"""RAG pipeline: embed -> retrieve -> (re-score) -> gate 1 -> prompt -> generate -> gate 2 -> answer.

Same structure as the Session 5.2 lab (FAISS + sentence-transformers + a small Qwen model),
adapted to French guides and English questions. Heavy libraries are imported only when a
model is actually loaded, so the plumbing can be tested with stand-ins.
"""
import json
import os
import re
from dataclasses import asdict, dataclass, field

import numpy as np

# Embedding models we compare. e5 models need "query: " / "passage: " prefixes.
EMBEDDERS = {
    "minilm": dict(name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", query_prefix="", passage_prefix=""),
    "e5-small": dict(name="intfloat/multilingual-e5-small", query_prefix="query: ", passage_prefix="passage: "),
    "e5-base": dict(name="intfloat/multilingual-e5-base", query_prefix="query: ", passage_prefix="passage: "),
}
RERANKER = "BAAI/bge-reranker-v2-m3"

REFUSAL_TEXT = ("I can't find this in the official Service-Public guides I use, so I won't guess. "
                "You can check service-public.gouv.fr or ask your school's international office.")
NOT_IN_DOCS = "NOT_IN_DOCS"

SYSTEM_PROMPT = ("You help international students in France with administrative procedures. "
                 "You answer ONLY from the passages you are given (official French government guides, written in French). "
                 "Never use outside knowledge. Never add websites, links, names or figures that are not in the passages.")

# Put at the END of the user message: a 1.5B model follows instructions there much better (dev run, 22 Nov).
ANSWER_INSTRUCTIONS = (
    "\n\nAnswer the question in English (translate from the French passages), in at most 3 sentences, using only the passages above. "
    "Keep official French terms in brackets. Then write a last line: SOURCE: <ID>, where <ID> is the guide ID shown in square brackets "
    f"before the passage you used. If the passages do not answer the question, write only: {NOT_IN_DOCS}")


@dataclass
class RAGConfig:
    embedder: str = "minilm"            # key of EMBEDDERS
    max_chars: int = 1000               # chunk size (see chunking.py)
    k_retrieve: int = 20                # candidates from FAISS
    k_context: int = 4                  # passages given to the LLM
    use_reranker: bool = False
    threshold: float = 0.0              # gate 1; CHOOSE IT ON DEV DATA (evaluate.choose_threshold)
    llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_new_tokens: int = 220
    cite: str = "top_passage"           # "top_passage": cite the guide of the best re-scored passage (dev run: the 1.5B
                                        # model's own SOURCE line was missing or pointed to the wrong guide too often).
                                        # "model": use the guide the model names, falling back to the top passage.
    require_citation: bool = False      # only with cite="model": refuse when the model names no retrieved guide
    check_numbers: bool = True          # gate 3: amounts and multi-digit numbers in the answer must appear in the passages

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


# ---------------------------------------------------------------- models

class Embedder:
    """sentence-transformers model with the right query/passage prefixes; vectors are L2-normalised."""

    def __init__(self, key="minilm", device=None):
        from sentence_transformers import SentenceTransformer
        spec = EMBEDDERS[key]
        self.key, self.name = key, spec["name"]
        self.qp, self.pp = spec["query_prefix"], spec["passage_prefix"]
        self.model = SentenceTransformer(self.name, device=device)
        self.max_seq_length = self.model.max_seq_length

    def _encode(self, texts, batch_size=32):
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 100)
        return np.asarray(v, dtype="float32")

    def encode_passages(self, texts):
        return self._encode([self.pp + t for t in texts])

    def encode_queries(self, texts):
        return self._encode([self.qp + t for t in texts])

    def truncation_rate(self, texts):
        """Share of passages longer than the model reads (the end of those is ignored when embedding)."""
        tok = self.model.tokenizer
        n = [len(tok(self.pp + t, add_special_tokens=True)["input_ids"]) for t in texts]
        return float(np.mean([x > self.max_seq_length for x in n]))


class Reranker:
    """Cross-encoder: reads question and passage together, returns a relevance score in [0, 1]."""

    def __init__(self, name=RERANKER, device=None):
        from sentence_transformers import CrossEncoder
        self.name = name
        self.model = CrossEncoder(name, device=device, max_length=512)

    def score(self, question, texts):
        s = self.model.predict([(question, t) for t in texts], show_progress_bar=False)
        s = np.asarray(s, dtype="float32")
        if s.min() < 0 or s.max() > 1:          # some versions return logits
            s = 1 / (1 + np.exp(-s))
        return s.tolist()


class HFChatLLM:
    """The lab's ask_llm(), as a callable: llm(system, user) -> text. Greedy decoding, so results are reproducible."""

    def __init__(self, name="Qwen/Qwen2.5-1.5B-Instruct", device=None, max_new_tokens=220):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name, self.max_new_tokens = name, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(self.device)

    def __call__(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------- index

@dataclass
class RAGIndex:
    chunks: list
    vectors: np.ndarray
    embedder_key: str
    max_chars: int
    faiss_index: object = field(default=None, repr=False)

    def __post_init__(self):
        import faiss
        if self.faiss_index is None:
            self.faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])   # normalised vectors: dot product = cosine
            self.faiss_index.add(self.vectors)

    def search(self, qvec, k):
        scores, ids = self.faiss_index.search(qvec.reshape(1, -1).astype("float32"), k)
        return [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, "vectors.npy"), self.vectors)
        with open(os.path.join(folder, "chunks.jsonl"), "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump({"embedder": self.embedder_key, "max_chars": self.max_chars, "n_chunks": len(self.chunks)}, f, indent=2)

    @classmethod
    def load(cls, folder):
        with open(os.path.join(folder, "meta.json")) as f:
            meta = json.load(f)
        with open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8") as f:
            chunks = [json.loads(l) for l in f]
        vectors = np.load(os.path.join(folder, "vectors.npy"))
        return cls(chunks, vectors, meta["embedder"], meta["max_chars"])


def build_index(chunks, embedder, max_chars):
    vectors = embedder.encode_passages([c["text"] for c in chunks])
    return RAGIndex(chunks, vectors, getattr(embedder, "key", "custom"), max_chars)


# ---------------------------------------------------------------- the assistant

def format_citation(c):
    """Attribution required by the Licence Ouverte: source, guide, date, link."""
    return f"Service-Public.gouv.fr / DILA — {c['title']} ({c['id']}, updated {c['last_modified']}) — {c['url']}"


class RAG:
    def __init__(self, index, embedder, config, reranker=None, llm=None):
        if index.embedder_key != getattr(embedder, "key", index.embedder_key):
            raise ValueError(f"Index was built with {index.embedder_key}, not {embedder.key}")
        if config.use_reranker and reranker is None:
            raise ValueError("config.use_reranker is True but no reranker was given")
        self.index, self.embedder, self.cfg = index, embedder, config
        self.reranker, self.llm = reranker, llm

    # steps 5-7: embed the question, retrieve, optionally re-score
    def retrieve(self, question, k=None):
        k = k or self.cfg.k_context
        qvec = self.embedder.encode_queries([question])[0]
        hits = [{"chunk": self.index.chunks[i], "retrieval_score": s, "score": s}
                for s, i in self.index.search(qvec, max(self.cfg.k_retrieve, k))]
        if self.cfg.use_reranker:
            rs = self.reranker.score(question, [h["chunk"]["text"] for h in hits])
            for h, r in zip(hits, rs):
                h["score"] = r
            hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:k]

    # step 9: the prompt
    @staticmethod
    def build_prompt(question, hits):
        blocks = []
        for h in hits:
            c = h["chunk"]
            situation = c["path"][len(c["title"]):].lstrip(" >") or "(general)"
            blocks.append(f"[{c['fiche_id']}] {c['title']} (updated {c['last_modified']})\n"
                          f"Situation: {situation}\n{c['body']}")
        return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}" + ANSWER_INSTRUCTIONS

    def _refusal(self, question, reason, hits, raw=None):
        return {"question": question, "answer": REFUSAL_TEXT, "refused": True, "reason": reason,
                "score": hits[0]["score"] if hits else None, "citations": [], "hits": _hit_summary(hits), "raw_llm": raw}

    # the whole thing
    def answer(self, question):
        question = (question or "").strip()
        if not question:
            return self._refusal(question, "empty_question", [])
        hits = self.retrieve(question)
        # gate 1: nothing close enough -> refuse without calling the LLM
        if not hits or hits[0]["score"] < self.cfg.threshold:
            return self._refusal(question, "low_score", hits)
        if self.llm is None:
            raise ValueError("No LLM loaded (use retrieve() for retrieval-only experiments)")
        raw = self.llm(SYSTEM_PROMPT, self.build_prompt(question, hits))
        # gate 2: the model says the passages don't answer. It sometimes appends NOT_IN_DOCS after a real
        # answer (dev run): that counts as an answer and the marker is dropped.
        cited, text = parse_citations(raw, hits)
        text = re.sub(r"\s*" + NOT_IN_DOCS + r"\.?", " ", text, flags=re.I).strip()
        if NOT_IN_DOCS in raw.upper().replace(" ", "_") and len(text) < 40:
            return self._refusal(question, "llm_refused", hits, raw)
        text = strip_unknown_links(text, hits)
        model_cited, top = cited, hits[0]["chunk"]["fiche_id"]
        if self.cfg.cite == "model":
            if not cited and self.cfg.require_citation:
                return self._refusal(question, "no_citation", hits, raw)
            cited, cited_by = (cited, "model") if cited else ([top], "retrieval")
        else:
            cited, cited_by = [top], "retrieval"
        # gate 3: figures the passages do not contain are probably invented
        if self.cfg.check_numbers:
            missing = unsupported_numbers(text, hits)
            if missing:
                r = self._refusal(question, "unsupported_numbers", hits, raw)
                r["unsupported"] = missing
                return r
        by_id = {h["chunk"]["fiche_id"]: h["chunk"] for h in hits}
        citations = [{"id": i, "title": by_id[i]["title"], "url": by_id[i]["url"],
                      "last_modified": by_id[i]["last_modified"]} for i in cited]
        return {"question": question, "answer": text, "refused": False, "reason": None, "cited_by": cited_by,
                "model_cited": model_cited,
                "score": hits[0]["score"], "citations": citations, "hits": _hit_summary(hits), "raw_llm": raw}


def parse_citations(raw, hits):
    """Guide IDs the answer cites, in order, kept only if they were in the context.
    Citations to guides we did not give the model are removed from the text."""
    allowed = {h["chunk"]["fiche_id"] for h in hits}
    cited = []
    for fid in re.findall(r"\b(F\d+)\b", raw):
        if fid in allowed and fid not in cited:
            cited.append(fid)
    text = re.sub(r"(?im)^\W*SOURCES?\s*:.*$", "", raw)                     # the SOURCE line is shown as citations instead
    text = re.sub(r"(?i)\s*SOURCES?\s*:\s*[\[<(]?F\d+[\]>)]?\.?\s*$", "", text)  # ... also when it ends the last sentence
    text = re.sub(r"[\[<(]\s*(F\d+)\s*[\]>)]", lambda m: m.group(0) if m.group(1) in allowed else "", text)
    return cited, re.sub(r"[ \t]{2,}", " ", text).strip()


def strip_unknown_links(text, hits):
    """Keep link text, drop URLs and domain names that none of the passages contain (the model invents them)."""
    context = " ".join(h["chunk"]["text"] for h in hits).lower()
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                  lambda m: m.group(0) if m.group(2).lower() in context else m.group(1), text)
    text = re.sub(r"\s*\(?(?:https?://|www\.)[^\s)]+\)?",
                  lambda m: m.group(0) if m.group(0).strip(" ()").lower() in context else "", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_AMOUNT = re.compile(r"(?:€\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:€|euros?\b|EUR\b))", re.I)


def _norm(n):
    n = n.replace(",", ".")
    return n[:-3] if n.endswith(".00") else n


def unsupported_numbers(answer, hits):
    """Figures in the answer that none of the passages contain: amounts (any size, must match an amount in the
    passages) and other numbers with 3+ digits or decimals. A cheap check against invented figures; small
    integers ("2 months") are too common to test this way."""
    context = " ".join(h["chunk"]["text"] for h in hits).replace("\u202f", " ").replace("\xa0", " ")
    ctx_nums = {_norm(n) for n in _NUM.findall(context)} | {_norm(n.replace(".", "")) for n in _NUM.findall(context)}
    ctx_amounts = {_norm(a or b) for a, b in _AMOUNT.findall(context)}
    answer = re.sub(r"\bF\d+\b", "", answer)                                    # guide IDs are not figures
    amounts = {_norm(a or b) for a, b in _AMOUNT.findall(answer)}
    others = {_norm(n) for n in _NUM.findall(answer)
              if len(n.replace(",", "").replace(".", "")) >= 3 or re.search(r"[.,]\d", n)} - amounts
    missing = {a for a in amounts if a not in ctx_amounts} | {n for n in others if n not in ctx_nums}
    return sorted(missing)


def _hit_summary(hits):
    return [{"chunk_id": h["chunk"]["chunk_id"], "fiche_id": h["chunk"]["fiche_id"], "path": h["chunk"]["path"],
             "score": round(float(h["score"]), 4), "retrieval_score": round(float(h["retrieval_score"]), 4)} for h in hits]
