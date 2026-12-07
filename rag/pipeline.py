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


# English-answer fixes (v2). The 1.5B model drifts into French when it reads French passages.
EN_PREFIX = "Here is the answer in English:\n"
RETRY_INSTRUCTION = "\nWrite your answer in English only, not in French."
TRANSLATE_SYSTEM = "You translate French text into English."
QUERY_FR_SYSTEM = "You translate English into French."
QUERY_FR_USER = "Translate this question into French. Write only the translation.\n\n{q}"
QUERY_FR_HINT_USER = ("Translate this question into French. Where they fit, use these official French terms: {terms}. "
                      "Write only the translation.\n\n{q}")
TRANSLATE_USER = ("Translate the following text into English. Keep every number, amount, date and guide ID "
                  "(like F1234) exactly as written. Write only the translation.\n\n{text}")

# v3: dictionary of official French terms, built from the 73 guide titles (not from failing questions).
# When the English pattern appears in the question, the French term is added to the French query, so the
# search and the re-scoring see the words the guides actually use ("rent receipt" -> "quittance de loyer").
GLOSSARY = [
    (r"long[- ]stay visa|student visa|vls-ts", "visa de long séjour"),
    (r"short[- ]stay visa|schengen visa|tourist visa", "visa de court séjour Schengen"),
    (r"need a visa|visa requirement", "besoin d'un visa"),
    (r"residen(ce|t) (permit|card)|resident permit|titre de s[ée]jour|carte de s[ée]jour", "titre de séjour carte de séjour"),
    (r"application receipt|receipt (for|of) (my |the )?(residence |permit )?application|r[ée]c[ée]piss[ée]", "récépissé de demande de titre de séjour"),
    (r"proof of (address|residence|domicile)", "justificatif de domicile"),
    (r"\blost\b|\blose\b|\bloss\b", "perte"),
    (r"stolen|\btheft\b|\bstole\b", "vol"),
    (r"mobility (programme|program|scheme)|exchange student", "programme de mobilité"),
    (r"\beu\b|\beea\b|european|schengen", "européen UE EEE"),
    (r"entrance exam|competitive exam|admission exam|\bconcours\b", "concours"),
    (r"\bwork\b|\bjob\b|working|employment", "travailler emploi"),
    (r"after (my |the )?(studies|graduation|degree)|graduat|job search|look(ing)? for (a )?job", "recherche d'emploi après les études"),
    (r"start (a|my own) (company|business)|entrepreneur|own business", "création d'entreprise"),
    (r"internship|\bintern\b|placement|trainee", "stage stagiaire"),
    (r"stipend|intern(ship)? (pay|salary|allowance)|paid internship|gratification", "gratification"),
    (r"civil service|ministry|public (administration|service|sector)|government (office|department)", "fonction publique administration"),
    (r"housing (aid|benefit|allowance|assistance|help)|help (to |with )?(pay(ing)? )?(my |the )?rent|\bapl\b|\bals\b|\balf\b", "aide au logement APL"),
    (r"student (residence|housing|accommodation|dorm)|dormitory|\bdorm\b|crous", "logement étudiant Crous"),
    (r"scholarship|\bgrant\b|bursary|\bdse\b", "bourse sur critères sociaux dossier social étudiant"),
    (r"guarantor|guarantee|visale", "caution garant garantie Visale"),
    (r"deposit", "dépôt de garantie"),
    (r"move[- ]?in|check[- ]?in|inventory|condition report", "état des lieux d'entrée"),
    (r"move[- ]?out|check[- ]?out|leaving (the|my) (flat|apartment)", "état des lieux de sortie"),
    (r"flat[- ]?share|flat[- ]?mate|room[- ]?mate|house[- ]?mate|co[- ]?tenant|shared (flat|apartment)", "colocation colocataire"),
    (r"\bfurnished\b", "logement meublé"),
    (r"unfurnished", "logement vide"),
    (r"notice|give up (my|the) (flat|apartment)|end (my|the) lease|terminate|leave (my|the) (flat|apartment)", "préavis congé donné par le locataire"),
    (r"(home|renter'?s?|tenant|contents|housing) insurance", "assurance habitation"),
    (r"rent receipt|receipt for (my |the )?rent|proof of (rent )?payment", "quittance de loyer"),
    (r"decent|minimum size|too small|substandard|unfit|unhealthy (flat|housing)", "logement décent"),
    (r"\blease\b|rental (contract|agreement)|tenancy", "bail d'habitation"),
    (r"landlord|owner", "propriétaire bailleur"),
    (r"tenant|renter", "locataire"),
    (r"\brent\b", "loyer"),
    (r"apprentic", "apprenti alternance Mobili-Jeune"),
    (r"social security", "sécurité sociale"),
    (r"health (insurance|cover|coverage)", "assurance maladie"),
    (r"(carte )?vitale|health card", "carte Vitale"),
    (r"\bgp\b|family doctor|general practitioner|primary (care )?doctor|referring doctor", "médecin traitant"),
    (r"top[- ]?up|complementary (health|insurance)|mutuelle|supplementary (health|insurance)", "complémentaire santé mutuelle"),
    (r"free (health|medical)|\bcss\b|\bcmu\b|low[- ]income (health|medical)", "complémentaire santé solidaire"),
    (r"\behic\b|european health( insurance)? card|\bceam\b", "carte européenne d'assurance maladie CEAM"),
    (r"reimburs|refund", "remboursement"),
    (r"doctor|consultation|appointment|\bgp\b", "consultation médicale médecin"),
    (r"bank account|open (an|a) account|\bbank\b", "compte bancaire"),
    (r"refus|turned down|right to (an|a) (bank )?account", "droit au compte refus d'ouverture"),
    (r"account (agreement|terms|contract)|bank (terms|fees)", "convention de compte"),
    (r"financial (aid|help|support)|student aid|money help", "aides financières"),
    (r"income tax|tax return|declare|\btax(es)?\b", "impôt sur le revenu déclarer"),
    (r"activity bonus|in[- ]work benefit|prime d'activit", "prime d'activité"),
    (r"\brsa\b|minimum income|welfare|basic income", "RSA revenu de solidarité active"),
    (r"student loan|\bloan\b", "prêt étudiant garanti par l'État"),
    (r"tuition|registration fee|enrol(l)?ment fee|university fee|\bcvec\b", "frais d'inscription CVEC"),
    (r"enrol|register(ing)? (at|for|with) (a |the )?(university|school)|first registration|parcoursup|apply to (a |the )?university", "inscription enseignement supérieur"),
    (r"gap year|take a year off|break (from|in) (my )?studies", "césure"),
    (r"change (my )?(course|programme|program|major|degree)|switch (course|programme|program|major)|reorient", "réorientation"),
    (r"student[- ]entrepreneur", "statut étudiant-entrepreneur"),
    (r"erasmus|study abroad|exchange", "Erasmus +"),
    (r"driv(ing|er'?s?) licen[cs]e|drive", "permis de conduire"),
    (r"exchange (my |a |the )?(driving |driver'?s? )?licen[cs]e|swap (my )?licen[cs]e", "échange de permis de conduire"),
]

GLOSSARY_V3 = list(GLOSSARY)
# v4: EU/EEA/Swiss nationalities and countries point to the "européen" guides (a German licence, a Portuguese student).
EU_NATIONS = ("austria|austrian|belgi(um|an)|bulgaria|croatia|cyprus|cypriot|czech|denmark|danish|estonia|finland|finnish|germany|"
              "german|greece|greek|hungary|hungarian|ireland|irish|italy|italian|latvia|lithuania|luxembourg|malta|maltese|"
              "netherlands|dutch|poland|polish|portugal|portuguese|romania|slovakia|slovak|slovenia|spain|spanish|sweden|swedish|"
              "iceland|liechtenstein|norway|norwegian|switzerland|swiss")
GLOSSARY_V4 = GLOSSARY_V3 + [(r"\b(" + EU_NATIONS + r")\b", "européen UE EEE")]
GLOSSARIES = {3: GLOSSARY_V3, 4: GLOSSARY_V4}

# v3 prompt rules (fixes 2 and 3), added to the end of the answer instructions when switched on.
BRAND_RULE = (" If the question asks you to name or recommend a company, bank, product or service, say first that the "
              "official guides do not recommend any, then give the related official information from the passages.")
CONDITION_RULE = (" When a rule in the passages applies only in one situation (shown as 'Situation:' or in square brackets "
                  "such as [Vous avez ...]), start that sentence with the situation, for example 'If you have ...'.")
# Fix 2 done in code (the prompt rule made the 1.5B model invent advice, dev run 6 Dec): a question asking to
# name a company gets a fixed first sentence, then the related official information.
# Narrowed after the final check of 6 Dec: "what ... bank" also matched "What information must be in the agreement
# my bank gives me?" (n08), a real question. Only questions asking to choose a company now match.
BRAND_QUESTION = re.compile(r"\b(which|best|cheapest|recommend\w*)\b[^?]*\b(banks?|insurances?|insurers?|"
                            r"compan(y|ies)|operators?|providers?|brands?|apps?|websites?|agenc(y|ies)|mutuelles?|carriers?)\b", re.I)
BRAND_NOTICE = "The official guides don't recommend any specific company. Here is the related official information: "
MARIAN_EN_FR = "Helsinki-NLP/opus-mt-en-fr"
MARIAN_FR_EN = "Helsinki-NLP/opus-mt-fr-en"

# Same word lists as app/app.py (looks_french), so the pipeline and the app agree on what "French" means.
FRENCH_WORDS = {"le", "la", "les", "des", "du", "est", "vous", "pour", "une", "dans", "aux", "avec", "pas", "qui", "que", "sur"}
ENGLISH_WORDS = {"the", "is", "you", "to", "and", "of", "for", "your", "in", "with", "are", "can", "must", "if", "an"}

# "The passages do not contain ..." written as an answer instead of NOT_IN_DOCS (test q06, app log x8).
SOFT_REFUSAL = re.compile(
    r"(passages?|information|sources?|documents?|context|text|guides?)\b[^.]{0,60}?\b(do(es)?n['’]?t|do(es)? not|cannot|can['’]?t)\b"
    r"[^.]{0,40}?\b(contain|mention|provide|include|specify|address|answer|say|give|state)"
    r"|cannot be (directly |clearly )?(derived|determined|answered|found|inferred)"
    r"|no (specific |relevant )?information (is |was )?(provided|given|available|found)"
    r"|not (mentioned|specified|provided|addressed|found|covered|stated) in (the|these|this) (passages?|documents?|sources?|guides?|text)",
    re.I)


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
    # v2 options (defaults = v1 behaviour, so the v1 test run stays reproducible)
    gate3_include_headers: bool = False # gate 3 also reads the passage labels shown to the model (title, update date)
    gate3_number_formats: bool = False  # gate 3 reads French numbers ("5 405", "4,50") and English ones ("5,405", "4.50")
    detect_soft_refusal: bool = False   # an answer that opens by saying the passages don't answer counts as a refusal
    query_mode: str = "en"              # "en" | "fr_rerank" (re-score with a French translation of the question) |
                                        # "fr_both" (search and re-score with it) | "max" (re-score each passage with the
                                        # question AND its French translation, keep the higher score). The answer always
                                        # uses the original question.
    english_fix: str = "none"           # "none" | "prefill" (start every answer with English words) |
                                        # "retry" (re-ask when the answer is French) | "translate" (translate a French answer)
    # v3 options (defaults = v2 behaviour)
    translator: str = "llm"             # who translates the question into French: "llm" (the chat model) | "marian"
                                        # (Helsinki-NLP opus-mt-en-fr, a dedicated translation model)
    answer_translator: str = "llm"      # who translates a French answer into English: "llm" | "marian" (opus-mt-fr-en)
    glossary: str = "off"               # "off" | "search" (official French terms added to the French query used to search)
                                        # | "all" (also to the French query used for re-scoring)
    k_search_fr: int = 0                # extra candidates from the embedding search with the French query
    k_keyword: int = 0                  # extra candidates from a keyword search (BM25) on the French text
    brand_rule: bool = False            # prompt rule: questions asking to name a company/product (fix 2)
    condition_rule: bool = False        # prompt rule: keep the situation a rule applies to (fix 3)
    context: str = "top_k"              # passages given to the model: "top_k" (best k_context) | "top_guide" (best
                                        # k_context passages of the top passage's guide, the guide that is cited)
    brand_notice: bool = False          # fixed first sentence for questions asking to name a company (fix 2)
    # v4 options (fix 1 on unseen questions; defaults = v3 behaviour)
    glossary_version: int = 3           # 3: v3 dictionary | 4: + EU/EEA nationalities and countries
    glossary_hint: bool = False         # give the official terms to the translator, inside the translation prompt
    rerank_en_titles: bool = False      # re-score passages with their English section headings ("path_en") in front
    rerank_en_passages: bool = False    # also re-score with the English question against the passage translated into
                                        # English ("text_en", translate_passages.py); a passage keeps its best score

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

    def __call__(self, system, user, prefix=""):
        """prefix: text the answer is forced to start with (not returned)."""
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + prefix
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class MarianTranslator:
    """Dedicated translation model (Helsinki-NLP opus-mt). Long text is translated line by line."""

    def __init__(self, name=MARIAN_EN_FR, device=None):
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = MarianTokenizer.from_pretrained(name)
        self.model = MarianMTModel.from_pretrained(name).to(self.device).eval()

    def __call__(self, text):
        lines = (text or "").split("\n")
        todo = [l for l in lines if re.search(r"[A-Za-zÀ-ÿ]{2}", l)]
        out = {}
        if todo:
            batch = self.tok(todo, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
            with self.torch.no_grad():
                gen = self.model.generate(**batch, num_beams=4, max_new_tokens=512)
            out = dict(zip(todo, self.tok.batch_decode(gen, skip_special_tokens=True)))
        return "\n".join(out.get(l, l) for l in lines)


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
        self._qfr = {}                                  # French translations of questions (query_mode)
        self.translator_q = self.translator_a = None    # Marian models, set by the caller when used
        self._bm25 = None
        if config.query_mode != "en" and llm is None and config.translator == "llm":
            raise ValueError("query_mode needs the LLM to translate the question")

    # steps 5-7: embed the question, retrieve, optionally re-score
    def french_query(self, question):
        if question not in self._qfr:
            if self.cfg.translator == "marian":
                out = self.translator_q(question)
            elif self.cfg.glossary_hint and glossary_terms(question, self.cfg.glossary_version):
                terms = "; ".join(glossary_terms(question, self.cfg.glossary_version))
                out = self.llm(QUERY_FR_SYSTEM, QUERY_FR_HINT_USER.format(q=question, terms=terms))
            else:
                out = self.llm(QUERY_FR_SYSTEM, QUERY_FR_USER.format(q=question))
            self._qfr[question] = clean_translation(out, question)
        return self._qfr[question]

    def french_queries(self, question):
        """(French query for searching, French query for re-scoring), with the official terms when switched on."""
        fr = self.french_query(question)
        ext = with_glossary(fr, question, self.cfg.glossary_version) if self.cfg.glossary != "off" else fr
        return ext, (ext if self.cfg.glossary == "all" else fr)

    def keyword_search(self, query, k):
        if self._bm25 is None:
            self._bm25 = BM25([c["text"] for c in self.index.chunks])
        return self._bm25.search(query, k)

    def retrieve(self, question, k=None):
        k = k or self.cfg.k_context
        q_search = q_rerank = question
        if self.cfg.query_mode != "en":
            q_rerank = self.french_query(question)
            if self.cfg.query_mode == "fr_both":
                q_search = q_rerank
            elif self.cfg.query_mode == "max":
                q_rerank = None
        qvec = self.embedder.encode_queries([q_search])[0]
        hits = [{"chunk": self.index.chunks[i], "retrieval_score": s, "score": s}
                for s, i in self.index.search(qvec, max(self.cfg.k_retrieve, k))]
        if self.cfg.k_search_fr or self.cfg.k_keyword:          # v3: extra candidates found in French
            fr_search = self.french_queries(question)[0]
            seen = {h["chunk"]["chunk_id"] for h in hits}
            extra = []
            if self.cfg.k_search_fr:
                extra += self.index.search(self.embedder.encode_queries([fr_search])[0], self.cfg.k_search_fr)
            if self.cfg.k_keyword:
                extra += self.keyword_search(fr_search, self.cfg.k_keyword)
            for s, i in extra:
                if self.index.chunks[i]["chunk_id"] not in seen:
                    seen.add(self.index.chunks[i]["chunk_id"])
                    hits.append({"chunk": self.index.chunks[i], "retrieval_score": float(s), "score": float(s)})
        if self.cfg.use_reranker:
            texts = [rerank_text(h["chunk"], self.cfg.rerank_en_titles) for h in hits]
            if q_rerank is None:   # "max": English and French question, best of the two per passage
                rs = [max(a, b) for a, b in zip(self.reranker.score(question, texts),
                                                self.reranker.score(self.french_queries(question)[1], texts))]
            else:
                rs = self.reranker.score(q_rerank, texts)
            if self.cfg.rerank_en_passages:
                rs = [max(a, b) for a, b in zip(rs, self.reranker.score(question, [h["chunk"]["text_en"] for h in hits]))]
            for h, r in zip(hits, rs):
                h["score"] = r
            hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:k]

    # step 9: the prompt
    def select_context(self, ranked):
        """The passages given to the model, from the re-scored candidates (best first)."""
        if self.cfg.context == "top_guide" and ranked:
            top = ranked[0]["chunk"]["fiche_id"]
            return [h for h in ranked if h["chunk"]["fiche_id"] == top][:self.cfg.k_context]
        return ranked[:self.cfg.k_context]

    def prompt_for(self, question, hits):
        """The prompt with the v3 rules switched on in the config (same as build_prompt when they are off)."""
        return self.build_prompt(question, hits, brand_rule=self.cfg.brand_rule, condition_rule=self.cfg.condition_rule)

    @staticmethod
    def build_prompt(question, hits, brand_rule=False, condition_rule=False):
        blocks = []
        for h in hits:
            c = h["chunk"]
            situation = c["path"][len(c["title"]):].lstrip(" >") or "(general)"
            blocks.append(f"[{c['fiche_id']}] {c['title']} (updated {c['last_modified']})\n"
                          f"Situation: {situation}\n{c['body']}")
        rules = (BRAND_RULE if brand_rule else "") + (CONDITION_RULE if condition_rule else "")
        return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}" + ANSWER_INSTRUCTIONS + rules

    def _refusal(self, question, reason, hits, raw=None):
        return {"question": question, "answer": REFUSAL_TEXT, "refused": True, "reason": reason,
                "score": hits[0]["score"] if hits else None, "citations": [], "hits": _hit_summary(hits), "raw_llm": raw}

    # the whole thing
    def answer(self, question):
        question = (question or "").strip()
        if not question:
            return self._refusal(question, "empty_question", [])
        hits = self.retrieve(question) if self.cfg.context == "top_k" else \
            self.select_context(self.retrieve(question, k=self.cfg.k_retrieve))
        # gate 1: nothing close enough -> refuse without calling the LLM
        if not hits or hits[0]["score"] < self.cfg.threshold:
            return self._refusal(question, "low_score", hits)
        if self.llm is None:
            raise ValueError("No LLM loaded (use retrieve() for retrieval-only experiments)")
        raw = self.generate(question, hits)
        english_alt = None
        if self.cfg.english_fix in ("retry", "translate") and looks_french(clean_answer(raw, hits)):
            english_alt = self.english_alternative(question, hits, raw)
        return self.finalize(question, hits, raw, english_alt)

    def generate(self, question, hits):
        prompt = self.prompt_for(question, hits)
        if self.cfg.english_fix == "prefill":
            return self.llm(SYSTEM_PROMPT, prompt, prefix=EN_PREFIX)
        return self.llm(SYSTEM_PROMPT, prompt)          # v1 call, unchanged

    def english_alternative(self, question, hits, raw):
        """Second LLM call for a French answer: re-ask in English, or translate the answer."""
        if self.cfg.english_fix == "retry":
            return self.llm(SYSTEM_PROMPT, self.prompt_for(question, hits) + RETRY_INSTRUCTION, prefix=EN_PREFIX)
        if self.cfg.answer_translator == "marian":
            return marian_answer(self.translator_a, raw)
        return self.llm(TRANSLATE_SYSTEM, TRANSLATE_USER.format(text=raw))

    def finalize(self, question, hits, raw, english_alt=None):
        """Gates 2 and 3, citation and clean-up on the model output. No model call: the evaluation reuses it
        on stored outputs. english_alt: the retry or translation of a French answer, if one was made."""
        if english_alt is not None:
            raw_used = english_alt
            if self.cfg.english_fix == "translate" and NOT_IN_DOCS in raw.upper().replace(" ", "_") \
                    and NOT_IN_DOCS not in english_alt.upper().replace(" ", "_"):
                raw_used = english_alt + "\n" + NOT_IN_DOCS      # a translation keeps the model's own refusal
        else:
            raw_used = raw
        # gate 2: the model says the passages don't answer. It sometimes appends NOT_IN_DOCS after a real
        # answer (dev run): that counts as an answer and the marker is dropped.
        cited, text = parse_citations(raw_used, hits)
        text = re.sub(r"\s*" + NOT_IN_DOCS + r"\.?", " ", text, flags=re.I).strip()
        if NOT_IN_DOCS in raw_used.upper().replace(" ", "_") and len(text) < 40:
            return self._refusal(question, "llm_refused", hits, raw)
        if self.cfg.detect_soft_refusal and is_soft_refusal(text):
            return self._refusal(question, "llm_soft_refusal", hits, raw)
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
            missing = unsupported_numbers(text, hits, include_headers=self.cfg.gate3_include_headers,
                                          number_formats=self.cfg.gate3_number_formats)
            if missing:
                r = self._refusal(question, "unsupported_numbers", hits, raw)
                r["unsupported"] = missing
                return r
        if self.cfg.brand_notice and BRAND_QUESTION.search(question):
            text = BRAND_NOTICE + text
        by_id = {h["chunk"]["fiche_id"]: h["chunk"] for h in hits}
        citations = [{"id": i, "title": by_id[i]["title"], "url": by_id[i]["url"],
                      "last_modified": by_id[i]["last_modified"]} for i in cited]
        return {"question": question, "answer": text, "refused": False, "reason": None, "cited_by": cited_by,
                "model_cited": model_cited, "english_fixed": english_alt is not None,
                "score": hits[0]["score"], "citations": citations, "hits": _hit_summary(hits), "raw_llm": raw}


def rerank_text(chunk, en_titles=False):
    """Passage text read by the re-scorer; with en_titles, its English section headings go first."""
    if en_titles and chunk.get("path_en"):
        return chunk["path_en"] + "\n" + chunk["text"]
    return chunk["text"]


def glossary_terms(question, version=3):
    """Official French terms whose English pattern appears in the question (in dictionary order, no repeats)."""
    q, terms = (question or "").lower(), []
    for pattern, fr in GLOSSARIES[version]:
        if re.search(pattern, q) and fr not in terms:
            terms.append(fr)
    return terms


def with_glossary(french_query, question, version=3):
    terms = glossary_terms(question, version)
    return french_query + (" (" + ", ".join(terms) + ")" if terms else "")


def marian_answer(translator, raw):
    """Translate a French answer with Marian, keeping the SOURCE line and NOT_IN_DOCS untouched."""
    keep = [l for l in raw.split("\n") if re.match(r"\s*SOURCE\s*:", l, re.I) or NOT_IN_DOCS in l]
    body = "\n".join(l for l in raw.split("\n") if l not in keep)
    return "\n".join([translator(body)] + keep).strip()


_STOP_FR = set("""le la les l un une des du de d et ou en à a au aux dans par pour sur avec sans ce cet cette ces
se sa son ses leur leurs mon ma mes ton ta tes vous nous je tu il elle ils elles on y qui que qu quoi dont où est
sont être été avoir ai as avez ont pas ne plus moins si comme tout tous toute toutes peut peuvent puis-je dois doit
faire fait quel quelle quels quelles comment quand combien c s n m j t""".split())


def _tokens(text):
    return [w for w in re.findall(r"[a-zà-ÿ0-9]+", (text or "").lower()) if len(w) > 1 and w not in _STOP_FR]


class BM25:
    """Keyword search (Okapi BM25) over the chunk texts: finds exact official words such as "quittance"."""

    def __init__(self, texts, k1=1.5, b=0.75):
        import math
        from collections import Counter
        self.docs = [Counter(_tokens(t)) for t in texts]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query, k):
        q = set(_tokens(query))
        scores = []
        for i, (d, L) in enumerate(zip(self.docs, self.len)):
            s = sum(self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + self.k1 * (1 - self.b + self.b * L / self.avg))
                    for w in q if w in d)
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return scores[:k]


def clean_translation(out, fallback):
    """The French question from the model's reply. It sometimes writes "D'accord, voici la traduction :" first,
    or wraps the question in quotes: keep the line that looks like the question."""
    lines = [l.strip().strip('"«»“”').strip() for l in (out or "").split("\n") if l.strip()]
    lines = [l for l in lines if not re.search(r"(?i)traduction|translation|voici", l) or "?" in l]
    questions = [l for l in lines if "?" in l]
    return (questions or lines or [fallback])[0]


def looks_french(text):
    words = re.findall(r"[a-zà-ÿ]+", (text or "").lower())
    french, english = sum(w in FRENCH_WORDS for w in words), sum(w in ENGLISH_WORDS for w in words)
    return french >= 3 and french > english


def clean_answer(raw, hits):
    """The answer text as shown, before the gates (used to decide whether it is French)."""
    return re.sub(r"\s*" + NOT_IN_DOCS + r"\.?", " ", parse_citations(raw, hits)[1], flags=re.I).strip()


def is_soft_refusal(text):
    """True when the answer OPENS by saying the passages don't answer (first sentence). A later sentence such
    as "the passages don't mention summer, but the limit is 964 hours a year" keeps a real answer."""
    first = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    return bool(SOFT_REFUSAL.search(first))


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


def _fr_numbers(text):
    """Numbers as written in the French passages: space (or narrow space) between thousands, comma for decimals."""
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", text)          # 5 405 -> 5405, 1 144,21 -> 1144,21
    return {_norm(n) for n in re.findall(r"\d+(?:,\d+)?", text)}


def _en_number(n):
    """A number as the English answer writes it: comma before 3 digits = thousands, dot = decimals."""
    n = re.sub(r",(?=\d{3}(?!\d))", "", n)                                     # 5,405 -> 5405, 1,144.21 -> 1144.21
    return _norm(n)


def unsupported_numbers(answer, hits, include_headers=False, number_formats=False):
    """Figures in the answer that none of the passages contain: amounts (any size, must match an amount in the
    passages) and other numbers with 3+ digits or decimals. A cheap check against invented figures; small
    integers ("2 months") are too common to test this way."""
    parts = [h["chunk"]["text"] for h in hits]
    if include_headers:   # the label the model sees above each passage: "[F675] title (updated 2023-03-21)"
        parts += [f"{h['chunk']['fiche_id']} {h['chunk']['title']} {h['chunk']['last_modified']}" for h in hits]
    context = " ".join(parts).replace("\u202f", " ").replace("\xa0", " ")
    ctx_nums = {_norm(n) for n in _NUM.findall(context)} | {_norm(n.replace(".", "")) for n in _NUM.findall(context)}
    ctx_amounts = {_norm(a or b) for a, b in _AMOUNT.findall(context)}
    answer = re.sub(r"\bF\d+\b", "", answer)                                    # guide IDs are not figures
    if number_formats:
        ctx_nums |= _fr_numbers(context)
        joined = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", context)   # amounts written "5 405 €"
        ctx_amounts |= {_norm(a or b) for a, b in re.findall(
            r"(?:€\s*(\d+(?:,\d+)?)|(\d+(?:,\d+)?)\s*(?:€|euros?\b|EUR\b))", joined, re.I)}
        en = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
        amounts = {_en_number(a or b) for a, b in re.findall(
            r"(?:€\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)|(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:€|euros?\b|EUR\b))",
            answer, re.I)}
        others = {_en_number(n) for n in en.findall(answer)
                  if len(re.sub(r"\D", "", n.split(".")[0])) >= 3 or "." in n} - amounts
        missing = {a for a in amounts if a not in ctx_amounts} | {n for n in others if n not in ctx_nums}
        return sorted(missing)
    amounts = {_norm(a or b) for a, b in _AMOUNT.findall(answer)}
    others = {_norm(n) for n in _NUM.findall(answer)
              if len(n.replace(",", "").replace(".", "")) >= 3 or re.search(r"[.,]\d", n)} - amounts
    missing = {a for a in amounts if a not in ctx_amounts} | {n for n in others if n not in ctx_nums}
    return sorted(missing)


def _hit_summary(hits):
    return [{"chunk_id": h["chunk"]["chunk_id"], "fiche_id": h["chunk"]["fiche_id"], "path": h["chunk"]["path"],
             "score": round(float(h["score"]), 4), "retrieval_score": round(float(h["retrieval_score"]), 4)} for h in hits]
