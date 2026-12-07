"""GPU part of the v3 retrieval experiment (fix 1). For each question, store every candidate passage and its
re-scoring under each French query variant, so every retrieval setting is compared offline on the same numbers.

French query variants: llm (the chat model's translation, reused from the v2 run: greedy, so identical),
marian (Helsinki-NLP opus-mt-en-fr), each with or without the official-term dictionary.
Candidates: English embedding search top 50 + French embedding search top 30 + keyword (BM25) top 30 per variant.

Usage (repo root, GPU): python rag/v3/retrieval_v3.py --out rag/v3/runs/retr_dev.jsonl
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag")); sys.path.insert(0, os.path.join(ROOT, "rag", "v2"))
from pipeline import RAGConfig, RAGIndex, Embedder, Reranker, MarianTranslator, BM25, clean_translation, with_glossary
from run_v2 import load_questions

K_EN, K_FR, K_KW = 50, 30, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dev,diag,olddev")
    ap.add_argument("--llm_fr", default=os.path.join(ROOT, "rag", "v2", "runs", "dev_max.jsonl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))
    index = RAGIndex.load(os.path.join(ROOT, "rag", "index"))
    emb, rr, mt = Embedder(cfg.embedder), Reranker(), MarianTranslator()
    bm = BM25([c["text"] for c in index.chunks])
    llm_fr = {r["question"]: r["q_fr"] for r in (json.loads(l) for l in open(a.llm_fr, encoding="utf-8"))}
    qs = load_questions(set(a.sets.split(",")))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for q in qs:
            t0 = time.time(); m = clean_translation(mt(q["question"]), q["question"]); t_marian = time.time() - t0
            fr = {"llm": llm_fr[q["question"]], "marian": m}
            fr.update({k + "_g": with_glossary(v, q["question"]) for k, v in list(fr.items())})
            cand = {}                                         # chunk index -> {source: rank}
            def add(src, pairs):
                for r, (_, i) in enumerate(pairs):
                    cand.setdefault(i, {})[src] = r + 1
            add("en", index.search(emb.encode_queries([q["question"]])[0], K_EN))
            for v, text in fr.items():
                add("fr:" + v, index.search(emb.encode_queries([text])[0], K_FR))
                add("kw:" + v, bm.search(text, K_KW))
            ids = sorted(cand)
            texts = [index.chunks[i]["text"] for i in ids]
            scores = {"en": rr.score(q["question"], texts)}
            for v, text in fr.items():
                same = next((w for w in scores if w != "en" and fr.get(w) == text), None)
                scores[v] = scores[same] if same else rr.score(text, texts)
            rec = {**q, "fr": fr, "t_marian": round(t_marian, 3),
                   "cands": [{"chunk_id": index.chunks[i]["chunk_id"], "src": cand[i],
                              "s": {v: round(float(sc[j]), 5) for v, sc in scores.items()}} for j, i in enumerate(ids)]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(q["id"], len(ids), "cands |", m, flush=True)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
