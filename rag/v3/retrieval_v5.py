"""GPU part of the v5 retrieval experiment: passages translated into English (translate_passages.py).
For each question, candidates from: English search on French vectors (50, as v3), keyword v3 (30, as v3),
English search on English vectors (30), keyword search with the English question on the English passages (30).
Every candidate is re-scored with: English question vs French passage ("en|fr", as v3), French question vs French
passage ("llm|fr", as v3; French question reused from retr_v4.jsonl, greedy so identical), English question vs
English passage ("en|en"). Offline: analyze_v5.py.
Usage (repo root, GPU): python rag/v3/retrieval_v5.py --out rag/v3/runs/retr_v5.jsonl
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag")); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "rag", "v2"))
from pipeline import RAGConfig, RAGIndex, Embedder, Reranker, BM25, with_glossary
from run_v3 import questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dev,diag,olddev,heldout3")
    ap.add_argument("--fr", default=os.path.join(HERE, "runs", "retr_v4.jsonl"), help="stored French questions")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))
    index = RAGIndex.load(os.path.join(ROOT, "rag", "index"))
    import faiss
    ven = np.load(os.path.join(ROOT, "rag", "index", "vectors_en.npy")); fen = faiss.IndexFlatIP(ven.shape[1]); fen.add(ven)
    emb, rr = Embedder(cfg.embedder), Reranker()
    bm_fr, bm_en = BM25([c["text"] for c in index.chunks]), BM25([c["text_en"] for c in index.chunks])
    frq = {r["question"]: r["fr"]["llm"] for r in (json.loads(l) for l in open(a.fr, encoding="utf-8"))}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for q in questions(set(a.sets.split(","))):
            qv = emb.encode_queries([q["question"]])[0]
            fr = frq[q["question"]]
            cand = {}
            def add(src, pairs):
                for r, (_, i) in enumerate(pairs):
                    cand.setdefault(i, {})[src] = r + 1
            add("en", index.search(qv, 50))
            add("kw3", bm_fr.search(with_glossary(fr, q["question"], 3), 30))
            s, ids = fen.search(qv.reshape(1, -1).astype("float32"), 30)
            add("en_vec", [(float(x), int(i)) for x, i in zip(s[0], ids[0])])
            add("kw_en", bm_en.search(q["question"], 30))
            ids = sorted(cand)
            sc = {"en|fr": rr.score(q["question"], [index.chunks[i]["text"] for i in ids]),
                  "llm|fr": rr.score(fr, [index.chunks[i]["text"] for i in ids]),
                  "en|en": rr.score(q["question"], [index.chunks[i]["text_en"] for i in ids])}
            rec = {**q, "fr": fr, "cands": [{"chunk_id": index.chunks[i]["chunk_id"], "src": cand[i],
                                             "s": {k: round(float(v[j]), 5) for k, v in sc.items()}} for j, i in enumerate(ids)]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(q["id"], len(ids), flush=True)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
