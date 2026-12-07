"""GPU part of the v4 retrieval experiment (fix 1 on unseen questions). For each question, store all candidates
and their re-scoring under each variant, so every combination is compared offline on the same numbers.

French query: "llm" (chat model, plain prompt, as v3) or "hint" (chat model given the official terms of the
v4 dictionary). Keyword search (BM25, 30) with: llm + v3 dictionary (= v3), llm + v4 dictionary, hint + v4 dictionary.
Re-scoring with the English question, llm and hint, each on the French passage ("fr") and on the passage with its
English headings in front ("en"). Needs rag/index/chunks.jsonl with path_en (add_english_paths.py).

Usage (repo root, GPU): python rag/v3/retrieval_v4.py --out rag/v3/runs/retr_v4.jsonl
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag")); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "rag", "v2"))
from pipeline import (RAGConfig, RAGIndex, Embedder, Reranker, HFChatLLM, BM25, clean_translation, with_glossary,
                      glossary_terms, rerank_text, QUERY_FR_SYSTEM, QUERY_FR_USER, QUERY_FR_HINT_USER)
from run_v3 import questions

K_EN, K_KW = 50, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dev,diag,olddev,heldout3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))
    index = RAGIndex.load(os.path.join(ROOT, "rag", "index"))
    assert all("path_en" in c for c in index.chunks), "run add_english_paths.py first"
    emb, rr, llm = Embedder(cfg.embedder), Reranker(), HFChatLLM(cfg.llm_model, max_new_tokens=cfg.max_new_tokens)
    bm = BM25([c["text"] for c in index.chunks])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for q in questions(set(a.sets.split(","))):
            t0 = time.time()
            fr = {"llm": clean_translation(llm(QUERY_FR_SYSTEM, QUERY_FR_USER.format(q=q["question"])), q["question"])}
            terms = glossary_terms(q["question"], 4)
            fr["hint"] = clean_translation(llm(QUERY_FR_SYSTEM, QUERY_FR_HINT_USER.format(q=q["question"], terms="; ".join(terms))),
                                           q["question"]) if terms else fr["llm"]
            t_tr = time.time() - t0
            search = {"llm_g3": with_glossary(fr["llm"], q["question"], 3), "llm_g4": with_glossary(fr["llm"], q["question"], 4),
                      "hint_g4": with_glossary(fr["hint"], q["question"], 4)}
            cand = {}
            for r, (_, i) in enumerate(index.search(emb.encode_queries([q["question"]])[0], K_EN)):
                cand.setdefault(i, {})["en"] = r + 1
            for v, text in search.items():
                for r, (_, i) in enumerate(bm.search(text, K_KW)):
                    cand.setdefault(i, {})["kw:" + v] = r + 1
            ids = sorted(cand)
            scores = {}
            for tt in ("fr", "en"):
                texts = [rerank_text(index.chunks[i], tt == "en") for i in ids]
                scores["en|" + tt] = rr.score(q["question"], texts)
                scores["llm|" + tt] = rr.score(fr["llm"], texts)
                scores["hint|" + tt] = scores["llm|" + tt] if fr["hint"] == fr["llm"] else rr.score(fr["hint"], texts)
            rec = {**q, "fr": fr, "terms": terms, "t_translate": round(t_tr, 2),
                   "cands": [{"chunk_id": index.chunks[i]["chunk_id"], "src": cand[i],
                              "s": {k: round(float(v[j]), 5) for k, v in scores.items()}} for j, i in enumerate(ids)]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(q["id"], len(ids), "|", fr["hint"], flush=True)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
