"""Regression check: with the frozen v1 config, the current pipeline must give the same final answer, refusal
and reason as the 20 stored v1 test results (rag/results/test_results.csv), from their stored model outputs.
Usage (repo root): python rag/v3/check_v1_reproduces.py
"""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag"))
from pipeline import RAG, RAGConfig, RAGIndex

cfg = RAGConfig.from_json(os.path.join(ROOT, "rag", "results", "frozen_config.json"))
chunks = {json.loads(l)["chunk_id"]: json.loads(l) for l in open(os.path.join(ROOT, "rag", "index", "chunks.jsonl"), encoding="utf-8")}


class _Emb:
    key = cfg.embedder


idx = RAGIndex.__new__(RAGIndex); idx.embedder_key = cfg.embedder
rag = RAG(idx, _Emb(), cfg, reranker=object())
ok = 0
rows = list(csv.DictReader(open(os.path.join(ROOT, "rag", "results", "test_results.csv"), encoding="utf-8")))
for r in rows:
    hits = [{"chunk": chunks[c.strip()], "score": float(r["top_score"]), "retrieval_score": 0.0} for c in r["retrieved"].split(";")]
    res = rag._refusal(r["question"], "low_score", hits) if hits[0]["score"] < cfg.threshold else rag.finalize(r["question"], hits, r["raw_llm"])
    same = (str(res["refused"]) == r["refused"] and (res["reason"] or "") == r["reason"] and res["answer"] == r["answer"])
    ok += same
    if not same:
        print("DIFF", r["id"], res["refused"], res["reason"], "| stored:", r["refused"], r["reason"])
print(f"v1 defaults reproduce stored test results: {ok}/{len(rows)}")
