"""GPU part of the v2 evaluation: run retrieval and the LLM once per question and setting, store everything.

Scoring (thresholds, gate options, which English fix) happens afterwards on these stored outputs with
rag/v2/score_v2.py, which reuses RAG.finalize(): no model is needed there, so every combination is
compared on exactly the same model outputs.

Usage (repo root, GPU):  python rag/v2/run_v2.py --sets dev,diag --k 20,50 --out rag/v2/runs/dev.jsonl
The held-out set is run once, at the end:  --sets heldout
"""
import argparse, csv, json, os, sys, time
from dataclasses import replace
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline import (RAG, RAGConfig, RAGIndex, Embedder, Reranker, HFChatLLM, SYSTEM_PROMPT, EN_PREFIX,
                      RETRY_INSTRUCTION, TRANSLATE_SYSTEM, TRANSLATE_USER, looks_french, clean_answer)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def load_questions(sets):
    rows = []
    for r in csv.DictReader(open(os.path.join(HERE, "questions.csv"), encoding="utf-8")):
        if r["set"] in sets:
            rows.append({"id": r["id"], "set": r["set"], "type": r["type"], "question": r["question"],
                         "sources": [s.strip() for s in r["source_ids"].split(";") if s.strip()]})
    if "olddev" in sets:   # v1 practice questions (7 answerable + 3 no-answer, and the 19 extra no-answer)
        for r in csv.DictReader(open(os.path.join(ROOT, "data", "rag_dev_questions.csv"), encoding="utf-8-sig")):
            rows.append({"id": r["id"], "set": "olddev", "type": r["type"], "question": r["question"],
                         "sources": [s.strip() for s in r["source_ids"].split(";") if s.strip()]})
        for r in csv.DictReader(open(os.path.join(ROOT, "rag", "dev_negatives.csv"), encoding="utf-8")):
            rows.append({"id": r["id"], "set": "olddev", "type": "no_answer", "question": r["question"], "sources": []})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dev,diag,olddev")
    ap.add_argument("--k", default="20,50")
    ap.add_argument("--gens", default="base,prefill")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qmode", default="en", help="en | fr_rerank | fr_both")
    a = ap.parse_args()
    cfg = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))
    index = RAGIndex.load(os.path.join(ROOT, "rag", "index"))
    emb, rr = Embedder(cfg.embedder), Reranker()
    llm = HFChatLLM(cfg.llm_model, max_new_tokens=cfg.max_new_tokens)
    qs = load_questions(set(a.sets.split(",")))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for k in [int(x) for x in a.k.split(",")]:
            rag = RAG(index, emb, replace(cfg, k_retrieve=k, query_mode=a.qmode), reranker=rr, llm=llm)
            for q in qs:
                t0 = time.time()
                ranked = rag.retrieve(q["question"], k=k)          # all k candidates, re-scored, best first
                hits = ranked[:cfg.k_context]
                rank = next((i + 1 for i, h in enumerate(ranked) if h["chunk"]["fiche_id"] in q["sources"]), None)
                prompt = RAG.build_prompt(q["question"], hits)
                rec = {**q, "k": k, "qmode": a.qmode, "q_fr": rag._qfr.get(q["question"]), "rank_expected": rank, "t_retrieve": round(time.time() - t0, 2),
                       "hits": [{"chunk_id": h["chunk"]["chunk_id"], "score": float(h["score"]),
                                 "retrieval_score": float(h["retrieval_score"])} for h in hits], "gens": {}}
                for g in a.gens.split(","):
                    t1 = time.time()
                    raw = llm(SYSTEM_PROMPT, prompt, prefix=EN_PREFIX) if g == "prefill" else llm(SYSTEM_PROMPT, prompt)
                    gen = {"raw": raw, "t": round(time.time() - t1, 2), "french": looks_french(clean_answer(raw, hits))}
                    if gen["french"]:     # the two second-call fixes, only needed for French answers
                        t2 = time.time()
                        gen["retry"] = llm(SYSTEM_PROMPT, prompt + RETRY_INSTRUCTION, prefix=EN_PREFIX)
                        gen["t_retry"] = round(time.time() - t2, 2); t2 = time.time()
                        gen["translate"] = llm(TRANSLATE_SYSTEM, TRANSLATE_USER.format(text=raw))
                        gen["t_translate"] = round(time.time() - t2, 2)
                    rec["gens"][g] = gen
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print(k, q["id"], "rank", rank, "top", round(hits[0]["score"], 3),
                      {g: ("FR" if v["french"] else "en") for g, v in rec["gens"].items()}, flush=True)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
