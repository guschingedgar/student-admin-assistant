"""Measurement for the RAG part.

Tuning (threshold, chunk size, embedder, re-scoring) uses DEV data only:
  - data/rag_dev_questions.csv   (7 answerable + 3 no-answer, written by hand)
  - rag/dev_negatives.csv        (20 extra no-answer questions, checked against the corpus)
  - data/labelled_questions.csv  train + val splits (generated questions with their source guide; retrieval only)
The 20 questions of data/rag_test_set.csv are run ONCE, with a frozen config (run_final_test).
"""
import csv
import json
import os
from datetime import datetime

import numpy as np


def _read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sources(s):
    return {x.strip() for x in (s or "").split(";") if x.strip()}


def load_dev_sets(data_dir="data", rag_dir="rag"):
    dev = _read(os.path.join(data_dir, "rag_dev_questions.csv"))
    extra = _read(os.path.join(rag_dir, "dev_negatives.csv"))
    gen = [r for r in _read(os.path.join(data_dir, "labelled_questions.csv")) if r["split"] in ("train", "val")]
    qkey = next(k for k in gen[0] if k.endswith("question"))
    return {
        "hand_pos": [{"id": r["id"], "question": r["question"], "sources": sources(r["source_ids"])} for r in dev if r["type"] == "answerable"],
        "gen_pos": [{"id": f"g{i:03d}", "question": r[qkey], "sources": {r["source_id"]}} for i, r in enumerate(gen)],
        "neg": [{"id": r["id"], "question": r["question"], "sources": set()} for r in dev + extra if r["type"] == "no_answer"],
    }


# ------------------------------------------------------------ retrieval

def retrieval_report(rag, questions, k=None):
    """For each question: rank of the first passage from a correct guide, and the best score (what gate 1 sees)."""
    k = k or max(rag.cfg.k_retrieve, rag.cfg.k_context)
    rows = []
    for q in questions:
        hits = rag.retrieve(q["question"], k=k)
        rank = next((i + 1 for i, h in enumerate(hits) if h["chunk"]["fiche_id"] in q["sources"]), None)
        rows.append({"id": q["id"], "rank": rank, "best_score": hits[0]["score"] if hits else 0.0,
                     "top_fiche": hits[0]["chunk"]["fiche_id"] if hits else None})
    return rows


def retrieval_metrics(rows, ks=(1, 4, 10)):
    ranks = [r["rank"] for r in rows]
    out = {f"hit@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in ks}
    out["MRR"] = float(np.mean([1 / r if r else 0 for r in ranks]))
    out["n"] = len(rows)
    return out


# ------------------------------------------------------------ threshold (gate 1)

def threshold_sweep(pos_scores, neg_scores, thresholds=None):
    pos, neg = np.asarray(pos_scores), np.asarray(neg_scores)
    if thresholds is None:
        thresholds = np.unique(np.round(np.concatenate([pos, neg]), 3))
    rows = []
    for t in thresholds:
        keep = float(np.mean(pos >= t))      # answerable questions that reach the LLM
        refuse = float(np.mean(neg < t))     # no-answer questions stopped at gate 1
        rows.append({"threshold": float(t), "answerable_kept": keep, "no_answer_refused": refuse,
                     "balanced": (keep + refuse) / 2})
    return rows


def choose_threshold(pos_scores, neg_scores):
    """Best balanced accuracy on dev; ties go to the higher threshold (the prof tests a no-answer question).
    Gate 2 (the prompt) is the second line of defence, so a perfect gate 1 is not required."""
    rows = threshold_sweep(pos_scores, neg_scores)
    best = max(rows, key=lambda r: (round(r["balanced"], 6), r["threshold"]))
    return best["threshold"], rows


# ------------------------------------------------------------ end-to-end

def _failure_hint(row, res):
    retrieved = {h["fiche_id"] for h in res["hits"]}
    if row["type"] == "no_answer":
        return "" if res["refused"] else "near-miss passed both gates"
    src = sources(row["source_ids"])
    if not src & retrieved:
        return "retrieval: right guide not in the passages"
    if res["refused"]:
        return {"low_score": "gate 1: threshold too high", "llm_refused": "LLM refused despite right passage",
                "no_citation": "LLM answered without a valid citation",
                "unsupported_numbers": "gate 3: answer contained figures not in the passages"}.get(res["reason"], res["reason"])
    if not src & {c["id"] for c in res["citations"]}:
        return "citation: cites another guide"
    return ""   # retrieval and citation fine: judge the answer text by hand


def run_answers(rag, rows):
    return [rag.answer(r["question"]) for r in rows]


def run_final_test(rag, test_csv, out_dir, overwrite=False):
    """Run the 20 test questions once, with the current (frozen) config. Writes a sheet to grade by hand."""
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "test_results.csv")
    if os.path.exists(out_csv) and not overwrite:
        raise FileExistsError(f"{out_csv} exists: the test set is run once. Pass overwrite=True only if you mean it.")
    rag.cfg.to_json(os.path.join(out_dir, "frozen_config.json"))
    rows = _read(test_csv)
    out = []
    for r in rows:
        res = rag.answer(r["question"])
        cited = [c["id"] for c in res["citations"]]
        src = sources(r["source_ids"])
        out.append({
            "id": r["id"], "type": r["type"], "question": r["question"], "expected_answer": r["expected_answer"],
            "source_ids": r["source_ids"], "answer": res["answer"], "refused": res["refused"], "reason": res["reason"] or "",
            "top_score": round(res["score"], 4) if res["score"] is not None else "",
            "cited_ids": "; ".join(cited), "cited_by": res.get("cited_by", ""), "retrieved": "; ".join(h["chunk_id"] for h in res["hits"]),
            "refusal_correct": (res["refused"] if r["type"] == "no_answer" else ""),
            "citation_correct": (bool(src & set(cited)) if r["type"] == "answerable" else ""),
            "answer_grade": "",          # FILL BY HAND for answerable rows: correct / partial / wrong
            "failure_hint": _failure_hint(r, res),
            "failure_notes": "",         # FILL BY HAND: why it failed
            "raw_llm": res["raw_llm"] or "",
        })
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump({"run_at": datetime.now().isoformat(timespec="seconds"), "n": len(out)}, f, indent=2)
    return out_csv


def summarize(results_csv):
    """Report numbers. Answer grades must be filled in by hand first."""
    rows = _read(results_csv)
    ans = [r for r in rows if r["type"] == "answerable"]
    neg = [r for r in rows if r["type"] == "no_answer"]
    grades = [r["answer_grade"].strip().lower() for r in ans]
    missing = sum(g not in ("correct", "partial", "wrong") for g in grades)
    return {
        "answer_correct": f"{grades.count('correct')}/{len(ans)}",
        "answer_partial": f"{grades.count('partial')}/{len(ans)}",
        "citation_correct": f"{sum(r['citation_correct'] == 'True' for r in ans)}/{len(ans)}",
        "wrongly_refused": f"{sum(r['refused'] == 'True' for r in ans)}/{len(ans)}",
        "correct_refusals": f"{sum(r['refusal_correct'] == 'True' for r in neg)}/{len(neg)}",
        "ungraded_answers": missing,
    }
