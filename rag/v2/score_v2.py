"""Score stored v2 runs (rag/v2/run_v2.py output) under every combination of settings, without any model.

Each combination replays the SAME model outputs through RAG.finalize() (the code the app runs), so the
differences between combinations come only from the settings, not from model randomness.

Usage: python rag/v2/score_v2.py rag/v2/runs/dev.jsonl [--detail name=value,...]
"""
import argparse, csv, itertools, json, os, re, sys
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag"))
from pipeline import RAG, RAGConfig, RAGIndex, looks_french

CHUNKS = {json.loads(l)["chunk_id"]: json.loads(l) for l in open(os.path.join(ROOT, "rag", "index", "chunks.jsonl"), encoding="utf-8")}
KEYS = {r["id"]: [k for k in r["key_facts"].split(" && ") if k]
        for r in csv.DictReader(open(os.path.join(HERE, "questions.csv"), encoding="utf-8"))}
BASE = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))


class _Emb:
    key = BASE.embedder


def _rag(cfg):
    idx = RAGIndex.__new__(RAGIndex); idx.embedder_key = BASE.embedder
    return RAG(idx, _Emb(), cfg, reranker=object())


def outcome(rec, english, threshold, headers, soft, formats=False):
    """Final result of one stored record under one combination of settings."""
    hits = [{"chunk": CHUNKS[h["chunk_id"]], "score": h["score"], "retrieval_score": h["retrieval_score"]} for h in rec["hits"]]
    cfg = replace(BASE, k_retrieve=rec["k"], threshold=threshold, gate3_include_headers=headers,
                  detect_soft_refusal=soft, english_fix=english, gate3_number_formats=formats,
                  query_mode="en")  # passages already stored: no translation needed offline
    rag = _rag(cfg)
    if hits[0]["score"] < threshold:
        return rag._refusal(rec["question"], "low_score", hits)
    gen = rec["gens"]["prefill" if english == "prefill" else "base"]
    alt = gen.get(english) if english in ("retry", "translate") and gen["french"] else None
    return rag.finalize(rec["question"], hits, gen["raw"], alt)


def judge(rec, res):
    keys = KEYS.get(rec["id"], [])
    answered = not res["refused"]
    d = {"answered": answered,
         "guide_ok": answered and bool(set(rec["sources"]) & {c["id"] for c in res["citations"]}),
         "english": answered and not looks_french(res["answer"]),
         "facts_ok": (answered and all(re.search(k, res["answer"], re.I) for k in keys)) if keys else None}
    d["auto_correct"] = bool(answered and d["english"] and d["guide_ok"] and (d["facts_ok"] if keys else True))
    return d


def summarize(recs, english, threshold, headers, soft, formats=False):
    pos = [r for r in recs if r["type"] == "answerable"]; neg = [r for r in recs if r["type"] == "no_answer"]
    J = [(r, judge(r, outcome(r, english, threshold, headers, soft, formats))) for r in pos]
    keyed = [j for r, j in J if KEYS.get(r["id"])]
    refused = sum(outcome(r, english, threshold, headers, soft, formats)["refused"] for r in neg)
    return {"answered": sum(j["answered"] for _, j in J), "guide_ok": sum(j["guide_ok"] for _, j in J),
            "facts_ok": sum(bool(j["facts_ok"]) for j in keyed), "n_keyed": len(keyed),
            "in_english": sum(j["english"] for _, j in J), "auto_correct": sum(j["auto_correct"] for _, j in J),
            "n_pos": len(pos), "neg_refused": refused, "n_neg": len(neg)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--thresholds", default="0.063,0.05,0.04,0.03,0.02,0.01,0.005")
    ap.add_argument("--detail", help="k=20,english=retry,threshold=0.063,headers=1,soft=1")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.runs, encoding="utf-8")]
    if a.detail:
        o = dict(kv.split("=") for kv in a.detail.split(","))
        for r in [r for r in recs if r["k"] == int(o["k"])]:
            res = outcome(r, o["english"], float(o["threshold"]), o["headers"] == "1", o["soft"] == "1", o.get("formats") == "1")
            j = judge(r, res) if r["type"] == "answerable" else {"refused_ok": res["refused"]}
            print(f"### {r['id']} [{r['set']}/{r['type']}] top={r['hits'][0]['score']:.3f} rank={r['rank_expected']} "
                  f"reason={res['reason']} {j}\n    Q: {r['question']}\n    A: {res['answer'][:500]}")
        return
    rows = []
    for k, english, t, headers, soft, formats in itertools.product(
            sorted({r["k"] for r in recs}),
            [e for e in ["none", "prefill", "retry", "translate"] if e != "prefill" or all("prefill" in r["gens"] for r in recs)],
            [float(x) for x in a.thresholds.split(",")], [False, True], [False, True], [False, True]):
        sub = [r for r in recs if r["k"] == k]
        rows.append({"k": k, "english": english, "threshold": t, "headers": int(headers), "soft": int(soft),
                     "formats": int(formats), **summarize(sub, english, t, headers, soft, formats)})
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
