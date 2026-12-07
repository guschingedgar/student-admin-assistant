"""Score stored v3 generation runs (rag/v3/run_v3.py output) for every model x prompt variant x answer translator
x threshold, by replaying the stored outputs through RAG.finalize() (the code the app runs). No model needed.

No-answer questions: a refusal is correct, and so is an answer whose first sentence says the official guides do not
name or recommend any company (the behaviour fix 2 asks for). Rule fixed before the final check was run.

Usage: python rag/v3/score_v3.py rag/v3/runs/gen_dev.jsonl [--detail gen=Qwen2.5-1.5B-Instruct:base,tr=llm,threshold=0.1]
"""
import argparse, csv, json, os, re, sys
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag")); sys.path.insert(0, os.path.join(ROOT, "rag", "v2"))
from pipeline import RAG, RAGConfig, RAGIndex, looks_french
import score_v2 as S2

KEYS = dict(S2.KEYS)
for _f in ("heldout_v3.csv", "heldout_v4.csv"):
    if os.path.exists(os.path.join(HERE, _f)):
        for r in csv.DictReader(open(os.path.join(HERE, _f), encoding="utf-8")):
            KEYS[r["id"]] = [k for k in r["key_facts"].split(" && ") if k]
NO_BRAND = re.compile(r"(do(es)?n['’]?t|do(es)? not|never) (recommend|name|mention|list|endorse|specify) (any|a specific|specific|particular)", re.I)


class _Emb:
    key = S2.BASE.embedder


def outcome(rec, gen_key, tr, threshold, brand_notice=False):
    cfg = RAGConfig(**{**rec["config"], "threshold": threshold, "answer_translator": tr, "query_mode": "en",
                       "brand_notice": brand_notice})
    idx = RAGIndex.__new__(RAGIndex); idx.embedder_key = cfg.embedder
    rag = RAG(idx, _Emb(), cfg, reranker=object())
    hits = [{"chunk": S2.CHUNKS[h["chunk_id"]], "score": h["score"], "retrieval_score": h["retrieval_score"]} for h in rec["hits"]]
    if hits[0]["score"] < threshold:
        return rag._refusal(rec["question"], "low_score", hits)
    g = rec["gens"][gen_key]
    alt = (g.get("translate_marian") if tr == "marian" else g.get("translate")) if g["french"] else None
    return rag.finalize(rec["question"], hits, g["raw"], alt)


def judge(rec, res):
    if rec["type"] == "no_answer":
        first = re.split(r"(?<=[.!?])\s+", res["answer"].strip(), maxsplit=1)[0]
        return {"refused_ok": res["refused"] or bool(NO_BRAND.search(first)), "refused": res["refused"]}
    keys = KEYS.get(rec["id"], [])
    answered = not res["refused"]
    d = {"answered": answered,
         "guide_ok": answered and bool(set(rec["sources"]) & {c["id"] for c in res["citations"]}),
         "english": answered and not looks_french(res["answer"]),
         "facts_ok": (answered and all(re.search(k, res["answer"], re.I) for k in keys)) if keys else None}
    d["auto_correct"] = bool(answered and d["english"] and d["guide_ok"] and (d["facts_ok"] if keys else True))
    return d


def summarize(recs, gen_key, tr, threshold, brand_notice=False):
    pos = [r for r in recs if r["type"] == "answerable"]; neg = [r for r in recs if r["type"] == "no_answer"]
    J = [judge(r, outcome(r, gen_key, tr, threshold, brand_notice)) for r in pos]
    N = [judge(r, outcome(r, gen_key, tr, threshold, brand_notice)) for r in neg]
    return {"answered": sum(j["answered"] for j in J), "auto_correct": sum(j["auto_correct"] for j in J),
            "in_english": sum(j["english"] for j in J), "n_pos": len(pos),
            "neg_ok": sum(n["refused_ok"] for n in N), "neg_refused": sum(n["refused"] for n in N), "n_neg": len(neg)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--thresholds", default="0.08,0.1,0.12")
    ap.add_argument("--detail")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.runs, encoding="utf-8")]
    if a.detail:
        o = dict(kv.split("=", 1) for kv in a.detail.split(","))
        for r in recs:
            res = outcome(r, o["gen"], o["tr"], float(o["threshold"]), o.get("brand") == "1")
            print(f"### {r['id']} [{r['set']}/{r['type']}] top={r['hits'][0]['score']:.3f} rank={r['rank_expected']} "
                  f"reason={res['reason']} {judge(r, res)}\n  Q: {r['question']}\n  A: {res['answer']}\n")
        return
    gens = sorted({g for r in recs for g in r["gens"]})
    print(f"{'generation':42s} tr      thr   answered correct(auto) English  no-answer ok (refused)")
    for g in gens:
        for tr in ("llm", "marian"):
            for t, b in [(float(x), b) for x in a.thresholds.split(",") for b in (False, True)]:
                s = summarize(recs, g, tr, t, b)
                print(f"{g:42s} {tr:7s} {t:<5}{' +notice' if b else '        '} {s['answered']:>2}/{s['n_pos']}    {s['auto_correct']:>2}/{s['n_pos']}"
                      f"        {s['in_english']:>2}      {s['neg_ok']:>2}/{s['n_neg']} ({s['neg_refused']})")


if __name__ == "__main__":
    main()
