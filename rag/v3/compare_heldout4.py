"""Final check of 7 Dec (run once): v3 (frozen config) vs v4 (English passages in re-scoring, cut-off 0.15) on the
15 new questions of heldout_v4.csv. Prints the summary, then every answer.
Usage: python rag/v3/compare_heldout4.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_v3 as S

G = "Qwen2.5-1.5B-Instruct:base"
runs = {}
for name, f in (("v3", "heldout4_v3.jsonl"), ("v4", "heldout4_v4.jsonl")):
    recs = [json.loads(l) for l in open(os.path.join(HERE, "runs", f), encoding="utf-8")]
    runs[name] = [(r, S.outcome(r, G, "llm", r["config"]["threshold"], True)) for r in recs]
for name, rs in runs.items():
    pos = [(r, S.judge(r, o)) for r, o in rs if r["type"] == "answerable"]
    neg = [S.judge(r, o) for r, o in rs if r["type"] == "no_answer"]
    guide4 = sum(1 for r, _ in pos if r["rank_expected"] and r["rank_expected"] <= 4 and r["hits"][0]["score"] >= r["config"]["threshold"])
    t = sum(r["t_retrieve"] for r, _ in rs) / len(rs)
    print(f"{name}: right guide in passages and above cut-off {guide4}/{len(pos)} | answered {sum(j['answered'] for _, j in pos)}/{len(pos)}"
          f" | correct (auto) {sum(j['auto_correct'] for _, j in pos)}/{len(pos)} | no-answer OK {sum(j['refused_ok'] for j in neg)}/{len(neg)}"
          f" | retrieval {t:.1f} s")
for (r, a), (_, b) in zip(runs["v3"], runs["v4"]):
    print(f"\n### {r['id']} [{r['type']}] {r['question']}")
    for name, rr, o in (("v3", r, a), ("v4", _, b)):
        print(f"  {name}: top={rr['hits'][0]['score']:.3f} rank={rr['rank_expected']} reason={o['reason']} {S.judge(rr, o)}\n      {o['answer'][:500]}")
