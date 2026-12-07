"""Final check (run once, after rag/config.json was frozen): v2 vs v3 on the 15 new questions of heldout_v3.csv.
Both runs use the same 1.5B model and prompt; v2 = v3 settings with glossary=off, k_keyword=0, brand_notice off.
Usage: python rag/v3/compare_heldout_v3.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_v3 as S

GEN = "Qwen2.5-1.5B-Instruct:base"
runs = {"v2": (os.path.join(HERE, "runs", "heldout3_v2.jsonl"), False),
        "v3": (os.path.join(HERE, "runs", "heldout3_v3.jsonl"), True)}
recs = {k: [json.loads(l) for l in open(p, encoding="utf-8")] for k, (p, _) in runs.items()}
for k, (_, brand) in runs.items():
    s = S.summarize(recs[k], GEN, "llm", recs[k][0]["config"]["threshold"], brand)
    t = sum(r["t_retrieve"] for r in recs[k]) / len(recs[k])
    print(f"{k}: answered {s['answered']}/{s['n_pos']}, correct (auto) {s['auto_correct']}/{s['n_pos']}, English {s['in_english']}"
          f" | no-answer ok {s['neg_ok']}/{s['n_neg']} (refused {s['neg_refused']}) | retrieval {t:.2f} s")
print()
for a, b in zip(recs["v2"], recs["v3"]):
    print(f"### {a['id']} [{a['type']}] {a['question']}")
    for k, r, brand in (("v2", a, False), ("v3", b, True)):
        res = S.outcome(r, GEN, "llm", r["config"]["threshold"], brand)
        print(f"  {k}: top={r['hits'][0]['score']:.3f} rank={r['rank_expected']} reason={res['reason']} {S.judge(r, res)}")
        print(f"      {res['answer']}")
