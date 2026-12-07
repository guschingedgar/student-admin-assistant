"""Practice-set comparison, v3 vs v4 (English passages in re-scoring, cut-off 0.15), end to end (answers and gates).
v3 = runs/gen_dev_A.jsonl (old practice) + runs/heldout3_v3.jsonl (6 Dec questions); v4 = runs/gen_v4_dev.jsonl.
Usage: python rag/v3/compare_dev_v4.py [--detail]
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_v3 as S

G = "Qwen2.5-1.5B-Instruct:base"
load = lambda f: [json.loads(l) for l in open(os.path.join(HERE, "runs", f), encoding="utf-8")]
v3 = {r["id"]: r for r in load("gen_dev_A.jsonl") + load("heldout3_v3.jsonl")}
v4 = {r["id"]: r for r in load("gen_v4_dev.jsonl")}
res = {}
for name, recs, t in (("v3", v3, 0.1), ("v4", v4, 0.15)):
    for i, r in recs.items():
        out = S.outcome(r, G, "llm", t, True)
        res[(name, i)] = (S.judge(r, out), out)
for label, ids in (("old practice", [i for i in v4 if v4[i]["set"] != "heldout3"]),
                   ("6 Dec questions", [i for i in v4 if v4[i]["set"] == "heldout3"]), ("all", list(v4))):
    for name in ("v3", "v4"):
        pos = [res[(name, i)][0] for i in ids if v4[i]["type"] == "answerable"]
        neg = [res[(name, i)][0] for i in ids if v4[i]["type"] == "no_answer"]
        print(f"{label:16s} {name}: answered {sum(j['answered'] for j in pos):>2}/{len(pos)}  correct (auto) "
              f"{sum(j['auto_correct'] for j in pos):>2}/{len(pos)}  no-answer OK {sum(j['refused_ok'] for j in neg):>2}/{len(neg)}")
if "--detail" in sys.argv:
    for i in v4:
        a, b = res[("v3", i)], res[("v4", i)]
        if a[0] != b[0]:
            print(f"\n### {i} [{v4[i]['type']}] {v4[i]['question']}")
            for n, (j, o) in (("v3", a), ("v4", b)):
                print(f"  {n}: {o['reason']} {j}\n      {o['answer'][:400]}")
