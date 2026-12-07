"""Final check, run ONCE after the v2 settings are frozen: v1 vs v2 on the held-out questions.

v1 = frozen 22 Nov settings (rag/results/frozen_config.json) replayed on heldout.jsonl (English question, 20 candidates).
v2 = rag/config.json replayed on heldout_max.jsonl (generated with those settings).
"""
import json, os, sys
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "rag"))
import score_v2 as S
from pipeline import RAGConfig

V1 = RAGConfig.from_json(os.path.join(ROOT, "rag", "results", "frozen_config.json"))
V2 = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))


def run(path, cfg, k):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    recs = [r for r in recs if r["k"] == k]
    out = []
    for r in recs:
        res = S.outcome(r, cfg.english_fix, cfg.threshold, cfg.gate3_include_headers, cfg.detect_soft_refusal,
                        cfg.gate3_number_formats)
        out.append((r, res, S.judge(r, res) if r["type"] == "answerable" else {"refused": res["refused"]}))
    return out


def table(name, rows):
    pos = [j for r, _, j in rows if r["type"] == "answerable"]; neg = [j for r, _, j in rows if r["type"] == "no_answer"]
    print(f"{name}: answered {sum(j['answered'] for j in pos)}/{len(pos)}, right guide {sum(j['guide_ok'] for j in pos)}, "
          f"key facts {sum(bool(j['facts_ok']) for j in pos)}, English {sum(j['english'] for j in pos)}, "
          f"correct (auto) {sum(j['auto_correct'] for j in pos)}/{len(pos)} | no-answer refused {sum(j['refused'] for j in neg)}/{len(neg)}")


if __name__ == "__main__":
    v1 = run(os.path.join(HERE, "runs", "heldout.jsonl"), V1, V1.k_retrieve)
    v2 = run(os.path.join(HERE, "runs", "heldout_max.jsonl"), V2, V2.k_retrieve)
    table("v1", v1); table("v2", v2)
    print()
    for (r1, a1, j1), (r2, a2, j2) in zip(sorted(v1, key=lambda x: x[0]["id"]), sorted(v2, key=lambda x: x[0]["id"])):
        print(f"### {r2['id']} [{r2['type']}] {r2['question']}")
        print(f"  v1: {a1['reason'] or 'answered'} {j1}  | {a1['answer'][:200]}")
        print(f"  v2: {a2['reason'] or 'answered'} top={r2['hits'][0]['score']:.3f} {j2}\n      {a2['answer'][:600]}")
