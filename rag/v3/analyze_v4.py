"""Offline part of the v4 retrieval experiment: rebuild the final ranking of each setting from
rag/v3/runs/retr_v4.jsonl and compare, separately on the old practice questions and on the 15 questions of the
6 Dec final check (now practice data too).

Setting = (translation: llm | hint, dictionary: 3 | 4, re-scored text: fr | en (English headings first)).
Candidates: English search top 50 + keyword search top 30 with (translation + dictionary). Score = max(score with
the English question, score with the French query), as in query_mode="max".
"""
import itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def rank(rec, tr="llm", gv=3, text="fr", kw=30):
    key = f"{tr}_g{gv}"
    out = []
    for c in rec["cands"]:
        if c["src"].get("en", 99) <= 50 or c["src"].get("kw:" + key, 99) <= kw:
            out.append((max(c["s"]["en|" + text], c["s"][f"{tr}|{text}"]), c["chunk_id"]))
    out.sort(reverse=True)
    return out


def info(rec, **s):
    rk = rank(rec, **s)
    exp = next((i + 1 for i, (_, cid) in enumerate(rk) if cid.split("#")[0] in rec["sources"]), None)
    return rk[0][0], exp


def metrics(recs, setting, t):
    P = {r["id"]: info(r, **setting) for r in recs if r["type"] == "answerable"}
    N = {r["id"]: info(r, **setting)[0] for r in recs if r["type"] == "no_answer"}
    auc = sum((p[0] > n) + 0.5 * (p[0] == n) for p in P.values() for n in N.values()) / max(len(P) * len(N), 1)
    return dict(top4=sum(1 for p in P.values() if p[1] and p[1] <= 4), answered=sum(p[0] >= t for p in P.values()),
                ans_top4=sum(1 for p in P.values() if p[0] >= t and p[1] and p[1] <= 4),
                neg_ref=sum(n < t for n in N.values()), auc=round(auc, 3), nP=len(P), nN=len(N), P=P, N=N)


SETTINGS = [dict(tr=tr, gv=gv, text=tx) for tr, gv, tx in
            [("llm", 3, "fr"), ("llm", 4, "fr"), ("hint", 4, "fr"), ("llm", 3, "en"), ("llm", 4, "en"), ("hint", 4, "en")]]

if __name__ == "__main__":
    recs = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "retr_v4.jsonl"))
    groups = {"old practice (62)": [r for r in recs if r["set"] != "heldout3"],
              "6 Dec check (15)": [r for r in recs if r["set"] == "heldout3"], "all (77)": recs}
    for t in [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0.1").split(",")]:
        print(f"\n=== threshold {t}")
        for g, rs in groups.items():
            print(f"-- {g}")
            for s in SETTINGS:
                m = metrics(rs, s, t)
                print(f"  {s['tr']:4s} dict{s['gv']} {s['text']}:  top4 {m['top4']:>2}/{m['nP']}  answered {m['answered']:>2} (top4 {m['ans_top4']:>2})"
                      f"  no-answer refused {m['neg_ref']:>2}/{m['nN']}  AUC {m['auc']}")
