"""Offline part of the v5 retrieval experiment (rag/v3/runs/retr_v5.jsonl): passages translated into English.
Setting = (which candidate sources, which scores are maxed). Compared on the old practice questions and on the
15 questions of the 6 Dec final check (practice data since then).
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {"v3": ("en", "kw3"), "v3+en_vec": ("en", "kw3", "en_vec"), "v3+kw_en": ("en", "kw3", "kw_en"),
           "all": ("en", "kw3", "en_vec", "kw_en"), "en_only": ("en", "en_vec", "kw_en")}
LIMIT = {"en": 50, "kw3": 30, "en_vec": 30, "kw_en": 30}
SCORES = {"v3 (en|fr,llm|fr)": ("en|fr", "llm|fr"), "+en|en": ("en|fr", "llm|fr", "en|en"),
          "no translation (en|fr,en|en)": ("en|fr", "en|en"), "en|en only": ("en|en",)}


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def rank(rec, src="v3", sc="v3 (en|fr,llm|fr)"):
    out = [(max(c["s"][k] for k in SCORES[sc]), c["chunk_id"]) for c in rec["cands"]
           if any(c["src"].get(s, 99) <= LIMIT[s] for s in SOURCES[src])]
    out.sort(reverse=True)
    return out


def info(rec, **s):
    rk = rank(rec, **s)
    return rk[0][0], next((i + 1 for i, (_, cid) in enumerate(rk) if cid.split("#")[0] in rec["sources"]), None)


def metrics(recs, s, t):
    P = {r["id"]: info(r, **s) for r in recs if r["type"] == "answerable"}
    N = {r["id"]: info(r, **s)[0] for r in recs if r["type"] == "no_answer"}
    auc = sum((p[0] > n) + 0.5 * (p[0] == n) for p in P.values() for n in N.values()) / max(len(P) * len(N), 1)
    return dict(top4=sum(1 for p in P.values() if p[1] and p[1] <= 4), answered=sum(p[0] >= t for p in P.values()),
                ans_top4=sum(1 for p in P.values() if p[0] >= t and p[1] and p[1] <= 4),
                neg_ref=sum(n < t for n in N.values()), auc=round(auc, 3), nP=len(P), nN=len(N), P=P, N=N)


if __name__ == "__main__":
    recs = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "retr_v5.jsonl"))
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    groups = {"old practice (62)": [r for r in recs if r["set"] != "heldout3"],
              "6 Dec check (15)": [r for r in recs if r["set"] == "heldout3"], "all (77)": recs}
    for g, rs in groups.items():
        print(f"-- {g}, threshold {t}")
        for src in SOURCES:
            for sc in SCORES:
                m = metrics(rs, dict(src=src, sc=sc), t)
                print(f"  {src:10s} {sc:30s} top4 {m['top4']:>2}/{m['nP']}  answered {m['answered']:>2} (top4 {m['ans_top4']:>2})"
                      f"  refused {m['neg_ref']:>2}/{m['nN']}  AUC {m['auc']}")
