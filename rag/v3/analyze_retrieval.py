"""Offline part of the v3 retrieval experiment: rebuild the final ranking of every retrieval setting from the
stored candidates and scores (rag/v3/runs/retr_dev.jsonl) and compare them.

A setting = (translator, glossary, k_search_fr, k_keyword). Ranking as in RAG.retrieve with query_mode="max":
candidates = English search top 50 (+ French search top k_search_fr + keyword top k_keyword), each scored with
max(score with the English question, score with the French query), best first.
"""
import itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def rank(rec, translator="llm", glossary="off", k_fr=0, k_kw=0, k_en=50):
    v_search = translator + ("_g" if glossary != "off" else "")
    v_rerank = translator + ("_g" if glossary == "all" else "")
    out = []
    for c in rec["cands"]:
        src = c["src"]
        keep = (src.get("en", 99) <= k_en or src.get("fr:" + v_search, 99) <= k_fr or src.get("kw:" + v_search, 99) <= k_kw)
        if keep:
            out.append((max(c["s"]["en"], c["s"][v_rerank]), c["chunk_id"]))
    out.sort(reverse=True)
    return out


def metrics(recs, setting, threshold):
    pos = [r for r in recs if r["type"] == "answerable"]; neg = [r for r in recs if r["type"] == "no_answer"]
    def info(r):
        rk = rank(r, **setting)
        exp = next((i + 1 for i, (_, cid) in enumerate(rk) if cid.split("#")[0] in r["sources"]), None)
        return rk[0][0], exp, len(rk)
    P = {r["id"]: info(r) for r in pos}; N = {r["id"]: info(r)[0] for r in neg}
    auc = sum((p[0] > n) + 0.5 * (p[0] == n) for p in P.values() for n in N.values()) / (len(P) * len(N))
    return {"top4": sum(1 for p in P.values() if p[1] and p[1] <= 4),
            "found": sum(1 for p in P.values() if p[1]),
            "answered": sum(1 for p in P.values() if p[0] >= threshold),
            "answered_top4": sum(1 for p in P.values() if p[0] >= threshold and p[1] and p[1] <= 4),
            "neg_refused": sum(1 for n in N.values() if n < threshold), "auc": round(auc, 3),
            "n_pos": len(P), "n_neg": len(N), "cands": round(sum(p[2] for p in P.values()) / len(P)), "_P": P, "_N": N}


GRID = [dict(translator=t, glossary=g, k_fr=f, k_kw=k)
        for t, g, f, k in itertools.product(["llm", "marian"], ["off", "search", "all"], [0, 10, 30], [0, 10, 30])]


if __name__ == "__main__":
    recs = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "retr_dev.jsonl"))
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    print(f"{'setting':48s} found top4  answered(top4)  neg_refused  AUC  cands")
    for s in GRID:
        m = metrics(recs, s, t)
        print(f"{str(list(s.values())):48s} {m['found']:>2}/{m['n_pos']} {m['top4']:>2}   {m['answered']:>2} ({m['answered_top4']:>2})"
              f"         {m['neg_refused']:>2}/{m['n_neg']}  {m['auc']}  {m['cands']}")
