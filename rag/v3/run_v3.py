"""GPU part of the v3 generation experiment (fixes 2 and 3, and the answer translator).

Retrieval uses rag/config.json with --set overrides (e.g. --set translator=marian glossary=all k_keyword=10).
For each question it stores the retrieved passages once, then the raw answer of every model x prompt variant
(base, brand rule, condition rule, both); a French answer also gets both translations (chat model, Marian).
Scoring happens offline with rag/v3/score_v3.py through the real RAG.finalize().

Usage (repo root, GPU):
  python rag/v3/run_v3.py --sets dev,diag,olddev --models Qwen/Qwen2.5-1.5B-Instruct:base,brand,cond,both \
      --set translator=marian --out rag/v3/runs/gen_dev.jsonl
Final check, once, after freezing: --sets heldout3 --models <frozen model>:<frozen variant>
"""
import argparse, csv, json, os, sys, time
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag")); sys.path.insert(0, os.path.join(ROOT, "rag", "v2"))
from pipeline import (RAG, RAGConfig, RAGIndex, Embedder, Reranker, HFChatLLM, MarianTranslator, MARIAN_FR_EN,
                      SYSTEM_PROMPT, TRANSLATE_SYSTEM, TRANSLATE_USER, looks_french, clean_answer, marian_answer)
from run_v2 import load_questions

VARIANTS = {"base": (False, False), "brand": (True, False), "cond": (False, True), "both": (True, True)}


def questions(sets):
    rows = load_questions(sets)
    for name, file in (("heldout3", "heldout_v3.csv"), ("heldout4", "heldout_v4.csv")):
        if name not in sets:
            continue
        for r in csv.DictReader(open(os.path.join(HERE, file), encoding="utf-8")):
            rows.append({"id": r["id"], "set": r["set"], "type": r["type"], "question": r["question"],
                         "sources": [s.strip() for s in r["source_ids"].split(";") if s.strip()]})
    return rows


def parse_value(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dev,diag,olddev")
    ap.add_argument("--models", nargs="+", required=True, help="name:variant1,variant2 ...")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))
    cfg = replace(cfg, **{k: parse_value(v) for k, v in (s.split("=", 1) for s in a.set)})
    index = RAGIndex.load(os.path.join(ROOT, "rag", "index"))
    emb, rr = Embedder(cfg.embedder), Reranker()
    mt_q, mt_a = MarianTranslator(), MarianTranslator(MARIAN_FR_EN)
    models = [(m.split(":")[0], m.split(":")[1].split(",")) for m in a.models]
    llms = {name: HFChatLLM(name, max_new_tokens=cfg.max_new_tokens) for name, _ in models}
    # retrieval: the chat model of the config translates the question when translator == "llm"
    rag = RAG(index, emb, cfg, reranker=rr, llm=llms.get(cfg.llm_model) or HFChatLLM(cfg.llm_model, max_new_tokens=cfg.max_new_tokens))
    rag.translator_q, rag.translator_a = mt_q, mt_a
    qs = questions(set(a.sets.split(",")))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for q in qs:
            t0 = time.time()
            ranked = rag.retrieve(q["question"], k=cfg.k_retrieve)
            t_ret = time.time() - t0
            hits = rag.select_context(ranked)
            rank = next((i + 1 for i, h in enumerate(ranked) if h["chunk"]["fiche_id"] in q["sources"]), None)
            rec = {**q, "config": {k: v for k, v in vars(cfg).items()}, "q_fr": rag._qfr.get(q["question"]),
                   "rank_expected": rank, "t_retrieve": round(t_ret, 2),
                   "hits": [{"chunk_id": h["chunk"]["chunk_id"], "score": float(h["score"]),
                             "retrieval_score": float(h["retrieval_score"])} for h in hits], "gens": {}}
            for name, variants in models:
                llm = llms[name]
                for v in variants:
                    prompt = RAG.build_prompt(q["question"], hits, *VARIANTS[v])
                    t1 = time.time(); raw = llm(SYSTEM_PROMPT, prompt)
                    gen = {"raw": raw, "t": round(time.time() - t1, 2), "french": looks_french(clean_answer(raw, hits))}
                    if gen["french"]:
                        t2 = time.time(); gen["translate"] = llm(TRANSLATE_SYSTEM, TRANSLATE_USER.format(text=raw))
                        gen["t_translate"] = round(time.time() - t2, 2)
                        t2 = time.time(); gen["translate_marian"] = marian_answer(mt_a, raw)
                        gen["t_translate_marian"] = round(time.time() - t2, 2)
                    rec["gens"][name.split("/")[-1] + ":" + v] = gen
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(q["id"], "rank", rank, "top", round(hits[0]["score"], 3), round(t_ret, 2), "s",
                  {g: ("FR" if x["french"] else "en") for g, x in rec["gens"].items()}, flush=True)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
