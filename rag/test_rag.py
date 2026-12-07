"""Plumbing tests with stand-in models (no downloads). Run from the repo root: python rag/test_rag.py"""
import os
import sys
import tempfile
import unicodedata
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from chunking import chunk_corpus, load_corpus, sections_with_paths          # noqa: E402
from evaluate import (choose_threshold, load_dev_sets, retrieval_metrics,     # noqa: E402
                      retrieval_report, run_final_test, summarize)
from pipeline import (NOT_IN_DOCS, RAG, RAGConfig, build_index, parse_citations,  # noqa: E402
                      strip_unknown_links, unsupported_numbers, looks_french, is_soft_refusal,
                      clean_translation, glossary_terms, with_glossary, BM25, marian_answer,
                      BRAND_RULE, CONDITION_RULE)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


class HashEmbedder:
    """Stand-in for a sentence-transformer: hashed character trigrams. Word overlap only, no meaning."""
    key = "hash"

    def _vec(self, t):
        t = unicodedata.normalize("NFKD", t.lower())
        v = np.zeros(512, dtype="float32")
        for i in range(len(t) - 2):
            v[zlib.crc32(t[i:i + 3].encode()) % 512] += 1
        return v / (np.linalg.norm(v) or 1)

    def encode_passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    encode_queries = encode_passages


class FakeLLM:
    """Cites the first passage, or refuses when told to."""

    def __init__(self, mode="cite"):
        self.mode, self.calls = mode, 0

    def __call__(self, system, user):
        self.calls += 1
        first = user.split("[", 1)[1].split("]", 1)[0]
        return {"cite": f"Answer from the guide.\nSOURCE: {first}", "refuse": NOT_IN_DOCS,
                "nocite": "An answer with no citation.", "bad": "Wrong citation [F99999].",
                "invented": "A meal costs 1 euro. SOURCE: " + first,
                "late_refusal": "Each tenant must be insured, see [site](https://www.fake.com). SOURCE: " + first + "\n\n" + NOT_IN_DOCS}[self.mode]


def test_chunker():
    guides = {g["id"]: g for g in load_corpus(os.path.join(DATA, "corpus.jsonl"))}
    chunks = chunk_corpus(guides.values())
    assert {c["fiche_id"] for c in chunks} == set(guides), "every guide must produce chunks"
    assert all(len(c["body"]) <= 1.2 * 1000 for c in chunks)
    q06 = [c for c in chunks if c["fiche_id"] == "F31269" and "délai maximum de 2 mois" in c["body"]]
    assert q06 and all("non conforme" in c["path"] for c in q06), "q06: '2 months' must keep its situation"
    q11 = [c for c in chunks if c["fiche_id"] == "F1069" and "Secteur 1 | 30 € | 30 € | 19 €" in c["body"]]
    assert q11 and "Médecin traitant > Généraliste" in q11[0]["path"], "q11: GP table must keep its situation"
    # empty headings become labels, note headings do not
    paths = [p for p, _ in sections_with_paths("### A\n##### Sit\n##### Rappel\nx\n##### Quel est le délai ?\ny")]
    assert paths == [["A", "Sit", "Rappel"], ["A", "Sit", "Quel est le délai ?"]], paths
    print(f"chunker ok: {len(chunks)} chunks")
    return chunks


def test_gates(chunks):
    idx = build_index(chunks, HashEmbedder(), 1000)
    q = "Quel est le délai pour rendre le dépôt de garantie ?"
    llm = FakeLLM("cite")
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=llm).answer(q)
    assert not r["refused"] and r["citations"] and r["citations"][0]["url"].startswith("https://")
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=1.01), llm=llm).answer(q)
    assert r["refused"] and r["reason"] == "low_score" and llm.calls == 1, "gate 1 must not call the LLM"
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=FakeLLM("cite")).answer(q)
    assert "SOURCE" not in r["answer"] and r["model_cited"], r["answer"]
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=FakeLLM("refuse")).answer(q)
    assert r["refused"] and r["reason"] == "llm_refused"
    for mode in ("nocite", "bad", "cite"):   # default: always cite the top passage's guide
        r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=FakeLLM(mode)).answer(q)
        assert not r["refused"] and r["cited_by"] == "retrieval" and r["citations"][0]["id"] == r["hits"][0]["fiche_id"]
        assert "F99999" not in r["answer"]
    for mode in ("nocite", "bad"):   # cite="model": fall back to the top passage, or refuse if citations are required
        r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, cite="model"), llm=FakeLLM(mode)).answer(q)
        assert not r["refused"] and r["cited_by"] == "retrieval"
        r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, cite="model", require_citation=True), llm=FakeLLM(mode)).answer(q)
        assert r["refused"] and r["reason"] == "no_citation"
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, cite="model"), llm=FakeLLM("cite")).answer(q)
    assert r["cited_by"] == "model"
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=FakeLLM("late_refusal")).answer(q)
    assert not r["refused"] and NOT_IN_DOCS not in r["answer"] and "fake.com" not in r["answer"] and "see site" in r["answer"], r["answer"]
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=FakeLLM("invented")).answer(q)
    assert r["refused"] and r["reason"] == "unsupported_numbers" and r["unsupported"] == ["1"], r
    assert RAG(idx, HashEmbedder(), RAGConfig(), llm=llm).answer("  ")["reason"] == "empty_question"
    cited, text = parse_citations("A [F1] B [F2231] C [F2231]", [{"chunk": {"fiche_id": "F2231"}}])
    assert cited == ["F2231"] and "[F1]" not in text
    cited, text = parse_citations("It is 3 months.\nSOURCE: <F2231>", [{"chunk": {"fiche_id": "F2231"}}])
    assert cited == ["F2231"] and text == "It is 3 months.", text
    ctx = [{"chunk": {"text": "Secteur 1 | 30 € | 19 € ; 964 heures ; 4,50 € par heure ; 1 mois"}}]
    assert unsupported_numbers("You get €19 back for a €30 visit, max 964 hours, €4.50 an hour.", ctx) == []
    assert unsupported_numbers("It costs 1 euro and 1,250 hours.", ctx) == ["1", "1.250"]
    assert unsupported_numbers("A meal costs 1 euro.", [{"chunk": {"text": "le repas à 1\u202f€ est disponible"}}]) == []
    assert strip_unknown_links("Go to www.made-up.fr now", [{"chunk": {"text": "x"}}]) == "Go to now"
    print("gates ok")
    return idx


def test_v2(idx):
    """v2 options: defaults keep v1 behaviour; each option does only its own job."""
    # French detection (same rule as the app)
    assert looks_french("Vous devez demander la carte de séjour dans les délais pour le titre.")
    assert not looks_french("You must apply for the residence permit (titre de séjour) in time.")
    # soft refusal only when the answer OPENS by saying the passages don't answer
    assert is_soft_refusal("The passages do not contain specific details about this. Therefore it cannot be derived.")
    assert is_soft_refusal("The answer cannot be directly derived from these passages alone.")
    assert not is_soft_refusal("The limit is 964 hours a year. The passages do not mention a summer exception.")
    assert not is_soft_refusal("Yes, each flatmate must be insured against rental risks.")
    # gate 3 sees the passage label only with the option on
    hit = [{"chunk": {"fiche_id": "F675", "title": "Sécurité sociale", "last_modified": "2023-03-21", "text": "pas de date ici"}}]
    assert unsupported_numbers("Guide F675 (updated 2023-03-21).", hit) == ["2023"]
    assert unsupported_numbers("Guide F675 (updated 2023-03-21).", hit, include_headers=True) == []
    q = "Quel est le délai pour rendre le dépôt de garantie ?"
    first_id = lambda user: user.split("[", 1)[1].split("]", 1)[0]
    class FrenchLLM:
        def __call__(self, system, user, prefix=""):
            if "Translate" in user:
                return "You must return the deposit within the time limit."
            return ("Here: you must return it." if prefix else
                    "Vous devez rendre le dépôt de garantie dans le délai pour le locataire.") + " SOURCE: " + first_id(user)
    for fix, expect in [("none", True), ("translate", False), ("retry", False), ("prefill", False)]:
        r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, english_fix=fix), llm=FrenchLLM()).answer(q)
        assert not r["refused"] and looks_french(r["answer"]) == expect, (fix, r["answer"])
    r = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, detect_soft_refusal=True),
            llm=lambda s, u: "The passages do not mention this. SOURCE: " + first_id(u)).answer(q)
    assert r["refused"] and r["reason"] == "llm_soft_refusal"
    # number formats: French passages vs English answers
    fr = [{"chunk": {"fiche_id": "F1228", "title": "Impôt", "last_modified": "2026-01-01",
                     "text": "abattement maximal égal à 5\u202f405 € ; 4,50 € par heure ; revenu supérieur à 1 144,21 €"}}]
    good = "Up to 5,405 euros, 4.50 euros an hour, and more than €1,144.21."
    assert unsupported_numbers(good, fr) != []                                   # v1 reading: false alarm
    assert unsupported_numbers(good, fr, number_formats=True) == []
    assert unsupported_numbers("Up to 6,405 euros or 4.80 an hour.", fr, number_formats=True) == ["4.80", "6405"]
    assert unsupported_numbers("A meal costs 1 euro.", fr, number_formats=True) == ["1"]
    # French version of the question: skip the model's chatter
    assert clean_translation("D'accord, voici la traduction en français :\n\nComment dure la carte ?", "q") == "Comment dure la carte ?"
    assert clean_translation('"Puis-je travailler l\'été ?"', "q") == "Puis-je travailler l'été ?"
    assert clean_translation("", "fallback") == "fallback"
    # "max": a passage keeps the better of its English and French scores
    class TwoScores:
        def score(self, q, texts):
            return [0.9 if q.startswith("FR") else 0.1 for _ in texts]
    class Tr:
        def __call__(self, system, user, prefix=""):
            return "FR question ?" if "into French" in user else "ok. SOURCE: " + user.split("[", 1)[1].split("]", 1)[0]
    idx_r = idx
    rag = RAG(idx_r, HashEmbedder(), RAGConfig(threshold=0.5, use_reranker=True, query_mode="max"), reranker=TwoScores(), llm=Tr())
    assert rag.retrieve("q")[0]["score"] == 0.9 and not rag.answer("q")["refused"]
    print("v2 options ok")


def test_v3(idx):
    """v3 options: defaults keep v2 behaviour; each option does only its own job."""
    # dictionary of official terms
    assert glossary_terms("Can my landlord charge me for a rent receipt?")[0] == "quittance de loyer"
    assert "état des lieux d'entrée" in glossary_terms("My landlord won't show up for the move-in inventory")
    assert glossary_terms("What's the best pizza in Paris?") == []
    assert with_glossary("Comment ?", "What's the best pizza?") == "Comment ?"
    assert with_glossary("Reçu ?", "rent receipt") .startswith("Reçu ? (quittance de loyer")
    # keyword search finds the exact official word
    b = BM25(["Une quittance de loyer est gratuite", "Le dépôt de garantie", "Compte bancaire"])
    assert b.search("relevé de loyer (quittance de loyer)", 2)[0][1] == 0 and b.search("pizza", 3) == []
    # prompt rules only when switched on
    hits = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0)).retrieve("dépôt de garantie")
    plain = RAG.build_prompt("q", hits)
    rag = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0))
    assert rag.prompt_for("q", hits) == plain and BRAND_RULE not in plain
    rag = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, brand_rule=True, condition_rule=True))
    assert rag.prompt_for("q", hits) == plain + BRAND_RULE + CONDITION_RULE
    # extra French candidates are added, never replace the English ones
    class Tr:
        def __call__(self, system, user, prefix=""):
            return "dépôt de garantie ?" if "into French" in user else "ok. SOURCE: " + user.split("[", 1)[1].split("]", 1)[0]
    class Count:
        n = []
        def score(self, q, texts):
            self.n.append(len(texts)); return [0.5] * len(texts)
    for extra, expect in [({}, 3), (dict(k_keyword=5, k_search_fr=2, glossary="search"), 4)]:
        c = Count(); c.n = []
        rag = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, k_retrieve=3, query_mode="max", use_reranker=True, **extra),
                  reranker=c, llm=Tr())
        rag.retrieve("deposit", k=3)
        assert (c.n[0] == 3) if not extra else (c.n[0] >= expect), (extra, c.n)
    # Marian answer translation keeps the SOURCE line and NOT_IN_DOCS
    up = lambda t: t.upper()
    assert marian_answer(up, "vous devez payer.\nSOURCE: F1") == "VOUS DEVEZ PAYER.\nSOURCE: F1"
    # fix 2 in code: fixed first sentence only for questions asking to name a company
    from pipeline import BRAND_QUESTION, BRAND_NOTICE
    assert BRAND_QUESTION.search("Which online bank lets me open an account?")
    assert not BRAND_QUESTION.search("Can I keep my student job in summer?")
    assert not BRAND_QUESTION.search("What information must be in the agreement my bank gives me?")   # final check n08
    llm = lambda s_, u: "You can ask the Banque de France. SOURCE: " + u.split("[", 1)[1].split("]", 1)[0]
    on = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, brand_notice=True), llm=llm)
    assert on.answer("Which bank is cheapest?")["answer"].startswith(BRAND_NOTICE)
    assert not on.answer("How do I open an account?")["answer"].startswith(BRAND_NOTICE)
    assert not RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=llm).answer("Which bank is cheapest?")["answer"].startswith(BRAND_NOTICE)
    # fix 3: context from the top guide only
    rag = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0, k_retrieve=30, context="top_guide"))
    ranked = rag.retrieve("dépôt de garantie", k=30)
    ctx = rag.select_context(ranked)
    assert ctx and {h["chunk"]["fiche_id"] for h in ctx} == {ranked[0]["chunk"]["fiche_id"]} and len(ctx) <= 4
    assert RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0)).select_context(ranked) == ranked[:4]
    # v4: English translations of the passages, best score kept
    class ByText:
        def score(self, q, texts):
            return [0.9 if t.startswith("EN ") else 0.1 for t in texts]
    idx_en = type(idx)(**{**idx.__dict__, "chunks": [{**c, "text_en": "EN " + c["text"]} for c in idx.chunks]})
    on = RAG(idx_en, HashEmbedder(), RAGConfig(threshold=0.0, use_reranker=True, rerank_en_passages=True), reranker=ByText())
    off = RAG(idx_en, HashEmbedder(), RAGConfig(threshold=0.0, use_reranker=True), reranker=ByText())
    assert on.retrieve("q")[0]["score"] == 0.9 and off.retrieve("q")[0]["score"] == 0.1
    print("v3 options ok")


def test_eval(idx):
    rag = RAG(idx, HashEmbedder(), RAGConfig(threshold=0.0), llm=FakeLLM("cite"))
    dev = load_dev_sets(DATA, os.path.dirname(__file__))
    assert len(dev["hand_pos"]) == 7 and len(dev["neg"]) == 22 and len(dev["gen_pos"]) > 250
    m = retrieval_metrics(retrieval_report(rag, dev["hand_pos"]))
    t, rows = choose_threshold([0.8, 0.7, 0.6], [0.3, 0.65])
    assert t == 0.7 and rows
    with tempfile.TemporaryDirectory() as d:
        out = run_final_test(rag, os.path.join(DATA, "rag_test_set.csv"), d)
        try:
            run_final_test(rag, os.path.join(DATA, "rag_test_set.csv"), d)
            raise AssertionError("second run must be refused")
        except FileExistsError:
            pass
        s = summarize(out)
        assert s["ungraded_answers"] == 15 and s["correct_refusals"] == "0/5"
    print("eval ok (stand-in embedder, meaningless scores):", m)


if __name__ == "__main__":
    idx = test_gates(test_chunker())
    test_v2(idx)
    test_v3(idx)
    test_eval(idx)
    print("ALL OK")
