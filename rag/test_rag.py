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
                      strip_unknown_links, unsupported_numbers)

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
    test_eval(test_gates(test_chunker()))
    print("ALL OK")
