# RAG part (Victor)

Answers a student's question in English from the 73 Service-Public guides (French), cites the guide it used, and refuses when the guides don't contain the answer.

## How it works, in plain words
1. **Chunk** (once): each guide is cut at its headings into passages of up to ~1,000 characters. Every passage starts with its heading path, e.g. `Dépôt de garantie > Logement vide > État des lieux de sortie non conforme > Quel est le délai…`, so "2 mois" still says *when* it applies.
2. **Embed** (once): a multilingual model turns each passage into a vector. English questions and French passages land close together when they mean the same thing. Vectors are stored in a FAISS index (`rag/index/`).
3. **Retrieve** (each question): the question is embedded with the same model; the 20 closest passages are taken.
4. **Re-score** (optional, kept only if dev numbers improve): a cross-encoder reads question + passage together and re-orders them.
5. **Gate 1**: if the best score is below the threshold chosen on dev data, refuse **without calling the LLM** (lab exercise A2).
6. **Prompt + generate**: the top 4 passages, labelled with their guide ID and situation, go to Qwen2.5-1.5B-Instruct (as in the lab), which must answer in English from the passages only and cite `[F…]`, or write `NOT_IN_DOCS`.
7. **Gate 2**: `NOT_IN_DOCS`, or an answer that cites no guide we gave it, becomes a refusal. Citations to guides not in the context are removed.
8. **Return** the answer, the refusal flag and the citations (title, guide ID, update date, URL, with the Service-Public / DILA attribution required by the licence).

## Files
| File | What |
|---|---|
| `chunking.py` | Heading-aware chunker |
| `pipeline.py` | Models, index, `RAG.answer()`, prompt, gates |
| `evaluate.py` | Retrieval metrics, threshold sweep, one-time test run, scoring |
| `dev_negatives.csv` | 20 extra no-answer **dev** questions (each checked against the corpus) for tuning the threshold |
| `test_rag.py` | Plumbing tests with stand-in models: `python rag/test_rag.py` |
| `RAG_pipeline.ipynb` | Colab notebook (T4): runs every step top to bottom and writes `rag/results/`, `rag/config.json`, `rag/index/` |

## Data discipline (what the brief grades)
- Everything is tuned on dev data: `data/rag_dev_questions.csv` (7 + 3), `rag/dev_negatives.csv` (20 no-answer), and the classifier's train/val questions for retrieval only.
- `data/rag_test_set.csv` (20 questions) is run **once** by `run_final_test`, with the config frozen in `rag/results/frozen_config.json`; a second run is refused.
- Answer correctness is graded by hand (`answer_grade`: correct / partial / wrong). Citation and refusal correctness are computed. Every failure gets a note.

## For the app (Jawad)
```python
from pipeline import RAG, RAGConfig, RAGIndex, Embedder, Reranker, HFChatLLM, format_citation
cfg = RAGConfig.from_json("rag/config.json")
rag = RAG(RAGIndex.load("rag/index"), Embedder(cfg.embedder), cfg,
          reranker=Reranker() if cfg.use_reranker else None, llm=HFChatLLM(cfg.llm_model))
r = rag.answer(question)
# r = {"answer", "refused", "reason", "score", "citations": [{"id","title","url","last_modified"}], "hits", "raw_llm"}
sources = [format_citation(c) for c in r["citations"]]
```
`reason` is `low_score`, `llm_refused`, `no_citation` or `empty_question` when refused. The free Space has no GPU: time the 0.5B and 1.5B models on CPU (optional cell in the notebook) before choosing.

## Known limits
- `build_corpus.py` caps headings at level 5, so situation labels in deep guides become siblings of the content headings. The chunker rebuilds them with a heuristic (empty or short label-like level-5 headings; a new label replaces its sibling, e.g. *conforme* / *non conforme*). It fixes the deposit (F31269) and GP-visit (F1069) guides used by the test set. One known miss: F1069 *Médecin correspondant (régulier)* labels a specialist table as *Généraliste*.
- The generated questions used for retrieval tuning are close to the guide wording, so their retrieval scores are optimistic; we report the 7 hand-written dev questions separately.
- A 1.5B model may forget to cite. `require_citation=True` then refuses, which is safe but can lower answer correctness; the dev run shows how often.
