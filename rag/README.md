# RAG part (Victor)

Answers a student's question in English from the 73 Service-Public guides (French), cites the guide it used, and refuses when the guides don't contain the answer.

## How it works, in plain words
1. **Chunk** (once): each guide is cut at its headings into passages of up to ~1,000 characters. Every passage starts with its heading path, e.g. `Dépôt de garantie > Logement vide > État des lieux de sortie non conforme > Quel est le délai…`, so "2 mois" still says *when* it applies.
2. **Embed** (once): a multilingual model turns each passage into a vector. English questions and French passages land close together when they mean the same thing. Vectors are stored in a FAISS index (`rag/index/`).
3. **Retrieve** (each question): the question is embedded with the same model; the 20 closest passages are taken.
4. **Re-score** (optional, kept only if dev numbers improve): a cross-encoder reads question + passage together and re-orders them.
5. **Gate 1**: if the best score is below the threshold chosen on dev data, refuse **without calling the LLM** (lab exercise A2).
6. **Prompt + generate**: the top 4 passages, labelled with their guide ID and situation, go to Qwen2.5-1.5B-Instruct (as in the lab). The instructions sit at the **end** of the user message (answer in English from the passages only, at most 3 sentences, last line `SOURCE: <ID>`, or only `NOT_IN_DOCS`): the 1.5B model ignored them in the system prompt.
7. **Gate 2**: an output that is only `NOT_IN_DOCS` becomes a refusal (the marker appended after a real answer is dropped). Websites and links that are not in the passages are removed.
8. **Citation**: the guide of the best re-scored passage (the model's own `SOURCE` line was missing or wrong too often on dev; it is kept in `model_cited` for analysis).
9. **Gate 3**: amounts and multi-digit numbers in the answer must appear in the passages, otherwise refuse.
10. **Return** the answer, the refusal flag and the citations (title, guide ID, update date, URL, with the Service-Public / DILA attribution required by the licence).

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

## Results (run of 22 Nov 2026, Colab T4)

Frozen v1 config: `rag/results/frozen_config.json`; code used: `rag/results/pipeline_used.py`. Since December, `rag/config.json` holds the **v3** settings used by the app (v2: fixes for French answers and wrongly refused questions, see [`v2/README.md`](v2/README.md); v3: official-term dictionary, keyword search and a fixed sentence for "which company" questions, see [`v3/README.md`](v3/README.md)); with the v1 config, `pipeline.py` still reproduces the 20 stored test results. Re-running `RAG_pipeline.ipynb` rewrites `rag/config.json` with v1 settings.

### Choices made on dev data
| Choice | Result | Decision |
|---|---|---|
| Embedder | MRR on 7 hand-written / 302 generated dev questions: MiniLM 0.74 / 0.62, e5-base 0.89 / 0.78 (600 chars). MiniLM truncates 58% of passages (128 tokens), e5 none | e5-base, 600-char passages (`retrieval_comparison.csv`) |
| Re-scoring (bge-reranker-v2-m3) | hit@4 on the 302 generated: 0.861 → 0.914; hit@1 on the 7 hand-written 0.857 → 0.714; 0.76 s/question on GPU vs 0.02 | kept: better ranking and much cleaner scores for the threshold (`reranker_comparison.csv`) |
| Threshold (gate 1) | 0.063: keeps 83% of answerable dev questions, refuses 91% of no-answer ones; the two score distributions barely overlap (`threshold.png`) | 0.063 |

### Dev answers: one change at a time (29-30 dev questions)
| Version | Change | Dev score | What we saw |
|---|---|---|---|
| v1 | as planned: instructions in the system prompt, answer refused if it cites no guide | 23/30 | all 7 answerable refused: the model answered correctly but never wrote `[F…]`; it also invented websites (d02) |
| v2 | instructions moved to the end of the user message | 23/30 | the model writes a SOURCE line, but copied the example ID "F1234"; one answer in French |
| v3 | `SOURCE: <ID>`, fall back to the top passage when no valid citation, gate 3 (figures) | 24/30 | the model appends `NOT_IN_DOCS` after good answers; cites the wrong guide |
| v4 | `NOT_IN_DOCS` only when nothing else is written, citation = top passage, unknown links removed | **26/29** | x01 removed from dev: it was mislabelled (see below) |

Mislabelled dev question: x01 ("meal at a CROUS restaurant") was written as no-answer, but F38579 says the €1 meal is available since 4 May 2026 (the earlier corpus check missed it because of a non-breaking space before "€"). The model was right; the label was wrong.

### Test set (20 questions, run once)
| Metric | Score |
|---|---|
| Answer correct (graded by hand, checked against the guide text) | **6/15** (+ 4 partial) |
| Citation correct | **7/15** (8/15 if F20314 is accepted for q11, see below) |
| Answerable questions wrongly refused | 4/15 |
| Correct refusals | **3/5** |

Every failure, with its cause (details in `results/test_results.csv`, column `failure_notes`; each answer was checked against the guide text):
| Cause | Questions |
|---|---|
| Gate 1 threshold slightly too high: right guide retrieved, score just under 0.063 | q04 (0.059), q05 (0.045) |
| Retrieval: right guide not found (English "guarantor" vs French "garant / Visale") | q08 |
| Generation, right passages in hand: said it could not answer (all 4 passages held the 1-month / 2-month rule) without the `NOT_IN_DOCS` marker, so it was shown as an answer | q06 |
| Generation, wrong or incomplete statement despite the right guide: mistranslated "zone tendue" and wrong "no reason needed" (q07); invented "6 months" driving rule (q15); grounded figures but not the EUR 19 asked (q11); rule attributed to the mobility-programme card (q03) | q07, q15, q11, q03 (all partial) |
| Our gate 3 bug: the model copied the guide's update date from the passage header, which gate 3 does not see | q10 (the site given was right) |
| Citation of the top passage points to another guide (answer correct) | q12, q14 |
| No-answer question not refused: near-miss with related passages (EU permanent residence turned into a citizenship procedure), and a score just above the threshold | n03, n05 (answered "No") |

Test-set issues found while checking (to fix in `data/rag_test_set.csv` with a note, without re-running): q15's expected answer is the rule for *French* students with a foreign licence (F1459#010); for a foreign student F1459 says you can drive during your studies under conditions. q11 is also answered by F20314#005, which the test set does not list as a source.

Dev questions were easier than the test: dev scores (26/29) overstate test quality (6/15 correct, 4 partial). The generated retrieval questions copy guide wording; the hand-written test questions do not.

### What we would do next
1. Translate the question into French before retrieval (fixes "guarantor" → Visale, q08) and add the guide title and headers to what gate 3 checks (q10).
2. Calibrate the threshold on more realistic hand-written dev questions (q04, q05 were just under it).
3. Detect "cannot be derived / not in the passages" phrasing as a refusal (q06), and check the answer language.
4. A stronger generator (Qwen2.5-3B on GPU, or an API) for faithfulness (q07, q15, n03).
5. Speed on the free CPU Space: re-scoring and the 1.5B model are slow without a GPU; measure before deploying.

## Known limits
- `build_corpus.py` caps headings at level 5, so situation labels in deep guides become siblings of the content headings. The chunker rebuilds them with a heuristic (empty or short label-like level-5 headings; a new label replaces its sibling, e.g. *conforme* / *non conforme*). It fixes the deposit (F31269) and GP-visit (F1069) guides used by the test set. One known miss: F1069 *Médecin correspondant (régulier)* labels a specialist table as *Généraliste*.
- The generated questions used for retrieval tuning are close to the guide wording, so their retrieval scores are optimistic; we report the 7 hand-written dev questions separately.
- The 1.5B model does not cite reliably, so the citation is the top passage's guide. When the same rule appears in several guides, that can be a different guide from the expected one (q03, q12, q14).
