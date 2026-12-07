# RAG v3: the three leftovers from v2 (Dec 2026)

Same method as v2 (`../v2/README.md`): each fix is a `RAGConfig` option (defaults = v2 behaviour), chosen on the
practice questions only (35 answerable + 27 no-answer, same as v2), then checked once on **15 new questions**
(`heldout_v3.csv`, written and checked against the guide text before any v3 result existed, from 10 guides no
earlier question used). With the v1 config the code still reproduces the 20 stored v1 test results.

## 1. Passages never found (rent receipt)

Cause: the French version of the question used for re-scoring does not use the guides' official words
("rent receipt" became *relevé de compte de loyer*; the guide says *quittance de loyer*).

Tried (`retrieval_v3.py` stores every candidate and score, `analyze_retrieval.py` compares 54 settings offline):

| Setting (practice set) | expected guide found | in the 4 passages | answered | no-answer refused | separation (AUC) |
|---|---|---|---|---|---|
| v2 | 34/35 | 33 | 33 | 26/27 | 0.983 |
| **+ official-term dictionary (73 guide titles) + keyword search (BM25, 30 extra candidates)** | **35/35** | **35** | 33 | **26/27** | **0.987** |
| dictionary also used for re-scoring | 35/35 | 34 | 34 | 20/27 | 0.981 |
| dedicated translator (Marian opus-mt-en-fr) instead of the chat model | 35/35 | 35 | 34 | 24/27 | 0.976 |

Kept: dictionary + keyword search (`glossary="search"`, `k_keyword=30`). The rent-receipt guide is now ranked 1st
(was not in the 50 candidates) but still scores 0.07, under the 0.1 cut-off, so it is still refused. Marian would
answer it (0.66) but also lifts off-topic questions (flight refund after visa refusal 0.06 → 0.38): rejected.
Marian for translating French *answers*: one fewer correct answer than the chat model: rejected.

## 2. "Which bank…?" answered as if the guides recommended one

| Tried (practice set, 1.5B model) | result |
|---|---|
| Prompt rule ("say the guides recommend no company, then…") | rejected: the model invented advice ("contact a bank in your origin country") and put the sentence third |
| **Fixed first sentence added in code when the question asks to choose a company** (`brand_notice`) | **kept**: bank and mutuelle questions handled (27/27 no-answer OK), no answerable question changed |

## 3. Conditions mixed up (S1 form given to every student)

| Tried (practice set) | correct (auto) | result |
|---|---|---|
| 1.5B, v3 retrieval, no prompt change | 28/35 | reference |
| Prompt rule "start a situation-specific sentence with 'If you…'" | 28/35 | rejected: S1 answer got worse ("1. Obtain the form S1") |
| Qwen2.5-3B instead of 1.5B | 26/35 | rejected: refuses Edgar's summer-job question again, miscalculates internship pay |
| Both rules with 3B | 24/35 | rejected |
| Only the cited guide's passages given to the model | 28/35 | rejected: still writes "fill out Form S1" (same guide mentions a form for EU students), new mix-up on v01 |

Not fixed: this is the 1.5B model's reading comprehension. A larger model would need a GPU Space.

## Final check (15 new questions, run once with the frozen config)

| | answered | correct (auto) | no-answer OK | retrieval time (T4) |
|---|---|---|---|---|
| v2 | 5/10 | 2/10 | 5/5 | 4.4 s |
| v3 | 6/10 | 2/10 | 5/5 | 5.8 s |

Read by hand: 13 of 15 answers identical. v3 additionally answers n09 (Schengen travel: right conclusion, wrong guide
cited, invented "six months"). **Fix 2 misfired on n08** ("What information must be in the agreement my *bank*
gives me?"): a correct answer started with "The official guides don't recommend any specific company". After the
final check the detector was narrowed to questions with which/best/cheapest/recommend (it now matches only the
4 real company questions in all question sets; practice-set results unchanged). **That change has not been tested
on unseen questions.**

What the new questions show is that the main weakness is now the 1.5B model itself: n02 (age limit: answers the
disability exception, 40, instead of 28), n03 (EU licence: retrieves the non-EU guide and says an exchange is
required, which is wrong), n06 (wrong procedure), plus 3 refusals from low scores (n01, n04, n07) and 1 from gate 3
(n10). Correct answers on new questions are 2–3/10 for both versions, far below the practice set: the practice
set is no longer a good estimate of real accuracy.

Files: `runs/retr_dev.jsonl` (retrieval experiment), `runs/gen_dev_A.jsonl` (model × prompt variants),
`runs/gen_dev_C.jsonl` (cited-guide passages), `runs/heldout3_v3.jsonl` (final check, v3). The v2 run of the final
check stayed in the Colab session (the browser blocked a second download); its per-question results are summarised above.

# Fix 1, second round (7 Dec): does it hold on unseen questions?

Goal: make fix 1 work on questions it was not tuned on. The 6 Dec final-check questions became practice data (77
practice questions in total), and **15 new questions** (`heldout_v4.csv`, 10 guides never used before) were written
and frozen (sha256 59dfcc4f…) before any experiment of this round.

Why fix 1 did little on the 6 Dec questions: the score that decides answer/refuse uses the 1.5B model's French
translation of the question, which misses official words ("passeport de résident" for *carte de séjour*, "garantie
jointe" for *caution solidaire*); the dictionary only fed the search.

| Tried (all 77 practice questions) | right guide used & above cut-off | no-answer refused | separation (AUC) | kept? |
|---|---|---|---|---|
| v3 (reference) | 39/45 | 31/32 | 0.974 | — |
| EU/EEA nationalities in the dictionary | 39/45 | 31/32 | 0.974 | no: no effect |
| Dictionary terms given to the translator as hints | 40/45 | 30/32 | 0.963 | no: translator sometimes translates the instructions |
| English section headings (`add_english_paths.py`) in front of passages | 38/45 | 31/32 | 0.977 | no |
| **Passages translated into English once (`translate_passages.py`), English question also scored against them, cut-off 0.15** | **42/45** | 30/32 | 0.979 | best retrieval |

End to end (answers read by hand, `compare_dev_v4.py`), the English-passage version answered 3 more practice
questions but several of them wrongly (a Belgian student told he needs a work authorisation; "you cannot visit Italy
with a French residence permit"; deposit "2 months" for an unfurnished flat), where v3 refused or was right.
A refusal is safer than a wrong answer, so **v3's settings were kept** (`rerank_en_passages` stays off).

Final check on the 15 new questions, run once (`compare_heldout4.py`):

| | right guide in passages | answered | correct (auto) | no-answer OK | retrieval (T4) |
|---|---|---|---|---|---|
| v3 (kept) | 9/10 | 9/10 | 7/10 | 4/5 | 5.5 s |
| v4 (English passages) | 9/10 | 9/10 | 7/10 | 4/5 | 7.8 s |

By hand: same answers except m02 (v4 gives the 4-month/2-month window correctly, v3 garbles it). Both wrongly say a
residence card is compulsory for a Portuguese citizen (m03) and that no long-stay visa is needed (m09), both answer
the CROUS-furniture question (k05), both refuse m06 (score 0.012). On these new questions v3 already finds the right
guide for 9/10: what is left is mostly the 1.5B model misreading correct passages.

Files: `passages_en.jsonl` (English headings and passages, to merge into `chunks.jsonl` as `path_en`/`text_en` if
`rerank_en_passages` is ever switched on), `runs/retr_v4.jsonl`, `runs/retr_v5.jsonl`, `runs/gen_v4_dev.jsonl`,
`runs/heldout4_v3.jsonl`, `runs/heldout4_v4.jsonl`; `check_v1_reproduces.py` (v1 still 20/20).
