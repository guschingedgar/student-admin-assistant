# RAG v2: fixes after the app and team testing (Dec 2026)

The v1 test result (`rag/results/test_results.csv`, 6/15 correct + 4 partial, refusals 3/5) is **final and unchanged**: the 20 test questions were seen, so they cannot measure v2. v2 is measured on **new questions** instead.

## Problems reported (Edgar, Jawad's app log)
1. Answers in French although the question is in English.
2. Answerable questions refused (e.g. "Can I keep my student job during the summer holidays without a limit on hours?").
3. Gate 3 refusing correct answers (the model copies the guide's update year from the passage label).
4. "The passages do not contain …" shown as an answer instead of a refusal.

## Method
- **New questions** (`questions.csv`), each answer checked in the guide text, with the facts the answer must contain:
  - `dev` (11 answerable + 5 no-answer) and `diag` (17 known failures: Edgar's question, Jawad's log, test questions q04/q05/q06/q10, the French-answer cases), plus the v1 practice questions: **used to choose fixes**;
  - `heldout` (10 answerable + 5 no-answer): **run once, after the choices were frozen**.
- `run_v2.py` (GPU) runs the model once per question and stores everything; `score_v2.py` replays the stored outputs through the real `RAG.finalize()` for every combination of settings, so combinations differ only by their settings.
- "Correct (auto)" = answered, in English, cites the expected guide, and contains every key fact. Every answer was also read by hand.
- Each fix is a setting in `RAGConfig` (defaults = v1). With the defaults, the code reproduces the 20 stored v1 test results exactly.

## Fixes tried (dev data), kept or rejected
Dev + diag: 35 answerable, 27 no-answer questions. Each row adds one fix to the row above.

| Setting | Answered | Correct (auto) | In English | No-answer refused |
|---|---|---|---|---|
| v1 (22 Nov settings) | 26/35 | 14/35 | 20 | 26/27 |
| + gate 3 also reads the passage labels (guide id, title, update date) | 28/35 | 16/35 | 22 | 26/27 |
| + gate 3 reads French/English number formats ("5 405 €" = "5,405 euros") | 29/35 | 17/35 | 23 | 26/27 |
| + "the passages don't say…" counted as a refusal | 28/35 | 17/35 | 22 | 26/27 |
| + French answers translated to English (second LLM call) | 28/35 | 21/35 | 28 | 26/27 |
| + 50 candidates re-scored instead of 20 | 28/35 | 23/35 | 28 | 26/27 |
| + re-scored with the English **and** a French translation of the question (best of the two), threshold 0.1 | **32/35** | **26/35** | 32 | **26/27** |

Rejected (same data):

| Alternative | Answered | Correct (auto) | In English | No-answer refused | Why rejected |
|---|---|---|---|---|---|
| Start the answer with "Here is the answer in English:" (prefill) | 28/35 | 18/35 | 25 | 27/27 | still 3 French answers; translate is better |
| Ask again in English when the answer is French | 28/35 | 20/35 | 26 | 26/27 | retry stays French twice |
| Just lower the threshold to 0.03 | 32/35 | 23/35 | 32 | 23/27 | answers 3 more off-topic questions |
| Re-score with the French question only | 30/35 | 23/35 | 30 | 25/27 | bad translations hurt some questions |
| French question for the search too | - | - | - | - | loses v02 and still misses a4; stopped |

Why each fix works:
- **Refused answerable questions** came from the re-ranker: the guides are in French, the questions in English, so the relevance score of the right passage was low (Edgar's summer-job question: 0.034, under the 0.063 threshold). Scoring each passage against the English question *and* a French translation of it, and keeping the better score, raises the right passages (summer job: 0.243) much more than the wrong ones. Separation of answerable vs no-answer questions (AUC of the top score): 0.968 → 0.983. The threshold was then re-chosen on dev: 0.1 is the lowest value that still refuses the same no-answer questions as v1.
- **French answers**: the 1.5B model often switches to the language of the passages. When the answer is detected as French (same detector as the app), it is translated to English by a second call to the same model. 0 French answers left on dev (was 15).
- **Gate 3** checked numbers in the answer against the passage text only, not the label "[F12006] title (updated 2026-07-01)", so an answer quoting the update year was refused. It now also reads the labels, and accepts "5,405" for "5 405". "1 euro" with no "1 €" in the passages is still refused (test kept).
- **Soft refusals**: if the first sentence of the answer says the passages don't contain the answer, the app now shows the standard refusal instead.

## Held-out check (run once, after the settings were frozen)

10 answerable + 5 no-answer questions never used to choose anything. `python3 rag/v2/compare_heldout.py`.

| | Answered | Correct (auto) | In English | No-answer refused |
|---|---|---|---|---|
| v1 | 7/10 | 5/10 | 5 | 5/5 |
| v2 | 7/10 | 6/10 | 7 | 5/5 |

Read by hand (stricter than the auto check):
- v2 gains h03 (ministry internship, refused by v1), h04 (v1 said "Yes" to a non-EU student; the guide says only French/EEA nationals; v2 says "No"), h07 (v1 answered in French about a *British* licence; v2 gives the right rule, 1 year then exchange, but cites the EU-licence guide F1459 instead of F1460).
- v2 loses h08 (landlord absent at move-in inventory): top score 0.087, refused under the new 0.1 threshold; v1 answered it, in French. The threshold was not changed after seeing this, since that would turn the held-out set into dev data.
- Both refuse h02 (furnished deposit, score 0.092) and h06 (prime d'activité, gate 3 on a computed number).
- By hand: v1 4 fully right + 1 right in French; v2 6 fully right + 1 right with the wrong guide cited. 10 questions is a small sample: this confirms the direction, not an exact rate.

## What is still wrong
- Retrieval still misses some passages entirely (a4 rent receipt: right guide ranked 72nd); a better multilingual embedder would be the next step.
- Some no-answer questions close to a real topic are still answered (x08 bank account at the Banque de France).
- The 1.5B model still invents details sometimes (q10 "form S1", x7 expansion of MSA); citation uses the top passage, which can be a sibling guide (h07).
- Borderline questions just under the threshold (h08 0.087, h02 0.092) are refused; lowering it lets off-topic questions through (x13 at 0.083).
- Latency (T4 GPU, median): retrieval 0.9 s → 4.8 s (question translation + 2 × 50 re-rankings), generation 3.7 s, plus ~3.8 s when an answer needs translating. On the free CPU Space this will be noticeably slower.
- Not RAG: the "Unclear" category for off-topic questions (classifier), source display in the app, and test-set labels q11/q15.
