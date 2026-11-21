# Data: corpus of official guides for international students in France

## Source and licence
- **Source:** "Fiches pratiques et ressources de Service-Public.gouv.fr Particuliers", data.gouv.fr
  https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers
- **File used:** `vosdroits-latest.zip` (XML feed, schema 3.5), downloaded 21 November 2026 (files inside dated 2026-11-21).
  Download URL: https://www.data.gouv.fr/api/1/datasets/r/0ed10f28-d197-4324-97b3-037f625095ac
- **Licence:** Licence Ouverte v2.0 (Etalab). Author: **Service-Public.gouv.fr / DILA**.
- This snapshot is frozen for the whole project. The feed is updated almost daily, so results are only reproducible with this file.

## What is in the archive
5,555 XML files: 2,997 practical guides (`F*.xml`), 2,306 resources (`R*.xml`), 243 theme/folder pages (`N*.xml`) and a few index files. We only use the `F` guides.

## How the corpus was built
1. `index_fiches.py` lists every guide with its ID, title, theme, folder, last-modified date and URL.
2. We filtered titles by keywords (étudiant, visa, séjour, logement, APL, Visale, Sécurité sociale, compte bancaire, stage…), removed off-topic matches (civil servants, minors, property purchase, asylum, family reunion, etc.), then picked guides by hand.
3. `build_corpus.py` keeps only the content sections (`Introduction`, `Texte`, `ListeSituations`) and the definitions. It drops navigation, legal references, office addresses and "see also" links, and keeps headings as Markdown so chunking can follow the structure.

**Result: 73 guides, about 0.92 M characters, in French.**

| Category | Guides |
|---|---|
| Housing | 18 |
| Visa & Residence | 17 |
| Money & Banking | 11 |
| Health | 10 |
| Studies & Daily Life | 9 |
| Work & Internships | 8 |

Category definitions and tie-breaking rules: `CATEGORIES.md`. Transport (3 guides) was merged into Studies & Daily Life because a category needs guides in every split.

## Labelled questions (classifier)
- `labelled_questions.csv`: 363 English student-style questions, columns `question, label, source_id, split, checked`.
- Written with an AI assistant from each guide's title, summary and section headings, then to be **checked by hand** (column `checked`). Phrasing is varied on purpose: formal, casual, lowercase without punctuation, with personal context ("I'm Algerian…").
- The label is the category of the source guide.
- **Split by guide** (seed 42, about 70/15/15 per category): every question from a given guide is in the same split, so the test set never contains questions about a guide seen in training.

| Split | Questions |
|---|---|
| train | 245 |
| val | 57 |
| test | 61 |

## RAG test set
- `rag_test_set.csv`: the 20 evaluation questions required by the brief, written by hand before the RAG pipeline was built.
  - 15 **answerable**: each with the expected answer (taken from the guide text) and the source guide ID(s). Mix of direct questions, casual wording, questions that need the right "situation" inside a long guide, a table lookup and one question that needs two guides.
  - 5 **no_answer**: the assistant must refuse. 4 of them are near-misses (close to a covered topic but not answered by any guide), because these are the hardest to refuse.
- Metrics to report: answer correctness (/15), citation correctness (/15), correct refusals (/5).
- `rag_dev_questions.csv`: 10 separate practice questions (7 answerable, 3 no-answer) for tuning the retrieval and the refusal threshold. **Tune on these, never on the 20 test questions**, or the final score is inflated.

## Real-world test set (classifier)
- `real_questions_test.csv`: 139 real question titles from **Expatriates Stack Exchange** (expatriates.stackexchange.com), tag `france`, downloaded 21 Nov 2026 through the public Stack Exchange API (518 questions, all pages).
- **Licence:** CC BY-SA (2.5 / 3.0 / 4.0 depending on the post date, see the `license` column). Each row keeps the original `url` for attribution. Only the titles are used; no usernames or post bodies are stored.
- Labelled by hand into the 6 categories, plus **`Unclear`** for questions outside the assistant's scope (citizenship, foreign taxes, cars, pets, phone plans…). These test the confidence threshold.
- Left out: ambiguous titles and anything touching health conditions, criminal records or other personal matters.
- Raw API pages are kept in `stackexchange_pages/` with usernames and profile data removed.
- **Never used for training.** It is a second test set to measure how the classifier does on real wording.

| Label | Questions |
|---|---|
| Visa & Residence | 45 |
| Unclear | 44 |
| Housing | 15 |
| Health | 14 |
| Studies & Daily Life | 9 |
| Money & Banking | 7 |
| Work & Internships | 5 |

Limits: the askers are expats in general, not only students; many posts date from 2015–2022, so some describe old rules (fine for classification, not for checking answers); Work and Money have very few examples.

## Files
- `corpus.jsonl`: one guide per line: `id, title, category, theme, url, last_modified, description, text`
- `manifest.csv`: the same list without the text, for review
- `scripts/shortlist.csv`: the selected IDs and their category (the hand-made decision)
- `labelled_questions.csv`, `CATEGORIES.md`: classifier data (see above)
- `scripts/questions_raw.py`, `scripts/make_labelled.py`: the questions and the script that labels and splits them

## Known limits
- Service-Public has no guides on student transport passes; only driving licences are covered.
- The questions were generated, not collected from real students, so they may be cleaner and closer to the guide wording than real questions. Report this in the results.
- Work & Internships has only 4 validation questions (1 guide); Studies & Daily Life has 6 test questions (1 guide). Per-class scores on these will be noisy.
- No guide is specifically about the CVEC; it is only mentioned inside F2865 (cost of enrolment).
- Some guides are long (up to 63k characters) and contain many "situations" (EU vs non-EU, first year vs renewal). Retrieval must pick the right situation.
