# Rebuilding the data

Run from the repository root with Python 3. Only the standard library is needed.

## 1. Corpus

Download `vosdroits-latest.zip` from the [data.gouv.fr dataset](https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers) and unzip it into `raw/extract/` (ignored by git). Our snapshot is dated 21 Nov 2026; a newer download may give slightly different text.

```bash
python scripts/index_fiches.py raw/extract raw/fiche_index.csv          # optional: list of all 2,997 guides
python scripts/build_corpus.py raw/extract scripts/shortlist.csv data   # -> data/corpus.jsonl, data/manifest.csv
```

`shortlist.csv` holds the 73 selected guide IDs and their category. It is the hand-made decision; edit it to change the corpus.

## 2. Labelled questions (classifier)

```bash
python scripts/make_labelled.py scripts/questions_raw.py scripts/shortlist.csv data/labelled_questions.csv
```

Labels come from the source guide's category; the split is by guide (seed 42).

## 3. Real-world test set (Stack Exchange)

```bash
python scripts/build_se_testset.py data/stackexchange_pages scripts/se_labels.py data/real_questions_test.csv
```

`se_labels.py` holds the hand-made labels (question ID → category or "Unclear").

Note: the `checked` column in both CSVs records the manual review; rebuilding resets it to empty.
