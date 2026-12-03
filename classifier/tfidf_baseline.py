import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "labelled_questions.csv"

with DATA.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

train = [row for row in rows if row["split"] == "train"]
val = [row for row in rows if row["split"] == "val"]

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
    LogisticRegression(max_iter=2000, random_state=42),
)

model.fit(
    [row["question"] for row in train],
    [row["label"] for row in train],
)

actual = [row["label"] for row in val]
predicted = model.predict([row["question"] for row in val])

print(f"Training questions: {len(train)}")
print(f"Validation questions: {len(val)}")
print(f"Accuracy: {accuracy_score(actual, predicted):.3f}")
print(f"Macro-F1: {f1_score(actual, predicted, average='macro'):.3f}")
print(classification_report(actual, predicted, zero_division=0))