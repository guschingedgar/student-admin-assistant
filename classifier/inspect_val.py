import csv
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "classifier" / "model"

with (ROOT / "data" / "labelled_questions.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    rows = [r for r in csv.DictReader(file) if r["split"] == "val"]

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)
model.eval()

actual, predicted, mistakes = [], [], []

for row in rows:
    inputs = tokenizer(
        row["question"], return_tensors="pt",
        truncation=True, max_length=128
    )
    with torch.no_grad():
        scores = model(**inputs).logits.softmax(dim=-1)[0]

    label = model.config.id2label[scores.argmax().item()]
    actual.append(row["label"])
    predicted.append(label)

    if label != row["label"]:
        mistakes.append((
            row["question"], row["label"], label,
            round(scores.max().item(), 3)
        ))

print(classification_report(actual, predicted, zero_division=0))
print(f"\nMistakes: {len(mistakes)} / {len(rows)}")
for question, expected, predicted_label, confidence in mistakes:
    print(f"\nQuestion: {question}")
    print(f"Expected: {expected} | Predicted: {predicted_label} | Confidence: {confidence}")