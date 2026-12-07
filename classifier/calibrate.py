import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "classifier" / "model"

with (ROOT / "data" / "labelled_questions.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    validation = [
        row for row in csv.DictReader(file) if row["split"] == "val"
    ]

with (ROOT / "classifier" / "unclear_dev.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    unclear = list(csv.DictReader(file))

questions = (
    [row["question"] for row in validation]
    + [row["question"] for row in unclear]
)
expected = (
    [row["label"] for row in validation]
    + ["Unclear"] * len(unclear)
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

categories = [model.config.id2label[i] for i in range(model.config.num_labels)]
top_labels = []
confidences = []

for start in range(0, len(questions), 16):
    batch = tokenizer(
        questions[start:start + 16],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    with torch.inference_mode():
        probabilities = model(**batch).logits.softmax(dim=-1)

    values, indices = probabilities.max(dim=-1)
    confidences.extend(values.tolist())
    top_labels.extend([categories[i] for i in indices.tolist()])


def predictions_at(threshold):
    return [
        label if confidence >= threshold else "Unclear"
        for label, confidence in zip(top_labels, confidences)
    ]


scores = []
for step in range(101):
    threshold = step / 100
    predicted = predictions_at(threshold)
    macro_f1 = f1_score(
        expected,
        predicted,
        labels=categories + ["Unclear"],
        average="macro",
        zero_division=0,
    )
    scores.append((macro_f1, threshold))

# If thresholds tie, choose the lower one.
best_f1, best_threshold = max(scores, key=lambda item: (item[0], -item[1]))
predicted = predictions_at(best_threshold)

correct_categories = sum(
    prediction == row["label"]
    for prediction, row in zip(predicted[:len(validation)], validation)
)
false_rejections = sum(
    prediction == "Unclear"
    for prediction in predicted[:len(validation)]
)
correct_rejections = sum(
    prediction == "Unclear"
    for prediction in predicted[len(validation):]
)

config = {
    "model": "classifier/model",
    "threshold": best_threshold,
    "selected_on": "57 validation questions and 20 separate unclear development questions",
}
config_path = ROOT / "classifier" / "rejection.json"
if config_path.exists():
    with config_path.open(encoding="utf-8") as file:
        previous = json.load(file)
    for key in ("gate_threshold", "gate_selected_on"):
        if key in previous:
            config[key] = previous[key]
with config_path.open(
    "w", encoding="utf-8"
) as file:
    json.dump(config, file, indent=2)

print(f"Selected threshold: {best_threshold:.2f}")
print(f"Seven-category development macro-F1: {best_f1:.3f}")
print(f"Seven-category development accuracy: {accuracy_score(expected, predicted):.3f}")
print(f"Correct in-scope categories: {correct_categories}/{len(validation)}")
print(f"In-scope questions incorrectly rejected: {false_rejections}/{len(validation)}")
print(f"Off-topic questions correctly rejected: {correct_rejections}/{len(unclear)}")
print("Saved: classifier/rejection.json")
