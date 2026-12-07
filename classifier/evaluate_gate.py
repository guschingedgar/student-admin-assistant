"""Try an off-topic detector alongside the existing six-category classifier.

This is an experiment: it does not change model files, inference.py, or the app.
Run from the repository root with the existing Python environment:
    python classifier/evaluate_gate.py
"""

import csv
import json
import os
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "classifier"
PROBES = [
    "How can I get a pizza in France?",
    "What's the best pizza in Paris?",
    "How do I apply for housing aid as a student?",
    "Can I keep my student job during the summer holidays without a limit on hours?",
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


original = read_csv(ROOT / "data" / "labelled_questions.csv")
in_train = [row for row in original if row["split"] == "train"]
in_dev = [row for row in original if row["split"] == "val"]
generated = [row for row in original if row["split"] == "test"]
out_train = read_csv(CLASSIFIER / "unclear_train.csv")
out_dev = read_csv(CLASSIFIER / "unclear_dev.csv")
real = read_csv(ROOT / "data" / "real_questions_test.csv")
dev = in_dev + [{"question": row["question"], "label": "Unclear"} for row in out_dev]

gate = make_pipeline(
    FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ]),
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
)
gate.fit(
    [row["question"] for row in in_train + out_train],
    [0] * len(in_train) + [1] * len(out_train),
)

with (CLASSIFIER / "rejection.json").open(encoding="utf-8") as file:
    original_threshold = json.load(file)["threshold"]
model_id = os.environ.get("CLASSIFIER_MODEL_ID", str(CLASSIFIER / "model"))
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
model.eval()
categories = [model.config.id2label[i] for i in range(model.config.num_labels)]
assert len(categories) == 6 and "Unclear" not in categories, categories


def scores(rows):
    questions = [row["question"] for row in rows]
    gate_probs = gate.predict_proba(questions)[:, 1].tolist()
    top_categories, top_confidences = [], []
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
        confidence, index = probabilities.max(dim=-1)
        top_categories.extend(categories[i] for i in index.tolist())
        top_confidences.extend(confidence.tolist())
    return list(zip(top_categories, top_confidences, gate_probs))


def predict(values, gate_threshold=None):
    return [
        "Unclear" if original_confidence < original_threshold or (
            gate_threshold is not None and gate_probability >= gate_threshold
        ) else category
        for category, original_confidence, gate_probability in values
    ]


dev_values = scores(dev)
dev_actual = [row["label"] for row in dev]
labels = categories + ["Unclear"]

# Choose the gate threshold only on development questions, never test questions.
candidate_thresholds = [step / 100 for step in range(101)]
def development_score(threshold):
    predicted = predict(dev_values, threshold)
    macro = f1_score(dev_actual, predicted, labels=labels, average="macro", zero_division=0)
    false_rejections = sum(
        prediction == "Unclear" for prediction in predicted[:len(in_dev)]
    )
    return macro, -false_rejections, threshold

best_threshold = max(candidate_thresholds, key=development_score)
print(f"Gate threshold selected on development only: {best_threshold:.2f}")
print(f"Development: old F1={f1_score(dev_actual, predict(dev_values), labels=labels, average='macro', zero_division=0):.3f}, "
      f"combined F1={development_score(best_threshold)[0]:.3f}")


def evaluate(name, rows):
    actual = [row["label"] for row in rows]
    values = scores(rows)
    old = predict(values)
    combined = predict(values, best_threshold)
    print(f"\n{name}: {len(rows)} questions")
    for title, predicted in (("Current", old), ("Combined", combined)):
        in_scope = [i for i, label in enumerate(actual) if label != "Unclear"]
        out_scope = [i for i, label in enumerate(actual) if label == "Unclear"]
        print(f"  {title}: accuracy={accuracy_score(actual, predicted):.3f}, "
              f"in-scope accuracy={accuracy_score([actual[i] for i in in_scope], [predicted[i] for i in in_scope]):.3f}, "
              f"valid rejected={sum(predicted[i] == 'Unclear' for i in in_scope)}/{len(in_scope)}")
        if out_scope:
            print(f"    7-category macro-F1={f1_score(actual, predicted, labels=labels, average='macro', zero_division=0):.3f}, "
                  f"off-topic caught={sum(predicted[i] == 'Unclear' for i in out_scope)}/{len(out_scope)}")


evaluate("GENERATED_TEST", generated)
evaluate("REAL_TEST", real)

print("\nEXAMPLES: question | current -> combined | gate off-topic probability")
for question, value in zip(PROBES, scores([{"question": q} for q in PROBES])):
    print(f"  {question}\n  {predict([value])[0]} -> {predict([value], best_threshold)[0]} | {value[2]:.3f}")
