import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = ROOT / "classifier"
RESULTS = CLASSIFIER / "results"
RESULTS.mkdir(exist_ok=True)

with (CLASSIFIER / "rejection.json").open(encoding="utf-8") as file:
    threshold = json.load(file)["threshold"]

tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER / "model")
model = AutoModelForSequenceClassification.from_pretrained(
    CLASSIFIER / "model"
)
model.eval()
categories = [
    model.config.id2label[i] for i in range(model.config.num_labels)
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def evaluate(name, rows):
    predictions = []

    for start in range(0, len(rows), 16):
        batch_rows = rows[start:start + 16]
        inputs = tokenizer(
            [row["question"] for row in batch_rows],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

        with torch.inference_mode():
            probabilities = model(**inputs).logits.softmax(dim=-1)

        confidences, indices = probabilities.max(dim=-1)
        for row, confidence, index in zip(
            batch_rows, confidences.tolist(), indices.tolist()
        ):
            raw_label = categories[index]
            final_label = (
                raw_label if confidence >= threshold else "Unclear"
            )
            predictions.append({
                "question": row["question"],
                "expected": row["label"],
                "raw_prediction": raw_label,
                "confidence": round(confidence, 4),
                "prediction": final_label,
            })

    with (RESULTS / f"{name}_finetuned.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)

    actual = [row["expected"] for row in predictions]
    raw = [row["raw_prediction"] for row in predictions]
    final = [row["prediction"] for row in predictions]

    print(f"\n{name.upper()} — {len(rows)} questions")
    if name == "generated_test":
        print(
            "Six-category accuracy:",
            round(accuracy_score(actual, raw), 3),
        )
        print(
            "Six-category macro-F1:",
            round(
                f1_score(
                    actual, raw, labels=categories,
                    average="macro", zero_division=0
                ), 3
            ),
        )
        print(
            "Valid test questions rejected:",
            sum(label == "Unclear" for label in final),
        )
    else:
        in_scope = [
            i for i, label in enumerate(actual) if label != "Unclear"
        ]
        off_topic = [
            i for i, label in enumerate(actual) if label == "Unclear"
        ]
        print(
            "Real in-scope six-category accuracy:",
            round(accuracy_score(
                [actual[i] for i in in_scope],
                [raw[i] for i in in_scope],
            ), 3),
        )
        print(
            "Real in-scope six-category macro-F1:",
            round(f1_score(
                [actual[i] for i in in_scope],
                [raw[i] for i in in_scope],
                labels=categories, average="macro", zero_division=0
            ), 3),
        )
        print(
            "Seven-category full-set accuracy:",
            round(accuracy_score(actual, final), 3),
        )
        print(
            "Seven-category full-set macro-F1:",
            round(f1_score(
                actual, final,
                labels=categories + ["Unclear"],
                average="macro", zero_division=0
            ), 3),
        )
        print(
            "Off-topic correctly rejected:",
            sum(final[i] == "Unclear" for i in off_topic),
            "/", len(off_topic),
        )
        print(
            "In-scope incorrectly rejected:",
            sum(final[i] == "Unclear" for i in in_scope),
            "/", len(in_scope),
        )
        print("\nSeven-category report:")
        print(classification_report(
            actual, final,
            labels=categories + ["Unclear"],
            zero_division=0,
        ))

    print(f"Saved predictions: classifier/results/{name}_finetuned.csv")


generated = [
    row for row in read_csv(ROOT / "data" / "labelled_questions.csv")
    if row["split"] == "test"
]
real = read_csv(ROOT / "data" / "real_questions_test.csv")

evaluate("generated_test", generated)
evaluate("real_test", real)