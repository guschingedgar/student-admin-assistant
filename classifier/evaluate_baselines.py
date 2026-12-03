import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "classifier" / "results"
RESULTS.mkdir(exist_ok=True)
MODEL_NAME = "distilbert/distilbert-base-uncased"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


all_generated = read_csv(ROOT / "data" / "labelled_questions.csv")
train = [row for row in all_generated if row["split"] == "train"]
generated_test = [
    row for row in all_generated if row["split"] == "test"
]
real_test = read_csv(ROOT / "data" / "real_questions_test.csv")

labels = sorted({row["label"] for row in train})
all_test = generated_test + real_test
questions = [row["question"] for row in all_test]


def report(method, predictions):
    for set_name, rows, guesses in (
        ("generated_test", generated_test, predictions[:len(generated_test)]),
        ("real_test", real_test, predictions[len(generated_test):]),
    ):
        output = [
            {
                "question": row["question"],
                "expected": row["label"],
                "prediction": guess,
            }
            for row, guess in zip(rows, guesses)
        ]
        with (RESULTS / f"{set_name}_{method}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=output[0].keys())
            writer.writeheader()
            writer.writerows(output)

        in_scope = [
            item for item in output if item["expected"] != "Unclear"
        ]
        actual = [item["expected"] for item in in_scope]
        predicted = [item["prediction"] for item in in_scope]

        print(f"\n{method} — {set_name}")
        print(
            f"In-scope accuracy: "
            f"{accuracy_score(actual, predicted):.3f}"
        )
        print(
            f"In-scope six-category macro-F1: "
            f"{f1_score(actual, predicted, labels=labels, average='macro', zero_division=0):.3f}"
        )
        if set_name == "real_test":
            print(
                "All 139 seven-category macro-F1: "
                f"{f1_score(
                    [item['expected'] for item in output],
                    [item['prediction'] for item in output],
                    labels=labels + ['Unclear'],
                    average='macro',
                    zero_division=0,
                ):.3f}"
            )
            print("Off-topic correctly rejected: 0/44 (no rejection rule)")


# Baseline 1: TF-IDF + logistic regression, fitted on train only.
tfidf = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
    LogisticRegression(max_iter=2000, random_state=42),
)
tfidf.fit(
    [row["question"] for row in train],
    [row["label"] for row in train],
)
report("tfidf", tfidf.predict(questions).tolist())


# Baseline 2: frozen pretrained embeddings and train-set centroids.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoder = AutoModel.from_pretrained(MODEL_NAME)
encoder.eval()


def embed(texts):
    vectors = []
    for start in range(0, len(texts), 16):
        batch = tokenizer(
            texts[start:start + 16],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            vectors.append(F.normalize(pooled, dim=1))
    return torch.cat(vectors)


train_vectors = embed([row["question"] for row in train])
test_vectors = embed(questions)

centroids = torch.stack([
    F.normalize(
        train_vectors[
            [i for i, row in enumerate(train) if row["label"] == label]
        ].mean(dim=0),
        dim=0,
    )
    for label in labels
])

indices = (test_vectors @ centroids.T).argmax(dim=1).tolist()
report("frozen", [labels[index] for index in indices])