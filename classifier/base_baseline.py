import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
NAME = "distilbert/distilbert-base-uncased"

with (ROOT / "data" / "labelled_questions.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    rows = list(csv.DictReader(file))

train = [r for r in rows if r["split"] == "train"]
val = [r for r in rows if r["split"] == "val"]
labels = sorted({r["label"] for r in train})

tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModel.from_pretrained(NAME)
model.eval()


def embed(questions):
    outputs = []
    for start in range(0, len(questions), 16):
        batch = tokenizer(
            questions[start:start + 16],
            padding=True, truncation=True, max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            outputs.append(F.normalize(pooled, dim=1))
    return torch.cat(outputs)


train_vectors = embed([r["question"] for r in train])
val_vectors = embed([r["question"] for r in val])

centroids = torch.stack([
    F.normalize(
        train_vectors[
            [i for i, row in enumerate(train) if row["label"] == label]
        ].mean(dim=0),
        dim=0,
    )
    for label in labels
])

predicted = [
    labels[i] for i in (val_vectors @ centroids.T).argmax(dim=1).tolist()
]
actual = [r["label"] for r in val]

print(f"Accuracy: {accuracy_score(actual, predicted):.3f}")
print(f"Macro-F1: {f1_score(actual, predicted, average='macro'):.3f}")
print(classification_report(actual, predicted, zero_division=0))