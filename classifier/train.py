import csv
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "distilbert/distilbert-base-uncased"
OUTPUT = ROOT / "classifier" / "model"
torch.manual_seed(42)

with (ROOT / "data" / "labelled_questions.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    rows = list(csv.DictReader(file))

train = [r for r in rows if r["split"] == "train"]
val = [r for r in rows if r["split"] == "val"]
labels = sorted({r["label"] for r in train})
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class Questions(Dataset):
    def __init__(self, examples):
        self.examples = examples
        self.tokens = tokenizer(
            [r["question"] for r in examples],
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.tokens.items()}
        item["labels"] = torch.tensor(
            label2id[self.examples[index]["label"]], dtype=torch.long
        )
        return item


device = torch.device("cpu")
print(f"Device: {device}")
print(f"Training: {len(train)}, validation: {len(val)}", flush=True)

train_loader = DataLoader(Questions(train), batch_size=8, shuffle=True)
val_loader = DataLoader(Questions(val), batch_size=16)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    label2id=label2id,
    id2label=id2label,
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
best_f1 = -1.0

for epoch in range(1, 6):
    model.train()
    for batch in train_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()

    model.eval()
    actual, predicted = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            predicted.extend(logits.argmax(dim=-1).cpu().tolist())
            actual.extend(batch["labels"].cpu().tolist())

    accuracy = accuracy_score(actual, predicted)
    macro_f1 = f1_score(
        actual, predicted, labels=list(range(len(labels))),
        average="macro", zero_division=0
    )
    print(
        f"Epoch {epoch}: accuracy={accuracy:.3f}, macro-F1={macro_f1:.3f}",
        flush=True,
    )

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        OUTPUT.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(OUTPUT)
        tokenizer.save_pretrained(OUTPUT)
        print(f"  Saved best model to {OUTPUT}", flush=True)

print(f"Best validation macro-F1: {best_f1:.3f}")