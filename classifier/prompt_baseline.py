import csv
import re
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
NAME = "Qwen/Qwen2.5-0.5B-Instruct"
RESULTS = ROOT / "classifier" / "results"
RESULTS.mkdir(exist_ok=True)

with (ROOT / "data" / "labelled_questions.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    rows = [r for r in csv.DictReader(file) if r["split"] == "val"]

choices = {
    "A": "Visa & Residence",
    "B": "Work & Internships",
    "C": "Housing",
    "D": "Health",
    "E": "Money & Banking",
    "F": "Studies & Daily Life",
}
labels = list(choices.values())

instructions = """Classify the student's question by its main topic.

A. Visa & Residence — visas, legal stay, residence cards.
B. Work & Internships — jobs, work permits, internships, work after graduation.
C. Housing — leases, guarantors, deposits, housing insurance, housing aid.
D. Health — healthcare, health insurance, social security, Carte Vitale.
E. Money & Banking — bank accounts, scholarships, student loans, income tax.
F. Studies & Daily Life — university enrolment, tuition fees, CVEC, Erasmus, driving licences.

Return ONLY the single letter A, B, C, D, E, or F."""

tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME)
model.eval()

actual = []
predicted = []
records = []

for number, row in enumerate(rows, start=1):
    messages = [
        {"role": "system", "content": instructions},
        {
            "role": "user",
            "content": f"Question: {row['question']}\nAnswer with one letter:",
        },
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0, inputs["input_ids"].shape[-1]:]
    raw = tokenizer.decode(generated, skip_special_tokens=True).strip()

    match = re.match(
        r"^\s*(?:ANSWER\s*:\s*)?[\(\[]?([A-F])(?:[\)\].:\s]|$)",
        raw.upper(),
    )
    prediction = choices[match.group(1)] if match else "INVALID"

    actual.append(row["label"])
    predicted.append(prediction)
    records.append({
        "question": row["question"],
        "expected": row["label"],
        "predicted": prediction,
        "raw": raw,
    })

    if number % 10 == 0:
        print(f"Processed {number}/{len(rows)}", flush=True)

with (RESULTS / "prompt_validation.csv").open(
    "w", encoding="utf-8", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print(f"Accuracy: {accuracy_score(actual, predicted):.3f}")
print(
    "Macro-F1: "
    f"{f1_score(actual, predicted, labels=labels, average='macro', zero_division=0):.3f}"
)
print(classification_report(actual, predicted, zero_division=0))
print(f"Invalid outputs: {predicted.count('INVALID')}")