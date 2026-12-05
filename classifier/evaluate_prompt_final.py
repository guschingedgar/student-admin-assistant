import csv
import re
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "classifier" / "results"
RESULTS.mkdir(exist_ok=True)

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


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


all_generated = read_csv(ROOT / "data" / "labelled_questions.csv")
sets = {
    "generated_test": [
        row for row in all_generated if row["split"] == "test"
    ],
    "real_test": read_csv(ROOT / "data" / "real_questions_test.csv"),
}

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct"
)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct"
)
model.eval()

for set_name, rows in sets.items():
    output_rows = []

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
        raw = tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()

        match = re.match(
            r"^\s*(?:ANSWER\s*:\s*)?[\(\[]?([A-F])(?:[\)\].:\s]|$)",
            raw.upper(),
        )
        prediction = choices[match.group(1)] if match else "INVALID"

        output_rows.append({
            "question": row["question"],
            "expected": row["label"],
            "prediction": prediction,
            "raw": raw,
        })

        if number % 25 == 0:
            print(f"{set_name}: processed {number}/{len(rows)}", flush=True)

    with (RESULTS / f"{set_name}_prompt.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)

    in_scope = [
        row for row in output_rows if row["expected"] != "Unclear"
    ]
    actual = [row["expected"] for row in in_scope]
    predicted = [row["prediction"] for row in in_scope]

    print(f"\n{set_name}")
    print(f"In-scope accuracy: {accuracy_score(actual, predicted):.3f}")
    print(
        "In-scope six-category macro-F1: "
        f"{f1_score(actual, predicted, labels=labels, average='macro', zero_division=0):.3f}"
    )
    print(
        "Invalid outputs:",
        sum(row["prediction"] == "INVALID" for row in output_rows),
    )

    if set_name == "real_test":
        print(
            "All 139 seven-category macro-F1: "
            f"{f1_score(
                [row['expected'] for row in output_rows],
                [row['prediction'] for row in output_rows],
                labels=labels + ['Unclear'],
                average='macro',
                zero_division=0,
            ):.3f}"
        )
        print("Off-topic correctly rejected: 0/44 (no rejection rule)")