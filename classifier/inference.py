import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CLASSIFIER_DIR = Path(__file__).resolve().parent
SHORT_WORD_LIMIT = 5


@lru_cache(maxsize=1)
def _load():
    local_model = CLASSIFIER_DIR / "model"
    model_id = os.environ.get(
        "CLASSIFIER_MODEL_ID", str(local_model)
    )

    with (CLASSIFIER_DIR / "rejection.json").open(
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()
    return tokenizer, model, settings


@lru_cache(maxsize=2)
def _off_topic_gate(short=False):
    """Fit the regular or short-question gate from training examples only."""
    with (CLASSIFIER_DIR.parent / "data" / "labelled_questions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        in_scope = [row for row in csv.DictReader(file) if row["split"] == "train"]
    with (CLASSIFIER_DIR / "unclear_train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        off_topic = list(csv.DictReader(file))

    in_questions = [row["question"] for row in in_scope]
    off_questions = [row["question"] for row in off_topic]
    if short:
        with (CLASSIFIER_DIR / "short_gate_train.csv").open(
            encoding="utf-8-sig", newline=""
        ) as file:
            extra = list(csv.DictReader(file))
        in_questions += [row["question"] for row in extra if row["label"] == "Valid"]
        off_questions += [row["question"] for row in extra if row["label"] == "Unclear"]

    gate = make_pipeline(
        FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    )
    gate.fit(
        in_questions + off_questions,
        [0] * len(in_questions) + [1] * len(off_questions),
    )
    return gate


def classify(question: str) -> dict:
    """Return a procedure category or Unclear for an English question."""
    if not question or not question.strip():
        return {
            "category": "Unclear",
            "confidence": 0.0,
            "raw_category": None,
            "rejected": True,
        }

    tokenizer, model, settings = _load()
    inputs = tokenizer(
        question,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    with torch.inference_mode():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0]

    index = probabilities.argmax().item()
    confidence = probabilities[index].item()
    raw_category = model.config.id2label[index]
    off_topic_probability = float(
        _off_topic_gate(short=len(question.split()) <= SHORT_WORD_LIMIT)
        .predict_proba([question])[0, 1]
    )
    low_confidence = confidence < settings["threshold"]
    off_topic = off_topic_probability >= settings["gate_threshold"]
    rejected = low_confidence or off_topic

    return {
        "category": "Unclear" if rejected else raw_category,
        "confidence": round(confidence, 4),
        "raw_category": raw_category,
        "rejected": rejected,
        "rejection_reason": "low_confidence" if low_confidence else "off_topic" if off_topic else None,
        "off_topic_probability": round(off_topic_probability, 4),
    }
