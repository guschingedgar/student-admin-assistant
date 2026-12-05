import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CLASSIFIER_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _load():
    local_model = CLASSIFIER_DIR / "model"
    model_id = os.environ.get(
        "CLASSIFIER_MODEL_ID", str(local_model)
    )

    with (CLASSIFIER_DIR / "rejection.json").open(
        encoding="utf-8"
    ) as file:
        threshold = json.load(file)["threshold"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()
    return tokenizer, model, threshold


def classify(question: str) -> dict:
    """Return a procedure category or Unclear for an English question."""
    if not question or not question.strip():
        return {
            "category": "Unclear",
            "confidence": 0.0,
            "raw_category": None,
            "rejected": True,
        }

    tokenizer, model, threshold = _load()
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
    rejected = confidence < threshold

    return {
        "category": "Unclear" if rejected else raw_category,
        "confidence": round(confidence, 4),
        "raw_category": raw_category,
        "rejected": rejected,
    }