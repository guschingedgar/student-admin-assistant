# Question classifier

This module labels English questions about French student administration with one of six procedure categories: Visa & Residence, Work & Internships, Housing, Health, Money & Banking, or Studies & Daily Life. It returns `Unclear` when its confidence is below 0.46.

## Use in the app

Hugging Face model ID: `adembennjima/student-admin-assistant-classifier`

In the Space, set `CLASSIFIER_MODEL_ID=adembennjima/student-admin-assistant-classifier`.
Then call `from classifier.inference import classify`.

From the repository root:

```python
from classifier.inference import classify

result = classify("How do I apply for housing aid?")
print(result["category"], result["confidence"])
```

The model loads from `classifier/model/` locally. For the Hugging Face Space, set `CLASSIFIER_MODEL_ID` to the uploaded model's repository ID. The model weights are excluded from Git; `rejection.json` stores the threshold.

The classifier's `Unclear` label is separate from the RAG pipeline's decision about whether its documents contain an answer.

## Method

The model is DistilBERT fine-tuned on 245 labelled questions. The 57 validation and 61 test questions come from different official guides than the training questions. A separate set of 139 real questions was used only for final testing. The best checkpoint was selected at epoch 3. The 0.46 rejection threshold was selected using validation questions and 20 separate off-topic development questions.

## Final results

| Method | Generated test accuracy / macro-F1 | Real in-scope accuracy / macro-F1 |
|---|---:|---:|
| Plain prompt | 0.180 / 0.140 | 0.211 / 0.138 |
| TF-IDF + logistic regression | 0.459 / 0.383 | 0.737 / 0.651 |
| Frozen DistilBERT embeddings | 0.508 / 0.459 | 0.547 / 0.450 |
| Fine-tuned DistilBERT | **0.623 / 0.561** | **0.884 / 0.828** |

On the guide-held-out test set, fine-tuning improved macro-F1 from 0.459 for frozen DistilBERT to 0.561. On 95 real in-scope questions, it reached 0.828 macro-F1. With the development-selected `Unclear` threshold, it achieved 0.727 accuracy and 0.708 seven-category macro-F1 across all 139 real questions. It correctly rejected 21/44 off-topic questions and incorrectly rejected 11/95 in-scope questions.

## Files

`train.py` fine-tunes the model; `calibrate.py` selects the rejection threshold; `inference.py` provides the app interface. The baseline and evaluation scripts reproduce the comparisons. Python dependencies: `torch`, `transformers`, `scikit-learn`.