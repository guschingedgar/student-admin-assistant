# Student Admin Assistant

An AI assistant that answers international students' questions about French administrative procedures (visa, residence permit, housing aid, health insurance, banking, internships) in English, cites the official page it used, and says so when the answer is not in its documents.

Group project for **Business Data Science** (AIDAMS, ESSEC × CentraleSupélec), Hassan Amraoui, 2026.

## Team

| Member | Part |
|---|---|
| Edgar Gusching | Data: corpus, labelled questions, test sets |
| Jawad Mallat | Gradio app, Hugging Face Space, reproducible notebook |
| Adem Ben Njima | Fine-tuning: classifier, baselines and comparison |
| Victor Henz | RAG pipeline: chunking, embeddings, retrieval, refusal threshold |

## How it works

1. **RAG (answer):** official Service-Public guides are chunked and embedded with a multilingual model. The best chunks go to a small LLM that answers in English and cites its source. Below a retrieval-confidence threshold, the assistant refuses.
2. **Classifier (category):** a small fine-tuned model tags each question with its procedure type (6 categories) or "Unclear". The tag is shown next to the answer and used to redirect the student when no answer is found.

## Repository

```
data/          corpus, labelled questions, test sets, documentation (see data/DATA_README.md)
scripts/       scripts that rebuild every data file from the raw downloads
rag/           RAG pipeline
classifier/    fine-tuning, baselines and evaluation
app/           Gradio app for the Hugging Face Space (run instructions: app/README.md)
notebooks/     reproduce.ipynb: reruns or recomputes every result
```

**Reproduce the results:** open [`notebooks/reproduce.ipynb`](notebooks/reproduce.ipynb) in Google Colab ([link](https://colab.research.google.com/github/guschingedgar/student-admin-assistant/blob/main/notebooks/reproduce.ipynb)) with a T4 GPU and run all cells.

## Data at a glance

| File | Content | Used by |
|---|---|---|
| `data/corpus.jsonl` | 73 official guides (French), cleaned | RAG |
| `data/labelled_questions.csv` | 363 generated questions, 6 categories, train/val/test split by guide | Classifier |
| `data/real_questions_test.csv` | 139 real questions from Expatriates Stack Exchange, incl. 44 off-topic | Classifier (test only) |
| `data/rag_test_set.csv` | 20 RAG evaluation questions (15 answerable with expected answer and source, 5 to refuse) | RAG (test only) |
| `data/rag_dev_questions.csv` | 10 practice questions for tuning the refusal threshold | RAG |
| `data/CATEGORIES.md` | Category definitions and tie-breaking rules | Classifier |

Sources and licences: Service-Public.gouv.fr / DILA (Licence Ouverte 2.0) and Expatriates Stack Exchange (CC BY-SA). Full details and attribution in [`data/DATA_README.md`](data/DATA_README.md).
