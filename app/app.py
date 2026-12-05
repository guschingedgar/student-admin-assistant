"""Student Admin Assistant. Run from the repo root: python app/app.py"""
import logging
import os
import sys
from pathlib import Path

import torch  # noqa: F401  Keep before FAISS loads, otherwise Python segfaults on Mac.
import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "rag")]
os.environ.setdefault("CLASSIFIER_MODEL_ID", "adembennjima/student-admin-assistant-classifier")
from pipeline import RAG, RAGConfig, RAGIndex, Embedder, Reranker, HFChatLLM  # noqa: E402
from classifier.inference import classify  # noqa: E402

# Practice (dev) questions, never test set questions. The last one should be refused.
EXAMPLES = [
    "How do I open a bank account in France and what ID do I need?",
    "How do I declare a médecin traitant?",
    "Can a non-EU student do an apprenticeship?",
    "What is the best mobile phone plan for students in France?",
]
MAX_CHARS = 500  # The search model only reads the start of very long inputs.
NOTE = ("**Check the official source.** Answers come from a small AI model and can be wrong, "
        "even when a source is shown. Read the official page before you act.")

# Official Service-Public theme page for each category, shown when no answer is found.
SP = "https://www.service-public.gouv.fr/particuliers/vosdroits/"
SECTIONS = {
    "Visa & Residence": ("Étranger - Europe", SP + "N19804"),
    "Work & Internships": ("Travail - Formation", SP + "N19806"),
    "Housing": ("Logement", SP + "N19808"),
    "Health": ("Social - Santé", SP + "N19811"),
    "Money & Banking": ("Argent - Impôts - Consommation", SP + "N19803"),
    "Studies & Daily Life": ("Famille - Scolarité", SP + "N19805"),
}

cfg = RAGConfig.from_json(ROOT / "rag" / "config.json")
rag = RAG(RAGIndex.load(ROOT / "rag" / "index"), Embedder(cfg.embedder), cfg,
          reranker=Reranker() if cfg.use_reranker else None,
          llm=HFChatLLM(cfg.llm_model, max_new_tokens=cfg.max_new_tokens))
classify("warm-up")  # Loads the classifier at startup instead of on the first question.


def source_link(c):
    updated = f", updated {c['last_modified']}" if c["last_modified"] else ""
    return f"- Service-Public.gouv.fr / DILA — [{c['title']} ({c['id']}{updated})]({c['url']})"


def ask(question):
    """Returns answer, category, sources."""
    question = (question or "").strip()
    if not question:
        return "Please type a question.", "", ""
    if len(question) > MAX_CHARS:
        return f"Please shorten your question to {MAX_CHARS} characters or fewer.", "", ""
    try:
        result = rag.answer(question)
        category = classify(question)["category"]
    except Exception:
        logging.exception("Could not answer a question")
        return "Something went wrong. Please try again.", "", ""
    sources = "\n".join(source_link(c) for c in result["citations"])
    if result["refused"] and category in SECTIONS:
        name, url = SECTIONS[category]
        sources = f"If your question is about {category}, the official [{name}]({url}) section of Service-Public may help."
    return result["answer"], category, sources or "No source."


with gr.Blocks(title="Student Admin Assistant") as demo:
    gr.Markdown("# Student Admin Assistant\n"
                "Ask a question in English about French admin procedures for international students.")
    gr.Markdown(NOTE)
    question = gr.Textbox(label="Your question")
    button = gr.Button("Ask", variant="primary")
    answer = gr.Textbox(label="Answer", lines=6, interactive=False)
    category = gr.Textbox(label="Category", interactive=False)
    gr.Markdown("**Sources**")
    sources = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=question)
    gr.on([button.click, question.submit], ask, inputs=question, outputs=[answer, category, sources])

if __name__ == "__main__":
    demo.launch()
