"""Student Admin Assistant. Run from the repo root: python app/app.py"""
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import spaces  # Before torch: on a ZeroGPU Space it must load first. Elsewhere it does nothing.
import torch  # noqa: F401  Keep before FAISS loads, otherwise Python segfaults on Mac.
import gradio as gr
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "rag")]

# Pinned so a later upload to the Hub cannot change the demo (revision of 3 Dec 2026).
CLASSIFIER_REPO = "adembennjima/student-admin-assistant-classifier"
CLASSIFIER_REVISION = "168652974fe6e2ed1fca756f849fdd7de441e01c"
if "CLASSIFIER_MODEL_ID" not in os.environ:
    os.environ["CLASSIFIER_MODEL_ID"] = snapshot_download(CLASSIFIER_REPO, revision=CLASSIFIER_REVISION)

from pipeline import RAG, RAGConfig, RAGIndex, Embedder, Reranker, HFChatLLM  # noqa: E402

# The classifier runs in its own process (see classifier_server.py for why).
_classifier = {"proc": None, "lock": threading.Lock()}


def classify(question):
    """Adem's classify(), answered by classifier_server.py. Restarts the helper process if it died."""
    with _classifier["lock"]:
        proc = _classifier["proc"]
        if proc is None or proc.poll() is not None:
            proc = _classifier["proc"] = subprocess.Popen(
                [sys.executable, str(ROOT / "app" / "classifier_server.py")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        proc.stdin.write(json.dumps(question) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
    if not line:
        raise RuntimeError("The classifier process stopped")
    return json.loads(line)

# Practice (dev) questions, never test set questions. The last one should be refused.
EXAMPLES = [
    "How do I open a bank account in France and what ID do I need?",
    "How do I declare a médecin traitant?",
    "Can a non-EU student do an apprenticeship?",
    "What is the best mobile phone plan for students in France?",
]
# New questions, not in any data set. The last one is off-topic.
CLASSIFY_EXAMPLES = [
    "My landlord still has my deposit two months after I left. What can I do?",
    "Do I need permission to work 15 hours a week during my master's?",
    "How do I get reimbursed after seeing a dentist?",
    "What is the weather like in Lyon in winter?",
]
MAX_CHARS = 500  # The search model only reads the start of very long inputs.
GPU_SECONDS = 15  # GPU time reserved per answer on ZeroGPU (answers took under 5 s). Shorter lets more through.
THRESHOLD = json.loads((ROOT / "classifier" / "rejection.json").read_text())["threshold"]

NOTE = ("**Check the official source.** Answers come from a small AI model and can be wrong, "
        "even when a source is shown. Read the official page before you act.")
QUOTA_TEXT = ("The free GPU time for this demo is used up for now. Visitors who are not logged in "
              "get a small daily allowance. Log in to Hugging Face (free) or try again later. "
              "The Classify tab still works.")
FRENCH_NOTE = ("\n\n(Note: the model answered in French, although it is told to answer in English. "
               "The official page below is in French too.)")
LOGIN_TIP = ("**Log in to Hugging Face for more questions.** Each answer uses free GPU time. Visitors who are not "
             "logged in share a small allowance with everyone on the same network; a free account has its own.")
UNCLEAR = "Unclear (outside the six areas, or the model is not sure)"
ABOUT = """**About this demo.** A student group project for Business Data Science (AIDAMS), not an official service.

Answers come from 73 practical guides of **Service-Public.gouv.fr / DILA**, taken from the open data set
[Fiches pratiques et ressources de Service-Public.gouv.fr Particuliers](https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers)
on data.gouv.fr ([file](https://www.data.gouv.fr/api/1/datasets/r/0ed10f28-d197-4324-97b3-037f625095ac) `vosdroits-latest.zip`,
version of 21 November 2026), reused under the [Licence Ouverte 2.0 (Etalab)](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
Each source shows the date the guide was last updated. The classifier was also tested on question titles from
[Expatriates Stack Exchange](https://expatriates.stackexchange.com/) (CC BY-SA).

Models: multilingual-e5-base (search), bge-reranker-v2-m3 (re-scoring), Qwen2.5-1.5B-Instruct (answers),
and a fine-tuned DistilBERT ([classifier](https://huggingface.co/adembennjima/student-admin-assistant-classifier)).
Code: [github.com/guschingedgar/student-admin-assistant](https://github.com/guschingedgar/student-admin-assistant)."""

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
if cfg.k_keyword:
    # Builds the keyword index now. On ZeroGPU each answer runs in a copy of this process, so anything built
    # during an answer is lost and would be rebuilt, on GPU time, for every question.
    rag.keyword_search("warm-up", 1)


@spaces.GPU(duration=GPU_SECONDS)
def answer_on_gpu(question):
    start = time.time()
    result = rag.answer(question)
    logging.warning("Answer took %.1f s on the GPU (reason: %s)", time.time() - start, result["reason"])
    return result


def is_quota_error(error):
    """True for ZeroGPU errors about GPU time running out (not for other GPU errors)."""
    text = f"{type(error).__name__} {error}".lower()
    return "quota" in text or "gpu limit" in text


# A trailing "SOURCE: [F2231], [F16162]." the pipeline leaves when the model names several guides.
SOURCE_TAIL = re.compile(r"\s*\bSOURCES?\s*:\s*(?:\[?F\d+\]?[\s,;.]*)+$", re.I)
# The "[" left when the pipeline removes "SOURCE: F1563]" from a translated answer ending in "[SOURCE: F1563]".
OPEN_BRACKET_TAIL = re.compile(r"\s*[\[(<]\s*$")
FRENCH_WORDS = {"le", "la", "les", "des", "du", "est", "vous", "pour", "une", "dans", "aux", "avec", "pas", "qui", "que", "sur"}
ENGLISH_WORDS = {"the", "is", "you", "to", "and", "of", "for", "your", "in", "with", "are", "can", "must", "if", "an"}


def looks_french(text):
    words = re.findall(r"[a-zà-ÿ']+", text.lower())
    french, english = sum(w in FRENCH_WORDS for w in words), sum(w in ENGLISH_WORDS for w in words)
    return french >= 3 and french > english


def tidy(answer):
    """Display only: drop the leftover SOURCE line (the cited guide is shown below) and flag French answers."""
    answer = OPEN_BRACKET_TAIL.sub("", SOURCE_TAIL.sub("", answer)).strip()
    return answer + FRENCH_NOTE if looks_french(answer) else answer


def check(question):
    """Returns the cleaned question and an error message, if any."""
    question = (question or "").strip()
    if not question:
        return question, "Please type a question."
    if len(question) > MAX_CHARS:
        return question, f"Please shorten your question to {MAX_CHARS} characters or fewer."
    return question, None


def source_link(c):
    updated = f", updated {c['last_modified']}" if c["last_modified"] else ""
    return f"- Service-Public.gouv.fr / DILA — [{c['title']} ({c['id']}{updated})]({c['url']})"


def ask(question):
    """Ask tab. Returns answer, category, sources."""
    question, error = check(question)
    if error:
        return error, "", ""
    try:
        category = classify(question)["category"]
        result = answer_on_gpu(question)
    except Exception as e:
        if is_quota_error(e):
            logging.warning("GPU quota: %s", e)
            return QUOTA_TEXT, "", ""
        logging.exception("Could not answer a question")
        return "Something went wrong. Please try again.", "", ""
    sources = "\n".join(source_link(c) for c in result["citations"])
    if result["refused"] and category in SECTIONS:
        name, url = SECTIONS[category]
        sources = f"If your question is about {category}, the official [{name}]({url}) section of Service-Public may help."
    answer = result["answer"] if result["refused"] else tidy(result["answer"])
    return answer, UNCLEAR if category == "Unclear" else category, sources or "No source."


def classify_only(question):
    """Classify tab: the fine-tuned model alone, with its confidence."""
    question, error = check(question)
    if error:
        return error
    try:
        r = classify(question)
    except Exception:
        logging.exception("Could not classify a question")
        return "Something went wrong. Please try again."
    if r["rejected"]:
        if r.get("rejection_reason") == "off_topic":
            return (f"**Unclear.** This question may be outside the six student-admin areas "
                    f"(off-topic score {r['off_topic_probability']:.2f}). "
                    f"The category model's best guess was {r['raw_category']}.")
        return (f"**Unclear.** The model's best guess is {r['raw_category']} with confidence {r['confidence']:.2f}, "
                f"below the {THRESHOLD} threshold, so the question may be outside the six areas.")
    return f"**{r['category']}** (confidence {r['confidence']:.2f})"


with gr.Blocks(title="Student Admin Assistant") as demo:
    gr.Markdown("# Student Admin Assistant\n"
                "Questions in English about French admin procedures for international students.")
    with gr.Tab("Ask"):
        gr.Markdown("Get an answer from the official Service-Public guides, with its source.\n\n" + NOTE
                    + "\n\n" + LOGIN_TIP)
        question = gr.Textbox(label="Your question")
        button = gr.Button("Ask", variant="primary")
        answer = gr.Textbox(label="Answer", lines=6, interactive=False)
        category = gr.Textbox(label="Category", interactive=False)
        gr.Markdown("**Sources**")
        sources = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=question)
        gr.on([button.click, question.submit], ask, inputs=question, outputs=[answer, category, sources],
              api_name="ask")
    with gr.Tab("Classify"):
        gr.Markdown("Label a question with its procedure type: Visa & Residence, Work & Internships, Housing, "
                    "Health, Money & Banking, or Studies & Daily Life. The label is Unclear when the "
                    "category model has low confidence or the off-topic check flags the question. "
                    "Some off-topic questions may still receive a category.")
        c_question = gr.Textbox(label="Your question")
        c_button = gr.Button("Classify", variant="primary")
        c_result = gr.Markdown()
        gr.Examples(CLASSIFY_EXAMPLES, inputs=c_question)
        gr.on([c_button.click, c_question.submit], classify_only, inputs=c_question, outputs=c_result,
              api_name="classify")
    gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
