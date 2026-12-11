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

NOTE = ("**Check the official page before you act.** A small AI model writes these answers, "
        "and it can be wrong even when it shows a source.")
QUOTA_TEXT = ("The free GPU time for this demo is used up for now. Visitors who are not logged in "
              "get a small daily allowance. Log in to Hugging Face (free) or try again later. "
              "The Classify tab still works.")
FRENCH_NOTE = ("\n\n(Note: the model answered in French, although it is told to answer in English. "
               "The official page below is in French too.)")
LOGIN_TIP = ("**Log in to Hugging Face for more questions.** Each answer uses free GPU time. Logged-out visitors "
             "share a small allowance with everyone on the same network; a free account has its own.")
UNCLEAR = "Unclear (outside the six areas, or the model is not sure)"
ABOUT = """**About this demo.** A student group project for Business Data Science (AIDAMS), not an official service.

- **Data:** 73 practical guides of **Service-Public.gouv.fr / DILA**, from the open data set
  [Fiches pratiques et ressources de Service-Public.gouv.fr Particuliers](https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers)
  on data.gouv.fr ([file](https://www.data.gouv.fr/api/1/datasets/r/0ed10f28-d197-4324-97b3-037f625095ac) `vosdroits-latest.zip`,
  version of 21 November 2026), reused under the [Licence Ouverte 2.0 (Etalab)](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
  Each source shows the date its guide was last updated.
- **Classifier:** also tested on question titles from [Expatriates Stack Exchange](https://expatriates.stackexchange.com/) (CC BY-SA).
- **Models:** multilingual-e5-base (search), bge-reranker-v2-m3 (re-scoring), Qwen2.5-1.5B-Instruct (answers)
  and a fine-tuned DistilBERT ([classifier](https://huggingface.co/adembennjima/student-admin-assistant-classifier)).
- **Code:** [github.com/guschingedgar/student-admin-assistant](https://github.com/guschingedgar/student-admin-assistant)."""
BANNER = """<div>
<span class="tag">Student project · not an official service</span>
<h1>Student Admin Assistant</h1>
<p>Questions in English about French admin procedures, for international students.</p>
</div>"""
CATEGORIES = """Labels a question with one of six procedure types:

- Visa & Residence
- Work & Internships
- Housing
- Health
- Money & Banking
- Studies & Daily Life

**Unclear** means the category model has low confidence or the off-topic check flags the question.
Some off-topic questions may still receive a category."""

# Look only. Blue and slate, Gradio's bundled IBM Plex fonts (served by the app, no Google Fonts call).
THEME = gr.themes.Soft(
    primary_hue="blue", secondary_hue="sky", neutral_hue="slate",
    font=[gr.themes.LocalFont("IBM Plex Sans", weights=(400, 600, 700)), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.LocalFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(  # Darker blue than Soft's default, for text contrast of at least 4.5:1 in light mode.
    background_fill_primary="*neutral_50",  # Soft's own value: a second set() would reset it to white.
    button_primary_background_fill="*primary_600", button_primary_background_fill_hover="*primary_700",
    button_primary_background_fill_dark="*primary_600", button_primary_background_fill_hover_dark="*primary_700",
    block_label_text_color="*primary_700", block_title_text_color="*primary_700",
    link_text_color="*primary_700", link_text_color_visited="*primary_700",
    link_text_color_hover="*primary_800", link_text_color_active="*primary_800")
# Targets only our own elem_id / elem_classes and theme variables, which follow light and dark mode.
# !important where Gradio's own block styles would win: on Spaces (SSR mode) they load after this CSS.
CSS = """
.gradio-container { max-width: 960px !important; margin: 0 auto !important; }
#banner { padding: 22px 26px; border: 1px solid var(--border-color-primary); border-radius: var(--radius-xl);
  background: linear-gradient(135deg, var(--primary-100), var(--background-fill-primary) 75%); }
.dark #banner { background: linear-gradient(135deg, rgba(59, 130, 246, 0.22), var(--background-fill-primary) 75%); }
#banner h1 { margin: 8px 0 4px; font-size: 1.9rem; font-weight: 700; color: var(--body-text-color); }
#banner p { margin: 0; color: var(--neutral-600); font-size: 1.05rem; }
.dark #banner p { color: var(--neutral-300); }
#banner .tag { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
  color: var(--primary-800); background: var(--primary-200); }
.dark #banner .tag { color: var(--primary-100); background: rgba(59, 130, 246, 0.3); }
.note { padding: 8px 14px !important; border-left: 3px solid var(--primary-500) !important;
  border-radius: var(--radius-md) !important; background: var(--background-fill-secondary) !important; font-size: 0.93rem; }
.note.warn { border-left-color: #d97706 !important; }
.note .note { padding: 0 !important; border: 0 !important; background: none !important; }
.note p { margin: 0 !important; }
.go { align-self: flex-end; min-height: 44px; }
.out-label, .out-body { background: var(--block-background-fill) !important; }
.out-label { padding: 10px 12px 0 !important; }
.out-label p { display: inline-block; margin: 0 !important; padding: 2px 6px; border-radius: var(--radius-sm);
  background: var(--block-label-background-fill) !important; color: var(--block-label-text-color) !important;
  font-size: var(--block-label-text-size); font-weight: var(--block-label-text-weight); }
.out-body { min-height: 44px; padding: 6px 12px 12px !important; }
.out-label .out-label, .out-body .out-body { padding: 0 !important; min-height: 0; }
#categories ul { columns: 2; margin: 6px 0 10px; }
#about { margin-top: 12px; padding-top: 14px; border-top: 1px solid var(--border-color-primary);
  font-size: 0.88rem; color: var(--body-text-color-subdued); }
@media (max-width: 600px) {
  #banner { padding: 16px 18px; }
  #banner h1 { font-size: 1.5rem; }
  #banner p { font-size: 0.98rem; }
}
"""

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
    gr.HTML(BANNER, elem_id="banner", container=False)
    with gr.Tab("Ask"):
        gr.Markdown("Get an answer from the official Service-Public guides, with its source.")
        gr.Markdown(NOTE, elem_classes=["note", "warn"])
        gr.Markdown(LOGIN_TIP, elem_classes=["note"])
        with gr.Row():
            question = gr.Textbox(label="Your question", placeholder="Type your question in English",
                                  scale=5, min_width=240)
            button = gr.Button("Ask", variant="primary", scale=1, min_width=120, elem_classes="go")
        with gr.Group():
            answer = gr.Textbox(label="Answer", lines=6, max_lines=40, interactive=False)
            category = gr.Textbox(label="Category", interactive=False)
            gr.Markdown("Sources", elem_classes="out-label")
            sources = gr.Markdown(elem_classes="out-body")
        gr.Examples(EXAMPLES, inputs=question, label="Try an example")
        gr.on([button.click, question.submit], ask, inputs=question, outputs=[answer, category, sources],
              api_name="ask")
    with gr.Tab("Classify"):
        gr.Markdown(CATEGORIES, elem_id="categories")
        with gr.Row():
            c_question = gr.Textbox(label="Your question", placeholder="Type your question in English",
                                    scale=5, min_width=240)
            c_button = gr.Button("Classify", variant="primary", scale=1, min_width=120, elem_classes="go")
        with gr.Group():
            gr.Markdown("Result", elem_classes="out-label")
            c_result = gr.Markdown(elem_classes="out-body")
        gr.Examples(CLASSIFY_EXAMPLES, inputs=c_question, label="Try an example")
        gr.on([c_button.click, c_question.submit], classify_only, inputs=c_question, outputs=c_result,
              api_name="classify")
    gr.Markdown(ABOUT, elem_id="about")

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
