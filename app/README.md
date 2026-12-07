# App (Jawad)

The Gradio app of the Student Admin Assistant, with two tabs:

- **Ask**: answers a question in English from the Service-Public guides (Victor's RAG pipeline, frozen config `rag/config.json`), cites the guide, or refuses. It also shows the question's category (Adem's classifier). When it refuses and the category is known, it links the matching Service-Public theme page.
- **Classify**: the fine-tuned six-category classifier plus a small off-topic check. The label is Unclear if model confidence is below 0.46 or the off-topic score is at least 0.57.

The app only calls `rag/pipeline.py` and `classifier/inference.py`; it does not change what they retrieve, answer, refuse or label. It changes the display only: it removes a leftover `SOURCE: [F…]` line from answers (the cited guide is listed under Sources), and adds a note when the model answered in French.

## Run it on your computer

Needs Python 3.12, about 10 GB of free disk for the models, and 16 GB of RAM. Tested on macOS (M5 MacBook Air).

```bash
git clone https://github.com/guschingedgar/student-admin-assistant.git
cd student-admin-assistant
python3.12 -m venv .venv
.venv/bin/pip install -r app/requirements.txt
.venv/bin/python app/app.py
```

If you have no `python3.12`, [uv](https://docs.astral.sh/uv/) can make the environment instead: `uv venv --python 3.12 .venv`, then `uv pip install --python .venv -r app/requirements.txt`. On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

Then open http://127.0.0.1:7860. Run the app from the repository root as shown: it reads `rag/` and `classifier/` from there.

- The first start downloads about 7 GB of models from Hugging Face (multilingual-e5-base 1.1 GB, bge-reranker-v2-m3 2.3 GB, Qwen2.5-1.5B-Instruct 3.1 GB, and the classifier 0.3 GB, pinned to revision `16865297`). With the models already downloaded, the app was ready in 15 to 50 seconds on the M5 (46 s in the final clean-clone check). It used about 7 GB of memory while answering.
- On a CPU, an answer takes about 10 to 16 seconds and a refusal about 1 second (M5, 5 Dec 2026). A classification takes under 0.1 second.
- On a CPU the answer model runs in float32. The RAG test was run on a GPU in float16, so a few answers can differ from the recorded test results.
- On macOS, `app.py` imports `torch` before FAISS on purpose: the other order crashes Python.

## The Hugging Face Space

The Space runs the same `app.py` on **ZeroGPU** (free GPU time shared between visitors). Each question that reaches the models uses one GPU call; empty or too-long inputs and the Classify tab use none. `app.py` reserves 15 seconds of GPU per answer (answers took under 5 seconds).

Visitors who are **not logged in** to Hugging Face are counted per internet address, so everyone on the same network shares one small allowance: 2 GPU-minutes a day per the [ZeroGPU docs](https://huggingface.co/docs/hub/en/spaces-zerogpu) (read 5 Dec 2026), plus a daily limit on the number of calls whose size is not published. In our tests a logged-out address was blocked after 6 to 16 calls (`space_check.md`). **Logged-in visitors**, even with a free account, have their own allowance, so open the Space at huggingface.co/spaces/jawadmallat/student-admin-assistant while logged in. When the GPU allowance runs out, the Ask tab says so; the Classify tab runs on CPU and keeps working.

To update the Space, from the repository root, logged in with `.venv/bin/hf auth login` (a write token, typed in your own terminal):

```bash
.venv/bin/python app/deploy_space.py <user>/<space-name>
```

`deploy_space.py` copies only the files the app needs (`app/app.py`, `app/classifier_server.py`, `rag/pipeline.py`, `rag/config.json`, `rag/index/`, `classifier/inference.py`, `classifier/rejection.json`, `classifier/unclear_train.csv`, and `data/labelled_questions.csv`), with `app/requirements.txt` (without `spaces`, which the Space installs itself) and a Space README at the root, and uploads them. Use `--dry-run` to see the list without uploading.

## Files

| File | What |
|---|---|
| `app.py` | The Gradio app |
| `classifier_server.py` | Runs the classifier in its own process. On ZeroGPU, running it in the app's main process stopped every GPU task from starting |
| `requirements.txt` | Pinned versions for local runs and the Space |
| `deploy_space.py` | Builds and uploads the Space |
| `test_log.md` | Checks of the app on new and odd inputs (not an evaluation score) |
