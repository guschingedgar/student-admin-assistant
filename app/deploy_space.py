"""Copy the files the app needs into a folder and upload it to a Hugging Face Space.

Run from the repo root, after `hf auth login`:
    python app/deploy_space.py <user>/<space-name>              # upload
    python app/deploy_space.py <user>/<space-name> --dry-run    # only build the folder and list it
"""
import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "app/app.py",
    "app/classifier_server.py",
    "rag/pipeline.py",
    "rag/config.json",
    "rag/index/chunks.jsonl",
    "rag/index/meta.json",
    "rag/index/vectors.npy",
    "classifier/inference.py",
    "classifier/rejection.json",
    "classifier/unclear_train.csv",
    "classifier/short_gate_train.csv",
    "data/labelled_questions.csv",
]
GITHUB = "https://github.com/guschingedgar/student-admin-assistant"
README = f"""---
title: Student Admin Assistant
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app/app.py
pinned: false
short_description: French admin answers for international students
models:
- intfloat/multilingual-e5-base
- BAAI/bge-reranker-v2-m3
- Qwen/Qwen2.5-1.5B-Instruct
- adembennjima/student-admin-assistant-classifier
---

# Student Admin Assistant

Answers international students' questions in English about French administrative procedures, cites the official
Service-Public guide it used, refuses when the answer is not in its documents, and labels each question with a
procedure type. A student group project for Business Data Science (AIDAMS), not an official service.

Code, data, evaluation and run instructions: {GITHUB}

Data: Service-Public.gouv.fr / DILA, "Fiches pratiques et ressources de Service-Public.gouv.fr Particuliers"
(data.gouv.fr, file of 21 November 2026), Licence Ouverte 2.0. Classifier test questions: Expatriates Stack
Exchange, CC BY-SA.
"""


def build(folder):
    """Copy the app files into `folder` with the Space README and requirements at its root."""
    folder = Path(folder)
    for name in FILES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, folder / name)
    # The Space installs its own `spaces` package; pinning another version breaks the build.
    lines = (ROOT / "app" / "requirements.txt").read_text().splitlines()
    (folder / "requirements.txt").write_text("\n".join(l for l in lines if not l.startswith("spaces")) + "\n")
    (folder / "README.md").write_text(README, encoding="utf-8")
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("space_id", help="for example jawadmallat/student-admin-assistant")
    parser.add_argument("--dry-run", action="store_true", help="build and list the folder, do not upload")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for name in build(tmp):
            print(f"{(Path(tmp) / name).stat().st_size:>10,}  {name}")
        if args.dry_run:
            return
        from huggingface_hub import HfApi
        info = HfApi().upload_folder(folder_path=tmp, repo_id=args.space_id, repo_type="space",
                                     delete_patterns=["app/**", "rag/**", "classifier/**", "data/**"],
                                     commit_message="Update app from GitHub")
        print("Uploaded:", info.commit_url)


if __name__ == "__main__":
    main()
