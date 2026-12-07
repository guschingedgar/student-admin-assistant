"""Add "path_en" (the passage's guide title and section headings, translated into English) to every chunk of
rag/index/chunks.jsonl. Run once (GPU or CPU, Helsinki-NLP opus-mt-fr-en); the index vectors do not change.
Each distinct heading is translated once, then the path is rebuilt with " > ".
Usage (repo root): python rag/v3/add_english_paths.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag"))
from pipeline import MarianTranslator, MARIAN_FR_EN

path = os.path.join(ROOT, "rag", "index", "chunks.jsonl")
chunks = [json.loads(l) for l in open(path, encoding="utf-8")]
parts = sorted({p.strip() for c in chunks for p in c["path"].split(" > ") if p.strip()})
mt = MarianTranslator(MARIAN_FR_EN)
en = {}
for i in range(0, len(parts), 32):
    batch = parts[i:i + 32]
    out = mt("\n".join(batch)).split("\n")
    en.update(zip(batch, out))
    print(i + len(batch), "/", len(parts), flush=True)
for c in chunks:
    c["path_en"] = " > ".join(en.get(p.strip(), p.strip()) for p in c["path"].split(" > "))
with open(path, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print("DONE", len(parts), "headings;", chunks[0]["path_en"])
