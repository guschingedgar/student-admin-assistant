"""Translate every passage of rag/index/chunks.jsonl into English once (Helsinki-NLP opus-mt-fr-en) and store it
as "text_en" (English headings + English body), plus English embeddings in rag/index/vectors_en.npy.
The French text, the French vectors and the chunk ids do not change. Run once on a GPU.
Usage (repo root): python rag/v3/translate_passages.py
"""
import json, os, re, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "rag"))
from pipeline import MarianTranslator, MARIAN_FR_EN, Embedder, RAGConfig

path = os.path.join(ROOT, "rag", "index", "chunks.jsonl")
chunks = [json.loads(l) for l in open(path, encoding="utf-8")]
assert all("path_en" in c for c in chunks), "run add_english_paths.py first"
# one sentence per line, so every piece stays short for the translator
pieces = sorted({s.strip() for c in chunks for line in c["body"].split("\n")
                 for s in re.split(r"(?<=[.!?;:])\s+", line) if s.strip()})
mt = MarianTranslator(MARIAN_FR_EN)
en, t0 = {}, time.time()
for i in range(0, len(pieces), 64):
    batch = pieces[i:i + 64]
    en.update(zip(batch, mt("\n".join(batch)).split("\n")))
    if i % 1280 == 0:
        print(i, "/", len(pieces), round(time.time() - t0), "s", flush=True)
for c in chunks:
    body_en = "\n".join(" ".join(en.get(s.strip(), s.strip()) for s in re.split(r"(?<=[.!?;:])\s+", line) if s.strip())
                        for line in c["body"].split("\n"))
    c["text_en"] = c["path_en"] + "\n" + body_en
with open(path, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
cfg = RAGConfig.from_json(os.path.join(ROOT, "rag", "config.json"))
vec = Embedder(cfg.embedder).encode_passages([c["text_en"] for c in chunks])
np.save(os.path.join(ROOT, "rag", "index", "vectors_en.npy"), vec)
print("DONE", len(pieces), "sentences;", chunks[100]["text_en"][:200])
