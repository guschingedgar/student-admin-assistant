"""Runs Adem's classifier in its own process: one JSON question per line in, one JSON result per line out.

On a ZeroGPU Space, running the classifier in the app's main process stops every later GPU task from
starting ("No CUDA GPUs are available", seen on 5 Dec 2026), so app.py starts this script instead.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
out, sys.stdout = sys.stdout, sys.stderr  # Library messages go to stderr; stdout carries only results.
from classifier.inference import classify  # noqa: E402

for line in sys.stdin:
    out.write(json.dumps(classify(json.loads(line))) + "\n")
    out.flush()
