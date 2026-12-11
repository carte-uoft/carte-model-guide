#!/usr/bin/env python3
"""Hosted image-text embeddings with Google Gemini Embedding 2 (Budget & Frontier API).

Install:
    pip install numpy

Run:
    export GEMINI_API_KEY=...
    python examples/image_embeddings/gemini_image_embeddings.py
"""
import base64
import json
import os
import urllib.request
from pathlib import Path
import numpy as np

MODEL_ID = "gemini-embedding-2"  # $0.00012 / image ($0.00006 via Batch API)
API_KEY = os.environ["GEMINI_API_KEY"]
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_ID}:embedContent"


def _embed(parts: list[dict], task_type: str, output_dim: int = 768) -> np.ndarray:
    payload = {
        "model": f"models/{MODEL_ID}",
        "content": {"parts": parts},
        "taskType": task_type,
        "outputDimensionality": output_dim,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": API_KEY},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        vec = np.asarray(json.loads(resp.read())["embedding"]["values"], dtype=np.float32)
    return vec / np.linalg.norm(vec)


images = [
    "public/examples/captioning/cap01_battery_chart.png",
    "public/examples/captioning/cap02_hpc_pipeline.png",
]
img_vecs = []
for path in images:
    mime = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    img_vecs.append(_embed([{"inline_data": {"mime_type": mime, "data": b64}}], "RETRIEVAL_DOCUMENT"))

q_vec = _embed([{"text": "Which chart shows electric bus battery capacity retention?"}], "RETRIEVAL_QUERY")
scores = np.stack(img_vecs) @ q_vec
for path, score in sorted(zip(images, scores), key=lambda x: -x[1]):
    print(f"  {score:.3f}  {Path(path).name}")
