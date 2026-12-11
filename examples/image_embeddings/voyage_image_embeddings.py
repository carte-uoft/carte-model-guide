#!/usr/bin/env python3
"""Hosted image-text embeddings with Voyage Multimodal 3.5 (Frontier API), served by MongoDB Atlas.

The first 150B pixels (~230k figures at 1024 px) are free. Without a card on
file the API is capped at 3 requests/min; adding one lifts it to 2,000/min.

Install:
    pip install numpy

Run:
    export VOYAGE_API_KEY=...
    python examples/image_embeddings/voyage_image_embeddings.py
"""
import base64
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

MODEL_ID = "voyage-multimodal-3.5"  # $0.60 / 1B pixels after the free tier; no Batch API
URL = "https://ai.mongodb.com/v1/multimodalembeddings"
API_KEY = os.environ["VOYAGE_API_KEY"]


def _embed(inputs: list[list[dict]], input_type: str) -> np.ndarray:
    """Each input is a list of content parts; input_type is "document" or "query"."""
    payload = {"model": MODEL_ID, "inputs": [{"content": c} for c in inputs], "input_type": input_type}
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = sorted(json.loads(resp.read())["data"], key=lambda d: d["index"])
    arr = np.asarray([d["embedding"] for d in data], dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


images = [
    "public/examples/captioning/cap01_battery_chart.png",
    "public/examples/captioning/cap02_hpc_pipeline.png",
]
parts = []
for path in images:
    mime = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    parts.append([{"type": "image_base64", "image_base64": f"data:{mime};base64,{b64}"}])
img_vecs = _embed(parts, "document")

query = "Which chart shows electric bus battery capacity retention?"
q_vec = _embed([[{"type": "text", "text": query}]], "query")[0]
scores = img_vecs @ q_vec
for path, score in sorted(zip(images, scores), key=lambda x: -x[1]):
    print(f"  {score:.3f}  {Path(path).name}")
