#!/usr/bin/env python3
"""Batch text embeddings via Voyage 4 Lite (Budget API), served by MongoDB Atlas.

The first 200M tokens per model are free. Without a card on file the API is
capped at 3 requests/min; adding one lifts it to 2,000/min (free tokens are
still used first).

Install:
    pip install numpy

Run:
    export VOYAGE_API_KEY=...
    python examples/embeddings/voyage_embeddings.py
"""
import json
import os
import urllib.request

import numpy as np

MODEL_ID = "voyage-4-lite"  # $0.02 / 1M tokens after the free 200M; no Batch API
URL = "https://ai.mongodb.com/v1/embeddings"
API_KEY = os.environ["VOYAGE_API_KEY"]

passages = [
    "Preconditioning electric bus battery packs to 8 C prevented lithium plating in winter.",
    "Single-cell RNA sequencing mapped T-cell exhaustion states across 42 melanoma biopsies.",
    "Structured JSON decoding with constrained grammars eliminates schema parse errors.",
]
query = "How does thermal preconditioning affect winter EV battery degradation?"


def embed_batch(texts: list[str], input_type: str, batch_size: int = 128) -> np.ndarray:
    """input_type is "document" for passages and "query" for search queries."""
    vecs = []
    for i in range(0, len(texts), batch_size):
        payload = {"model": MODEL_ID, "input": texts[i : i + batch_size], "input_type": input_type}
        req = urllib.request.Request(
            URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = sorted(json.loads(resp.read())["data"], key=lambda d: d["index"])
        vecs.extend(d["embedding"] for d in data)
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


doc_vecs = embed_batch(passages, "document")
q_vec = embed_batch([query], "query")
scores = (q_vec @ doc_vecs.T)[0]
best = int(np.argmax(scores))
print(f"Top match ({scores[best]:.3f}): {passages[best]}")
