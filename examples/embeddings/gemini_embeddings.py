#!/usr/bin/env python3
"""Text embeddings via Google Gemini Embedding 2 (Frontier API).

Install:
    pip install numpy

Run:
    export GEMINI_API_KEY=...
    python examples/embeddings/gemini_embeddings.py
"""
import json
import os
import urllib.request
import numpy as np

MODEL_ID = "gemini-embedding-2"
API_KEY = os.environ["GEMINI_API_KEY"]
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_ID}:embedContent"


def embed(text: str, task_type: str, output_dim: int = 768) -> np.ndarray:
    payload = {
        "model": f"models/{MODEL_ID}",
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,  # RETRIEVAL_DOCUMENT for corpus, RETRIEVAL_QUERY for queries
        "outputDimensionality": output_dim,  # Matryoshka: 768, 1536, or 3072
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


passages = [
    "Preconditioning electric bus battery packs to 8 C prevented lithium plating in winter.",
    "Single-cell RNA sequencing mapped T-cell exhaustion states across 42 melanoma biopsies.",
]
query = "How does thermal preconditioning affect winter EV battery degradation?"

doc_vecs = np.stack([embed(p, "RETRIEVAL_DOCUMENT") for p in passages])
q_vec = embed(query, "RETRIEVAL_QUERY")
scores = doc_vecs @ q_vec
best = int(np.argmax(scores))
print(f"Top match ({scores[best]:.3f}): {passages[best]}")
