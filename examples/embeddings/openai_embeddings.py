#!/usr/bin/env python3
"""Batch text embeddings via OpenAI text-embedding-3-small (Budget API).

Install:
    pip install openai numpy

Run:
    export OPENAI_API_KEY=...
    python examples/embeddings/openai_embeddings.py
"""
import numpy as np
from openai import OpenAI

MODEL_ID = "text-embedding-3-small"  # $0.02 / 1M tokens ($0.01 via Batch API)

passages = [
    "Preconditioning electric bus battery packs to 8 C prevented lithium plating in winter.",
    "Single-cell RNA sequencing mapped T-cell exhaustion states across 42 melanoma biopsies.",
    "Structured JSON decoding with constrained grammars eliminates schema parse errors.",
]
query = "How does thermal preconditioning affect winter EV battery degradation?"

client = OpenAI()


def embed_batch(texts: list[str], batch_size: int = 128) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), batch_size):
        resp = client.embeddings.create(model=MODEL_ID, input=texts[i : i + batch_size])
        vecs.extend(item.embedding for item in resp.data)
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


doc_vecs = embed_batch(passages)
q_vec = embed_batch([query])
scores = (q_vec @ doc_vecs.T)[0]
best = int(np.argmax(scores))
print(f"Top match ({scores[best]:.3f}): {passages[best]}")
