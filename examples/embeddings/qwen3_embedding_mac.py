#!/usr/bin/env python3
"""Text embeddings on MacBook Pro with Qwen3-Embedding-4B (MPS).

Install:
    pip install sentence-transformers torch

Run:
    python examples/embeddings/qwen3_embedding_mac.py
"""
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_ID = "Qwen/Qwen3-Embedding-4B"

passages = [
    "Preconditioning electric bus battery packs to 8 C prevented lithium plating in winter.",
    "Single-cell RNA sequencing mapped T-cell exhaustion states across 42 melanoma biopsies.",
    "Structured JSON decoding with constrained grammars eliminates schema parse errors.",
]
queries = [
    "How does thermal preconditioning affect winter EV battery degradation?",
]

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer(
    MODEL_ID,
    device=device,
    model_kwargs={"torch_dtype": torch.bfloat16},
)

# Pass prompt_name="query" for queries ONLY — leave documents unprefixed.
doc_vecs = model.encode(passages, batch_size=8, normalize_embeddings=True)
query_vecs = model.encode(queries, prompt_name="query", batch_size=8, normalize_embeddings=True)

scores = query_vecs @ doc_vecs.T
for qi, q in enumerate(queries):
    best = int(np.argmax(scores[qi]))
    print(f"Query: {q}")
    print(f"Top match ({scores[qi, best]:.3f}): {passages[best]}")
