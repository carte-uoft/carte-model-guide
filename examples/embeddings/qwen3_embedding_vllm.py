#!/usr/bin/env python3
"""Batch text embeddings on NVIDIA GPUs with Qwen3-Embedding + vLLM.

Install:
    pip install vllm numpy

Run (Gaming PC, 12 GB VRAM):
    python examples/embeddings/qwen3_embedding_vllm.py --model Qwen/Qwen3-Embedding-4B --enforce-eager

Run (ML Workstation, 48 GB VRAM):
    python examples/embeddings/qwen3_embedding_vllm.py --model Qwen/Qwen3-Embedding-8B
"""
import argparse
import numpy as np
from vllm import LLM

QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query: "
)

passages = [
    "Preconditioning electric bus battery packs to 8 C prevented lithium plating in winter.",
    "Single-cell RNA sequencing mapped T-cell exhaustion states across 42 melanoma biopsies.",
    "Structured JSON decoding with constrained grammars eliminates schema parse errors.",
]
queries = [
    "How does thermal preconditioning affect winter EV battery degradation?",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--enforce-eager", action="store_true", help="Required on 12 GB GPUs")
    args = p.parse_args()

    # vLLM >= 0.34 uses runner="pooling" (replaces the removed task="embed" flag).
    llm = LLM(
        model=args.model,
        runner="pooling",
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        enforce_eager=args.enforce_eager,
    )

    doc_out = llm.embed(passages)
    query_out = llm.embed([QUERY_PREFIX + q for q in queries])

    doc_vecs = np.array([o.outputs.embedding for o in doc_out], dtype=np.float32)
    query_vecs = np.array([o.outputs.embedding for o in query_out], dtype=np.float32)
    doc_vecs /= np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    query_vecs /= np.linalg.norm(query_vecs, axis=1, keepdims=True)

    scores = query_vecs @ doc_vecs.T
    best = int(np.argmax(scores[0]))
    print(f"Top match ({scores[0, best]:.3f}): {passages[best]}")


if __name__ == "__main__":
    main()
