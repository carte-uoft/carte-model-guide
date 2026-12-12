#!/usr/bin/env python3
"""Batch text embeddings on NVIDIA GPUs with Nemotron 3.5 Embed 8B + vLLM.

Install:
    pip install vllm transformers numpy

Run (ML Workstation, 48 GB VRAM):
    python examples/embeddings/nemotron_embedding_vllm.py

Nemotron puts the retrieval role in the chat template's system turn:
"query:" for questions, "passage:" for documents.
"""

import argparse

import numpy as np
from transformers import AutoProcessor
from vllm import LLM
from vllm.config import PoolerConfig

passages = [
    "Preconditioning electric bus battery packs to 8 C prevented lithium plating in winter.",
    "Single-cell RNA sequencing mapped T-cell exhaustion states across 42 melanoma biopsies.",
    "Structured JSON decoding with constrained grammars eliminates schema parse errors.",
]
queries = [
    "How does thermal preconditioning affect winter EV battery degradation?",
]


def prompts(
    processor: AutoProcessor, prefix: str, texts: list[str]
) -> list[dict[str, str]]:
    return [
        {
            "prompt": processor.apply_chat_template(
                [
                    {"role": "system", "content": prefix},
                    {"role": "user", "content": [{"type": "text", "text": t}]},
                ],
                tokenize=False,
            )
        }
        for t in texts
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nvidia/Nemotron-3.5-Embed-8B-BF16")
    args = p.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        pooler_config=PoolerConfig(
            pooling_type="MEAN", use_activation=True
        ),  # mean-pool + L2-normalize
    )

    # The chat template already adds the special tokens.
    no_special = {"tokenization_kwargs": {"add_special_tokens": False}}
    doc_out = llm.embed(prompts(processor, "passage:", passages), **no_special)
    query_out = llm.embed(prompts(processor, "query:", queries), **no_special)

    doc_vecs = np.array([o.outputs.embedding for o in doc_out], dtype=np.float32)
    query_vecs = np.array([o.outputs.embedding for o in query_out], dtype=np.float32)

    scores = query_vecs @ doc_vecs.T
    best = int(np.argmax(scores[0]))
    print(f"Top match ({scores[0, best]:.3f}): {passages[best]}")


if __name__ == "__main__":
    main()
