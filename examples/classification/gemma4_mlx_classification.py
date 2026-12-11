#!/usr/bin/env python3
"""Fixed-label text classification on MacBook Pro with Gemma 4 26B-A4B (MLX).

Install:
    pip install mlx-lm

Run:
    python examples/classification/gemma4_mlx_classification.py
"""
import json
from mlx_lm import generate, load

MODEL_ID = "mlx-community/gemma-4-26B-A4B-it-qat-mxfp4"
LABELS = [
    "bioinformatics", "neuroscience", "immunology", "cancer biology", "genetics",
    "microbiology", "ecology", "biophysics", "cell biology", "evolutionary biology",
]

ABSTRACT = (
    "We trained a graph neural network on 14,000 cortical electrophysiology recordings "
    "to decode spike-timing synchrony during working-memory tasks in awake mice."
)

model, tokenizer = load(MODEL_ID)
prompt = tokenizer.apply_chat_template(
    [
        {
            "role": "user",
            "content": (
                f"Classify the abstract into exactly one label from: {', '.join(LABELS)}.\n"
                'Return ONLY JSON: {"label": "<one label>"}.\n\n'
                f"Abstract:\n{ABSTRACT}"
            ),
        }
    ],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
raw = generate(model, tokenizer, prompt=prompt, max_tokens=64, verbose=False).strip()
if raw.startswith("```"):
    raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

print(json.loads(raw))
