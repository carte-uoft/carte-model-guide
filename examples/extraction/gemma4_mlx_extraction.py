#!/usr/bin/env python3
"""Structured JSON extraction on MacBook Pro with Gemma 4 26B-A4B (MLX).

Install:
    pip install mlx-lm

Run:
    python examples/extraction/gemma4_mlx_extraction.py
"""
import json
from mlx_lm import generate, load

MODEL_ID = "mlx-community/gemma-4-26B-A4B-it-qat-mxfp4"

ABSTRACT = (
    "We analyzed 118 cold-climate electric transit buses across four Canadian agencies "
    "using electrochemical plating models. Thermal preconditioning to 8 C extended "
    "projected pack life from 6.4 to 9.1 years. Study limitations include reliance on "
    "manufacturer telemetry rather than cell teardowns."
)

PROMPT = (
    "Return ONLY valid JSON with keys: domain (string), sample_size (integer or null), "
    "methods (list of strings), key_finding (string), limitations_stated (boolean).\n\n"
    f"Abstract:\n{ABSTRACT}"
)

model, tokenizer = load(MODEL_ID)
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": PROMPT}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
raw = generate(model, tokenizer, prompt=prompt, max_tokens=512, verbose=False).strip()
if raw.startswith("```"):
    raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

print(json.dumps(json.loads(raw), indent=2))
