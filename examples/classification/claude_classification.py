#!/usr/bin/env python3
"""Strict enum classification via Anthropic API (Budget: claude-haiku-5-5).

Install:
    pip install anthropic

Run (Budget API):
    export ANTHROPIC_API_KEY=...
    python examples/classification/claude_classification.py
"""

import argparse
import json

import anthropic

LABELS = [
    "bioinformatics", "neuroscience", "immunology", "cancer biology", "genetics",
    "microbiology", "ecology", "biophysics", "cell biology", "evolutionary biology",
]  # fmt: skip
SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
    "additionalProperties": False,
}

ABSTRACT = (
    "We trained a graph neural network on 14,000 cortical electrophysiology recordings "
    "to decode spike-timing synchrony during working-memory tasks in awake mice."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="claude-haiku-5-5")
    args = p.parse_args()

    resp = anthropic.Anthropic().messages.create(
        model=args.model,
        max_tokens=256,
        system=f"Pick exactly one label from: {', '.join(LABELS)}.",
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": f"Abstract:\n{ABSTRACT}"}],
    )
    if resp.stop_reason == "refusal":
        raise SystemExit("Request declined by a safety classifier.")
    text = "".join(b.text for b in resp.content if b.type == "text")
    print(json.loads(text))


if __name__ == "__main__":
    main()
