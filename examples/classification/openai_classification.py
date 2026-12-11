#!/usr/bin/env python3
"""Strict enum classification via OpenAI API (Budget: gpt-6-luna, Frontier: gpt-6.2-sol).

Install:
    pip install openai

Run (Budget API):
    export OPENAI_API_KEY=...
    python examples/classification/openai_classification.py --model gpt-6-luna

Run (Frontier API):
    python examples/classification/openai_classification.py --model gpt-6.2-sol
"""
import argparse
import json
from openai import OpenAI

LABELS = [
    "bioinformatics", "neuroscience", "immunology", "cancer biology", "genetics",
    "microbiology", "ecology", "biophysics", "cell biology", "evolutionary biology",
]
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
    p.add_argument("--model", default="gpt-6-luna")
    args = p.parse_args()

    client = OpenAI()
    # Keep max_completion_tokens >= 256 so reasoning tokens on gpt-6-luna do not truncate output.
    resp = client.chat.completions.create(
        model=args.model,
        max_completion_tokens=256,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "discipline_label", "strict": True, "schema": SCHEMA},
        },
        messages=[
            {"role": "system", "content": f"Pick exactly one label from: {', '.join(LABELS)}."},
            {"role": "user", "content": ABSTRACT},
        ],
    )
    print(json.loads(resp.choices[0].message.content))


if __name__ == "__main__":
    main()
