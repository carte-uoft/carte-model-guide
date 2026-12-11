#!/usr/bin/env python3
"""Strict JSON schema extraction via OpenAI API (Budget: gpt-6-luna, Frontier: gpt-6.2-sol).

Install:
    pip install openai

Run (Budget API):
    export OPENAI_API_KEY=...
    python examples/extraction/openai_extraction.py --model gpt-6-luna --service-tier flex

Run (Frontier API — note: gpt-6.2-sol does not support service_tier=flex):
    python examples/extraction/openai_extraction.py --model gpt-6.2-sol
"""
import argparse
import json
from openai import OpenAI

SCHEMA = {
    "type": "object",
    "properties": {
        "domain": {"type": "string"},
        "sample_size": {"type": ["integer", "null"]},
        "methods": {"type": "array", "items": {"type": "string"}},
        "key_finding": {"type": "string"},
        "limitations_stated": {"type": "boolean"},
    },
    "required": ["domain", "sample_size", "methods", "key_finding", "limitations_stated"],
    "additionalProperties": False,
}

ABSTRACT = (
    "We analyzed 118 cold-climate electric transit buses across four Canadian agencies "
    "using electrochemical plating models. Thermal preconditioning to 8 C extended "
    "projected pack life from 6.4 to 9.1 years. Limitations include reliance on telemetry."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--service-tier", default=None, help="Use 'flex' on gpt-6-luna for 50% off")
    args = p.parse_args()

    client = OpenAI()
    kwargs = dict(
        model=args.model,
        max_completion_tokens=1024,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "abstract_extraction", "strict": True, "schema": SCHEMA},
        },
        messages=[
            {"role": "system", "content": "Extract structured study metadata strictly from the text."},
            {"role": "user", "content": ABSTRACT},
        ],
    )
    if args.service_tier:
        kwargs["service_tier"] = args.service_tier

    resp = client.chat.completions.create(**kwargs)
    print(json.dumps(json.loads(resp.choices[0].message.content), indent=2))


if __name__ == "__main__":
    main()
