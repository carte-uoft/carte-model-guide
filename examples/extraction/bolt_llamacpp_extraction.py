#!/usr/bin/env python3
"""Strict JSON schema extraction with Nemotron 3.5 Bolt E4B (4-bit GGUF) on a 12 GB GPU via llama.cpp.

1. Download the model (6.2 GB):
    pip install huggingface_hub openai
    hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf --local-dir bolt-models

2. Start llama.cpp's server (NVIDIA's documented command; any recent llama-server build also works):
    docker run --rm --gpus all -p 8000:8000 -v "$PWD/bolt-models:/models:ro" \
      ghcr.io/ggml-org/llama.cpp:server-cuda13-b11459 \
      -m /models/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf --alias nemotron-bolt \
      --host 0.0.0.0 --port 8000 -c 32768 -ngl 999 --jinja

3. Run (Gaming PC, 12 GB VRAM):
    python examples/extraction/bolt_llamacpp_extraction.py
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
    "required": [
        "domain",
        "sample_size",
        "methods",
        "key_finding",
        "limitations_stated",
    ],
    "additionalProperties": False,
}

ABSTRACT = (
    "We analyzed 118 cold-climate electric transit buses across four Canadian agencies "
    "using electrochemical plating models. Thermal preconditioning to 8 C extended "
    "projected pack life from 6.4 to 9.1 years. Limitations include reliance on telemetry."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="nemotron-bolt", help="The server's --alias")
    args = p.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="not-needed")
    resp = client.chat.completions.create(
        model=args.model,
        max_tokens=1024,
        temperature=0,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "abstract_extraction",
                "strict": True,
                "schema": SCHEMA,
            },
        },
        messages=[
            {
                "role": "system",
                "content": "Extract structured study metadata strictly from the text.",
            },
            {"role": "user", "content": ABSTRACT},
        ],
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False}
        },  # answer directly, no reasoning
    )
    print(json.dumps(json.loads(resp.choices[0].message.content), indent=2))


if __name__ == "__main__":
    main()
