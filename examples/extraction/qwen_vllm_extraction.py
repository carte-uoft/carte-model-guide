#!/usr/bin/env python3
"""Constrained JSON extraction on NVIDIA GPUs with Qwen + vLLM.

Install:
    pip install vllm

Run (Gaming PC, 12 GB VRAM):
    python examples/extraction/qwen_vllm_extraction.py --model Qwen/Qwen3.5-4B --enforce-eager --max-model-len 4096

Run (ML Workstation, 48 GB VRAM):
    python examples/extraction/qwen_vllm_extraction.py --model Qwen/Qwen3.8-27B-FP8 --kv-cache-dtype fp8
"""
import argparse
import json
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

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

ABSTRACTS = [
    "We analyzed 118 cold-climate electric transit buses across four Canadian agencies "
    "using electrochemical plating models. Thermal preconditioning to 8 C extended "
    "projected pack life from 6.4 to 9.1 years. Limitations include reliance on telemetry.",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--enforce-eager", action="store_true")
    args = p.parse_args()

    # Disable unused multimodal encoders on text-only jobs to free VRAM for KV cache.
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        kv_cache_dtype=args.kv_cache_dtype,
        enforce_eager=args.enforce_eager,
        limit_mm_per_prompt={"image": 0, "video": 0},
        max_num_seqs=64,  # needed for Qwen3.8 27B on a 48 GB card
    )

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=512,
        structured_outputs=StructuredOutputsParams(json=SCHEMA),
    )
    messages = [[{"role": "user", "content": f"Extract the requested fields:\n\n{a}"}] for a in ABSTRACTS]
    outs = llm.chat(messages=messages, sampling_params=sampling, chat_template_kwargs={"enable_thinking": False})

    for out in outs:
        print(json.dumps(json.loads(out.outputs[0].text), indent=2))


if __name__ == "__main__":
    main()
