#!/usr/bin/env python3
"""Constrained enum classification on NVIDIA GPUs with Qwen + vLLM.

Install:
    pip install vllm

Run (Gaming PC, 12 GB VRAM):
    python examples/classification/qwen_vllm_classification.py --model Qwen/Qwen3.5-4B --enforce-eager

Run (ML Workstation, 48 GB VRAM):
    python examples/classification/qwen_vllm_classification.py --model Qwen/Qwen3.8-27B-FP8 --kv-cache-dtype fp8
"""
import argparse
import json
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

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

ABSTRACTS = [
    "We trained a graph neural network on 14,000 cortical electrophysiology recordings "
    "to decode spike-timing synchrony during working-memory tasks in awake mice.",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--enforce-eager", action="store_true")
    args = p.parse_args()

    llm = LLM(
        model=args.model,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        kv_cache_dtype=args.kv_cache_dtype,
        enforce_eager=args.enforce_eager,
        limit_mm_per_prompt={"image": 0, "video": 0},
        max_num_seqs=64,  # needed for Qwen3.8 27B on a 48 GB card
    )

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        structured_outputs=StructuredOutputsParams(json=SCHEMA),
    )
    sys_prompt = f"Classify each abstract into exactly one label from: {', '.join(LABELS)}."
    messages = [
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": a}]
        for a in ABSTRACTS
    ]
    outs = llm.chat(messages=messages, sampling_params=sampling, chat_template_kwargs={"enable_thinking": False})

    for out in outs:
        print(json.loads(out.outputs[0].text))


if __name__ == "__main__":
    main()
