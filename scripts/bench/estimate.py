#!/usr/bin/env python3
"""Reference-job runtime and API cost estimator for the Carte Model Guide.

Reference workloads (from data/tasks.yaml):
  - embeddings:    100,000 passages (500 tokens each = 50M tokens)
  - extraction:     10,000 abstracts (500 in / 200 out)
  - summarization:   1,000 reports (10,000 in / 500 out)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

REFERENCE_JOBS = {
    "embeddings": {
        "label": "100k passages (500 tokens each)",
        "items": 100_000,
        "input_tokens": 500,
        "output_tokens": 0,
    },
    "extraction": {
        "label": "10k abstracts (500 in / 200 out)",
        "items": 10_000,
        "input_tokens": 500,
        "output_tokens": 200,
    },
    "summarization": {
        "label": "1k reports (10k in / 500 out)",
        "items": 1_000,
        "input_tokens": 10_000,
        "output_tokens": 500,
    },
}


@dataclass
class JobEstimate:
    task: str
    reference_label: str
    estimated_seconds: float | None
    runtime_human: str | None
    api_cost_usd: float | None
    cost_human: str | None


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"~{max(1, round(seconds))} sec"
    minutes = seconds / 60.0
    if minutes < 90:
        return f"~{round(minutes)} min"
    hours = minutes / 60.0
    if hours < 48:
        return f"~{hours:.1f} hr"
    return f"~{hours / 24.0:.1f} days"


def format_usd(amount: float) -> str:
    if amount < 0.01:
        return "<$0.01"
    if amount < 10:
        return f"~${amount:.2f}"
    return f"~${round(amount)}"


def estimate_reference_job(
    task: str,
    *,
    observed_input_tokens: int = 0,
    observed_output_tokens: int = 0,
    observed_reasoning_tokens: int = 0,
    observed_items: int = 0,
    elapsed_seconds: float = 0.0,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
    system_prompt_tokens: int = 0,
) -> JobEstimate:
    if task not in REFERENCE_JOBS:
        raise ValueError(f"Unknown task: {task}")

    ref = REFERENCE_JOBS[task]
    ref_items = ref["items"]
    ref_in = ref["input_tokens"] + system_prompt_tokens
    ref_out = ref["output_tokens"]

    # Scale output tokens if the model produced extra reasoning tokens during smoke test.
    reasoning_multiplier = 1.0
    if observed_output_tokens > 0 and observed_reasoning_tokens > 0:
        reasoning_multiplier = 1.0 + (observed_reasoning_tokens / observed_output_tokens)
    effective_ref_out = ref_out * reasoning_multiplier

    est_seconds: float | None = None
    if elapsed_seconds > 0 and observed_items > 0:
        if task == "embeddings":
            obs_tokens = observed_input_tokens or (observed_items * ref["input_tokens"])
            tok_per_sec = obs_tokens / elapsed_seconds
            est_seconds = (ref_items * ref["input_tokens"]) / max(tok_per_sec, 1e-6)
        else:
            obs_total_tok = observed_input_tokens + observed_output_tokens + observed_reasoning_tokens
            if obs_total_tok > 0:
                total_tok_per_sec = obs_total_tok / elapsed_seconds
                ref_total_tok = ref_items * (ref_in + effective_ref_out)
                est_seconds = ref_total_tok / max(total_tok_per_sec, 1e-6)
            else:
                est_seconds = (elapsed_seconds / observed_items) * ref_items

    api_cost: float | None = None
    if input_price_per_1m is not None:
        out_price = output_price_per_1m if output_price_per_1m is not None else 0.0
        total_in_m = (ref_items * ref_in) / 1_000_000.0
        total_out_m = (ref_items * effective_ref_out) / 1_000_000.0
        api_cost = (total_in_m * input_price_per_1m) + (total_out_m * out_price)

    return JobEstimate(
        task=task,
        reference_label=ref["label"],
        estimated_seconds=round(est_seconds, 1) if est_seconds is not None else None,
        runtime_human=format_duration(est_seconds) if est_seconds is not None else None,
        api_cost_usd=round(api_cost, 4) if api_cost is not None else None,
        cost_human=format_usd(api_cost) if api_cost is not None else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate Carte reference-job runtime and API cost.")
    parser.add_argument("--task", required=True, choices=sorted(REFERENCE_JOBS))
    parser.add_argument("--observed-items", type=int, default=0)
    parser.add_argument("--observed-input-tokens", type=int, default=0)
    parser.add_argument("--observed-output-tokens", type=int, default=0)
    parser.add_argument("--observed-reasoning-tokens", type=int, default=0)
    parser.add_argument("--elapsed-seconds", type=float, default=0.0)
    parser.add_argument("--input-price-per-1m", type=float, default=None)
    parser.add_argument("--output-price-per-1m", type=float, default=None)
    parser.add_argument("--system-prompt-tokens", type=int, default=0)
    args = parser.parse_args()

    est = estimate_reference_job(
        args.task,
        observed_input_tokens=args.observed_input_tokens,
        observed_output_tokens=args.observed_output_tokens,
        observed_reasoning_tokens=args.observed_reasoning_tokens,
        observed_items=args.observed_items,
        elapsed_seconds=args.elapsed_seconds,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
        system_prompt_tokens=args.system_prompt_tokens,
    )
    print(json.dumps(est.__dict__, indent=2))


if __name__ == "__main__":
    main()
