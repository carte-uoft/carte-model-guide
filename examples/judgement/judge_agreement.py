#!/usr/bin/env python3
"""Check how often an LLM judge agrees with your own labels before trusting it.

Label ~100 items yourself in a CSV with columns `text,label`, then run the judge on
them. The script prints the % of items where the judge matches you and Cohen's kappa
(agreement beyond chance: 0 = chance, 1 = perfect). Without --csv it runs a tiny demo.

Install:
    pip install openai anthropic

Run (Frontier API, Claude Opus 5.5):
    export ANTHROPIC_API_KEY=...
    python examples/judgement/judge_agreement.py --provider anthropic --model claude-opus-5-5 --csv my_labels.csv

Run (Budget API, GPT-6 Luna):
    export OPENAI_API_KEY=...
    python examples/judgement/judge_agreement.py --model gpt-6-luna --csv my_labels.csv

Run (local: Gemma 4 26B-A4B or Qwen3.5 4B behind `vllm serve` or `mlx_lm.server`):
    python examples/judgement/judge_agreement.py --base-url http://localhost:8000/v1 \\
        --model RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic --csv my_labels.csv
"""

import argparse
import csv
from collections import Counter

DEMO = [  # (text, label): is the reply polite?
    ("Thanks so much for the quick fix, really appreciated!", "polite"),
    ("Read the docs before wasting my time.", "impolite"),
    ("Could you share the dataset when you get a chance?", "polite"),
    ("This is obviously wrong. Did you even test it?", "impolite"),
    ("Happy to help, let me know if anything else comes up.", "polite"),
    ("Whatever. Just merge it.", "impolite"),
]
QUESTION = "Is this reply polite or impolite?"


def ask(args, prompt: str) -> str:
    if args.provider == "anthropic":
        import anthropic

        resp = anthropic.Anthropic().beta.messages.create(
            model=args.model,
            max_tokens=2048,  # Opus 5.5 always thinks a little; leave room before the answer
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # retry on another model if a safety classifier declines
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in resp.content if b.type == "text")
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url) if args.base_url else OpenAI()
    extra = {"max_completion_tokens": 1024}
    if args.base_url:  # local server: switch off Qwen/Gemma thinking
        extra = {
            "max_tokens": 64,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
    elif args.model.startswith("gpt-6-luna") or args.model.startswith("gpt-6.1"):
        extra["reasoning_effort"] = "none"
    resp = client.chat.completions.create(
        model=args.model, messages=[{"role": "user", "content": prompt}], **extra
    )
    return resp.choices[0].message.content or ""


def cohen_kappa(human: list[str], judge: list[str]) -> float:
    n = len(human)
    observed = sum(h == j for h, j in zip(human, judge)) / n
    ch, cj = Counter(human), Counter(judge)
    expected = sum(ch[k] * cj[k] for k in ch) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    p.add_argument("--base-url", default="", help="OpenAI-compatible local server")
    p.add_argument("--csv", help="your labelled items: columns text,label")
    p.add_argument("--question", default=QUESTION, help="what the judge should decide")
    args = p.parse_args()

    if args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            items = [(r["text"], r["label"].strip().lower()) for r in csv.DictReader(f)]
        question = args.question
    else:
        items, question = DEMO, QUESTION
    labels = sorted({label for _, label in items}, key=len, reverse=True)

    human, judge = [], []
    for text, label in items:
        prompt = f"{question}\n\nText: {text}\n\nAnswer with exactly one of: {', '.join(sorted(labels))}."
        answer = ask(args, prompt).strip().lower()
        # longest label first, so "impolite" is not read as "polite"
        picked = next((lab for lab in labels if lab in answer), "(no valid answer)")
        human.append(label)
        judge.append(picked)

    agree = sum(h == j for h, j in zip(human, judge)) / len(items)
    print(
        f"{len(items)} items · agreement {agree:.0%} · Cohen's kappa {cohen_kappa(human, judge):.2f}"
    )
    for (text, label), j in zip(items, judge):
        if j != label:
            print(f"  you: {label:<12} judge: {j:<12} {text[:70]}")


if __name__ == "__main__":
    main()
