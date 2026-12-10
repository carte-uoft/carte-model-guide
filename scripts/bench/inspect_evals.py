#!/usr/bin/env python3
"""Summarize unsaturated BEIR SciFact and ExtractBench-Text-16 evaluation outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    res_dir = Path("results")
    scifact_files = sorted(res_dir.glob("scifact_*.json"))
    eb_files = sorted(res_dir.glob("eb16_*.jsonl"))

    if scifact_files:
        print("## BEIR SciFact Retrieval (300 queries x 5,183 abstracts)\n")
        print("| File | Tier | Model | nDCG@10 | Recall@10 | MRR@10 | Top-1 | Speed | Dim |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        rows = []
        for f in scifact_files:
            d = json.loads(f.read_text("utf-8"))
            m = d["metrics"]
            rows.append((m["ndcg@10"], f.name, d, m))
        for _, name, d, m in sorted(rows, reverse=True):
            print(
                f"| `{name}` | {d['tier']} | `{d['model']}` | **{m['ndcg@10']:.4f}** | "
                f"{m['recall@10']:.4f} | {m['mrr@10']:.4f} | {m['top1_acc']:.4f} | "
                f"{d['tokens_per_sec']} tok/s | {d['dimensions']}d |"
            )
        print()

    if eb_files:
        print("## ExtractBench-Text-16 (16 real nested-schema docs: 8 short + 8 medium)\n")
        print("| File | Tier | Model | Micro F1 | Macro F1 | Short F1 | Med F1 | Null Acc | JSON | Out+Reason tok |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        rows = []
        for f in eb_files:
            lines = [json.loads(l) for l in f.read_text("utf-8").splitlines() if l.strip()]
            s = next((r for r in reversed(lines) if r.get("__type__") == "summary"), None)
            if not s:
                rows.append((-1.0, f.name, None))
                continue
            rows.append((s["overall"]["micro_f1"], f.name, s))
        for _, name, s in sorted(rows, key=lambda x: x[0], reverse=True):
            if not s:
                print(f"| `{name}` | (no summary — running or failed) | | | | | | | | |")
                continue
            ov, sh, md = s["overall"], s["short"], s["medium"]
            tok_str = f"{s['output_tokens']}+{s['reasoning_tokens']}"
            print(
                f"| `{name}` | {s['tier']} | `{s['model']}` | **{ov['micro_f1']:.1f}%** | "
                f"{ov['macro_f1']:.1f}% | {sh['micro_f1']:.1f}% | {md['micro_f1']:.1f}% | "
                f"{ov['null_acc']:.1f}% | {s['valid_json']} | {tok_str} |"
            )


if __name__ == "__main__":
    main()
