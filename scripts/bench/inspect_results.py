#!/usr/bin/env python3
"""Summarize smoke-test JSONL files and inspect extraction sanity-check diffs."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(paths: list[str]) -> None:
    files = [Path(p) for p in paths] if paths else sorted(Path("results").glob("*.jsonl"))
    if not files:
        print("No result files found.")
        return

    print("| File | Task | Tier | Model | Quality | Speed | Load | VRAM | Ref job |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    diffs: list[str] = []

    for f in files:
        rows = [json.loads(line) for line in f.read_text("utf-8").splitlines() if line.strip()]
        summary = next((r for r in reversed(rows) if r.get("__type__") == "summary"), None)
        if not summary:
            print(f"| `{f.name}` | (no summary — failed or running) | | | | | | | |")
            continue

        task = summary["task"]
        if task == "embeddings":
            qual = f"top1 {summary['retrieval_top1_hits']} ({summary['dimensions']}d)"
            speed = f"{summary['tokens_per_sec']} tok/s"
        elif task == "extraction":
            qual = f"schema {summary['valid_schema']}, sanity {summary['sanity_checks']}"
            speed = f"{summary['output_tokens_per_sec']} out tok/s"
        else:
            qual = f"{summary['items_run']} docs"
            speed = f"{summary['output_tokens_per_sec']} out tok/s"

        mem = summary.get("memory", {})
        if "nvidia_smi_used_gb" in mem:
            vram = f"{mem['nvidia_smi_used_gb']}/{mem['nvidia_smi_total_gb']} GB"
        elif "mlx_peak_gb" in mem:
            vram = f"MLX {mem['mlx_peak_gb']} GB"
        elif "mps_allocated_gb" in mem:
            vram = f"MPS {mem['mps_allocated_gb']} GB (RSS {mem.get('process_max_rss_gb', '?')} GB)"
        else:
            vram = f"RSS {mem.get('process_max_rss_gb', '?')} GB"
        ref = summary.get("reference_job", {})
        ref_str = ref.get("cost_human") or ref.get("runtime_human") or "—"
        print(f"| `{f.name}` | {task} | {summary['tier']} | `{summary['model']}` | {qual} | {speed} | {summary['load_seconds']}s | {vram} | {ref_str} |")

        if task == "extraction":
            file_diffs = []
            for r in rows:
                if r.get("__type__") == "item":
                    bad = {k: r["output"].get(k) if isinstance(r.get("output"), dict) else r.get("parse_error") for k, v in r.get("sanity_checks", {}).items() if not v}
                    if bad or r.get("schema_errors") or r.get("parse_error"):
                        file_diffs.append(f"  - {r['id']}: bad={bad} schema_err={r.get('schema_errors')} ({r.get('notes')})")
            if file_diffs:
                diffs.append(f"\nDiffs in {f.name}:\n" + "\n".join(file_diffs))

    if diffs:
        print("\n".join(diffs))


if __name__ == "__main__":
    main(sys.argv[1:])
