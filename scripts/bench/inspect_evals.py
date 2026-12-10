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


    arxiv_files = sorted(res_dir.glob("arxivqa_*.json"))
    cap_files = sorted(res_dir.glob("cap_*.jsonl"))

    if arxiv_files:
        print("## ViDoRe ArXivQA Image Retrieval (500 queries x 500 scientific figures)\n")
        print("| File | Tier | Model | nDCG@10 | Recall@1 | Recall@5 | Recall@10 | Speed | Dim | 10k est |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        rows = []
        for f in arxiv_files:
            d = json.loads(f.read_text("utf-8"))
            m = d["metrics"]
            rows.append((m["ndcg_at_10"], f.name, d, m))
        for _, name, d, m in sorted(rows, reverse=True):
            est = d["reference_job"].get("cost_human") or d["reference_job"].get("runtime_human")
            print(
                f"| `{name}` | {d['tier']} | `{d['model']}` | **{m['ndcg_at_10']:.4f}** | "
                f"{m['recall_at_1']:.4f} | {m['recall_at_5']:.4f} | {m['recall_at_10']:.4f} | "
                f"{d['images_per_sec']} img/s | {d['embed_dim']}d | {est} |"
            )
        print()

    if cap_files:
        print("## Image Captioning (4 shared research images)\n")
        print("| File | Tier | Model | Img/s | Tok/s | Avg In / Out+Reason | Mem | 10k est |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for f in cap_files:
            lines = [json.loads(l) for l in f.read_text("utf-8").splitlines() if l.strip()]
            s = next((r for r in reversed(lines) if r.get("__type__") == "summary"), None)
            if not s:
                print(f"| `{f.name}` | (no summary) | | | | | | |")
                continue
            mem = s["memory"]
            mem_str = (
                f"{mem['nvidia_smi_used_gb']}/{mem['nvidia_smi_total_gb']} GB"
                if mem.get("nvidia_smi_used_gb")
                else (f"{mem['mlx_peak_gb']} GB MLX" if mem.get("mlx_peak_gb") else "Hosted")
            )
            est = s["reference_job"].get("cost_human") or s["reference_job"].get("runtime_human")
            toks = f"{s['avg_input_tokens']:.0f} / {s['avg_output_tokens']:.0f}+{s['avg_reasoning_tokens']:.0f}r"
            print(
                f"| `{f.name}` | {s['tier']} | `{s['model']}` | {s['images_per_sec']} img/s | "
                f"{s['output_tokens_per_sec']} tok/s | {toks} | {mem_str} | {est} |"
            )
        print()


    clf_files = sorted(res_dir.glob("clf_*.json"))
    ocr_files = sorted(res_dir.glob("ocr_*.json"))

    if clf_files:
        print("## BioRxiv-10 Classification (200 scientific abstracts x 10 disciplines)\n")
        print("| File | Tier | Model | Macro F1 | Acc | Valid | Speed | Mem | 10k est |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        rows = []
        for f in clf_files:
            d = json.loads(f.read_text("utf-8"))
            rows.append((d["metrics"]["macro_f1"], f.name, d))
        for _, name, d in sorted(rows, reverse=True):
            m = d["metrics"]
            mem = d["memory"]
            mem_str = (
                f"{mem['nvidia_smi_used_gb']} GB VRAM"
                if mem.get("nvidia_smi_used_gb")
                else (f"{mem['mlx_peak_gb']} GB MLX" if mem.get("mlx_peak_gb") else (f"{mem['mps_peak_gb']} GB MPS" if mem.get("mps_peak_gb") else "Hosted"))
            )
            est = d["reference_job"].get("cost_human") or d["reference_job"].get("runtime_human")
            print(
                f"| `{name}` | {d['tier']} | `{d['model']}` | **{m['macro_f1']:.1f}%** | "
                f"{m['accuracy']:.1f}% | {m['valid_label_pct']:.0f}% | {d['items_per_sec']} abs/s | {mem_str} | {est} |"
            )
        print()

    if ocr_files:
        print("## olmOCR-Bench-30 Document Parsing (30 pages across 6 categories)\n")
        print("| File | Tier | Model | Pass % | Tests | Speed | Mem | 500 PDFs (10k pg) | Breakdown |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        rows = []
        for f in ocr_files:
            d = json.loads(f.read_text("utf-8"))
            rows.append((d["pass_rate"], f.name, d))
        for _, name, d in sorted(rows, reverse=True):
            mem = d["memory"]
            mem_str = (
                f"{mem['nvidia_smi_used_gb']} GB VRAM"
                if mem.get("nvidia_smi_used_gb")
                else (f"{mem['mlx_peak_gb']} GB MLX" if mem.get("mlx_peak_gb") else "Hosted")
            )
            est = d["reference_job"].get("cost_human") or d["reference_job"].get("runtime_human")
            cats = " ".join(f"{k[:3]}:{v:.0f}%" for k, v in d.get("by_category", {}).items())
            print(
                f"| `{name}` | {d['tier']} | `{d['model']}` | **{d['pass_rate']:.1f}%** | "
                f"{d['tests_passed']}/{d['num_tests']} | {d['pages_per_sec']} pg/s | {mem_str} | {est} | {cats} |"
            )
        print()


if __name__ == "__main__":
    main()
