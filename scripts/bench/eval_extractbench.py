#!/usr/bin/env python3
"""Unsaturated structured-extraction evaluation on a stratified slice of llamaindex/ExtractBench.

Uses real-world complex nested JSON schemas ($defs, arrays of objects, multi-column tables,
nullable fields) and gold ground truth from Hugging Face `llamaindex/ExtractBench` (Apache-2.0).
PDFs are pre-extracted once via `pdftotext -layout` into a self-contained JSONL slice so
every text LLM and commercial API receives identical text (isolating extraction quality from
OCR/VLM parser variance) and can run completely offline on HPC nodes.

Usage:
  # 1. Build reproducible 16-doc slice (8 short + 8 medium, needs internet + pdftotext):
  python3 scripts/bench/eval_extractbench.py --prepare

  # 2. Evaluate a model (supports vllm, mlx, openai, anthropic, gemini):
  python3 scripts/bench/eval_extractbench.py \
    --backend openai --model gpt-6-luna --tier budget_api --service-tier flex \
    --disable-thinking --output results/eb16_openai_gpt6_luna.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from smoke_test import (  # noqa: E402
    TextGenerator,
    append_jsonl,
    approx_tokens,
    detect_peak_memory,
    ensure_jsonl_header,
    sha256_file,
    strip_code_fences,
)

DEFAULT_SLICE = REPO_ROOT / "results" / "benchmarks" / "extractbench_text_16.jsonl"
HF_BASE = "https://huggingface.co/datasets/llamaindex/ExtractBench/resolve/main"

EB_SYSTEM_PROMPT = (
    "You are an expert structured information extraction system. "
    "Extract all fields requested by the JSON Schema from the provided document text. "
    "Return ONLY valid JSON matching the schema — no markdown fences, no commentary. "
    "Use null (or empty array where appropriate) for any field not explicitly present in the document; "
    "never guess or fabricate values."
)


def download_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "carte-model-guide/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def count_gold_leaves(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, dict):
        return sum(count_gold_leaves(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_gold_leaves(x) for x in obj)
    if isinstance(obj, str) and not obj.strip():
        return 0
    return 1


def prepare_slice(out_path: Path, n_short: int = 8, n_medium: int = 8) -> None:
    """Download ExtractBench short/medium metadata + PDFs and build a deterministic text slice."""
    selected: list[dict[str, Any]] = []

    for split, target_n, max_chars, max_schema, max_leaves in [
        ("short", n_short, 10000, 16000, 160),
        ("medium", n_medium, 45000, 35000, 500),
    ]:
        print(f"Fetching ExtractBench {split}.jsonl...", file=sys.stderr)
        raw_lines = download_url(f"{HF_BASE}/{split}.jsonl").decode("utf-8").splitlines()
        candidates = [json.loads(line) for line in raw_lines if line.strip()]
        # Sort deterministically by id, prioritizing diverse schema tags and moderate schema size.
        candidates.sort(key=lambda r: r["id"])

        picked_for_split: list[dict[str, Any]] = []
        seen_prefixes: set[str] = set()

        with tempfile.TemporaryDirectory() as tmpdir:
            for pass_idx in (0, 1):
                if len(picked_for_split) >= target_n:
                    break
                for row in candidates:
                    if len(picked_for_split) >= target_n:
                        break
                    if any(p["id"] == row["id"] for p in picked_for_split):
                        continue
                    schema_str = row["data_schema"]
                    if len(schema_str) > max_schema:
                        continue
                    gold = json.loads(row["expected_output"])
                    n_leaves = count_gold_leaves(gold)
                    if n_leaves < 8 or n_leaves > max_leaves:
                        continue
                    # Encourage document-type diversity on pass 0 via filename stem prefix.
                    stem = Path(row["pdf"]).stem
                    prefix = re.split(r"[_-]", stem)[0].lower()
                    if pass_idx == 0 and prefix in seen_prefixes:
                        continue

                    pdf_url = f"{HF_BASE}/{row['pdf']}"
                    try:
                        pdf_bytes = download_url(pdf_url)
                    except Exception:
                        continue
                    pdf_path = Path(tmpdir) / "doc.pdf"
                    pdf_path.write_bytes(pdf_bytes)
                    try:
                        txt = subprocess.check_output(
                            ["pdftotext", "-layout", str(pdf_path), "-"],
                            stderr=subprocess.DEVNULL,
                            text=True,
                            timeout=15,
                        ).strip()
                    except Exception:
                        continue
                    # Require digitally native text (not scanned image PDFs) within context budget.
                    alnum = sum(c.isalnum() for c in txt)
                    if alnum < 400 or len(txt) > max_chars:
                        continue

                    picked_for_split.append(
                        {
                            "id": row["id"],
                            "category": split,
                            "pdf": row["pdf"],
                            "tags": row.get("tags", []),
                            "gold_leaves": n_leaves,
                            "text_chars": len(txt),
                            "text": txt,
                            "data_schema": json.loads(schema_str),
                            "expected_output": gold,
                        }
                    )
                    seen_prefixes.add(prefix)
                    print(
                        f"  + [{split}] {row['id']} ({len(txt)} chars, {n_leaves} gold leaves)",
                        file=sys.stderr,
                    )

        selected.extend(picked_for_split)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in selected:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(
        f"Saved {len(selected)} ExtractBench-Text docs "
        f"({sum(x['gold_leaves'] for x in selected)} total gold leaf values) -> {out_path}",
        file=sys.stderr,
    )


# ---- Deterministic recursive leaf-level Value F1 scorer -------------------

def is_absent(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    if isinstance(val, (list, dict)) and len(val) == 0:
        return True
    return False


def try_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().replace(",", "").replace("$", "").replace("€", "").replace("£", "")
        if s.startswith("(") and s.endswith(")"):
            s = "-" + s[1:-1]
        if s.endswith("%"):
            s = s[:-1].strip()
        try:
            return float(s)
        except ValueError:
            return None
    return None


def norm_str(val: Any) -> str:
    s = str(val).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[.,;:]+$", "", s)
    return s


def scalar_match(gold: Any, pred: Any) -> bool:
    if isinstance(gold, bool) or isinstance(pred, bool):
        if isinstance(gold, bool) and isinstance(pred, bool):
            return gold is pred
        return norm_str(gold) == norm_str(pred)
    gf = try_float(gold)
    pf = try_float(pred)
    if gf is not None and pf is not None:
        if gf == 0 and pf == 0:
            return True
        denom = max(abs(gf), abs(pf), 1e-9)
        if abs(gf - pf) / denom <= 1e-3:
            return True
        # Handle percent representation (0.05 vs 5.0)
        if abs(gf * 100.0 - pf) / max(abs(gf * 100.0), abs(pf), 1e-9) <= 1e-3:
            return True
        if abs(gf - pf * 100.0) / max(abs(gf), abs(pf * 100.0), 1e-9) <= 1e-3:
            return True
        return False
    return norm_str(gold) == norm_str(pred)


def score_nodes(gold: Any, pred: Any) -> tuple[int, int, int, int, int]:
    """Return (tp, gold_non_null, pred_non_null, null_correct, null_total)."""
    g_abs = is_absent(gold)
    p_abs = is_absent(pred)
    if g_abs and p_abs:
        return (0, 0, 0, 1, 1)
    if g_abs and not p_abs:
        return (0, 0, count_gold_leaves(pred), 0, 1)
    if not g_abs and p_abs:
        return (0, count_gold_leaves(gold), 0, 0, 0)

    if isinstance(gold, dict) and isinstance(pred, dict):
        tp = gn = pn = nc = nt = 0
        for k in set(gold.keys()) | set(pred.keys()):
            a, b, c, d, e = score_nodes(gold.get(k), pred.get(k))
            tp += a
            gn += b
            pn += c
            nc += d
            nt += e
        return (tp, gn, pn, nc, nt)

    if isinstance(gold, list) and isinstance(pred, list):
        # Greedy bipartite match between elements to avoid order sensitivity on table rows.
        pairs: list[tuple[float, int, int, tuple[int, int, int, int, int]]] = []
        for gi, g_el in enumerate(gold):
            for pi, p_el in enumerate(pred):
                res = score_nodes(g_el, p_el)
                t, g_cnt, p_cnt, _, _ = res
                f1 = (2 * t / (g_cnt + p_cnt)) if (g_cnt + p_cnt) > 0 else 0.0
                if t > 0:
                    pairs.append((f1, gi, pi, res))
        pairs.sort(key=lambda x: x[0], reverse=True)
        used_g: set[int] = set()
        used_p: set[int] = set()
        tp = gn = pn = nc = nt = 0
        for _, gi, pi, res in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            tp += res[0]
            gn += res[1]
            pn += res[2]
            nc += res[3]
            nt += res[4]
        for gi, g_el in enumerate(gold):
            if gi not in used_g:
                gn += count_gold_leaves(g_el)
        for pi, p_el in enumerate(pred):
            if pi not in used_p:
                pn += count_gold_leaves(p_el)
        return (tp, gn, pn, nc, nt)

    if isinstance(gold, (dict, list)) or isinstance(pred, (dict, list)):
        return (0, count_gold_leaves(gold), count_gold_leaves(pred), 0, 0)

    return (1 if scalar_match(gold, pred) else 0, 1, 1, 0, 0)


def build_prompt(row: dict[str, Any]) -> str:
    schema_str = json.dumps(row["data_schema"], ensure_ascii=False)
    return (
        f"Extract all information from the document below into a single JSON object matching this JSON Schema:\n"
        f"{schema_str}\n\n"
        f"Document:\n{row['text']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsaturated ExtractBench-Text 16-doc evaluation.")
    parser.add_argument("--prepare", action="store_true", help="Build the 16-doc ExtractBench-Text slice.")
    parser.add_argument("--slice", default=str(DEFAULT_SLICE), help="Path to ExtractBench-Text JSONL slice.")
    parser.add_argument("--split", choices=["all", "short", "medium"], default="all", help="Optional split filter.")
    parser.add_argument("--backend", choices=["vllm", "mlx", "openai", "anthropic", "gemini"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--kv-cache-dtype", default=None)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--batched", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--service-tier", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--vllm-extra-json", default=None)
    args = parser.parse_args()

    slice_path = Path(args.slice)
    if args.prepare:
        prepare_slice(slice_path)
        if not args.backend:
            return

    if not args.backend or not args.model or not args.tier or not args.output:
        parser.error("--backend, --model, --tier, and --output are required unless only --prepare is set.")
    if not slice_path.exists():
        raise FileNotFoundError(f"Slice missing at {slice_path}. Run with --prepare first.")

    rows = [json.loads(line) for line in slice_path.read_text("utf-8").splitlines() if line.strip()]
    if args.split != "all":
        rows = [r for r in rows if r["category"] == args.split]
    cfg = {
        "benchmark": "ExtractBench-Text-16",
        "backend": args.backend,
        "model": args.model,
        "tier": args.tier,
        "quantization": args.quantization,
        "disable_thinking": args.disable_thinking,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
    }
    output_path = Path(args.output)
    completed = ensure_jsonl_header(output_path, cfg, sha256_file(slice_path))

    # Each doc has its own complex schema ($defs, anyOf); prompt carries the full schema and
    # TextGenerator runs JSON-mode / prompt-guided extraction without forcing one shared schema.
    gen = TextGenerator(args, json_schema=None)
    pending = [r for r in rows if r["id"] not in completed]

    total_sec = 0.0
    if args.batched and pending:
        batch_res, wall_sec = gen.generate_batch(
            EB_SYSTEM_PROMPT,
            [build_prompt(r) for r in pending],
            args.max_tokens,
        )
        pairs = list(zip(pending, batch_res))
        total_sec = wall_sec
    else:
        pairs = []
        for r in pending:
            res = gen.generate(EB_SYSTEM_PROMPT, build_prompt(r), args.max_tokens)
            total_sec += res["latency_sec"]
            pairs.append((r, res))

    for r, res in pairs:
        raw = strip_code_fences(res["text"])
        # Extract outer JSON object if any preamble slipped in.
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        cand = m.group(0) if m else raw
        parsed = None
        parse_err = None
        try:
            parsed = json.loads(cand)
        except Exception as exc:
            parse_err = str(exc)

        if parsed is not None:
            tp, gn, pn, nc, nt = score_nodes(r["expected_output"], parsed)
        else:
            tp, gn, pn, nc, nt = (0, count_gold_leaves(r["expected_output"]), 0, 0, 0)

        prec = tp / pn if pn > 0 else 0.0
        rec = tp / gn if gn > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        append_jsonl(
            output_path,
            {
                "__type__": "item",
                "id": r["id"],
                "category": r["category"],
                "valid_json": parsed is not None,
                "parse_error": parse_err,
                "tp": tp,
                "gold_leaves": gn,
                "pred_leaves": pn,
                "null_correct": nc,
                "null_total": nt,
                "value_f1": round(f1 * 100.0, 2),
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "latency_sec": round(res["latency_sec"], 3),
            },
        )

    # Aggregate over ALL items in file (including resumed items) for an exact full-slice score.
    all_items = [
        json.loads(line)
        for line in output_path.read_text("utf-8").splitlines()
        if line.strip() and json.loads(line).get("__type__") == "item"
    ]
    by_id = {it["id"]: it for it in all_items}
    items = list(by_id.values())

    def agg(subset: list[dict[str, Any]]) -> dict[str, float]:
        tp = sum(x["tp"] for x in subset)
        gn = sum(x["gold_leaves"] for x in subset)
        pn = sum(x["pred_leaves"] for x in subset)
        nc = sum(x["null_correct"] for x in subset)
        nt = sum(x["null_total"] for x in subset)
        p = tp / pn if pn > 0 else 0.0
        r = tp / gn if gn > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {
            "micro_precision": round(p * 100.0, 2),
            "micro_recall": round(r * 100.0, 2),
            "micro_f1": round(f1 * 100.0, 2),
            "macro_f1": round(sum(x["value_f1"] for x in subset) / max(len(subset), 1), 2),
            "null_acc": round((nc / nt) * 100.0, 2) if nt > 0 else 100.0,
        }

    short_items = [x for x in items if x["category"] == "short"]
    med_items = [x for x in items if x["category"] == "medium"]
    total_in = sum(x["input_tokens"] for x in items)
    total_out = sum(x["output_tokens"] for x in items)
    total_reason = sum(x["reasoning_tokens"] for x in items)

    summary = {
        "__type__": "summary",
        "benchmark": "ExtractBench-Text-16",
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "items_total": len(items),
        "valid_json": f"{sum(1 for x in items if x['valid_json'])}/{len(items)}",
        "overall": agg(items),
        "short": agg(short_items),
        "medium": agg(med_items),
        "load_seconds": round(gen.load_seconds, 2),
        "inference_seconds": round(total_sec, 2),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "reasoning_tokens": total_reason,
        "output_tokens_per_sec": round((total_out + total_reason) / max(total_sec, 1e-6), 1),
        "memory": detect_peak_memory(),
    }
    append_jsonl(output_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
