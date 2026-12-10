#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
SCRIPT="scripts/bench/bench_teaching_2026.py"
OUT="results/teaching"
mkdir -p "$OUT"

run_if_missing() {
  local out="$1"; shift
  if [[ -f "$out" ]]; then
    echo "=== SKIP (exists): $out ==="
    return 0
  fi
  echo "=== RUN: $out ==="
  "$PY" "$SCRIPT" "$@" --output "$out" || echo "=== FAILED: $out ==="
}

# Fast CPU models first (image embeddings, classification, compact Granite R2)
run_if_missing "$OUT/img_siglip2_base_naflex.json" img \
  --model "google/siglip2-base-patch16-naflex" --batch-size 8

run_if_missing "$OUT/img_siglip2_so400m_naflex.json" img \
  --model "google/siglip2-so400m-patch16-naflex" --batch-size 8

run_if_missing "$OUT/clf_modernbert_base_fp32.json" clf \
  --model "MoritzLaurer/ModernBERT-base-zeroshot-v2.0" --batch-size 8

run_if_missing "$OUT/emb_granite_small_r2_bs8.json" emb \
  --model "ibm-granite/granite-embedding-small-english-r2" \
  --batch-size 8 --max-seq-len 512

run_if_missing "$OUT/emb_granite_base_r2_bs8.json" emb \
  --model "ibm-granite/granite-embedding-english-r2" \
  --batch-size 8 --max-seq-len 512

# Heavier 0.6B decoder-based embedders last (slower on CPU)
run_if_missing "$OUT/emb_qwen3_06b_fp32.json" emb \
  --model "Qwen/Qwen3-Embedding-0.6B" \
  --prompt-name "query" --dtype float32 --batch-size 8 --max-seq-len 512

run_if_missing "$OUT/emb_harrier_06b_fp32.json" emb \
  --model "microsoft/harrier-oss-v1-0.6b" \
  --query-prefix "Instruct: Given a scientific claim, retrieve relevant abstracts
Query: " --dtype float32 --batch-size 8 --max-seq-len 512

# Document parsing (already done)
run_if_missing "$OUT/ocr_pymupdf4llm_rapidocr.json" ocr --engine pymupdf4llm
run_if_missing "$OUT/ocr_pdftotext.json" ocr --engine pdftotext

echo "=== ALL TEACHING 2026 CPU BENCHMARKS DONE ==="
