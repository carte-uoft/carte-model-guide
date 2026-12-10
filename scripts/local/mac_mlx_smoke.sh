#!/bin/bash
# Carte Model Guide — Apple Silicon (MacBook) smoke test runner
# Run plugged in on the M5 Pro MacBook (24 GB unified memory).
#
# Usage:
#   bash scripts/local/mac_mlx_smoke.sh extraction mlx-community/Qwen3.5-9B-4bit
#   bash scripts/local/mac_mlx_smoke.sh summarization mlx-community/Qwen3.5-9B-4bit
#   bash scripts/local/mac_mlx_smoke.sh embeddings Qwen/Qwen3-Embedding-4B

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <embeddings|extraction|summarization> <model_id> [extra smoke_test.py args...]" >&2
  exit 2
fi

TASK="$1"
MODEL_ID="$2"
shift 2

SLUG="$(echo "${TASK}_${MODEL_ID}" | tr '/: ' '___')"
OUT_FILE="results/laptop_${SLUG}.jsonl"

if [ "$TASK" = "embeddings" ]; then
  BACKEND="${BACKEND:-sentence_transformers}"
else
  BACKEND="${BACKEND:-mlx}"
fi

mkdir -p results
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

"$PYTHON_BIN" scripts/bench/smoke_test.py \
  --task "$TASK" \
  --backend "$BACKEND" \
  --model "$MODEL_ID" \
  --tier laptop \
  --output "$OUT_FILE" \
  "$@"
