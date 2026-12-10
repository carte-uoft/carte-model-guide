#!/bin/bash
# Prefetch all Nibi Single H100 (80 GB) benchmark models to $SCRATCH/hf
# and verify optional vision/fuzzy wheels in the existing Nibi virtualenv.
#
# Run on a Nibi login node (NEVER inside a Slurm compute job):
#   bash scripts/alliance/prefetch_nibi_all.sh

set -euo pipefail

: "${SCRATCH:?SCRATCH is not set; run this script on a Nibi login node.}"

ENV_DIR="${ENV_DIR:-$PWD/env}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"
mkdir -p "$HF_HOME" results/benchmarks

module purge
module load StdEnv/2023 gcc python/3.12 opencv cuda

if [ ! -d "$ENV_DIR" ]; then
  echo "Virtualenv not found at $ENV_DIR — run scripts/alliance/setup_nibi_env.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"

echo "==> Installing any missing lightweight helper wheels from Alliance wheelhouse (--no-index)"
for pkg in pillow torchvision rapidfuzz; do
  python -c "import ${pkg/pillow/PIL}" 2>/dev/null || pip install --no-index "$pkg" || echo "    [note] $pkg not in wheelhouse (optional fallback active)"
done

MODELS=(
  "microsoft/harrier-oss-v1-27b"
  "Qwen/Qwen3-Embedding-8B"
  "Qwen/Qwen3-VL-Embedding-8B"
  "Qwen/Qwen3.8-27B-FP8"
  "Qwen/Qwen3.5-122B-A10B-GPTQ-Int4"
  "allenai/olmOCR-2-7B-1025"
)

echo "==> Prefetching ${#MODELS[@]} models to $HF_HOME (HF_HUB_DISABLE_XET=1)"
for model_id in "${MODELS[@]}"; do
  echo "--> $model_id"
  if command -v hf >/dev/null 2>&1; then
    HF_HUB_DISABLE_XET=1 hf download --max-workers=1 "$model_id"
  else
    HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import snapshot_download; snapshot_download('$model_id', max_workers=1)"
  fi
done

echo "==> Checking benchmark caches in results/benchmarks/"
for req in results/benchmarks/scifact.json.gz results/benchmarks/extractbench_text_16.jsonl results/benchmarks/biorxiv_10.jsonl results/benchmarks/vidore_arxivqa/manifest.json results/benchmarks/olmocr_bench_30/manifest.json; do
  if [ -e "$req" ]; then
    echo "    OK: $req"
  else
    echo "    MISSING: $req  (rsync results/benchmarks/ from laptop before submitting!)"
  fi
done

echo "==> Prefetch complete."
