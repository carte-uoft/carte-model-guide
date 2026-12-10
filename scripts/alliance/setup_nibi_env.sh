#!/bin/bash
# One-time login-node environment setup + Hugging Face weight prefetch for Nibi.
# Run on a Nibi login node (never inside a compute job).
#
# Usage:
#   bash scripts/alliance/setup_nibi_env.sh [MODEL_ID ...]
#
# Example:
#   bash scripts/alliance/setup_nibi_env.sh Qwen/Qwen3-32B-FP8

set -euo pipefail

: "${SCRATCH:?SCRATCH is not set; run this script on an Alliance login node.}"

ENV_DIR="${ENV_DIR:-$PWD/env}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"
mkdir -p "$HF_HOME"

echo "==> Loading Alliance modules (verify versions with 'module spider opencv' / 'avail_wheels vllm*')"
module purge
module load StdEnv/2023 gcc python/3.12 opencv cuda

if [ ! -d "$ENV_DIR" ]; then
  echo "==> Creating virtualenv at $ENV_DIR"
  virtualenv --no-download "$ENV_DIR"
fi

# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
pip install --no-index --upgrade pip

echo "==> Available vLLM wheels in current StdEnv:"
avail_wheels 'vllm*' || true

echo "==> Installing Python packages (preferring Alliance wheelhouse)"
pip install --no-index vllm sentence-transformers huggingface_hub pyyaml pydantic \
  || pip install vllm sentence-transformers huggingface_hub pyyaml pydantic

if [ "$#" -gt 0 ]; then
  echo "==> Prefetching Hugging Face model weights to $HF_HOME"
  for model_id in "$@"; do
    echo "    Downloading: $model_id"
    HF_HUB_DISABLE_XET=1 hf download --max-workers=1 "$model_id"
  done
else
  echo "==> No MODEL_ID arguments provided. Prefetch weights before submitting jobs:"
  echo "    HF_HOME=\"\$SCRATCH/hf\" HF_HUB_DISABLE_XET=1 hf download --max-workers=1 <org/model>"
fi

echo "==> Nibi setup complete."
