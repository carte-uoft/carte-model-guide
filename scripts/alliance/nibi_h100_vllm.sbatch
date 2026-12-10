#!/bin/bash
#SBATCH --job-name=carte-h100-smoke
#SBATCH --account=def-replace_me
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=250G
#SBATCH --time=0-00:30
#SBATCH --output=slurm-%j.out

# Carte Model Guide — Nibi Single H100 (80 GB) offline vLLM Slurm template
#
# Submit from a Nibi login node after running scripts/alliance/setup_nibi_env.sh:
#   sbatch --account=def-<pi> scripts/alliance/nibi_h100_vllm.sbatch <python_script> [args...]
#
# Override tier on CLI without editing this file (example: Nibi 2g.20gb MIG):
#   sbatch --account=def-<pi> --gpus-per-node=h100_2g.20gb:1 --cpus-per-task=4 --mem=62G \
#     scripts/alliance/nibi_h100_vllm.sbatch <python_script> [args...]

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: sbatch --account=def-<pi> $0 <python_script> [script_args...]" >&2
  exit 2
fi

module purge
module load StdEnv/2023 gcc python/3.12 opencv cuda

ENV_DIR="${ENV_DIR:-$PWD/env}"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"

# Keep high-inode caches on $SCRATCH and run fully offline for cluster portability
export HF_HOME="${HF_HOME:-$SCRATCH/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCRATCH/triton_cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$SCRATCH/vllm_cache}"
export TORCH_HOME="${TORCH_HOME:-$SCRATCH/torch}"
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TORCH_HOME"

# Required Alliance vLLM flags (avoids fork/CUDA init issues and runtime nvcc JIT)
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_DEEP_GEMM=0
export VLLM_USE_FLASHINFER_MOE_FP16=0
export VLLM_USE_FLASHINFER_MOE_FP8=0

echo "=== Job metadata ==="
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname) | Date: $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "===================="

srun python "$@"
