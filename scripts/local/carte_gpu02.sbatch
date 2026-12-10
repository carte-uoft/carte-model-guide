#!/bin/bash
#SBATCH --job-name=carte-gpu02-smoke
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1,vram:12
#SBATCH --nodelist=carte-gpu02
#SBATCH --cpus-per-task=12
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=/data/scratch/%u/logs/%x-%j.log

# Carte Model Guide — Desktop GPU 12 GB (carte-gpu02, RTX 3060 Ampere)
#
# Preflight (run once in carte-gpu01 login shell):
#   mkdir -p "/data/scratch/$USER/logs" results
#   # Download models on carte-gpu01 first — /data/models/hf/hub is read-only on carte-gpu02!
#
# Note: carte-gpu02 RealMemory is 13000M, so --mem=12G is the exact ceiling.
# Always pass -n 1 to srun because carte-gpu02 has ThreadsPerCore=2.
#
# Example:
#   sbatch scripts/local/carte_gpu02.sbatch \
#     --task embeddings --backend vllm --model Qwen/Qwen3-Embedding-4B \
#     --tier desktop_gpu --output results/gpu02_qwen3_emb_4b.jsonl

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: sbatch $0 <smoke_test.py args...>" >&2
  exit 2
fi

echo "node=$(hostname) job=${SLURM_JOB_ID:-local} date=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

VLLM_ENV="${VLLM_ENV:-/data/envs/vllm}"
# shellcheck disable=SC1091
source "$VLLM_ENV/bin/activate"
export HF_HUB_OFFLINE=1

BENCH_SCRIPT="${BENCH_SCRIPT:-scripts/bench/smoke_test.py}"
srun -n 1 python "$BENCH_SCRIPT" "$@"
