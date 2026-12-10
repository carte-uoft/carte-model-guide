#!/bin/bash
#SBATCH --job-name=carte-gpu01-smoke
#SBATCH --partition=interactive
#SBATCH --gres=gpu:1
#SBATCH --nodelist=carte-gpu01
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/data/scratch/%u/logs/%x-%j.log

# Carte Model Guide — Workstation 48 GB (carte-gpu01, RTX PRO 5000 Blackwell)
#
# Preflight (run once in carte-gpu01 login shell):
#   mkdir -p "/data/scratch/$USER/logs" results
#
# Uses the shared read-only vLLM env (/data/envs/vllm by default; pass
# VLLM_ENV=/data/envs/vllm-0.35 via --export=ALL,VLLM_ENV=/data/envs/vllm-0.35
# for models requiring vLLM 0.35 such as Inkling 2 Mini).
#
# Inherits HF_HUB_CACHE=/data/models/hf/hub from login shell; never overrides
# HF_HOME, HF_HUB_CACHE, or CUDA_VISIBLE_DEVICES.
#
# Example:
#   sbatch scripts/local/carte_gpu01.sbatch \
#     --task extraction --backend vllm --model /data/models/Qwen3.8-27B-FP8 \
#     --kv-cache-dtype fp8 --tier workstation --disable-thinking \
#     --output results/gpu01_qwen38_27b_ext.jsonl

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
