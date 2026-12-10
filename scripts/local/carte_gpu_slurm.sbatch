#!/bin/bash
#SBATCH --job-name=carte-local-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-01:00
#SBATCH --output=slurm-%j.out

# Carte Model Guide — Lab GPU Slurm template (carte-gpu01 48 GB / carte-gpu02 12 GB)
#
# Usage:
#   sbatch -w carte-gpu02 scripts/local/carte_gpu_slurm.sbatch \
#     --task extraction --backend vllm --model Qwen/Qwen3.5-9B --quantization awq \
#     --tier desktop_gpu --disable-thinking --output results/gpu02_qwen35_9b.jsonl
#
#   sbatch -w carte-gpu01 scripts/local/carte_gpu_slurm.sbatch \
#     --task extraction --backend vllm --model Qwen/Qwen3.5-27B --quantization fp8 \
#     --tier workstation --disable-thinking --output results/gpu01_qwen35_27b.jsonl

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: sbatch [-w carte-gpu01|carte-gpu02] $0 <smoke_test.py args...>" >&2
  exit 2
fi

VENV_DIR="${VENV_DIR:-$PWD/.venv}"
if [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

echo "=== Carte GPU job metadata ==="
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname) | Date: $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "=============================="

python3 scripts/bench/smoke_test.py "$@"
