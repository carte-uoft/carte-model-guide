#!/bin/bash
# Submit all Nibi Single H100 (80 GB) benchmark jobs across all 7 Carte Model Guide tasks.
#
# Run on a Nibi login node AFTER:
#   1. rsync -avz results/benchmarks/ awolson@nibi.alliancecan.ca:<repo>/results/benchmarks/
#   2. bash scripts/alliance/prefetch_nibi_all.sh
#
# Usage:
#   bash scripts/alliance/submit_nibi_all.sh def-awolson

set -euo pipefail

ACCOUNT="${1:-def-awolson}"
SBATCH="scripts/alliance/nibi_h100_vllm.sbatch"
mkdir -p results logs

submit() {
  local name="$1"
  local wall="$2"
  shift 2
  sbatch --account="$ACCOUNT" --job-name="$name" --time="$wall" \
    --output="logs/${name}-%j.out" "$SBATCH" "$@"
}

SCIFACT_PREFIX=$'Instruct: Given a scientific claim, retrieve relevant abstracts that verify or refute the claim\nQuery: '

echo "==> Submitting Nibi H100 (80 GB) benchmark suite under account=$ACCOUNT"

# 1. Text Embeddings (BEIR SciFact) — Harrier-OSS 27B (80 GB exclusive) vs Qwen3-Embedding-8B
submit "nibi-emb-harrier27b" "0-00:45" \
  scripts/bench/eval_scifact.py --backend vllm --model microsoft/harrier-oss-v1-27b \
  --tier single_h100 --query-prefix "$SCIFACT_PREFIX" \
  --output results/scifact_nibi_harrier_27b.json

submit "nibi-emb-qwen3-8b" "0-00:30" \
  scripts/bench/eval_scifact.py --backend vllm --model Qwen/Qwen3-Embedding-8B \
  --tier single_h100 --query-prefix "$SCIFACT_PREFIX" \
  --output results/scifact_nibi_qwen3_8b.json

# 2. Image Embeddings (ViDoRe ArXivQA) — Qwen3-VL-Embedding-8B
submit "nibi-img-qwen3vl8b" "0-00:30" \
  scripts/bench/eval_image_retrieval.py --backend qwen3_vl_emb --model Qwen/Qwen3-VL-Embedding-8B \
  --tier single_h100 --batch-size 16 --out results/arxivqa_nibi_qwen3_vl_8b.json

# 3. Information Extraction (ExtractBench-Text-15 + smoke) — Qwen3.8-27B-FP8 vs Qwen3.5-122B-A10B-GPTQ-Int4
submit "nibi-ext-qwen38-27b" "0-00:45" \
  scripts/bench/eval_extractbench.py --backend vllm --model Qwen/Qwen3.8-27B-FP8 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --batched \
  --max-model-len 24576 --max-tokens 4096 --max-num-seqs 64 \
  --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}}' \
  --output results/eb16_nibi_qwen38_27b.jsonl

submit "nibi-smk-qwen38-27b" "0-00:30" \
  scripts/bench/smoke_test.py --task extraction --backend vllm --model Qwen/Qwen3.8-27B-FP8 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --batched \
  --max-num-seqs 128 --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}}' \
  --output results/nibi_qwen38_27b_ext.jsonl

submit "nibi-ext-qwen35-122b" "0-01:00" \
  scripts/bench/eval_extractbench.py --backend vllm --model Qwen/Qwen3.5-122B-A10B-GPTQ-Int4 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --batched \
  --max-model-len 24576 --max-tokens 4096 --gpu-memory-utilization 0.92 --max-num-seqs 32 \
  --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}}' \
  --output results/eb16_nibi_qwen35_122b.jsonl

submit "nibi-smk-qwen35-122b" "0-00:45" \
  scripts/bench/smoke_test.py --task extraction --backend vllm --model Qwen/Qwen3.5-122B-A10B-GPTQ-Int4 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --batched \
  --gpu-memory-utilization 0.92 --max-num-seqs 64 \
  --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}}' \
  --output results/nibi_qwen35_122b_ext.jsonl

# 4. Classification & Labelling (BioRxiv-10) — Qwen3.8-27B-FP8 vs Qwen3.5-122B-A10B-GPTQ-Int4
submit "nibi-clf-qwen38-27b" "0-00:30" \
  scripts/bench/eval_classification.py --backend vllm --model Qwen/Qwen3.8-27B-FP8 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --max-model-len 4096 \
  --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}, "max_num_seqs": 128}' \
  --out results/clf_nibi_qwen38_27b.json

submit "nibi-clf-qwen35-122b" "0-00:45" \
  scripts/bench/eval_classification.py --backend vllm --model Qwen/Qwen3.5-122B-A10B-GPTQ-Int4 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --max-model-len 4096 \
  --gpu-memory-utilization 0.92 \
  --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}, "max_num_seqs": 64}' \
  --out results/clf_nibi_qwen35_122b.json

# 5. Document Parsing (olmOCR-Bench-30) — olmOCR-2 7B
submit "nibi-ocr-olmocr2-7b" "0-00:30" \
  scripts/bench/eval_doc_parsing.py --backend vllm --model allenai/olmOCR-2-7B-1025 \
  --tier single_h100 --max-model-len 12288 --gpu-memory-utilization 0.90 \
  --vllm-extra-json '{"max_num_seqs": 32}' \
  --out results/ocr_nibi_olmocr2_7b.json

# 6. Summarization (4 shared docs) — Qwen3.8-27B-FP8 & Qwen3.5-122B-A10B-GPTQ-Int4
submit "nibi-sum-qwen38-27b" "0-00:30" \
  scripts/bench/smoke_test.py --task summarization --backend vllm --model Qwen/Qwen3.8-27B-FP8 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --max-num-seqs 16 \
  --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}}' \
  --output results/nibi_qwen38_27b_sum.jsonl

submit "nibi-sum-qwen35-122b" "0-00:45" \
  scripts/bench/smoke_test.py --task summarization --backend vllm --model Qwen/Qwen3.5-122B-A10B-GPTQ-Int4 \
  --tier single_h100 --kv-cache-dtype fp8 --disable-thinking --gpu-memory-utilization 0.92 \
  --max-num-seqs 16 --vllm-extra-json '{"limit_mm_per_prompt": {"image": 0, "video": 0}}' \
  --output results/nibi_qwen35_122b_sum.jsonl

# 7. Image Captioning (4 shared images) — Qwen3.8-27B-FP8 & Qwen3.5-122B-A10B-GPTQ-Int4
submit "nibi-cap-qwen38-27b" "0-00:30" \
  scripts/bench/bench_captioning.py --backend vllm --model Qwen/Qwen3.8-27B-FP8 \
  --tier single_h100 --kv-cache-dtype fp8 --max-model-len 8192 --disable-thinking \
  --vllm-extra-json '{"max_num_seqs": 16}' \
  --out results/cap_nibi_qwen38_27b.jsonl

submit "nibi-cap-qwen35-122b" "0-00:45" \
  scripts/bench/bench_captioning.py --backend vllm --model Qwen/Qwen3.5-122B-A10B-GPTQ-Int4 \
  --tier single_h100 --kv-cache-dtype fp8 --max-model-len 8192 --disable-thinking \
  --gpu-memory-utilization 0.92 --vllm-extra-json '{"max_num_seqs": 16}' \
  --out results/cap_nibi_qwen35_122b.jsonl

echo "==> Submitted all 14 Nibi H100 jobs. Check status with: sq"
