# Starter & Smoke-Test Scripts

Runnable scripts for all v1 tiers live here and are linked directly from `data/picks.yaml`.

## Smoke-test harness (`scripts/bench/`)

- `scripts/bench/smoke_test.py` — runs the shared fixtures in `samples/` (`embeddings.jsonl`, `extraction.jsonl` + `extraction_schema.json`, `summarization.jsonl`) across `vllm`, `sentence_transformers`, `mlx`, `openai` (including OpenAI-compatible servers like `llama.cpp` and Voyage AI), `anthropic`, and `gemini`.
  - Appends resumable JSONL output with a config+input hash header.
  - Reports load time, wall-clock speed, peak VRAM/RSS, schema compliance, retrieval top-1 hits, actual reasoning tokens, and reference-job time/cost estimates.
- `scripts/bench/estimate.py` — standalone reference-job runtime & USD cost estimator.

## Alliance HPC — Nibi (`scripts/alliance/`)

Run on a Nibi login node (`ssh <user>@nibi.alliancecan.ca`):

1. Check account, quotas, and queue state:
   ```bash
   sacctmgr show assoc user=$USER format=account%30
   diskusage_report
   partition-stats
   ```
2. Build the virtualenv once and prefetch model weights to `$SCRATCH/hf` (`HF_HUB_DISABLE_XET=1` is required on Alliance clusters):
   ```bash
   bash scripts/alliance/setup_nibi_env.sh Qwen/Qwen3-Embedding-8B Qwen/Qwen3.5-27B
   ```
3. Submit a 30-minute Single H100 smoke test:
   ```bash
   sbatch --account=def-<pi> scripts/alliance/nibi_h100_vllm.sbatch \
     scripts/bench/smoke_test.py \
     --task extraction --backend vllm --model Qwen/Qwen3.5-27B \
     --tier single_h100 --disable-thinking --output results/nibi_qwen35_27b_ext.jsonl
   ```
4. Monitor and check efficiency:
   ```bash
   sq
   sacct -u $USER -X --format=JobID,JobName%18,State,Elapsed,ReqTRES%45,ExitCode,Start,End -S today
   seff <jobid>
   ```

## Local & Lab GPUs (`scripts/local/`)

- **MacBook (24 GB unified memory, plugged in):**
  ```bash
  bash scripts/local/mac_mlx_smoke.sh extraction mlx-community/Qwen3.5-9B-4bit --disable-thinking
  ```
- **Carte lab GPUs (`carte-gpu01` 48 GB / `carte-gpu02` 12 GB via Slurm):**
  ```bash
  sbatch -w carte-gpu02 scripts/local/carte_gpu_slurm.sbatch \
    --task extraction --backend vllm --model Qwen/Qwen3.5-9B --quantization awq \
    --tier desktop_gpu --disable-thinking --output results/gpu02_qwen35_9b.jsonl
  ```

## Commercial APIs (`scripts/api/`)

- `scripts/api/run_api_smoke.sh` wraps `smoke_test.py` using environment-variable API keys (`OPENAI_API_KEY`, `VOYAGE_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`).
