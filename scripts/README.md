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
  - Submit all jobs from `carte-gpu01`, create `/data/scratch/$USER/logs` once, and prefetch any uncached HF weights in the `carte-gpu01` login shell (`source /data/envs/vllm/bin/activate && hf download <org>/<repo>`).
  - Never override `HF_HOME`, `HF_HUB_CACHE`, or `CUDA_VISIBLE_DEVICES`.
  - Pass `--export=ALL,VLLM_ENV=/data/envs/vllm-0.35` when testing models requiring vLLM 0.35 (e.g., `thinkingmachines/Inkling-2-Mini`).
  ```bash
  mkdir -p "/data/scratch/$USER/logs" results
  sbatch scripts/local/carte_gpu01.sbatch \
    --task extraction --backend vllm --model /data/models/Qwen3.8-27B-FP8 \
    --kv-cache-dtype fp8 --tier workstation --disable-thinking \
    --output results/gpu01_qwen38_27b_ext.jsonl

  sbatch scripts/local/carte_gpu02.sbatch \
    --task embeddings --backend vllm --model Qwen/Qwen3-Embedding-4B \
    --tier desktop_gpu --output results/gpu02_qwen3_emb_4b.jsonl
  ```

## Commercial APIs (`scripts/api/`)

- `scripts/api/run_api_smoke.sh` wraps `smoke_test.py` using environment-variable API keys (`OPENAI_API_KEY`, `VOYAGE_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`).

## Judgement benchmark (`scripts/bench/judgebench.py`, `scripts/bench/eval_judgement.py`)

LLM-as-a-judge agreement with human raters on a fixed sample of [JUDGE-BENCH](https://github.com/dmg-illc/JUDGE-BENCH), pinned to commit `5a0bf500`. The sample and all outputs live under the git-ignored `results/`. Only summary scores go into `data/benchmarks.yaml`, and we never redistribute the data.

1. **Prepare a JUDGE-BENCH checkout once.** Clone it outside this repo and check out the pinned commit. Five datasets are not stored in the upstream repo, so they have to be downloaded and converted with the upstream scripts:
   ```bash
   git clone https://github.com/dmg-illc/JUDGE-BENCH.git /path/to/JUDGE-BENCH
   git -C /path/to/JUDGE-BENCH checkout 5a0bf500325029efb5dc8adff2c1e991996f0e78
   cd /path/to/JUDGE-BENCH/data
   # The Dailydialog/Switchboard converters eval() fields of a downloaded CSV; make them parse data only:
   sed -i '' -e 's/= eval(/= ast.literal_eval(/' -e 's/^import random$/import ast\nimport random/' \
     dailydialog-acceptability/convert.py switchboard-acceptability/convert.py
   r() { uv run --no-project --with pandas --with numpy --with requests --with pydantic python "$@"; }
   (cd dailydialog-acceptability && PYTHONPATH=../.. r convert.py)
   (cd switchboard-acceptability && PYTHONPATH=../.. r convert.py)
   (cd qags && bash download_original_data.sh && r convert.py)
   (cd persona_chat/original_data && r download_data.py) && (cd persona_chat && r convert_persona_chat.py --prompt short)
   (cd topical_chat/original_data && r download_data.py) && (cd topical_chat && r convert_topical_chat.py --prompt short)
   ```
   On Linux, drop the `''` after `sed -i`.
2. **Build the sample.** It contains up to 100 items per dataset variant, 5 fixed CoLA-grammar questions and the ToxicChat test split only, for 5,732 prompts in total:
   ```bash
   uv run python scripts/bench/judgebench.py --src /path/to/JUDGE-BENCH
   ```
3. **Smoke-test a model on 5 prompts per variant, then run the full sample.** Responses are saved as they arrive, so you can rerun the same command to resume or retry failures:
   ```bash
   uv run python scripts/bench/eval_judgement.py --backend anthropic --model claude-haiku-5-5 \
     --anthropic-thinking disabled --tier budget_api --limit-per-variant 5 --out results/judge_smoke_haiku.json
   sbatch scripts/local/carte_gpu02.sbatch ...   # vLLM: --backend vllm --disable-thinking --model <repo>
   ```
   - **Claude models:** Claude Haiku 5.5 thinks by default, and its hidden thinking uses up the short answer budget, so pass `--anthropic-thinking disabled`.
     - Claude Sonnet 5.5 needs `between_tools` instead.
     - Claude Opus 5.5 can't turn thinking off. Use `--effort low` with a larger `--max-tokens`.
   - **Always run paid API models with `--batch`.** It submits every prompt as one batch at 50% of standard prices (Anthropic Message Batches, OpenAI Batch, Gemini Batch) and waits for the results. Pass the batch prices to `--price-in`/`--price-out`. The batch ID is saved to `<out>.batch.json`, so if the script stops, rerunning the same command resumes waiting instead of submitting (and paying) again. Failed prompts are left out of the results, and a rerun sends only those.
   - **Lowest thinking settings that work:** GPT-6.2 Sol and Astra accept no lower than `--reasoning-effort low`; Terra and Luna take `none`. Gemini 4 Neon and Hydrogen keep thinking even with `--gemini-thinking-budget 0`, and those thinking tokens are billed as output.
   - **Scoring:**
     - Cohen's κ for categorical datasets and Spearman's ρ for graded and continuous ones, each averaged over metrics within a variant and then over variants.
     - The headline score is ((mean κ + mean ρ) / 2) × 100, with a bootstrap 95% confidence interval.
     - Invalid answers are scored as the worst possible answer.
