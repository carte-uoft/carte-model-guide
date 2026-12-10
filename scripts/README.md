# Starter Scripts

Runnable starter scripts for each hardware tier live here and are linked directly from `data/picks.yaml`.

## Alliance HPC (Nibi — Single H100)

Follow this order on a Nibi login node (`ssh <user>@nibi.alliancecan.ca`):

1. Check cluster state and valid Slurm account:
   ```bash
   sacctmgr show assoc user=$USER format=account%30
   diskusage_report
   partition-stats
   ```
2. Build the virtualenv once and prefetch model weights to `$SCRATCH/hf` (`HF_HUB_DISABLE_XET=1` is required on Alliance clusters):
   ```bash
   bash scripts/alliance/setup_nibi_env.sh <org/model-id>
   ```
3. Submit a short 30-minute smoke test using `--gpus-per-node`:
   ```bash
   sbatch --account=def-<pi> scripts/alliance/nibi_h100_vllm.sbatch <smoke_test.py> [args...]
   ```
4. Monitor and inspect efficiency:
   ```bash
   sq
   sacct -u $USER -X --format=JobID,JobName%18,State,Elapsed,ReqTRES%45,ExitCode,Start,End -S today
   seff <jobid>
   ```

## Local & API Tiers

Starter scripts for the M5 Pro MacBook (`mlx` / `llama.cpp`), `carte-gpu02` (12 GB), `carte-gpu01` (48 GB), and commercial APIs will be added alongside v1 candidate smoke tests.
