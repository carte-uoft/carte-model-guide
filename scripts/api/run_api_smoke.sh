#!/bin/bash
# Carte Model Guide — Commercial API smoke test helper
# Uses API keys from environment variables (OPENAI_API_KEY, VOYAGE_API_KEY,
# ANTHROPIC_API_KEY, GEMINI_API_KEY) — never store keys in the repo.
#
# Examples:
#   # Budget embeddings via Voyage AI (OpenAI-compatible endpoint):
#   VOYAGE_API_KEY=... bash scripts/api/run_api_smoke.sh \
#     --task embeddings --backend openai --base-url https://api.voyageai.com/v1 \
#     --api-key-env VOYAGE_API_KEY --model voyage-4-lite --tier budget_api \
#     --input-price-per-1m 0.02
#
#   # Budget extraction via OpenAI:
#   OPENAI_API_KEY=... bash scripts/api/run_api_smoke.sh \
#     --task extraction --backend openai --model <dated-model-id> --tier budget_api \
#     --input-price-per-1m 0.10 --output-price-per-1m 0.50

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <smoke_test.py args... (omit --output to auto-name under results/)>" >&2
  exit 2
fi

HAS_OUTPUT=0
for arg in "$@"; do
  if [ "$arg" = "--output" ]; then
    HAS_OUTPUT=1
    break
  fi
done

if [ "$HAS_OUTPUT" -eq 1 ]; then
  python3 scripts/bench/smoke_test.py "$@"
else
  STAMP="$(date +%Y%m%d_%H%M%S)"
  python3 scripts/bench/smoke_test.py "$@" --output "results/api_${STAMP}.jsonl"
fi
