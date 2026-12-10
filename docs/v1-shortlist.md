# v1 Candidate Model Shortlist

Dec 10, 2026 · Revised after unbiased Dec 2026 leaderboard & release sweep

This shortlist selects a small, overlapping set of candidates across the 6 v1 tiers so the final guide stays around ~8–12 models total while reusing extraction LLMs for v1 summarization side-by-side examples.

All exact Hugging Face repo IDs, licences, runtime support (especially Nibi's CVMFS `vllm` wheelhouse for Nov/Dec 2026 architectures), and exact dated commercial API IDs/pricing must be verified during hands-on smoke testing.

## Embeddings & retrieval

Task benchmark reference: [MTEB English v2](https://huggingface.co/spaces/mteb/leaderboard) (retrieval & clustering subsets).

| Tier | Primary candidates to test | Licence | Runtime | Notes |
| --- | --- | --- | --- | --- |
| Laptop (24 GB Mac) | `Qwen/Qwen3-Embedding-4B` · `jinaai/jina-embeddings-v5-text-small` · `microsoft/harrier-oss-v1-0.6b` | Apache-2.0 / MIT | MLX / `sentence-transformers` | Compare 4B quality vs sub-1B speed (`harrier-oss-v1-0.6b`, `jina-embeddings-v5-text-small`, `EmbeddingGemma 2`). |
| Desktop GPU (12 GB, `carte-gpu02`) | `Qwen/Qwen3-Embedding-4B` · `jinaai/jina-embeddings-v5-text-small` · `microsoft/harrier-oss-v1-0.6b` | Apache-2.0 / MIT | `sentence-transformers` / `vLLM` | Check BF16 VRAM headroom on RTX 3060 (12 GB) on 2k–4k token passages. |
| Workstation (48 GB, `carte-gpu01`) | `Qwen/Qwen3-Embedding-8B` · `BAAI/bge-m3` (hybrid fallback) | Apache-2.0 / MIT | `vLLM` / `sentence-transformers` | `Qwen3-Embedding-8B` (~16 GB BF16, 4096d MRL, 32k ctx) fits comfortably with large batch sizes. |
| Single H100 (80 GB, Nibi) | `microsoft/harrier-oss-v1-27b` · `Qwen/Qwen3-Embedding-8B` | MIT / Apache-2.0 | `vLLM` / `sentence-transformers` | `harrier-oss-v1-27b` leads MTEB v2 overall (~54 GB BF16 — fits 80 GB H100); compare throughput vs `Qwen3-Embedding-8B` to see if 8B is the better practical pick. |
| Budget API | `voyage-4-lite` · OpenAI `text-embedding-3-small` · Cohere Embed 5 Fast | Commercial API | API | ~$0.02/1M standard ($0.01–$0.013 batch); 100k × 500 tok = 50M tokens (~$0.50–$1.00). |
| Frontier API | `voyage-4-large` · Cohere Embed 5 Pro · Google `gemini-embedding-2` | Commercial API | API | Cohere Embed 5 offers 128k context + shared Pro/Fast vector space; `gemini-embedding-2` adds multimodal for v2. |

## Information extraction (and v1 Summarization)

Task benchmark references: [ExtractBench (Contextual AI)](https://arxiv.org/abs/2602.12247) · [ExtractBench (LlamaIndex)](https://github.com/run-llama/ExtractBench) · Artificial Analysis open-weights & API index (Dec 2026).

> **Hardware & runtime notes:**
> - `carte-gpu02` (RTX 3060, Ampere SM 8.6) lacks native FP8 tensor cores — use BF16 for small models or AWQ/INT4 for 9B–15B models.
> - Brand-new Nov/Dec 2026 architectures (`Qwen/Qwen4-35B-A3B` with Gated DeltaNet + QSA + 20.5B per-layer N-gram embeddings; `thinkingmachines/Inkling-2-Mini` looped MoE) must be checked against `avail_wheels 'vllm*'` on Nibi and local `mlx-lm` support before committing; keep `Qwen3.8` / `Gemma 4` as battle-tested fallbacks if wheelhouse support lags.
> - **Why `Amazon-FMR/Ergo` (Dec 1, 2026) is API-only here:** At 1.1T total parameters (55B active, ~626 GB checkpoint), it does not fit on any v1 local or single-H100 tier (or even a single 4×H100 node without extreme quantization), so it belongs in the commercial/hosted API shootout rather than self-hosted v1 tiers.

| Tier | Primary candidates to test | Licence | Runtime | Notes |
| --- | --- | --- | --- | --- |
| Laptop (24 GB Mac) | `thinkingmachines/Inkling-2-Mini` (4-bit) · `google/gemma-4-12b-it` (4-bit) · `MiniCPM5-15B` / `Qwen3.5-9B` | Apache-2.0 | `mlx-lm` / `llama.cpp` | `Inkling-2-Mini` (26.4B total / 3.4B active looped MoE, Nov 2026) fits ~14–16 GB at 4-bit; check memory pressure on 24 GB unified RAM vs 12B/9B dense. |
| Desktop GPU (12 GB, `carte-gpu02`) | `google/gemma-4-12b-it` (AWQ/INT4) · `MiniCPM5-15B` (4-bit) · `Qwen3.5-9B` (AWQ/INT4) · `google/gemma-4-4b-it` (BF16) | Apache-2.0 | `vLLM` | Verify KV-cache room on 12 GB VRAM with guided JSON decoding (`structured_outputs`) on 3k–8k token inputs. |
| Workstation (48 GB, `carte-gpu01`) | `Qwen/Qwen4-35B-A3B` (FP8/4-bit) · `thinkingmachines/Inkling-2-Mini` (FP8/BF16) · `google/gemma-4-26B-A4B-it` · `Qwen3.8` (27B FP8) | Apache-2.0 | `vLLM` | Note `Qwen4-35B-A3B` has ~20.5B per-layer N-gram embeddings in addition to 35B MoE weights — verify actual VRAM footprint on 48 GB before assuming FP8 fits. |
| Single H100 (80 GB, Nibi) | `Qwen/Qwen4-35B-A3B` · `Qwen3.8` (27B / Flash Next, ~89.8% ExtractBench F1) · `google/gemma-4-31B-it` · `DeepSeek V4.1 Flash` (~87.1% F1) | Apache-2.0 / MIT | `vLLM` | Check Nibi's CVMFS `vllm` wheel support first; compare schema accuracy and tokens/sec in a 30-min H100 shootout. |
| Budget API | Verify live dated IDs: `gpt-6-luna` · `claude-haiku-5-5` · `gemini-3.8-flash` · hosted open-weights (`DeepSeek V4.1 Flash` / `Qwen4-35B-A3B` / `Amazon Ergo` on Bedrock/serverless) | Commercial API | API | Compare total cost including observed reasoning tokens and 50% batch discounts on `samples/extraction.jsonl`. |
| Frontier API | Verify live dated IDs: `gpt-6.1/6.2` (`Sol`/`Terra`) · `claude-sonnet-5-5` · `gemini-4-neon` · `Amazon Ergo` (Bedrock) · `Kimi K3.1 Pro` | Commercial API | API | Top ExtractBench general API cluster (~94–95% Value F1); document clearly when frontier quality justifies 10–20× cost over Budget API or Nibi H100. |
