# Carte Model Guide: Spec

Dec 10, 2026 · @Alex Olson

## Overview

The **Carte Model Guide** is a public recommendations page (and companion write-up) helping students and researchers pick an AI model for common research tasks based on their hardware or API budget.

Existing sources don't solve this well: LLM advice lags behind new releases, public leaderboards churn constantly, and neither tells you what actually runs on a student's laptop or an Alliance cluster node. Because Alliance clusters serve researchers across Canada, the cluster guidance is useful well beyond U of T.

The guide covers batch, programmatic workflows where a researcher calls a model from code over their own data. It skips interactive tools like chatbots and coding assistants (e.g., Claude Code).

## Tasks

The guide is structured as a grid of **tasks × hardware/API tiers**. Each cell gives one recommended pick (plus an occasional runner-up if there's a clear trade-off like speed or a permissive licence). Neighbouring tiers often share a pick—bigger hardware doesn't require a bigger model—and one general model can cover multiple tasks, so the whole grid should only need about 10–15 models.

| Task | Job | Approach | Target |
| --- | --- | --- | --- |
| Embeddings & retrieval | Vectorize text for search, clustering, and similarity | Recommended pick | v1 |
| Information extraction | Pull structured fields, entities, or relations out of text | Recommended pick | v1 |
| Summarization | Condense one or many documents | Side-by-side examples | v1 |
| Classification & labelling | Assign items to fixed categories | Recommended pick | v2 |
| Document parsing | Turn PDFs, scans, tables, and figures into clean text/data | Recommended pick | v2 |
| Image captioning | Describe images, charts, or diagrams | Side-by-side examples | v2 |

**Deferred for later:** image embeddings, LLM-as-a-judge, transcription, synthetic data generation, fine-tuning picks, and domain-specific scientific models.

## Hardware and API tiers

Hardware tiers are grouped by available memory rather than specific GPU models, so the structure holds up as cluster hardware rotates. Carte has test machines for all three local tiers.

| Tier | Model memory | Test hardware |
| --- | --- | --- |
| Laptop | 24 GB unified memory | Alex's M5 Pro MacBook |
| Desktop GPU | 12 GB VRAM | `carte-gpu02` (RTX 3060) |
| Workstation | 48 GB VRAM | `carte-gpu01` (RTX PRO 5000) |
| Partial Alliance GPU (MIG) | 10, 20, or 40 GB | Fir, Nibi, or Rorqual |
| Single H100 | 80 GB | Fir, Nibi, Rorqual, or Trillium |
| Four-H100 node | 320 GB | Fir or Trillium |
| Budget API | — | Commercial API (task-dependent) |
| Frontier API | — | Commercial API (with notes on when it's worth the cost) |

### Practical notes on tiers

- **Local machines:** Included because researchers prototype locally and some data can't leave the machine. Mac picks should state the minimum recommended total RAM since macOS reserves part of unified memory. Windows/Linux laptops with discrete GPUs map to the desktop column by VRAM. CPU-only machines are skipped in v1.
- **Portability:** Mac and NVIDIA setups don't carry over to each other, and splitting a model across 4×H100 doesn't behave like a single 320 GB GPU. Only list a pick as expected to work on a larger tier if it uses the same weights and runtime.
- **Alliance MIG slices:** [Fir, Nibi, and Rorqual offer MIG slices](https://docs.alliancecan.ca/wiki/Multi-Instance_GPU) (10, 20, and 40 GB at 1/8, 2/8, and 3/8 compute, one slice per job via `--gpus=NAME:1`). Using the smallest slice that fits saves group priority; check exact slice names on each cluster during testing. [Trillium](https://docs.scinet.utoronto.ca/index.php/Slurm) does not offer MIG—only 1 or 4 GPUs per node.
- **Upcoming Trillium additions:** SciNet's [Trillium AI expansion](https://education.scinet.utoronto.ca/pluginfile.php/112818/mod_resource/content/1/cocobrillium_handout.pdf) adds 52 nodes with 8×180 GB B200s (requestable as 1 GPU or a full node, expected in the 2027 allocation cycle) plus a free, rate-limited hosted model service accessible from within the SciNet data centre. Add both as tiers once they're live.

## What each recommendation includes

Each pick should give a researcher enough to go straight to a working run:

- **Model, licence, and exact version:** Official Hugging Face repo (so people avoid random re-uploads), quantization, and runtime (`vLLM` on NVIDIA, `MLX` or `llama.cpp` on Mac, dedicated tools like `Docling` or `Marker` for PDFs). For APIs, the provider, dated model ID, and key settings (e.g., reasoning effort, structured output). For embeddings, vector size, context limit, query prefix/instruction, and language support.
- **Verification status and date:** Whether Carte actually ran it on that tier (*Tested*, *Expected to work*, or *Unavailable*) and when it was last checked.
- **Why this pick:** Two or three sentences on the trade-offs, plus any obvious quirks (like formatting failures) and the smallest tier that handles the task well.
- **Rough resource and cost numbers:** Memory needed, rough throughput (tokens/sec or items/hour), tested input length, and ballpark USD cost for APIs.
- **Starter script:** A link to the script used to run it—for Alliance clusters, a working Slurm batch script.

## Picking and testing models

This is an editorial guide, not a benchmark paper. Picks are chosen by a person using good public task benchmarks where they exist, paired with hands-on sanity checks on real hardware.

- **Use task-specific benchmarks, not generic leaderboards:** High general "intelligence" scores don't predict extraction or OCR quality. Good starting references include [MTEB English v2](https://huggingface.co/spaces/mteb/leaderboard) (retrieval and clustering subsets) for embeddings, OmniDocBench and [olmOCR-Bench](https://huggingface.co/datasets/allenai/olmOCR-bench) for document parsing, and [ExtractBench](https://arxiv.org/abs/2602.12247) / [LlamaIndex ExtractBench](https://github.com/run-llama/ExtractBench) as point-in-time references for extraction. Where no current benchmark fits, say so plainly and make a practical call based on speed, memory, licence, and hands-on testing.
- **Run a quick smoke test:** Before recommending a configuration, run it on a small set of representative inputs (including a few tricky or long ones) to confirm it loads, fits in memory, follows the required output format, and produces sensible results. Record rough memory usage, speed, and (for APIs) actual token usage including any reasoning tokens.
- **Use real cluster workflows:** On Alliance clusters, run the smoke test as a Slurm batch job under default priority and publish that job script. Compute nodes on [Rorqual](https://docs.mila.quebec/technical_reference/clusters/drac/) and Trillium have no internet access, so starter scripts should download weights on a login node to project or scratch space (not home). On `carte-gpu01`/`02`, run via Slurm; on the MacBook, run plugged in.
- **Show examples for subjective tasks:** Summarization and image captioning are hard to score reliably without human grading. Instead of inventing scores, show unedited outputs side by side on ~4–5 shared, openly licensed inputs (e.g., a dense paper, a long report, a chart, a technical diagram) alongside memory, speed, and cost so readers can judge fit for themselves. For v1, reuse the language models already tested for extraction to avoid extra work.
- **Standard caveat:** Remind readers to test any pick on a small sample of their own data before scaling up.

## Costs, licences, and data rules

- **API costs:** Per-token rates alone are misleading once reasoning tokens, system prompts, and batch/caching discounts kick in. Show ballpark USD cost for a concrete reference job alongside the per-token price, noting when prices were checked:
  - *Embeddings:* 100k passages (500 tokens each)
  - *Classification:* 10k abstracts (500 in / 20 out)
  - *Extraction:* 10k abstracts (500 in / 200 out)
  - *Document parsing:* 500 PDFs (20 pages each)
  - *Summarization:* 1k reports (10k in / 500 out)
  - *Captioning:* 10k images (100 out)
- **Local/cluster runtime estimates:** Give rough order-of-magnitude job time (enough to tell a 2-hour job from a 200-hour job), noting that model loading and queue wait add overhead.
- **Licences and versions:** Flag non-commercial licence restrictions (important for industry partners) and always list exact model versions / dated API IDs so researchers can cite what they used.
- **Data residency:** Don't write Carte-specific policy. Link directly to U of T InfoSec's [Use artificial intelligence intelligently](https://security.utoronto.ca/governance/guidelines/use-ai-intelligently/) guideline and [Data Classification Standard](https://security.utoronto.ca/governance/standards/data-classification-standard/). Note that commercial APIs count as external tools, and running locally or on an Alliance cluster still requires following university and ethics/partner rules for restricted data.

## Publishing and upkeep

Keep the workflow light enough for one person to maintain in **2–3 hours a month**.

- **One Git repo:** Store the picks, hardware tiers, starter scripts, and sample outputs in a single public repo that builds a standalone page (linked from the Carte site). Also publish the picks as plain text and JSON at a stable URL so LLMs with web search can pull current recommendations. Keep `hardware.yaml` structured so Carte's Alliance cluster skill can read the same file.
- **Monthly refresh:** A Carte RA does a quick monthly pass—scanning for notable new models, deprecated APIs, or major price shifts—and only re-tests configurations that changed (plus a quick sanity re-run on API picks if needed). Mark withdrawn models unavailable right away.
- **Changelog:** Keep a simple dated changelog on the page and review picks via PR so changes are easy to trace. Flag picks as stale if they haven't been reviewed in ~60 days.

## Rollout

**v1 (launch):**
1. Set up the repo, page layout, and JSON/plain-text output.
2. Pick and smoke-test models for **embeddings** and **information extraction** on Carte's local machines (`carte-gpu01`, `carte-gpu02`, MacBook), API tiers, and **one Alliance H100** (including Slurm starter scripts).
3. Generate **summarization** side-by-side examples using the same language models.
4. Publish v1 and time the first monthly review to make sure upkeep stays within 2–3 hours.

**v2 (follow-up):**
- Add **classification**, **document parsing**, and **image captioning**.
- Add **MIG partial GPUs** and **4×H100** tiers (plus single B200 and SciNet's hosted service once live).

## Open questions

- [ ] Assign the Carte research associate who owns the monthly refresh.
- [ ] Before v2, pick which OmniDocBench version to reference and check whether Vectara's hallucination leaderboard is worth linking for summarization.
- [ ] Confirm with U of T how personal API keys are treated before finalizing the data residency note.

## Sources

*Note: The Alliance wiki blocked automated reads, so cluster details below should be spot-checked by hand before publishing. MIG details were read directly by Alex on Dec 10, 2026.*

- [Fir announcement, Digital Research Alliance of Canada](https://alliancecan.ca/en/latest/news/supercomputer-fir-now-fully-operational)
- [The Trillium supercomputer, SciNet](https://scinethpc.ca/trillium/)
- [AI Expansion of the Trillium Cluster, SciNet (Oct 21, 2026)](https://education.scinet.utoronto.ca/pluginfile.php/112818/mod_resource/content/1/cocobrillium_handout.pdf)
- [Trillium, Alliance documentation](https://docs.alliancecan.ca/wiki/Trillium)
- [Slurm on Trillium, SciNet documentation](https://docs.scinet.utoronto.ca/index.php/Slurm)
- [Multi-Instance GPU, Alliance documentation](https://docs.alliancecan.ca/wiki/Multi-Instance_GPU)
- [Alliance clusters, Mila documentation](https://docs.mila.quebec/technical_reference/clusters/drac/)
- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- [ExtractBench (Contextual AI)](https://arxiv.org/abs/2602.12247) · [ExtractBench (LlamaIndex)](https://github.com/run-llama/ExtractBench)
- [olmOCR-Bench (AI2)](https://huggingface.co/datasets/allenai/olmOCR-bench)
- [Use artificial intelligence intelligently, U of T InfoSec](https://security.utoronto.ca/governance/guidelines/use-ai-intelligently/)
- [Data Classification Standard, U of T InfoSec](https://security.utoronto.ca/governance/standards/data-classification-standard/)
