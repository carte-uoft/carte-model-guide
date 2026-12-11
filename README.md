# Carte Model Guide

Public recommendations page (`https://carte.utoronto.ca/model-guide/`), machine-readable exports, and runnable starter scripts helping students and researchers pick AI models for batch research workflows across laptops, lab GPUs, Digital Research Alliance of Canada clusters, and commercial APIs.

See [docs/spec.md](docs/spec.md) for the full project specification.

## Structure

- `data/` — single source of truth YAML files:
  - `hardware.yaml` — hardware/API tiers and Alliance cluster registry (shared with Carte's Alliance HPC skills)
  - `tasks.yaml` — task definitions, reference workloads, and benchmarks
  - `picks.yaml` — model recommendations, verification dates, and starter script links
  - `benchmarks.yaml` — measured benchmark scores across tested models
  - `summarization-examples.yaml` — unedited side-by-side summarization outputs
  - `captioning-examples.yaml` — unedited side-by-side image captioning outputs
  - `teaching.yaml` — 8 GB CPU-only classroom picks (`/model-guide/teaching`)
  - `changelog.yaml` — dated refresh log
- `src/` — Astro 7 static site mounted at `/model-guide` matching Carte's design system (`carte-website`), plus build-time endpoints for `/model-guide/recommendations.json`, `/model-guide/recommendations.txt`, `/model-guide/llms.txt`, and `/model-guide/hardware.yaml`
- `examples/` — self-contained local and API starter scripts
- `scripts/` — Alliance Slurm scripts, teaching setup scripts, and benchmark runners
- `tests/` — schema, export, and benchmark harness validation tests
- `Dockerfile` & `Caddyfile` — static `caddy:alpine` container served behind `carte-website`'s Caddy proxy (`ghcr.io/carte-uoft/carte-model-guide:latest`)

## Commands

```bash
npm install
npm test          # validate YAML schemas, script paths, staleness logic, and exports
npm run dev       # local Astro dev server at http://localhost:4321/model-guide/
npm run build     # build static site + JSON/text/YAML exports into dist/
```
