# Carte Model Guide

Public recommendations page, machine-readable exports, and runnable starter scripts helping students and researchers pick AI models for batch research workflows across laptops, lab GPUs, Digital Research Alliance of Canada clusters, and commercial APIs.

See [docs/spec.md](docs/spec.md) for the full project specification.

## Structure

- `data/` — single source of truth YAML files:
  - `hardware.yaml` — hardware/API tiers and Alliance cluster registry (shared with Carte's Alliance HPC skills)
  - `tasks.yaml` — task definitions, reference workloads, and benchmarks
  - `picks.yaml` — model recommendations, verification dates, and starter script links
  - `summarization-examples.yaml` — unedited side-by-side summarization outputs
  - `changelog.yaml` — dated refresh log
- `src/` — Astro 7 static site matching Carte's design system (`carte-website`), plus build-time endpoints for `/recommendations.json`, `/recommendations.txt`, `/llms.txt`, and `/hardware.yaml`
- `scripts/` — runnable local, API, and Alliance Slurm starter scripts (starting with Nibi Single H100)
- `tests/` — schema and export validation tests

## Commands

```bash
npm install
npm test          # validate YAML schemas, script paths, staleness logic, and exports
npm run dev       # local Astro dev server
npm run build     # build static site + JSON/text/YAML exports into dist/
```
