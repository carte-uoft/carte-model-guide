#!/usr/bin/env python3
"""Run CPU-only classroom benchmarks for 8 GB student laptops (no GPU/MPS).

Measures exact accuracy, CPU speed, and peak RSS RAM on:
  1. BEIR SciFact (text embeddings): BAAI/bge-small-en-v1.5
  2. ViDoRe ArXivQA (image embeddings): google/siglip2-base-patch16-224
  3. BioRxiv-10 (classification): MoritzLaurer/ModernBERT-base-zeroshot-v2.0
  4. olmOCR-Bench-30 (document parsing): pdftotext (born-digital CPU baseline)
"""
from __future__ import annotations

import gzip
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

from eval_classification import LABELS, compute_metrics, ensure_dataset as ensure_bio
from eval_doc_parsing import evaluate_test, ensure_dataset as ensure_ocr
from eval_image_retrieval import ensure_dataset as ensure_arxiv, score_retrieval


def rss_gb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(raw / (1024 ** 3) if sys.platform == "darwin" else raw / (1024 ** 2), 2)


def run_bge_small_scifact() -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    cache = json.loads(gzip.open(REPO_ROOT / "results/benchmarks/scifact.json.gz", "rt", encoding="utf-8").read())
    c_ids = [c["id"] for c in cache["corpus"]]
    c_texts = [f"{c.get('title', '')} {c.get('text', '')}".strip() for c in cache["corpus"]]
    q_ids = [q["id"] for q in cache["queries"]]
    q_texts = [q["text"] for q in cache["queries"]]
    qrels = cache["qrels"]

    t0 = time.perf_counter()
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    c_vecs = model.encode(c_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q_vecs = model.encode(
        [f"Represent this sentence for searching relevant passages: {q}" for q in q_texts],
        batch_size=64, normalize_embeddings=True, show_progress_bar=False,
    )
    inf_sec = time.perf_counter() - t1

    sims = np.asarray(q_vecs, dtype=np.float32) @ np.asarray(c_vecs, dtype=np.float32).T
    ndcgs, r10s = [], []
    for qi, qid in enumerate(q_ids):
        rel = qrels[qid]
        order = np.argsort(-sims[qi])[:10]
        rels = [rel.get(c_ids[int(j)], 0) for j in order]
        dcg = sum((2 ** r - 1) / math.log2(rank + 1) for rank, r in enumerate(rels, 1))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum((2 ** r - 1) / math.log2(rank + 1) for rank, r in enumerate(ideal, 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        r10s.append(sum(1 for r in rels if r > 0) / max(len(rel), 1))

    # Approximate total tokens (~1.95M on SciFact corpus+queries)
    passages_per_sec = round(len(c_texts) / max(inf_sec, 1e-6), 1)
    res = {
        "task": "embeddings",
        "model": "BAAI/bge-small-en-v1.5",
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
        "recall_at_10": round(float(np.mean(r10s)), 4),
        "embed_dim": int(c_vecs.shape[1]),
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 2),
        "passages_per_sec_cpu": passages_per_sec,
        "est_1k_passages_sec": round(1000 / max(passages_per_sec, 1e-6), 1),
        "rss_gb": rss_gb(),
    }
    print("[cpu-emb]", res, flush=True)
    return res


def run_siglip2_base_cpu() -> dict[str, Any]:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    cache_dir = REPO_ROOT / "results/benchmarks/vidore_arxivqa"
    manifest = ensure_arxiv(cache_dir)
    corpus = manifest["corpus"]
    queries = manifest["queries"]
    qrels = manifest["qrels"]

    model_id = "google/siglip2-base-patch16-224"
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=torch.float32).to("cpu").eval()
    load_sec = time.perf_counter() - t0

    def _to_t(out: Any) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        return getattr(out, "pooler_output", None) if getattr(out, "pooler_output", None) is not None else out[0]

    t1 = time.perf_counter()
    img_chunks = []
    with torch.no_grad():
        for start in range(0, len(corpus), 32):
            imgs = [Image.open(cache_dir / c["image_file"]).convert("RGB") for c in corpus[start : start + 32]]
            inp = proc(images=imgs, return_tensors="pt")
            f = _to_t(model.get_image_features(**inp))
            f = f / f.norm(dim=-1, keepdim=True)
            img_chunks.append(f.numpy())
    img_sec = time.perf_counter() - t1

    q_chunks = []
    with torch.no_grad():
        for start in range(0, len(queries), 64):
            inp = proc(text=[q["text"] for q in queries[start : start + 64]], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            f = _to_t(model.get_text_features(**inp))
            f = f / f.norm(dim=-1, keepdim=True)
            q_chunks.append(f.numpy())

    img_vecs = np.concatenate(img_chunks, axis=0)
    q_vecs = np.concatenate(q_chunks, axis=0)
    metrics = score_retrieval([q["id"] for q in queries], q_vecs, [c["id"] for c in corpus], img_vecs, qrels)
    ips = round(len(corpus) / max(img_sec, 1e-6), 2)
    res = {
        "task": "image_embeddings",
        "model": model_id,
        "metrics": metrics,
        "embed_dim": int(img_vecs.shape[1]),
        "load_seconds": round(load_sec, 2),
        "image_encode_seconds": round(img_sec, 2),
        "images_per_sec_cpu": ips,
        "est_500_images_sec": round(500 / max(ips, 1e-6), 1),
        "rss_gb": rss_gb(),
    }
    print("[cpu-img-emb]", res, flush=True)
    return res


def run_modernbert_base_cpu() -> dict[str, Any]:
    from transformers import pipeline

    items = ensure_bio(REPO_ROOT / "results/benchmarks/biorxiv_10.jsonl")
    model_id = "MoritzLaurer/ModernBERT-base-zeroshot-v2.0"
    t0 = time.perf_counter()
    clf = pipeline("zero-shot-classification", model=model_id, device=-1)
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = []
    texts = [it["text"] for it in items]
    for start in range(0, len(texts), 16):
        outs = clf(texts[start : start + 16], candidate_labels=LABELS, hypothesis_template="This scientific abstract is about {}.", multi_label=False, batch_size=16)
        if isinstance(outs, dict):
            outs = [outs]
        preds.extend(o["labels"][0] for o in outs)
    inf_sec = time.perf_counter() - t1
    metrics = compute_metrics([it["label"] for it in items], preds)
    aps = round(len(items) / max(inf_sec, 1e-6), 2)
    res = {
        "task": "classification",
        "model": model_id,
        "metrics": metrics,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 2),
        "items_per_sec_cpu": aps,
        "est_200_abstracts_sec": round(200 / max(aps, 1e-6), 1),
        "rss_gb": rss_gb(),
    }
    print("[cpu-clf]", res, flush=True)
    return res


def run_pdftotext_olmocr() -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    manifest = ensure_ocr(REPO_ROOT / "results/benchmarks/olmocr_bench_30")
    pages = manifest["pages"]

    t0 = time.perf_counter()
    cat_pass: dict[str, int] = {}
    cat_tot: dict[str, int] = {}
    tot_p = tot_n = 0
    for pg in pages:
        pdf_local = hf_hub_download("allenai/olmOCR-bench", f"bench_data/pdfs/{pg['pdf']}", repo_type="dataset")
        md = subprocess.check_output(["pdftotext", "-layout", pdf_local, "-"], text=True, errors="replace")
        cat = pg["category"]
        for t in pg["tests"]:
            ok = evaluate_test(md, t)
            cat_tot[cat] = cat_tot.get(cat, 0) + 1
            cat_pass[cat] = cat_pass.get(cat, 0) + (1 if ok else 0)
            tot_n += 1
            tot_p += 1 if ok else 0
    inf_sec = time.perf_counter() - t0
    by_cat = {c: round(cat_pass.get(c, 0) / max(cat_tot.get(c, 1), 1) * 100, 1) for c in sorted(cat_tot)}
    res = {
        "task": "document_parsing",
        "model": "pdftotext (Poppler CPU)",
        "pass_rate": round(tot_p / max(tot_n, 1) * 100, 1),
        "tests_passed": tot_p,
        "num_tests": tot_n,
        "by_category": by_cat,
        "inference_seconds": round(inf_sec, 2),
        "pages_per_sec_cpu": round(len(pages) / max(inf_sec, 1e-6), 1),
    }
    print("[cpu-ocr]", res, flush=True)
    return res


def main() -> None:
    out = {
        "embeddings": run_bge_small_scifact(),
        "image_embeddings": run_siglip2_base_cpu(),
        "classification": run_modernbert_base_cpu(),
        "document_parsing": run_pdftotext_olmocr(),
    }
    p = REPO_ROOT / "results" / "teaching_cpu_benchmarks.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {p}", flush=True)


if __name__ == "__main__":
    main()
