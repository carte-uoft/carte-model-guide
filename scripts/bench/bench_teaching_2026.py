#!/usr/bin/env python3
"""Run isolated CPU-only classroom benchmarks for 2026 sub-1B / 8 GB laptop contenders.

Each invocation runs a single model in its own Python process so peak RSS RAM
is measured cleanly without interference from other models.
"""
from __future__ import annotations

import argparse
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
from eval_doc_parsing import ensure_dataset as ensure_ocr, evaluate_test
from eval_image_retrieval import ensure_dataset as ensure_arxiv, score_retrieval


def rss_gb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(raw / (1024 ** 3) if sys.platform == "darwin" else raw / (1024 ** 2), 2)


def run_emb(model_id: str, query_prefix: str, prompt_name: str | None, doc_prompt_name: str | None, dtype: str, batch_size: int, trust_remote_code: bool, max_seq_len: int | None) -> dict[str, Any]:
    import torch
    from sentence_transformers import SentenceTransformer

    cache = json.loads(gzip.open(REPO_ROOT / "results/benchmarks/scifact.json.gz", "rt", encoding="utf-8").read())
    c_ids = [c["id"] for c in cache["corpus"]]
    c_texts = [f"{c.get('title', '')} {c.get('text', '')}".strip() for c in cache["corpus"]]
    q_ids = [q["id"] for q in cache["queries"]]
    q_texts = [q["text"] for q in cache["queries"]]
    qrels = cache["qrels"]

    model_kwargs: dict[str, Any] = {}
    if dtype == "bfloat16":
        model_kwargs["torch_dtype"] = torch.bfloat16
    elif dtype == "float16":
        model_kwargs["torch_dtype"] = torch.float16
    elif dtype == "float32":
        model_kwargs["torch_dtype"] = torch.float32

    config_kwargs: dict[str, Any] = {}
    if "arctic-embed" in model_id.lower():
        config_kwargs["use_memory_efficient_attention"] = False
        config_kwargs["unpad_inputs"] = False

    t0 = time.perf_counter()
    model = SentenceTransformer(
        model_id,
        device="cpu",
        trust_remote_code=trust_remote_code,
        model_kwargs=model_kwargs if model_kwargs else None,
        config_kwargs=config_kwargs if config_kwargs else None,
    )
    if max_seq_len:
        model.max_seq_length = max_seq_len
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    if doc_prompt_name:
        c_vecs = model.encode(c_texts, prompt_name=doc_prompt_name, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    else:
        c_vecs = model.encode(c_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    if prompt_name:
        q_vecs = model.encode(q_texts, prompt_name=prompt_name, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    else:
        q_in = [f"{query_prefix}{q}" for q in q_texts] if query_prefix else q_texts
        q_vecs = model.encode(q_in, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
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

    passages_per_sec = round(len(c_texts) / max(inf_sec, 1e-6), 2)
    return {
        "task": "embeddings",
        "model": model_id,
        "dtype": dtype,
        "query_prefix": query_prefix or prompt_name or "",
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
        "recall_at_10": round(float(np.mean(r10s)), 4),
        "embed_dim": int(np.asarray(c_vecs).shape[1]),
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 2),
        "passages_per_sec_cpu": passages_per_sec,
        "est_1k_passages_sec": round(1000 / max(passages_per_sec, 1e-6), 1),
        "rss_gb": rss_gb(),
    }


def run_img(model_id: str, batch_size: int) -> dict[str, Any]:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    cache_dir = REPO_ROOT / "results/benchmarks/vidore_arxivqa"
    manifest = ensure_arxiv(cache_dir)
    corpus = manifest["corpus"]
    queries = manifest["queries"]
    qrels = manifest["qrels"]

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
        for start in range(0, len(corpus), batch_size):
            imgs = [Image.open(cache_dir / c["image_file"]).convert("RGB") for c in corpus[start : start + batch_size]]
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
    return {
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


def run_ocr(engine: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    manifest = ensure_ocr(REPO_ROOT / "results/benchmarks/olmocr_bench_30")
    pages = manifest["pages"]

    if engine == "pymupdf4llm":
        import pymupdf4llm

    t0 = time.perf_counter()
    cat_pass: dict[str, int] = {}
    cat_tot: dict[str, int] = {}
    tot_p = tot_n = 0
    for pg in pages:
        pdf_local = hf_hub_download("allenai/olmOCR-bench", f"bench_data/pdfs/{pg['pdf']}", repo_type="dataset", local_files_only=True)
        if engine == "pymupdf4llm":
            md = pymupdf4llm.to_markdown(pdf_local)
        elif engine == "pdftotext":
            md = subprocess.check_output(["pdftotext", "-layout", pdf_local, "-"], text=True, errors="replace")
        else:
            raise ValueError(engine)
        cat = pg["category"]
        for t in pg["tests"]:
            ok = evaluate_test(md, t)
            cat_tot[cat] = cat_tot.get(cat, 0) + 1
            cat_pass[cat] = cat_pass.get(cat, 0) + (1 if ok else 0)
            tot_n += 1
            tot_p += 1 if ok else 0
    sec = time.perf_counter() - t0
    by_cat = {c: round(cat_pass.get(c, 0) / max(cat_tot.get(c, 1), 1) * 100, 1) for c in sorted(cat_tot)}
    return {
        "task": "document_parsing",
        "model": f"{engine} (CPU)",
        "pass_rate": round(tot_p / max(tot_n, 1) * 100, 1),
        "tests_passed": tot_p,
        "num_tests": tot_n,
        "by_category": by_cat,
        "inference_seconds": round(sec, 2),
        "pages_per_sec_cpu": round(len(pages) / max(sec, 1e-6), 2),
        "rss_gb": rss_gb(),
    }


def run_clf(model_id: str, batch_size: int) -> dict[str, Any]:
    import torch
    from transformers import pipeline

    items = ensure_bio(REPO_ROOT / "results/benchmarks/biorxiv_10.jsonl")
    t0 = time.perf_counter()
    clf = pipeline("zero-shot-classification", model=model_id, device=-1, dtype=torch.float32)
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = []
    texts = [it["text"] for it in items]
    for start in range(0, len(texts), batch_size):
        outs = clf(
            texts[start : start + batch_size],
            candidate_labels=LABELS,
            hypothesis_template="This scientific abstract is about {}.",
            multi_label=False,
            batch_size=batch_size,
        )
        if isinstance(outs, dict):
            outs = [outs]
        preds.extend(o["labels"][0] for o in outs)
    inf_sec = time.perf_counter() - t1
    metrics = compute_metrics([it["label"] for it in items], preds)
    aps = round(len(items) / max(inf_sec, 1e-6), 2)
    return {
        "task": "classification",
        "model": model_id,
        "dtype": "float32",
        "metrics": metrics,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 2),
        "items_per_sec_cpu": aps,
        "est_200_abstracts_sec": round(200 / max(aps, 1e-6), 1),
        "rss_gb": rss_gb(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("emb")
    pe.add_argument("--model", required=True)
    pe.add_argument("--query-prefix", default="")
    pe.add_argument("--prompt-name", default=None)
    pe.add_argument("--doc-prompt-name", default=None)
    pe.add_argument("--dtype", default="float32")
    pe.add_argument("--batch-size", type=int, default=16)
    pe.add_argument("--max-seq-len", type=int, default=512)
    pe.add_argument("--trust-remote-code", action="store_true")
    pe.add_argument("--output", required=True)

    pi = sub.add_parser("img")
    pi.add_argument("--model", required=True)
    pi.add_argument("--batch-size", type=int, default=16)
    pi.add_argument("--output", required=True)

    po = sub.add_parser("ocr")
    po.add_argument("--engine", choices=["pymupdf4llm", "pdftotext"], required=True)
    po.add_argument("--output", required=True)

    pc = sub.add_parser("clf")
    pc.add_argument("--model", required=True)
    pc.add_argument("--batch-size", type=int, default=16)
    pc.add_argument("--output", required=True)

    args = p.parse_args()
    if args.cmd == "emb":
        res = run_emb(args.model, args.query_prefix, args.prompt_name, args.doc_prompt_name, args.dtype, args.batch_size, args.trust_remote_code, args.max_seq_len)
    elif args.cmd == "img":
        res = run_img(args.model, args.batch_size)
    elif args.cmd == "clf":
        res = run_clf(args.model, args.batch_size)
    else:
        res = run_ocr(args.engine)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
