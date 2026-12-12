#!/usr/bin/env python3
"""Unsaturated retrieval evaluation on BEIR SciFact (300 queries x 5,183 PubMed abstracts).

Usage:
  # 1. Prepare self-contained gzipped JSON cache (once, needs internet + pyarrow):
  .venv/bin/python scripts/bench/eval_scifact.py --prepare

  # 2. Evaluate an embedding backend (works offline on HPC once cache exists):
  python3 scripts/bench/eval_scifact.py \
    --backend openai --model text-embedding-3-large --tier frontier_api \
    --output results/scifact_openai_emb_large.json
"""

from __future__ import annotations

import argparse
import gzip
import inspect
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from smoke_test import approx_tokens, detect_peak_memory, http_post_json

DEFAULT_CACHE = REPO_ROOT / "results" / "benchmarks" / "scifact.json.gz"

HF_CORPUS_URL = "https://huggingface.co/datasets/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet"
HF_QUERIES_URL = "https://huggingface.co/datasets/BeIR/scifact/resolve/main/queries/queries-00000-of-00001.parquet"
HF_QRELS_URL = "https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/main/test.tsv"


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "carte-model-guide/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def prepare_cache(cache_path: Path) -> None:
    import io

    import pyarrow.parquet as pq  # type: ignore

    print("Downloading BEIR SciFact corpus, queries, and test qrels...", file=sys.stderr)
    corpus_tbl = pq.read_table(io.BytesIO(download_bytes(HF_CORPUS_URL)))
    queries_tbl = pq.read_table(io.BytesIO(download_bytes(HF_QUERIES_URL)))
    qrels_tsv = download_bytes(HF_QRELS_URL).decode("utf-8")

    qrels: dict[str, dict[str, int]] = {}
    for line in qrels_tsv.splitlines()[1:]:
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        qid, docid, score = parts[0], parts[1], int(parts[2])
        if score > 0:
            qrels.setdefault(qid, {})[docid] = score

    corpus: list[dict[str, str]] = []
    for row in corpus_tbl.to_pylist():
        doc_id = str(row["_id"])
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        combined = f"{title}\n{text}".strip() if title else text
        corpus.append({"id": doc_id, "text": combined})

    queries: list[dict[str, str]] = []
    for row in queries_tbl.to_pylist():
        qid = str(row["_id"])
        if qid in qrels:
            queries.append({"id": qid, "text": (row.get("text") or "").strip()})

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"corpus": corpus, "queries": queries, "qrels": qrels}
    with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    print(
        f"Saved {len(corpus)} corpus docs, {len(queries)} test queries, "
        f"{sum(len(v) for v in qrels.values())} qrels -> {cache_path}",
        file=sys.stderr,
    )


VOYAGE_BASE_URL = "https://ai.mongodb.com/v1"
# Per-request total-token caps from the Atlas Embedding API reference.
VOYAGE_REQUEST_TOKEN_CAPS = {
    "voyage-4-lite": 1_000_000,
    "voyage-3.5-lite": 1_000_000,
    "voyage-4": 320_000,
    "voyage-3.5": 320_000,
    "voyage-code-4": 320_000,
}


def voyage_max_tokens(model: str) -> int:
    return VOYAGE_REQUEST_TOKEN_CAPS.get(model, 120_000)


def voyage_chunks(texts: list[str], max_tokens: int, max_items: int = 1000):
    """Split texts into requests under the item cap and half the token cap (approx_tokens undercounts)."""
    budget = max_tokens // 2
    chunk: list[str] = []
    used = 0
    for t in texts:
        n = approx_tokens(t)
        if chunk and (len(chunk) >= max_items or used + n > budget):
            yield chunk
            chunk, used = [], 0
        chunk.append(t)
        used += n
    if chunk:
        yield chunk


def voyage_embed(
    model: str,
    texts: list[str],
    input_type: str,
    api_key: str,
    post=http_post_json,
    max_items: int = 1000,
) -> tuple[np.ndarray, int]:
    headers = {"Authorization": f"Bearer {api_key}"}
    vecs: list[list[float]] = []
    tokens = 0
    for chunk in voyage_chunks(texts, voyage_max_tokens(model), max_items):
        payload = {"model": model, "input": chunk, "input_type": input_type}
        resp = post(f"{VOYAGE_BASE_URL}/embeddings", payload, headers)
        vecs.extend(d["embedding"] for d in sorted(resp["data"], key=lambda d: d["index"]))
        tokens += int(resp.get("usage", {}).get("total_tokens") or 0)
    return np.asarray(vecs, dtype=np.float32), tokens


def chat_prefixed_prompts(texts: list[str], prefix: str, apply_chat_template: Any) -> list[dict[str, str]]:
    """Wrap each text in a chat turn whose system message is the retrieval prefix (Nemotron 3.5 Embed style)."""
    return [
        {
            "prompt": apply_chat_template(
                [
                    {"role": "system", "content": prefix},
                    {"role": "user", "content": [{"type": "text", "text": t}]},
                ],
                tokenize=False,
            )
        }
        for t in texts
    ]


def embed_texts(
    args: argparse.Namespace, corpus_texts: list[str], query_texts: list[str]
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    all_est_tokens = sum(approx_tokens(t) for t in corpus_texts) + sum(approx_tokens(t) for t in query_texts)
    prefixed_queries = [f"{args.query_prefix}{q}" if args.query_prefix else q for q in query_texts]

    t_load0 = time.perf_counter()
    usage_tokens = all_est_tokens

    if args.backend == "sentence_transformers":
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer(args.model, trust_remote_code=args.trust_remote_code)
        load_sec = time.perf_counter() - t_load0
        t0 = time.perf_counter()
        c_vecs = model.encode(
            corpus_texts, normalize_embeddings=True, batch_size=args.batch_size, show_progress_bar=False
        )
        if args.query_prompt_name:
            q_vecs = model.encode(
                query_texts,
                prompt_name=args.query_prompt_name,
                normalize_embeddings=True,
                batch_size=args.batch_size,
                show_progress_bar=False,
            )
        else:
            q_vecs = model.encode(
                prefixed_queries, normalize_embeddings=True, batch_size=args.batch_size, show_progress_bar=False
            )
        inf_sec = time.perf_counter() - t0
        return np.asarray(c_vecs, dtype=np.float32), np.asarray(q_vecs, dtype=np.float32), load_sec, inf_sec, usage_tokens

    if args.backend == "vllm":
        from vllm import LLM  # type: ignore
        from vllm.engine.arg_utils import EngineArgs  # type: ignore

        engine_params = inspect.signature(EngineArgs.__init__).parameters
        llm_kwargs: dict[str, Any] = {
            "model": args.model,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "trust_remote_code": args.trust_remote_code,
        }
        if "runner" in engine_params:
            llm_kwargs["runner"] = "pooling"
        elif "task" in engine_params:
            llm_kwargs["task"] = "embed"
        if args.max_model_len:
            llm_kwargs["max_model_len"] = args.max_model_len
        if args.dtype:
            llm_kwargs["dtype"] = args.dtype
        if args.enforce_eager:
            llm_kwargs["enforce_eager"] = True
        if args.pooler_json:
            from vllm.config import PoolerConfig  # type: ignore

            llm_kwargs["pooler_config"] = PoolerConfig(**json.loads(args.pooler_json))
        llm = LLM(**llm_kwargs)
        load_sec = time.perf_counter() - t_load0
        t0 = time.perf_counter()
        if args.doc_system_prefix or args.query_system_prefix:
            from transformers import AutoProcessor  # type: ignore

            template = AutoProcessor.from_pretrained(args.model).apply_chat_template
            no_special = {"tokenization_kwargs": {"add_special_tokens": False}}
            c_out = llm.embed(chat_prefixed_prompts(corpus_texts, args.doc_system_prefix, template), **no_special)
            q_out = llm.embed(chat_prefixed_prompts(query_texts, args.query_system_prefix, template), **no_special)
        else:
            c_out = llm.embed(corpus_texts)
            q_out = llm.embed(prefixed_queries)
        c_vecs = np.asarray([o.outputs.embedding for o in c_out], dtype=np.float32)
        q_vecs = np.asarray([o.outputs.embedding for o in q_out], dtype=np.float32)
        inf_sec = time.perf_counter() - t0
        return c_vecs, q_vecs, load_sec, inf_sec, usage_tokens

    if args.backend == "openai":
        base_url = (args.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        api_key = os.environ.get(args.api_key_env or "OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY before running openai backend")
        headers = {"Authorization": f"Bearer {api_key}"}
        load_sec = 0.0
        t0 = time.perf_counter()
        usage_tokens = 0

        def call_batched(texts: list[str], input_type: str | None) -> np.ndarray:
            nonlocal usage_tokens
            vecs: list[list[float]] = []
            chunk_sz = args.batch_size
            for i in range(0, len(texts), chunk_sz):
                chunk = [t[:20000] for t in texts[i : i + chunk_sz]]
                payload: dict[str, Any] = {"model": args.model, "input": chunk}
                if input_type:  # asymmetric models on OpenAI-compatible hosts (e.g. NVIDIA) require it
                    payload["input_type"] = input_type
                resp = http_post_json(f"{base_url}/embeddings", payload, headers)
                data_sorted = sorted(resp["data"], key=lambda d: d["index"])
                vecs.extend(d["embedding"] for d in data_sorted)
                usage_tokens += int(resp.get("usage", {}).get("total_tokens") or 0)
            return np.asarray(vecs, dtype=np.float32)

        c_vecs = call_batched(corpus_texts, getattr(args, "doc_input_type", None))
        q_vecs = call_batched(prefixed_queries, getattr(args, "query_input_type", None))
        inf_sec = time.perf_counter() - t0
        if usage_tokens == 0:
            usage_tokens = all_est_tokens
        return c_vecs, q_vecs, load_sec, inf_sec, usage_tokens

    if args.backend == "gemini":
        api_key = os.environ.get(args.api_key_env or "GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running gemini backend")
        headers = {"x-goog-api-key": api_key}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:batchEmbedContents"
        load_sec = 0.0
        t0 = time.perf_counter()

        def call_batched(texts: list[str], task_type: str) -> np.ndarray:
            vecs: list[list[float]] = []
            chunk_sz = min(args.batch_size, 100)
            for i in range(0, len(texts), chunk_sz):
                chunk = texts[i : i + chunk_sz]
                reqs = [
                    {
                        "model": f"models/{args.model}",
                        "taskType": task_type,
                        "content": {"parts": [{"text": t[:16000]}]},
                    }
                    for t in chunk
                ]
                resp = http_post_json(url, {"requests": reqs}, headers)
                vecs.extend(e["values"] for e in resp["embeddings"])
            return np.asarray(vecs, dtype=np.float32)

        c_vecs = call_batched(corpus_texts, "RETRIEVAL_DOCUMENT")
        q_vecs = call_batched(query_texts, "RETRIEVAL_QUERY")
        inf_sec = time.perf_counter() - t0
        return c_vecs, q_vecs, load_sec, inf_sec, all_est_tokens

    if args.backend == "voyage":
        api_key = os.environ.get(args.api_key_env or "VOYAGE_API_KEY", "")
        if not api_key:
            raise RuntimeError("Set VOYAGE_API_KEY before running voyage backend")
        t0 = time.perf_counter()
        # input_type adds Voyage's own retrieval prompts, so queries are sent unprefixed.
        c_vecs, c_tok = voyage_embed(args.model, corpus_texts, "document", api_key)
        q_vecs, q_tok = voyage_embed(args.model, query_texts, "query", api_key)
        inf_sec = time.perf_counter() - t0
        return c_vecs, q_vecs, 0.0, inf_sec, (c_tok + q_tok) or all_est_tokens

    raise ValueError(f"Unsupported backend: {args.backend}")


def compute_ir_metrics(
    corpus_ids: list[str],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    c_vecs: np.ndarray,
    q_vecs: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    c_norm = c_vecs / np.maximum(np.linalg.norm(c_vecs, axis=1, keepdims=True), 1e-12)
    q_norm = q_vecs / np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)
    sims = q_norm @ c_norm.T

    ndcgs: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    top1s: list[float] = []

    for qi, qid in enumerate(query_ids):
        rel_map = qrels[qid]
        row = sims[qi]
        top_idx = np.argpartition(-row, kth=min(k, len(corpus_ids) - 1))[:k]
        top_idx = top_idx[np.argsort(-row[top_idx])]

        dcg = 0.0
        hits = 0
        rr = 0.0
        for rank, idx in enumerate(top_idx, start=1):
            rel = rel_map.get(corpus_ids[int(idx)], 0)
            if rel > 0:
                dcg += (2**rel - 1) / math.log2(rank + 1)
                hits += 1
                if rr == 0.0:
                    rr = 1.0 / rank
        ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
        idcg = sum((2**r - 1) / math.log2(rank + 1) for rank, r in enumerate(ideal_rels, start=1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        recalls.append(hits / max(len(rel_map), 1))
        mrrs.append(rr)
        top1s.append(1.0 if rel_map.get(corpus_ids[int(top_idx[0])], 0) > 0 else 0.0)

    return {
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4),
        f"recall@{k}": round(float(np.mean(recalls)), 4),
        f"mrr@{k}": round(float(np.mean(mrrs)), 4),
        "top1_acc": round(float(np.mean(top1s)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BEIR SciFact unsaturated retrieval benchmark.")
    parser.add_argument("--prepare", action="store_true", help="Download and build scifact.json.gz cache.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE), help="Path to scifact.json.gz cache.")
    parser.add_argument("--backend", choices=["vllm", "sentence_transformers", "openai", "gemini", "voyage"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--doc-input-type", default=None, help="openai backend: input_type for passages (e.g. passage).")
    parser.add_argument("--query-input-type", default=None, help="openai backend: input_type for queries (e.g. query).")
    parser.add_argument("--query-prompt-name", default=None)
    parser.add_argument("--doc-system-prefix", default="", help="vllm: chat-template system prefix for passages.")
    parser.add_argument("--query-system-prefix", default="", help="vllm: chat-template system prefix for queries.")
    parser.add_argument("--pooler-json", default="", help='vllm: PoolerConfig kwargs, e.g. {"pooling_type": "MEAN"}.')
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    cache_path = Path(args.cache)
    if args.prepare:
        prepare_cache(cache_path)
        if not args.backend:
            return

    if not args.backend or not args.model or not args.tier or not args.output:
        parser.error("--backend, --model, --tier, and --output are required unless only --prepare is set.")

    if not cache_path.exists():
        raise FileNotFoundError(f"SciFact cache missing at {cache_path}. Run with --prepare first.")

    with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)

    corpus_ids = [d["id"] for d in data["corpus"]]
    corpus_texts = [d["text"] for d in data["corpus"]]
    query_ids = [q["id"] for q in data["queries"]]
    query_texts = [q["text"] for q in data["queries"]]
    qrels = data["qrels"]

    c_vecs, q_vecs, load_sec, inf_sec, tokens = embed_texts(args, corpus_texts, query_texts)
    metrics = compute_ir_metrics(corpus_ids, query_ids, qrels, c_vecs, q_vecs, k=10)

    summary = {
        "benchmark": "BEIR/scifact",
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "dimensions": int(c_vecs.shape[1]),
        "corpus_size": len(corpus_ids),
        "queries_size": len(query_ids),
        "tokens_processed": tokens,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 2),
        "tokens_per_sec": round(tokens / max(inf_sec, 1e-6), 1),
        "metrics": metrics,
        "memory": detect_peak_memory(),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
