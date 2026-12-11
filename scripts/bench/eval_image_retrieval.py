#!/usr/bin/env python3
"""Evaluate image/multimodal embedding models on ViDoRe ArXivQA (MIEB/MTEB).

Dataset: mteb/VidoreArxivQARetrieval (MIT license, 500 scientific figures from
arXiv papers x 500 technical text queries x 500 qrels).

Measures nDCG@10, Recall@1, Recall@5, Recall@10, MRR@10, encoding throughput
(images/sec), peak memory, and estimated time or cost for a 10k-image batch.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import resource
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "results" / "benchmarks" / "vidore_arxivqa"
REF_IMAGES = 10_000


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} sec"
    if seconds < 3600:
        return f"{seconds / 60:.0f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} hr"
    return f"{seconds / 86400:.1f} days"


def fmt_usd(usd: float) -> str:
    if usd < 10:
        return f"${usd:.2f}"
    return f"${usd:.0f}"


def nvidia_smi_mem_gb() -> tuple[float, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        used, total = [float(x.strip()) / 1024.0 for x in out.split(",")]
        return round(used, 2), round(total, 2)
    except Exception:
        return 0.0, 0.0


def max_rss_gb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(raw / (1024 ** 3), 2)
    return round(raw / (1024 ** 2), 2)


def ensure_dataset(cache_dir: Path, max_dim: int = 1024) -> dict[str, Any]:
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    from datasets import load_dataset
    from PIL import Image

    print("[dataset] Downloading mteb/VidoreArxivQARetrieval from Hugging Face...", flush=True)
    img_dir = cache_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds_corpus = load_dataset("mteb/VidoreArxivQARetrieval", "corpus", split="test")
    ds_queries = load_dataset("mteb/VidoreArxivQARetrieval", "queries", split="test")
    ds_qrels = load_dataset("mteb/VidoreArxivQARetrieval", "qrels", split="test")

    corpus: list[dict[str, Any]] = []
    for idx, row in enumerate(ds_corpus):
        cid = str(row["id"])
        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.open(io.BytesIO(img["bytes"]))
        img = img.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        rel_name = f"{idx:04d}_{cid.replace('/', '_')}.jpg"
        out_p = img_dir / rel_name
        img.save(out_p, "JPEG", quality=88)
        corpus.append({"id": cid, "image_file": f"images/{rel_name}", "width": img.width, "height": img.height})

    queries = [{"id": str(row["id"]), "text": str(row["text"])} for row in ds_queries]
    qrels: dict[str, dict[str, int]] = {}
    for row in ds_qrels:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = int(row["score"])
        if score > 0:
            qrels.setdefault(qid, {})[cid] = score

    manifest = {
        "dataset": "mteb/VidoreArxivQARetrieval",
        "licence": "MIT",
        "max_dim": max_dim,
        "corpus": corpus,
        "queries": queries,
        "qrels": qrels,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[dataset] Cached {len(corpus)} images and {len(queries)} queries at {cache_dir}", flush=True)
    return manifest


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def score_retrieval(
    q_ids: list[str],
    q_vecs: np.ndarray,
    c_ids: list[str],
    c_vecs: np.ndarray,
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    qn = l2_normalize(q_vecs)
    cn = l2_normalize(c_vecs)
    sims = qn @ cn.T  # (Q, C)

    ndcg10s, r1s, r5s, r10s, mrr10s = [], [], [], [], []
    for i, qid in enumerate(q_ids):
        rel_map = qrels.get(qid, {})
        if not rel_map:
            continue
        order = np.argsort(-sims[i])[:10]
        top_cids = [c_ids[j] for j in order]
        rels = [rel_map.get(cid, 0) for cid in top_cids]

        # Recall@k
        total_rel = len(rel_map)
        r1s.append(sum(1 for r in rels[:1] if r > 0) / total_rel)
        r5s.append(sum(1 for r in rels[:5] if r > 0) / total_rel)
        r10s.append(sum(1 for r in rels[:10] if r > 0) / total_rel)

        # MRR@10
        rr = 0.0
        for rank, r in enumerate(rels, start=1):
            if r > 0:
                rr = 1.0 / rank
                break
        mrr10s.append(rr)

        # nDCG@10
        dcg = sum((2 ** r - 1) / math.log2(rank + 1) for rank, r in enumerate(rels, start=1))
        ideal = sorted(rel_map.values(), reverse=True)[:10]
        idcg = sum((2 ** r - 1) / math.log2(rank + 1) for rank, r in enumerate(ideal, start=1))
        ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "ndcg_at_10": round(float(np.mean(ndcg10s)), 4),
        "recall_at_1": round(float(np.mean(r1s)), 4),
        "recall_at_5": round(float(np.mean(r5s)), 4),
        "recall_at_10": round(float(np.mean(r10s)), 4),
        "mrr_at_10": round(float(np.mean(mrr10s)), 4),
    }


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 120) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(6):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:400]
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504):
                wait = min(60, 2 ** attempt)
                print(f"[retry] HTTP {e.code}, sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            time.sleep(min(30, 2 ** attempt))
    raise last_err or RuntimeError("Request failed")


def run_gemini(
    model: str,
    image_paths: list[Path],
    query_texts: list[str],
    output_dim: int | None,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[str, Any]]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in environment")

    model_path = model if model.startswith("models/") else f"models/{model}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    # Embed images
    t0 = time.perf_counter()
    img_vecs: list[list[float]] = []
    # Keep per-request payload compact (images are ~80-150KB JPEG -> batch 16 at a time)
    img_bs = min(batch_size, 16)
    for start in range(0, len(image_paths), img_bs):
        chunk = image_paths[start : start + img_bs]
        reqs = []
        for p in chunk:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            r: dict[str, Any] = {
                "model": model_path,
                "content": {"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": b64}}]},
                "taskType": "RETRIEVAL_DOCUMENT",
            }
            if output_dim:
                r["outputDimensionality"] = output_dim
            reqs.append(r)
        resp = _http_post_json(url, {"requests": reqs}, headers)
        for emb in resp["embeddings"]:
            img_vecs.append(emb["values"])
        if (start // img_bs) % 5 == 0:
            print(f"[gemini] embedded {len(img_vecs)}/{len(image_paths)} images", flush=True)
    img_sec = time.perf_counter() - t0

    # Embed queries
    t1 = time.perf_counter()
    q_vecs: list[list[float]] = []
    q_bs = min(batch_size, 64)
    for start in range(0, len(query_texts), q_bs):
        chunk = query_texts[start : start + q_bs]
        reqs = []
        for q in chunk:
            r = {
                "model": model_path,
                "content": {"parts": [{"text": q}]},
                "taskType": "RETRIEVAL_QUERY",
            }
            if output_dim:
                r["outputDimensionality"] = output_dim
            reqs.append(r)
        resp = _http_post_json(url, {"requests": reqs}, headers)
        for emb in resp["embeddings"]:
            q_vecs.append(emb["values"])
    q_sec = time.perf_counter() - t1

    extra = {"api_image_price_usd": 0.00012, "api_batch_discount": 0.5}
    return np.array(img_vecs, dtype=np.float32), np.array(q_vecs, dtype=np.float32), 0.0, img_sec, q_sec, extra


VOYAGE_MM_URL = "https://ai.mongodb.com/v1/multimodalembeddings"
VOYAGE_PIXEL_PRICE_PER_B = 0.60  # USD per billion pixels, voyage-multimodal-3.5


def run_voyage(
    model: str,
    image_paths: list[Path],
    query_texts: list[str],
    batch_size: int,
    api_key: str | None = None,
    post=None,
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[str, Any]]:
    api_key = api_key or os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing VOYAGE_API_KEY in environment")
    post = post or _http_post_json
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    pixels = 0

    def embed(inputs: list[list[dict[str, str]]], input_type: str, bs: int) -> np.ndarray:
        nonlocal pixels
        vecs: list[list[float]] = []
        for start in range(0, len(inputs), bs):
            chunk = [{"content": c} for c in inputs[start : start + bs]]
            resp = post(VOYAGE_MM_URL, {"model": model, "inputs": chunk, "input_type": input_type}, headers)
            vecs.extend(d["embedding"] for d in sorted(resp["data"], key=lambda d: d["index"]))
            pixels += int(resp.get("usage", {}).get("image_pixels") or 0)
        return np.array(vecs, dtype=np.float32)

    t0 = time.perf_counter()
    img_inputs = []
    for p in image_paths:
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        img_inputs.append([{"type": "image_base64", "image_base64": f"data:{mime};base64,{b64}"}])
    img_vecs = embed(img_inputs, "document", min(batch_size, 16))
    img_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_vecs = embed([[{"type": "text", "text": q}] for q in query_texts], "query", min(batch_size, 64))
    q_sec = time.perf_counter() - t1

    extra = {"api_image_pixels": pixels, "api_pixel_price_per_b_usd": VOYAGE_PIXEL_PRICE_PER_B}
    return img_vecs, q_vecs, 0.0, img_sec, q_sec, extra


def run_sentence_transformers(
    model_id: str,
    image_paths: list[Path],
    query_texts: list[str],
    batch_size: int,
    query_prompt: str | None,
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[str, Any]]:
    import torch
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.perf_counter()
    st_kwargs: dict[str, Any] = {"trust_remote_code": True, "device": device}
    if device in ("cuda", "mps"):
        st_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    model = SentenceTransformer(model_id, **st_kwargs)
    load_sec = time.perf_counter() - t0

    # Some multimodal ST models (e.g. Mistral-Multimodal-Embed-1B) accept PIL images directly
    imgs = [Image.open(p).convert("RGB") for p in image_paths]
    t1 = time.perf_counter()
    img_vecs = model.encode(imgs, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    img_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    q_inputs = [f"{query_prompt}{q}" for q in query_texts] if query_prompt else query_texts
    q_vecs = model.encode(q_inputs, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    q_sec = time.perf_counter() - t2

    extra: dict[str, Any] = {"device": device}
    if device == "mps":
        try:
            extra["mps_peak_gb"] = round(torch.mps.driver_allocated_memory() / (1024 ** 3), 2)
        except Exception:
            pass
    return np.asarray(img_vecs, dtype=np.float32), np.asarray(q_vecs, dtype=np.float32), load_sec, img_sec, q_sec, extra


def run_siglip(
    model_id: str,
    image_paths: list[Path],
    query_texts: list[str],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[str, Any]]:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()
    load_sec = time.perf_counter() - t0

    def _to_tensor(out: Any) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            return out.image_embeds
        if hasattr(out, "text_embeds") and out.text_embeds is not None:
            return out.text_embeds
        return out[0]

    # Encode images
    t1 = time.perf_counter()
    img_chunks = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            pil_batch = [Image.open(p).convert("RGB") for p in image_paths[start : start + batch_size]]
            inputs = processor(images=pil_batch, return_tensors="pt").to(device)
            feats = _to_tensor(model.get_image_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            img_chunks.append(feats.float().cpu().numpy())
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    img_sec = time.perf_counter() - t1
    img_vecs = np.concatenate(img_chunks, axis=0)

    # Encode queries (SigLIP/SigLIP2 expects padding="max_length", truncation=True)
    t2 = time.perf_counter()
    q_chunks = []
    with torch.no_grad():
        for start in range(0, len(query_texts), batch_size):
            texts = query_texts[start : start + batch_size]
            inputs = processor(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
            feats = _to_tensor(model.get_text_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            q_chunks.append(feats.float().cpu().numpy())
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    q_sec = time.perf_counter() - t2
    q_vecs = np.concatenate(q_chunks, axis=0)

    extra: dict[str, Any] = {"device": device}
    if device == "mps":
        try:
            extra["mps_peak_gb"] = round(torch.mps.driver_allocated_memory() / (1024 ** 3), 2)
        except Exception:
            pass
    return img_vecs, q_vecs, load_sec, img_sec, q_sec, extra


def run_qwen3_vl_emb(
    model_id: str,
    image_paths: list[Path],
    query_texts: list[str],
    batch_size: int,
    query_instruction: str,
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[str, Any]]:
    """Run Qwen3-VL-Embedding-2B/8B via transformers with official last-token pooling."""
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, padding_side="right")
    model = AutoModel.from_pretrained(model_id, dtype=dtype, trust_remote_code=True).to(device).eval()
    load_sec = time.perf_counter() - t0

    def last_token_pool(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # Handle right-padded sequences cleanly
        flipped = attn_mask.flip(dims=[1])
        last_pos = flipped.argmax(dim=1)
        col = attn_mask.shape[1] - last_pos - 1
        row = torch.arange(last_hidden.shape[0], device=last_hidden.device)
        return last_hidden[row, col]

    def encode_messages(messages_list: list[list[dict[str, Any]]], imgs_list: list[Any] | None) -> np.ndarray:
        chunks = []
        with torch.no_grad():
            for start in range(0, len(messages_list), batch_size):
                sub_msgs = messages_list[start : start + batch_size]
                texts = [
                    processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                    for m in sub_msgs
                ]
                if imgs_list is not None:
                    sub_imgs = imgs_list[start : start + batch_size]
                    inputs = processor(text=texts, images=sub_imgs, padding=True, truncation=True, return_tensors="pt").to(device)
                else:
                    inputs = processor(text=texts, padding=True, truncation=True, return_tensors="pt").to(device)
                out = model(**inputs)
                hidden = out.last_hidden_state
                pooled = last_token_pool(hidden, inputs["attention_mask"])
                pooled = pooled / pooled.norm(dim=-1, keepdim=True)
                chunks.append(pooled.float().cpu().numpy())
                if (start // batch_size) % 10 == 0:
                    print(f"[qwen3_vl_emb] encoded {min(start + batch_size, len(messages_list))}/{len(messages_list)}", flush=True)
        return np.concatenate(chunks, axis=0)

    # Corpus images
    pil_images = [Image.open(p).convert("RGB") for p in image_paths]
    img_msgs = [
        [
            {"role": "system", "content": [{"type": "text", "text": "Represent the user's input."}]},
            {"role": "user", "content": [{"type": "image"}]},
        ]
        for _ in pil_images
    ]
    t1 = time.perf_counter()
    img_vecs = encode_messages(img_msgs, pil_images)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    img_sec = time.perf_counter() - t1

    # Text queries
    q_msgs = [
        [
            {"role": "system", "content": [{"type": "text", "text": query_instruction}]},
            {"role": "user", "content": [{"type": "text", "text": q}]},
        ]
        for q in query_texts
    ]
    t2 = time.perf_counter()
    q_vecs = encode_messages(q_msgs, None)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    q_sec = time.perf_counter() - t2

    extra: dict[str, Any] = {"device": device}
    if device == "mps":
        try:
            extra["mps_peak_gb"] = round(torch.mps.driver_allocated_memory() / (1024 ** 3), 2)
        except Exception:
            pass
    return img_vecs, q_vecs, load_sec, img_sec, q_sec, extra


def run_vllm_mm_embed(
    model_id: str,
    image_paths: list[Path],
    query_texts: list[str],
    max_model_len: int,
    gpu_memory_utilization: float,
    enforce_eager: bool,
    query_instruction: str,
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[str, Any]]:
    """Run Qwen3-VL-Embedding / multimodal embedding models via vLLM pooling runner."""
    from PIL import Image
    from vllm import LLM

    t0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        runner="pooling",
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enforce_eager=enforce_eager,
        trust_remote_code=True,
    )
    load_sec = time.perf_counter() - t0

    # Format prompts using Qwen3-VL chat format with <|image_pad|>
    img_inputs = []
    for p in image_paths:
        pil_img = Image.open(p).convert("RGB")
        prompt = (
            "<|im_start|>system\nRepresent the user's input.<|im_end|>\n"
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        img_inputs.append({"prompt": prompt, "multi_modal_data": {"image": pil_img}})

    t1 = time.perf_counter()
    img_outs = llm.embed(img_inputs)
    img_sec = time.perf_counter() - t1
    img_vecs = np.array([o.outputs.embedding for o in img_outs], dtype=np.float32)

    q_prompts = [
        f"<|im_start|>system\n{query_instruction}<|im_end|>\n"
        f"<|im_start|>user\n{q}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        for q in query_texts
    ]
    t2 = time.perf_counter()
    q_outs = llm.embed(q_prompts)
    q_sec = time.perf_counter() - t2
    q_vecs = np.array([o.outputs.embedding for o in q_outs], dtype=np.float32)

    return img_vecs, q_vecs, load_sec, img_sec, q_sec, {"runner": "vllm_pooling"}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate multimodal/image embedding models on ViDoRe ArXivQA.")
    p.add_argument("--prepare-only", action="store_true", help="Download and cache dataset locally, then exit.")
    p.add_argument("--backend", choices=["sentence_transformers", "siglip", "qwen3_vl_emb", "vllm", "gemini", "voyage"])
    p.add_argument("--model", help="HF repo, local path, or API model ID")
    p.add_argument("--tier", default="unknown")
    p.add_argument("--out", help="Output JSON summary path")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-items", type=int, default=0, help="Optional cap for quick debug runs (0 = full 500).")
    p.add_argument("--output-dim", type=int, default=0, help="Optional Matryoshka dimension (Gemini).")
    p.add_argument("--query-prompt", default="", help="Optional prefix for sentence-transformers text queries.")
    p.add_argument(
        "--query-instruction",
        default="Retrieve the scientific figure or chart that answers the user's question.",
        help="System instruction for Qwen3-VL-Embedding / VLM embedders.",
    )
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--cache-dir", default=str(CACHE_DIR))
    args = p.parse_args()

    cache_dir = Path(args.cache_dir)
    manifest = ensure_dataset(cache_dir)
    if args.prepare_only:
        return

    if not args.backend or not args.model or not args.out:
        p.error("--backend, --model, and --out are required unless --prepare-only is set.")

    corpus = manifest["corpus"]
    queries = manifest["queries"]
    qrels = manifest["qrels"]
    if args.max_items > 0:
        corpus = corpus[: args.max_items]
        valid_cids = {c["id"] for c in corpus}
        queries = [q for q in queries if any(cid in valid_cids for cid in qrels.get(q["id"], {}))]

    c_ids = [c["id"] for c in corpus]
    image_paths = [cache_dir / c["image_file"] for c in corpus]
    q_ids = [q["id"] for q in queries]
    query_texts = [q["text"] for q in queries]

    if args.backend == "gemini":
        img_vecs, q_vecs, load_sec, img_sec, q_sec, extra = run_gemini(
            args.model, image_paths, query_texts, args.output_dim or None, args.batch_size
        )
    elif args.backend == "voyage":
        img_vecs, q_vecs, load_sec, img_sec, q_sec, extra = run_voyage(
            args.model, image_paths, query_texts, args.batch_size
        )
    elif args.backend == "sentence_transformers":
        img_vecs, q_vecs, load_sec, img_sec, q_sec, extra = run_sentence_transformers(
            args.model, image_paths, query_texts, args.batch_size, args.query_prompt or None
        )
    elif args.backend == "siglip":
        img_vecs, q_vecs, load_sec, img_sec, q_sec, extra = run_siglip(
            args.model, image_paths, query_texts, args.batch_size
        )
    elif args.backend == "qwen3_vl_emb":
        img_vecs, q_vecs, load_sec, img_sec, q_sec, extra = run_qwen3_vl_emb(
            args.model, image_paths, query_texts, args.batch_size, args.query_instruction
        )
    elif args.backend == "vllm":
        img_vecs, q_vecs, load_sec, img_sec, q_sec, extra = run_vllm_mm_embed(
            args.model, image_paths, query_texts, args.max_model_len,
            args.gpu_memory_utilization, args.enforce_eager, args.query_instruction
        )
    else:
        raise ValueError(f"Unsupported backend: {args.backend}")

    metrics = score_retrieval(q_ids, q_vecs, c_ids, img_vecs, qrels)
    imgs_per_sec = round(len(image_paths) / max(img_sec, 1e-6), 2)
    q_per_sec = round(len(query_texts) / max(q_sec, 1e-6), 2)
    used_gb, total_gb = nvidia_smi_mem_gb()

    est_sec = REF_IMAGES / max(imgs_per_sec, 1e-6)
    api_cost_usd = None
    cost_human = None
    if args.backend == "gemini":
        api_cost_usd = round(REF_IMAGES * extra["api_image_price_usd"], 2)
        cost_human = fmt_usd(api_cost_usd)
    elif args.backend == "voyage" and extra["api_image_pixels"]:
        px_per_img = extra["api_image_pixels"] / len(image_paths)
        api_cost_usd = round(REF_IMAGES * px_per_img * extra["api_pixel_price_per_b_usd"] / 1e9, 2)
        cost_human = fmt_usd(api_cost_usd)

    result = {
        "benchmark": "ViDoRe ArXivQA (MIEB)",
        "dataset": manifest["dataset"],
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "num_images": len(image_paths),
        "num_queries": len(query_texts),
        "embed_dim": int(img_vecs.shape[1]),
        "metrics": metrics,
        "load_seconds": round(load_sec, 2),
        "image_encode_seconds": round(img_sec, 2),
        "query_encode_seconds": round(q_sec, 2),
        "images_per_sec": imgs_per_sec,
        "queries_per_sec": q_per_sec,
        "memory": {
            "nvidia_smi_used_gb": used_gb,
            "nvidia_smi_total_gb": total_gb,
            "mps_peak_gb": extra.get("mps_peak_gb", 0.0),
            "process_max_rss_gb": max_rss_gb(),
        },
        "reference_job": {
            "label": "10k images",
            "estimated_seconds": round(est_sec, 1),
            "runtime_human": fmt_duration(est_sec),
            "api_cost_usd": api_cost_usd,
            "cost_human": cost_human,
        },
        "extra": extra,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[done] {args.model} ({args.tier}): nDCG@10={metrics['ndcg_at_10']:.4f} "
        f"R@1={metrics['recall_at_1']:.4f} R@5={metrics['recall_at_5']:.4f} "
        f"({imgs_per_sec} img/s, {result['embed_dim']}d, 10k={cost_human or result['reference_job']['runtime_human']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
