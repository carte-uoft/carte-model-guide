#!/usr/bin/env python3
"""Run side-by-side image captioning benchmark on samples/captioning.jsonl.

Supports:
  - mlx_vlm  (Apple Silicon MacBook)
  - vllm     (NVIDIA workstation / cluster GPUs)
  - openai   (GPT-6 Vision, with optional --service-tier flex)
  - anthropic (Claude 5.5 Vision)
  - gemini   (Gemini 4 Vision)

Records unedited outputs, actual image input / output / reasoning token counts,
speed (images/sec & output tok/s), memory, and 10k-image (100 out) estimates.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import resource
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_PATH = REPO_ROOT / "samples" / "captioning.jsonl"
PROMPT_TEXT = (
    "Describe this image for a technical researcher in 80-120 words. "
    "State what kind of visual it is, the main axes, labels, or spatial structure visible, "
    "and the key quantitative or visual takeaways without inventing any numbers or labels not shown."
)
REF_IMAGES = 10_000
REF_OUT_TOKENS = 100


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


def mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "application/octet-stream"


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 180) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(5):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(45, 2 ** attempt))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            time.sleep(min(30, 2 ** attempt))
    raise last_err or RuntimeError("Request failed")


def run_mlx_vlm(model_id: str, items: list[dict[str, Any]], max_tokens: int) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    t0 = time.perf_counter()
    model, processor = load(model_id)
    config = model.config
    load_sec = time.perf_counter() - t0

    records = []
    for item in items:
        img_path = str(REPO_ROOT / item["image_path"])
        formatted = apply_chat_template(processor, config, PROMPT_TEXT, num_images=1)
        t1 = time.perf_counter()
        res = generate(
            model,
            processor,
            formatted,
            image=[img_path],
            max_tokens=max_tokens,
            temperature=0.0,
            verbose=False,
        )
        dt = time.perf_counter() - t1
        text = res.text if hasattr(res, "text") else str(res)
        in_tok = int(getattr(res, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(res, "generation_tokens", 0) or len(text.split()) * 1.3)
        records.append({
            "id": item["id"],
            "title": item["title"],
            "text": text.strip(),
            "latency_seconds": round(dt, 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": 0,
        })
        print(f"[mlx_vlm] {item['id']}: {out_tok} tok in {dt:.2f}s", flush=True)

    peak_gb = round(mx.get_peak_memory() / (1024 ** 3), 2)
    return records, load_sec, {"mlx_peak_gb": peak_gb}


def run_vllm(
    model_id: str,
    items: list[dict[str, Any]],
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    enforce_eager: bool,
    kv_cache_dtype: str | None,
    disable_thinking: bool,
    vllm_extra: dict[str, Any],
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": enforce_eager,
        "trust_remote_code": True,
        "limit_mm_per_prompt": {"image": 1, "video": 0},
    }
    if kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = kv_cache_dtype
    llm_kwargs.update(vllm_extra)

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t0

    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    records = []
    for item in items:
        img_path = REPO_ROOT / item["image_path"]
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        data_uri = f"data:{mime_for(img_path)};base64,{b64}"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": PROMPT_TEXT},
                ],
            }
        ]
        chat_kwargs: dict[str, Any] = {"messages": [messages], "sampling_params": sampling, "use_tqdm": False}
        if disable_thinking:
            chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
        t1 = time.perf_counter()
        outs = llm.chat(**chat_kwargs)
        dt = time.perf_counter() - t1
        o = outs[0]
        text = o.outputs[0].text.strip()
        in_tok = len(o.prompt_token_ids or [])
        out_tok = len(o.outputs[0].token_ids or [])
        records.append({
            "id": item["id"],
            "title": item["title"],
            "text": text,
            "latency_seconds": round(dt, 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": 0,
        })
        print(f"[vllm] {item['id']}: {in_tok} in / {out_tok} out in {dt:.2f}s", flush=True)

    used_gb, total_gb = nvidia_smi_mem_gb()
    return records, load_sec, {"nvidia_smi_used_gb": used_gb, "nvidia_smi_total_gb": total_gb}


def run_openai(model: str, items: list[dict[str, Any]], max_tokens: int, service_tier: str | None) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    records = []
    for item in items:
        img_path = REPO_ROOT / item["image_path"]
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        payload: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT_TEXT},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_for(img_path)};base64,{b64}"}},
                    ],
                }
            ],
        }
        if service_tier:
            payload["service_tier"] = service_tier
        t1 = time.perf_counter()
        resp = _http_post_json(url, payload, headers)
        dt = time.perf_counter() - t1
        msg = resp["choices"][0]["message"]["content"] or ""
        usage = resp.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        reason_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
        records.append({
            "id": item["id"],
            "title": item["title"],
            "text": msg.strip(),
            "latency_seconds": round(dt, 2),
            "input_tokens": in_tok,
            "output_tokens": max(0, out_tok - reason_tok),
            "reasoning_tokens": reason_tok,
        })
        print(f"[openai] {item['id']}: {in_tok} in / {out_tok} out ({reason_tok} reason) in {dt:.2f}s", flush=True)
    return records, 0.0, {"service_tier": service_tier or "default"}


def run_anthropic(model: str, items: list[dict[str, Any]], max_tokens: int) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY")
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    records = []
    for item in items:
        img_path = REPO_ROOT / item["image_path"]
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": mime_for(img_path), "data": b64},
                        },
                        {"type": "text", "text": PROMPT_TEXT},
                    ],
                }
            ],
        }
        t1 = time.perf_counter()
        resp = _http_post_json(url, payload, headers)
        dt = time.perf_counter() - t1
        parts = [b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text"]
        text = "\n".join(parts).strip()
        usage = resp.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        records.append({
            "id": item["id"],
            "title": item["title"],
            "text": text,
            "latency_seconds": round(dt, 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": 0,
        })
        print(f"[anthropic] {item['id']}: {in_tok} in / {out_tok} out in {dt:.2f}s", flush=True)
    return records, 0.0, {}


def run_gemini(model: str, items: list[dict[str, Any]], max_tokens: int) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    records = []
    for item in items:
        img_path = REPO_ROOT / item["image_path"]
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": mime_for(img_path), "data": b64}},
                        {"text": PROMPT_TEXT},
                    ],
                }
            ],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        t1 = time.perf_counter()
        resp = _http_post_json(url, payload, headers)
        dt = time.perf_counter() - t1
        cands = resp.get("candidates", [])
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        um = resp.get("usageMetadata", {})
        in_tok = int(um.get("promptTokenCount", 0))
        out_tok = int(um.get("candidatesTokenCount", 0))
        reason_tok = int(um.get("thoughtsTokenCount", 0))
        records.append({
            "id": item["id"],
            "title": item["title"],
            "text": text,
            "latency_seconds": round(dt, 2),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reason_tok,
        })
        print(f"[gemini] {item['id']}: {in_tok} in / {out_tok} out ({reason_tok} reason) in {dt:.2f}s", flush=True)
    return records, 0.0, {}


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark image captioning on samples/captioning.jsonl.")
    p.add_argument("--backend", required=True, choices=["mlx_vlm", "vllm", "openai", "anthropic", "gemini"])
    p.add_argument("--model", required=True)
    p.add_argument("--tier", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--service-tier", default="")
    p.add_argument("--price-in", type=float, default=0.0, help="Standard USD per 1M input tokens")
    p.add_argument("--price-out", type=float, default=0.0, help="Standard USD per 1M output tokens")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--kv-cache-dtype", default="")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--vllm-extra-json", default="{}")
    args = p.parse_args()

    items = [json.loads(line) for line in SAMPLES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    if args.backend == "mlx_vlm":
        records, load_sec, extra = run_mlx_vlm(args.model, items, args.max_tokens)
    elif args.backend == "vllm":
        records, load_sec, extra = run_vllm(
            args.model, items, args.max_tokens, args.max_model_len,
            args.gpu_memory_utilization, args.enforce_eager,
            args.kv_cache_dtype or None, args.disable_thinking, json.loads(args.vllm_extra_json),
        )
    elif args.backend == "openai":
        records, load_sec, extra = run_openai(args.model, items, args.max_tokens, args.service_tier or None)
    elif args.backend == "anthropic":
        records, load_sec, extra = run_anthropic(args.model, items, args.max_tokens)
    elif args.backend == "gemini":
        records, load_sec, extra = run_gemini(args.model, items, args.max_tokens)
    else:
        raise ValueError(args.backend)

    total_sec = sum(r["latency_seconds"] for r in records)
    total_in = sum(r["input_tokens"] for r in records)
    total_out = sum(r["output_tokens"] for r in records)
    total_reason = sum(r["reasoning_tokens"] for r in records)
    n = len(records)

    avg_in = total_in / max(n, 1)
    avg_out = total_out / max(n, 1)
    avg_reason = total_reason / max(n, 1)
    imgs_per_sec = round(n / max(total_sec, 1e-6), 3)
    out_tok_per_sec = round((total_out + total_reason) / max(total_sec, 1e-6), 1)
    used_gb = extra.get("nvidia_smi_used_gb") or nvidia_smi_mem_gb()[0]
    total_gb = extra.get("nvidia_smi_total_gb") or nvidia_smi_mem_gb()[1]

    # Reference job: 10k images (100 out) — scale measured latency proportionally to 100 visible out tokens
    scale_out = REF_OUT_TOKENS / max(avg_out, 1.0)
    est_sec_per_img = (total_sec / max(n, 1)) * min(max(scale_out, 0.5), 1.5)
    est_sec = REF_IMAGES * est_sec_per_img

    api_cost_usd = None
    cost_human = None
    if args.price_in > 0 or args.price_out > 0:
        # Scale billed output+reasoning tokens proportionally when targeting 100 visible output tokens
        reason_ratio = (avg_out + avg_reason) / max(avg_out, 1.0)
        billed_out_per_img = REF_OUT_TOKENS * reason_ratio
        api_cost_usd = round(
            (REF_IMAGES * avg_in / 1e6) * args.price_in
            + (REF_IMAGES * billed_out_per_img / 1e6) * args.price_out,
            2,
        )
        cost_human = fmt_usd(api_cost_usd)

    summary = {
        "__type__": "summary",
        "task": "image_captioning",
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "items_run": n,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(total_sec, 2),
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "avg_reasoning_tokens": round(avg_reason, 1),
        "images_per_sec": imgs_per_sec,
        "output_tokens_per_sec": out_tok_per_sec,
        "memory": {
            "nvidia_smi_used_gb": used_gb,
            "nvidia_smi_total_gb": total_gb,
            "mlx_peak_gb": extra.get("mlx_peak_gb", 0.0),
            "process_max_rss_gb": max_rss_gb(),
        },
        "reference_job": {
            "label": "10k images (100 out)",
            "estimated_seconds": round(est_sec, 1),
            "runtime_human": fmt_duration(est_sec),
            "api_cost_usd": api_cost_usd,
            "cost_human": cost_human,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(
        f"[done] {args.model} ({args.tier}): {imgs_per_sec} img/s, {out_tok_per_sec} tok/s, "
        f"avg_in={avg_in:.0f}, avg_out={avg_out:.0f}+{avg_reason:.0f}r, "
        f"10k={cost_human or summary['reference_job']['runtime_human']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
