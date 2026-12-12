#!/usr/bin/env python3
"""Evaluate zero-shot text classification on BioRxiv-10 (200 scientific abstracts, 10 classes).

Dataset: mteb/biorxiv-clustering-p2p (deterministic balanced sample of 20 abstracts
each across 10 overlapping life-science disciplines).

Supports:
  - zeroshot  (transformers NLI zero-shot pipeline, e.g. ModernBERT-large-zeroshot-v2.0)
  - gliclass  (knowledgator/gliclass-large-v3.0 single-pass zero-shot classifier)
  - mlx       (mlx_lm on Apple Silicon)
  - vllm      (vLLM with guided JSON enum output on NVIDIA GPUs)
  - openai    (GPT-6 with strict json_schema enum)
  - anthropic (Claude 5.5 with native output_config json_schema enum)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = REPO_ROOT / "results" / "benchmarks" / "biorxiv_10.jsonl"
REF_ITEMS = 10_000
REF_IN_TOKENS = 500
REF_OUT_TOKENS = 20

LABELS = [
    "bioinformatics",
    "neuroscience",
    "immunology",
    "cancer biology",
    "genetics",
    "microbiology",
    "ecology",
    "biophysics",
    "cell biology",
    "evolutionary biology",
]

LABEL_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "Classify the scientific abstract into exactly one of these 10 bioRxiv disciplines: "
    + ", ".join(LABELS)
    + '. Return ONLY a JSON object of the form {"label": "<discipline>"}.'
)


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


def ensure_dataset(cache_path: Path, per_class: int = 20) -> list[dict[str, Any]]:
    if cache_path.exists():
        return [json.loads(l) for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    from datasets import load_dataset

    print("[dataset] Downloading mteb/biorxiv-clustering-p2p from Hugging Face...", flush=True)
    ds = load_dataset("mteb/biorxiv-clustering-p2p", split="test")

    buckets: dict[str, list[str]] = {lab: [] for lab in LABELS}
    for row in ds:
        lab = str(row["labels"]).strip().lower()
        if lab not in buckets or len(buckets[lab]) >= per_class:
            continue
        text = str(row["sentences"]).strip()
        if 300 <= len(text) <= 2800:
            buckets[lab].append(text)
        if all(len(v) >= per_class for v in buckets.values()):
            break

    items: list[dict[str, Any]] = []
    # Interleave across classes deterministically so partial slices are balanced
    for idx in range(per_class):
        for lab in LABELS:
            if idx < len(buckets[lab]):
                items.append({
                    "id": f"bio_{len(items):03d}",
                    "label": lab,
                    "text": buckets[lab][idx],
                })

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[dataset] Cached {len(items)} balanced scientific abstracts across {len(LABELS)} classes at {cache_path}", flush=True)
    return items


def parse_label(raw: str) -> str | None:
    s = raw.strip()
    # Try JSON parse first
    m = re.search(r"\{[^{}]*\}", s, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            val = str(obj.get("label", "")).strip().lower()
            if val in LABELS:
                return val
        except Exception:
            pass
    low = s.lower()
    for lab in sorted(LABELS, key=len, reverse=True):
        if lab in low:
            return lab
    return None


def compute_metrics(gold: list[str], preds: list[str | None]) -> dict[str, Any]:
    correct = sum(1 for g, p in zip(gold, preds) if p == g)
    valid = sum(1 for p in preds if p in LABELS)
    n = len(gold)

    f1s = []
    per_class = {}
    for lab in LABELS:
        tp = sum(1 for g, p in zip(gold, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(gold, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(gold, preds) if g == lab and p != lab)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[lab] = round(f1 * 100, 1)

    return {
        "macro_f1": round(sum(f1s) / len(f1s) * 100, 1),
        "accuracy": round(correct / max(n, 1) * 100, 1),
        "valid_label_pct": round(valid / max(n, 1) * 100, 1),
        "per_class_f1": per_class,
    }


_PACE_LOCK = threading.Lock()
_PACE_NEXT = [0.0]  # monotonic time of the next free request slot


def _pace() -> None:
    """Space requests evenly when CARTE_MAX_RPM is set (free tiers such as NVIDIA's cap requests per minute)."""
    rpm = float(os.environ.get("CARTE_MAX_RPM") or 0)
    if rpm <= 0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        slot = max(now, _PACE_NEXT[0])
        _PACE_NEXT[0] = slot + 60.0 / rpm
    if slot > now:
        time.sleep(slot - now)


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 120) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(10):  # ~4 min of backoff: hosted free tiers (e.g. NVIDIA) throttle for over a minute
        _pace()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:400]
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** attempt))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            time.sleep(min(30, 2 ** attempt))
    raise last_err or RuntimeError("Request failed")


def run_zeroshot(model_id: str, items: list[dict[str, Any]], batch_size: int) -> tuple[list[str | None], float, float, dict[str, Any]]:
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else -1)
    dtype = torch.bfloat16 if device != -1 else torch.float32

    t0 = time.perf_counter()
    clf = pipeline(
        "zero-shot-classification",
        model=model_id,
        device=device,
        torch_dtype=dtype,
    )
    load_sec = time.perf_counter() - t0

    texts = [it["text"] for it in items]
    t1 = time.perf_counter()
    preds: list[str | None] = []
    # Run in chunks so progress is visible
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        outs = clf(
            chunk,
            candidate_labels=LABELS,
            hypothesis_template="This scientific abstract is about {}.",
            multi_label=False,
            batch_size=batch_size,
        )
        if isinstance(outs, dict):
            outs = [outs]
        for o in outs:
            preds.append(o["labels"][0])
        if (start // batch_size) % 5 == 0:
            print(f"[zeroshot] classified {len(preds)}/{len(texts)}", flush=True)
    if device == "mps":
        torch.mps.synchronize()
    elif device == 0:
        torch.cuda.synchronize()
    inf_sec = time.perf_counter() - t1

    used_gb, total_gb = nvidia_smi_mem_gb()
    mps_gb = 0.0
    if device == "mps":
        try:
            mps_gb = round(torch.mps.driver_allocated_memory() / (1024 ** 3), 2)
        except Exception:
            pass
    return preds, load_sec, inf_sec, {"nvidia_smi_used_gb": used_gb, "nvidia_smi_total_gb": total_gb, "mps_peak_gb": mps_gb}


def run_gliclass(model_id: str, items: list[dict[str, Any]], batch_size: int) -> tuple[list[str | None], float, float, dict[str, Any]]:
    import torch
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.perf_counter()
    model = GLiClassModel.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    pipe = ZeroShotClassificationPipeline(model, tokenizer, classification_type="single-label", device=device)
    load_sec = time.perf_counter() - t0

    texts = [it["text"] for it in items]
    t1 = time.perf_counter()
    outs = pipe(texts, LABELS, threshold=0.0, batch_size=batch_size)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    inf_sec = time.perf_counter() - t1

    preds: list[str | None] = []
    for o in outs:
        if o:
            best = max(o, key=lambda x: x["score"])
            preds.append(best["label"])
        else:
            preds.append(None)

    used_gb, total_gb = nvidia_smi_mem_gb()
    mps_gb = 0.0
    if device == "mps":
        try:
            mps_gb = round(torch.mps.driver_allocated_memory() / (1024 ** 3), 2)
        except Exception:
            pass
    return preds, load_sec, inf_sec, {"nvidia_smi_used_gb": used_gb, "nvidia_smi_total_gb": total_gb, "mps_peak_gb": mps_gb}


def run_mlx(model_id: str, items: list[dict[str, Any]], max_tokens: int) -> tuple[list[str | None], float, float, dict[str, Any]]:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    t0 = time.perf_counter()
    model, tokenizer = load(model_id)
    load_sec = time.perf_counter() - t0

    sampler = make_sampler(temp=0.0)
    preds: list[str | None] = []
    total_in = 0
    total_out = 0
    t1 = time.perf_counter()
    for i, it in enumerate(items):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Abstract:\n{it['text']}"},
        ]
        try:
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
        preds.append(parse_label(out))
        total_in += len(tokenizer.encode(prompt))
        total_out += len(tokenizer.encode(out))
        if (i + 1) % 25 == 0:
            print(f"[mlx] classified {i + 1}/{len(items)}", flush=True)
    inf_sec = time.perf_counter() - t1
    peak_gb = round(mx.get_peak_memory() / (1024 ** 3), 2)
    return preds, load_sec, inf_sec, {"mlx_peak_gb": peak_gb, "avg_in": total_in / len(items), "avg_out": total_out / len(items)}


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
) -> tuple[list[str | None], float, float, dict[str, Any]]:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": enforce_eager,
        "trust_remote_code": True,
    }
    if kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = kv_cache_dtype
    llm_kwargs.update(vllm_extra)

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t0

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        structured_outputs=StructuredOutputsParams(json=LABEL_SCHEMA),
    )
    conversations = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Abstract:\n{it['text']}"},
        ]
        for it in items
    ]
    chat_kwargs: dict[str, Any] = {"messages": conversations, "sampling_params": sampling, "use_tqdm": False}
    if disable_thinking:
        chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

    t1 = time.perf_counter()
    outs = llm.chat(**chat_kwargs)
    inf_sec = time.perf_counter() - t1

    used_gb, total_gb = nvidia_smi_mem_gb()
    preds = [parse_label(o.outputs[0].text) for o in outs]
    avg_in = sum(len(o.prompt_token_ids or []) for o in outs) / len(outs)
    avg_out = sum(len(o.outputs[0].token_ids or []) for o in outs) / len(outs)
    return preds, load_sec, inf_sec, {
        "nvidia_smi_used_gb": used_gb,
        "nvidia_smi_total_gb": total_gb,
        "avg_in": avg_in,
        "avg_out": avg_out,
    }


def run_openai(model: str, items: list[dict[str, Any]], max_tokens: int, service_tier: str | None, workers: int, reasoning_effort: str | None = None, disable_thinking: bool = False) -> tuple[list[str | None], float, float, dict[str, Any]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")
    base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def one(it: dict[str, Any]) -> tuple[str | None, int, int, int]:
        payload: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "discipline_label", "strict": True, "schema": LABEL_SCHEMA},
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Abstract:\n{it['text']}"},
            ],
        }
        if service_tier:
            payload["service_tier"] = service_tier
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if "api.openai.com" not in url:  # OpenAI-compatible hosts (NVIDIA, vLLM): match the local-model settings
            payload["temperature"] = 0.0
            if disable_thinking:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        resp = _http_post_json(url, payload, headers)
        text = resp["choices"][0]["message"]["content"] or ""
        u = resp.get("usage", {})
        in_t = int(u.get("prompt_tokens", 0))
        out_t = int(u.get("completion_tokens", 0))
        r_t = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
        return parse_label(text), in_t, max(0, out_t - r_t), r_t

    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, items))
    inf_sec = time.perf_counter() - t1

    preds = [r[0] for r in results]
    avg_in = sum(r[1] for r in results) / len(results)
    avg_out = sum(r[2] for r in results) / len(results)
    avg_r = sum(r[3] for r in results) / len(results)
    return preds, 0.0, inf_sec, {"avg_in": avg_in, "avg_out": avg_out, "avg_reason": avg_r}


def run_anthropic(model: str, items: list[dict[str, Any]], max_tokens: int, workers: int) -> tuple[list[str | None], float, float, dict[str, Any]]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY")
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }

    def one(it: dict[str, Any]) -> tuple[str | None, int, int]:
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "system": SYSTEM_PROMPT,
            "output_config": {"format": {"type": "json_schema", "schema": LABEL_SCHEMA}},
            "messages": [{"role": "user", "content": f"Abstract:\n{it['text']}"}],
        }
        resp = _http_post_json(url, payload, headers)
        parts = [b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text"]
        u = resp.get("usage", {})
        return parse_label("\n".join(parts)), int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))

    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, items))
    inf_sec = time.perf_counter() - t1

    preds = [r[0] for r in results]
    avg_in = sum(r[1] for r in results) / len(results)
    avg_out = sum(r[2] for r in results) / len(results)
    return preds, 0.0, inf_sec, {"avg_in": avg_in, "avg_out": avg_out, "avg_reason": 0.0}


def run_gemini(model: str, items: list[dict[str, Any]], max_tokens: int, workers: int) -> tuple[list[str | None], float, float, dict[str, Any]]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    gemini_schema = {
        "type": "OBJECT",
        "properties": {"label": {"type": "STRING", "enum": LABELS}},
        "required": ["label"],
    }

    def one(it: dict[str, Any]) -> tuple[str | None, int, int, int]:
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": f"Abstract:\n{it['text']}"}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "responseSchema": gemini_schema,
            },
        }
        resp = _http_post_json(url, payload, headers)
        cands = resp.get("candidates", [])
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        um = resp.get("usageMetadata", {})
        return (
            parse_label(text),
            int(um.get("promptTokenCount", 0)),
            int(um.get("candidatesTokenCount", 0)),
            int(um.get("thoughtsTokenCount", 0)),
        )

    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, items))
    inf_sec = time.perf_counter() - t1

    preds = [r[0] for r in results]
    avg_in = sum(r[1] for r in results) / len(results)
    avg_out = sum(r[2] for r in results) / len(results)
    avg_r = sum(r[3] for r in results) / len(results)
    return preds, 0.0, inf_sec, {"avg_in": avg_in, "avg_out": avg_out, "avg_reason": avg_r}


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate text classification on BioRxiv-10 (200 abstracts x 10 classes).")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--backend", choices=["zeroshot", "gliclass", "mlx", "vllm", "openai", "anthropic", "gemini"])
    p.add_argument("--model")
    p.add_argument("--tier", default="unknown")
    p.add_argument("--out")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--service-tier", default="")
    p.add_argument("--reasoning-effort", default="")
    p.add_argument("--price-in", type=float, default=0.0)
    p.add_argument("--price-out", type=float, default=0.0)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--kv-cache-dtype", default="")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--vllm-extra-json", default="{}")
    p.add_argument("--cache-path", default=str(CACHE_PATH))
    args = p.parse_args()

    items = ensure_dataset(Path(args.cache_path))
    if args.prepare_only:
        return
    if not args.backend or not args.model or not args.out:
        p.error("--backend, --model, and --out are required unless --prepare-only is set.")

    if args.backend == "zeroshot":
        preds, load_sec, inf_sec, extra = run_zeroshot(args.model, items, args.batch_size)
    elif args.backend == "gliclass":
        preds, load_sec, inf_sec, extra = run_gliclass(args.model, items, args.batch_size)
    elif args.backend == "mlx":
        preds, load_sec, inf_sec, extra = run_mlx(args.model, items, args.max_tokens)
    elif args.backend == "vllm":
        preds, load_sec, inf_sec, extra = run_vllm(
            args.model, items, args.max_tokens, args.max_model_len,
            args.gpu_memory_utilization, args.enforce_eager,
            args.kv_cache_dtype or None, args.disable_thinking, json.loads(args.vllm_extra_json),
        )
    elif args.backend == "openai":
        preds, load_sec, inf_sec, extra = run_openai(args.model, items, args.max_tokens, args.service_tier or None, args.workers, args.reasoning_effort or None, args.disable_thinking)
    elif args.backend == "anthropic":
        preds, load_sec, inf_sec, extra = run_anthropic(args.model, items, args.max_tokens, args.workers)
    elif args.backend == "gemini":
        preds, load_sec, inf_sec, extra = run_gemini(args.model, items, args.max_tokens, args.workers)
    else:
        raise ValueError(args.backend)

    gold = [it["label"] for it in items]
    metrics = compute_metrics(gold, preds)
    items_per_sec = round(len(items) / max(inf_sec, 1e-6), 2)
    est_sec = REF_ITEMS / max(items_per_sec, 1e-6)

    api_cost_usd = None
    cost_human = None
    if args.price_in > 0 or args.price_out > 0:
        avg_in = extra.get("avg_in", REF_IN_TOKENS)
        avg_out = extra.get("avg_out", REF_OUT_TOKENS)
        avg_r = extra.get("avg_reason", 0.0)
        # Scale reference 500 in / 20 out using observed output+reasoning inflation
        out_mult = (avg_out + avg_r) / max(min(avg_out, 20.0), 1.0)
        billed_out = max(avg_out + avg_r, REF_OUT_TOKENS)
        api_cost_usd = round(
            (REF_ITEMS * REF_IN_TOKENS / 1e6) * args.price_in
            + (REF_ITEMS * billed_out / 1e6) * args.price_out,
            2,
        )
        cost_human = fmt_usd(api_cost_usd)

    result = {
        "benchmark": "BioRxiv-10 (10-class scientific abstracts)",
        "dataset": "mteb/biorxiv-clustering-p2p",
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "num_items": len(items),
        "metrics": metrics,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 2),
        "items_per_sec": items_per_sec,
        "avg_input_tokens": round(extra.get("avg_in", 0.0), 1),
        "avg_output_tokens": round(extra.get("avg_out", 0.0), 1),
        "avg_reasoning_tokens": round(extra.get("avg_reason", 0.0), 1),
        "memory": {
            "nvidia_smi_used_gb": extra.get("nvidia_smi_used_gb", 0.0),
            "nvidia_smi_total_gb": extra.get("nvidia_smi_total_gb", 0.0),
            "mps_peak_gb": extra.get("mps_peak_gb", 0.0),
            "mlx_peak_gb": extra.get("mlx_peak_gb", 0.0),
            "process_max_rss_gb": max_rss_gb(),
        },
        "reference_job": {
            "label": "10k abstracts (500 in / 20 out)",
            "estimated_seconds": round(est_sec, 1),
            "runtime_human": fmt_duration(est_sec),
            "api_cost_usd": api_cost_usd,
            "cost_human": cost_human,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[done] {args.model} ({args.tier}): Macro F1={metrics['macro_f1']}% Acc={metrics['accuracy']}% "
        f"({items_per_sec} abs/s, 10k={cost_human or result['reference_job']['runtime_human']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
