#!/usr/bin/env python3
"""Evaluate LLM-as-a-judge agreement with human raters on the fixed JUDGE-BENCH sample.

Build the sample first (scripts/bench/judgebench.py). Each prompt asks the model for a label or
score in the dataset's own annotation format; answers are scored with Cohen's kappa (categorical)
and Spearman's rho (graded/continuous) against the human judgements.

Raw responses are appended to <out>.responses.jsonl as they arrive, so an interrupted run resumes
where it stopped. A different model/backend writing to the same file is refused.

Backends:
  - vllm      (offline vLLM on NVIDIA GPUs)
  - mlx       (mlx_lm on Apple Silicon)
  - openai    (OpenAI, or any OpenAI-compatible server via --base-url)
  - anthropic (Claude Messages API)
  - gemini    (Gemini generateContent)
  - dry_run   (model "oracle" answers with the human label; "silent" answers nothing; for tests)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_classification import (
    _http_post_json,
    fmt_duration,
    fmt_usd,
    max_rss_gb,
    nvidia_smi_mem_gb,
)
from judgebench import (
    SAMPLE_DIR,
    aggregate,
    bootstrap_ci,
    fill_invalid,
    load_sample,
    parse_answer,
    task_scores,
)

REF_ITEMS = 10_000
REF_IN_TOKENS = 800
REF_OUT_TOKENS = 10

Record = Callable[[str, str, int, int, int], None]


def row_key(r: dict[str, Any]) -> str:
    return f"{r['variant']}|{r['instance_id']}|{r['metric']}"


def _fmt_gold(r: dict[str, Any]) -> str:
    return f"{r['gold']:g}" if isinstance(r["gold"], float) else str(r["gold"])


# ---------------------------------------------------------------- backends


def run_dry(
    model: str, rows: list[dict[str, Any]], record: Record, **_: Any
) -> dict[str, Any]:
    for r in rows:
        text = _fmt_gold(r) if model == "oracle" else ""
        record(row_key(r), text, len(r["prompt"]) // 4, 1, 0)
    return {}


def run_vllm(
    model: str,
    rows: list[dict[str, Any]],
    record: Record,
    args: argparse.Namespace,
    **_: Any,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {
        "model": model,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "trust_remote_code": True,
    }
    if args.kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    llm_kwargs.update(json.loads(args.vllm_extra_json))
    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t0

    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    chat_kwargs: dict[str, Any] = {"sampling_params": sampling, "use_tqdm": False}
    if args.disable_thinking:
        chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}
    # Chunk so partial progress is saved for resume.
    for start in range(0, len(rows), 500):
        chunk = rows[start : start + 500]
        outs = llm.chat(
            messages=[[{"role": "user", "content": r["prompt"]}] for r in chunk],
            **chat_kwargs,
        )
        for r, o in zip(chunk, outs):
            record(
                row_key(r),
                o.outputs[0].text,
                len(o.prompt_token_ids or []),
                len(o.outputs[0].token_ids or []),
                0,
            )
        print(f"[vllm] judged {min(start + 500, len(rows))}/{len(rows)}", flush=True)
    used_gb, total_gb = nvidia_smi_mem_gb()
    return {
        "load_seconds": load_sec,
        "nvidia_smi_used_gb": used_gb,
        "nvidia_smi_total_gb": total_gb,
    }


def run_mlx(
    model: str,
    rows: list[dict[str, Any]],
    record: Record,
    args: argparse.Namespace,
    **_: Any,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    t0 = time.perf_counter()
    mdl, tok = load(model)
    load_sec = time.perf_counter() - t0
    sampler = make_sampler(temp=0.0)
    for i, r in enumerate(rows):
        msgs = [{"role": "user", "content": r["prompt"]}]
        try:
            prompt = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=not args.disable_thinking,
            )
        except TypeError:
            prompt = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        out = generate(
            mdl,
            tok,
            prompt=prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
            verbose=False,
        )
        record(row_key(r), out, len(tok.encode(prompt)), len(tok.encode(out)), 0)
        if (i + 1) % 100 == 0:
            print(f"[mlx] judged {i + 1}/{len(rows)}", flush=True)
    return {
        "load_seconds": load_sec,
        "mlx_peak_gb": round(mx.get_peak_memory() / (1024**3), 2),
    }


def _threaded(
    rows: list[dict[str, Any]],
    one: Callable[[dict[str, Any]], tuple[str, int, int, int]],
    record: Record,
    workers: int,
) -> int:
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, r): r for r in rows}
        for n, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = futs[fut]
            try:
                text, tin, tout, tr = fut.result()
                record(row_key(r), text, tin, tout, tr)
            except Exception as e:  # noqa: BLE001 - any API failure leaves the prompt unrecorded so a rerun retries it
                errors += 1
                print(
                    f"[error] {row_key(r)}: {str(e)[:200]}", file=sys.stderr, flush=True
                )
            if n % 250 == 0:
                print(f"[api] judged {n}/{len(rows)}", flush=True)
    return errors


def _openai_target(args: argparse.Namespace) -> tuple[str, dict[str, str], bool]:
    base = (
        args.base_url
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    api_key = os.environ.get(args.api_key_env) or (
        "not-needed" if args.base_url else None
    )
    if not api_key:
        raise RuntimeError(f"Missing {args.api_key_env}")
    return base, {"Authorization": f"Bearer {api_key}"}, "api.openai.com" in base


def openai_request(
    r: dict[str, Any], model: str, args: argparse.Namespace, official: bool
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": r["prompt"]}],
    }
    payload["max_completion_tokens" if official else "max_tokens"] = args.max_tokens
    if not official:
        payload["temperature"] = 0.0
        if args.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    if args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort
    if args.service_tier:
        payload["service_tier"] = args.service_tier
    return payload


def openai_parse(resp: dict[str, Any]) -> tuple[str, int, int, int]:
    text = resp["choices"][0]["message"].get("content") or ""
    u = resp.get("usage", {})
    r_t = int(
        (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    )
    return (
        text,
        int(u.get("prompt_tokens", 0)),
        max(0, int(u.get("completion_tokens", 0)) - r_t),
        r_t,
    )


def _anthropic_headers() -> dict[str, str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY")
    return {"x-api-key": api_key, "anthropic-version": "2023-06-01"}


def anthropic_request(
    r: dict[str, Any], model: str, args: argparse.Namespace
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": r["prompt"]}],
    }
    # Haiku 5.5 thinks by default with hidden thinking text, which eats a small max_tokens budget.
    # Haiku 5.5 accepts "disabled" (effort high or below); Sonnet 5.5 needs "between_tools";
    # Opus 5.5 cannot disable thinking, so use --effort low and a larger --max-tokens there.
    if args.anthropic_thinking:
        payload["thinking"] = {"type": args.anthropic_thinking}
    if args.effort:
        payload["output_config"] = {"effort": args.effort}
    return payload


def anthropic_parse(resp: dict[str, Any]) -> tuple[str, int, int, int]:
    text = "".join(
        b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text"
    )
    u = resp.get("usage", {})
    return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0)), 0


def _gemini_headers() -> dict[str, str]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    return {"x-goog-api-key": api_key}


def gemini_request(r: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    gen: dict[str, Any] = {"maxOutputTokens": args.max_tokens}
    if args.gemini_thinking_budget is not None:
        gen["thinkingConfig"] = {"thinkingBudget": args.gemini_thinking_budget}
    return {
        "contents": [{"role": "user", "parts": [{"text": r["prompt"]}]}],
        "generationConfig": gen,
    }


def gemini_parse(resp: dict[str, Any]) -> tuple[str, int, int, int]:
    cands = resp.get("candidates", [])
    parts = cands[0].get("content", {}).get("parts", []) if cands else []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    um = resp.get("usageMetadata", {})
    return (
        text,
        int(um.get("promptTokenCount", 0)),
        int(um.get("candidatesTokenCount", 0)),
        int(um.get("thoughtsTokenCount", 0)),
    )


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


def run_openai(
    model: str,
    rows: list[dict[str, Any]],
    record: Record,
    args: argparse.Namespace,
    **_: Any,
) -> dict[str, Any]:
    if getattr(args, "batch", False):
        return run_batch("openai", model, rows, record, args)
    base, headers, official = _openai_target(args)
    headers = {**headers, "Content-Type": "application/json"}

    def one(r: dict[str, Any]) -> tuple[str, int, int, int]:
        resp = _http_post_json(
            f"{base}/chat/completions",
            openai_request(r, model, args, official),
            headers,
        )
        return openai_parse(resp)

    return {"errors": _threaded(rows, one, record, args.workers)}


def run_anthropic(
    model: str,
    rows: list[dict[str, Any]],
    record: Record,
    args: argparse.Namespace,
    **_: Any,
) -> dict[str, Any]:
    if getattr(args, "batch", False):
        return run_batch("anthropic", model, rows, record, args)
    headers = {**_anthropic_headers(), "Content-Type": "application/json"}

    def one(r: dict[str, Any]) -> tuple[str, int, int, int]:
        resp = _http_post_json(
            "https://api.anthropic.com/v1/messages",
            anthropic_request(r, model, args),
            headers,
        )
        return anthropic_parse(resp)

    return {"errors": _threaded(rows, one, record, args.workers)}


def run_gemini(
    model: str,
    rows: list[dict[str, Any]],
    record: Record,
    args: argparse.Namespace,
    **_: Any,
) -> dict[str, Any]:
    if getattr(args, "batch", False):
        return run_batch("gemini", model, rows, record, args)
    headers = {**_gemini_headers(), "Content-Type": "application/json"}
    url = f"{GEMINI_BASE}/models/{model}:generateContent"

    def one(r: dict[str, Any]) -> tuple[str, int, int, int]:
        return gemini_parse(_http_post_json(url, gemini_request(r, args), headers))

    return {"errors": _threaded(rows, one, record, args.workers)}


# ---------------------------------------------------------------- batch (50% off) mode


def _http_get(url: str, headers: dict[str, str]) -> bytes:
    """GET with retries on transient errors; returns the raw body."""
    last: Exception | None = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=300
            ) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last = RuntimeError(
                f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"
            )
            if e.code not in (429, 500, 502, 503, 504):
                raise last from e
        except OSError as e:
            last = e
        time.sleep(min(45, 2**attempt))
    raise last or RuntimeError("GET failed")


def _http_upload(
    url: str,
    filename: str,
    data: bytes,
    fields: dict[str, str],
    headers: dict[str, str],
) -> dict[str, Any]:
    """multipart/form-data POST of one file plus plain fields (OpenAI Files API)."""
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/jsonl\r\n\r\n".encode()
        + data
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        url,
        data=b"".join(parts),
        method="POST",
        headers={
            **headers,
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _jsonl(raw: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()
    ]


class BatchFailed(RuntimeError):
    """The provider ended the batch without usable results (failed/expired/cancelled)."""


def _batch_submit(
    backend: str, model: str, reqs: dict[str, dict[str, Any]], args: argparse.Namespace
) -> str:
    if backend == "anthropic":
        h = {**_anthropic_headers(), "Content-Type": "application/json"}
        body = {
            "requests": [
                {"custom_id": cid, "params": anthropic_request(r, model, args)}
                for cid, r in reqs.items()
            ]
        }
        return _http_post_json(
            "https://api.anthropic.com/v1/messages/batches", body, h
        )["id"]
    if backend == "openai":
        base, h, _ = _openai_target(args)
        lines = [
            json.dumps(
                {
                    "custom_id": cid,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": openai_request(r, model, args, True),
                }
            )
            for cid, r in reqs.items()
        ]
        f = _http_upload(
            f"{base}/files",
            "judgebench.jsonl",
            "\n".join(lines).encode(),
            {"purpose": "batch"},
            h,
        )
        body = {
            "input_file_id": f["id"],
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        }
        return _http_post_json(
            f"{base}/batches", body, {**h, "Content-Type": "application/json"}
        )["id"]
    h = {**_gemini_headers(), "Content-Type": "application/json"}
    body = {
        "batch": {
            "display_name": f"judgebench-{model}",
            "input_config": {
                "requests": {
                    "requests": [
                        {"request": gemini_request(r, args), "metadata": {"key": cid}}
                        for cid, r in reqs.items()
                    ]
                }
            },
        }
    }
    return _http_post_json(
        f"{GEMINI_BASE}/models/{model}:batchGenerateContent", body, h
    )["name"]


def _batch_poll(
    backend: str, batch_id: str, args: argparse.Namespace
) -> tuple[bool, dict[str, Any]]:
    """Returns (finished, status object). Raises if the batch ended without results."""
    if backend == "anthropic":
        st = json.loads(
            _http_get(
                f"https://api.anthropic.com/v1/messages/batches/{batch_id}",
                _anthropic_headers(),
            )
        )
        return st.get("processing_status") == "ended", st
    if backend == "openai":
        base, h, _ = _openai_target(args)
        st = json.loads(_http_get(f"{base}/batches/{batch_id}", h))
        if st.get("status") in ("failed", "expired", "cancelled") and not st.get(
            "output_file_id"
        ):
            raise BatchFailed(
                f"OpenAI batch {batch_id} {st.get('status')}: {st.get('errors')}"
            )
        return st.get("status") in ("completed", "failed", "expired", "cancelled"), st
    st = json.loads(_http_get(f"{GEMINI_BASE}/{batch_id}", _gemini_headers()))
    state = str(st.get("state") or (st.get("metadata") or {}).get("state") or "")
    if any(x in state for x in ("FAILED", "CANCELLED", "EXPIRED")):
        raise BatchFailed(f"Gemini batch {batch_id} ended {state}: {st.get('error')}")
    return bool(st.get("done")) or "SUCCEEDED" in state, st


def _gemini_inlined(st: dict[str, Any]) -> list[dict[str, Any]]:
    for holder in (
        st.get("response") or {},
        st.get("dest") or {},
        (st.get("metadata") or {}).get("output") or {},
    ):
        inl = holder.get("inlinedResponses")
        if isinstance(inl, dict):
            inl = inl.get("inlinedResponses")
        if isinstance(inl, list):
            return inl
    raise BatchFailed(
        f"Gemini batch finished but no inlined responses found: keys {sorted(st)}"
    )


def _batch_results(
    backend: str, st: dict[str, Any], args: argparse.Namespace
) -> list[tuple[str, tuple[str, int, int, int] | None]]:
    out: list[tuple[str, tuple[str, int, int, int] | None]] = []
    if backend == "anthropic":
        for x in _jsonl(_http_get(st["results_url"], _anthropic_headers())):
            res = x.get("result") or {}
            ok = res.get("type") == "succeeded"
            out.append(
                (x["custom_id"], anthropic_parse(res["message"]) if ok else None)
            )
    elif backend == "openai":
        base, h, _ = _openai_target(args)
        for fid in (st.get("output_file_id"), st.get("error_file_id")):
            if not fid:
                continue
            for x in _jsonl(_http_get(f"{base}/files/{fid}/content", h)):
                resp = x.get("response") or {}
                ok = resp.get("status_code") == 200 and not x.get("error")
                out.append((x["custom_id"], openai_parse(resp["body"]) if ok else None))
    else:
        for x in _gemini_inlined(st):
            key = (x.get("metadata") or {}).get("key")
            out.append(
                (key, gemini_parse(x["response"]) if x.get("response") else None)
            )
    return out


def run_batch(
    backend: str,
    model: str,
    rows: list[dict[str, Any]],
    record: Record,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run rows as one batch, or as sequential batches of --batch-chunk rows.

    Chunking keeps each submission under a provider's per-model queued-token cap (OpenAI
    rejects a whole batch with token_limit_exceeded above it). A saved in-flight chunk is
    resumed first; only rows it doesn't cover are submitted afterwards.
    """
    state_path = Path(args.out).with_suffix(".batch.json")
    chunk = getattr(args, "batch_chunk", 0) or len(rows) or 1
    errors, batch_ids = 0, []
    if state_path.exists():
        saved = set(json.loads(state_path.read_text("utf-8"))["ids"].values())
        extra = _run_one_batch(backend, model, [], record, args)
        errors += extra["errors"]
        batch_ids.append(extra["batch_id"])
        rows = [r for r in rows if row_key(r) not in saved]
    for i in range(0, len(rows), chunk):
        extra = _run_one_batch(backend, model, rows[i : i + chunk], record, args)
        errors += extra["errors"]
        batch_ids.append(extra["batch_id"])
    return {"errors": errors, "batch_id": ",".join(batch_ids)}


def _run_one_batch(
    backend: str,
    model: str,
    rows: list[dict[str, Any]],
    record: Record,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Submit all prompts as one discounted batch, poll until done, record results.

    The batch id is saved beside the output so an interrupted run resumes polling instead of
    paying twice; the state file is removed once results are recorded. Failed items are left
    unrecorded, so a rerun submits only those.
    """
    state_path = Path(args.out).with_suffix(".batch.json")
    by_key = {row_key(r): r for r in rows}
    if state_path.exists():
        state = json.loads(state_path.read_text("utf-8"))
        if state.get("backend") != backend or state.get("model") != model:
            raise SystemExit(
                f"{state_path} belongs to {state.get('backend')}/{state.get('model')}"
            )
        print(f"[batch] resuming {state['batch_id']}", flush=True)
    else:
        ids = {f"r{i}": k for i, k in enumerate(by_key)}
        batch_id = _batch_submit(
            backend, model, {c: by_key[k] for c, k in ids.items()}, args
        )
        state = {"backend": backend, "model": model, "batch_id": batch_id, "ids": ids}
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), "utf-8")
        tmp.replace(state_path)
        print(f"[batch] submitted {batch_id} ({len(ids)} requests)", flush=True)

    while True:
        try:
            done, st = _batch_poll(backend, state["batch_id"], args)
        except BatchFailed:
            state_path.unlink()  # dead batch: forget it so a rerun resubmits
            raise
        except (
            OSError
        ) as e:  # network outage (DNS, reset): the batch is still alive, keep waiting
            print(f"[batch] status check failed ({e}); retrying", flush=True)
            time.sleep(max(args.batch_poll, 1) if args.batch_poll else 0)
            continue
        if done:
            break
        print(f"[batch] {state['batch_id']} still running", flush=True)
        time.sleep(args.batch_poll)

    errors, seen = 0, set()
    for cid, parsed in _batch_results(backend, st, args):
        key = state["ids"].get(cid)
        if key is None:
            continue
        seen.add(key)
        if parsed is None:
            errors += 1
        else:
            record(key, *parsed)
    errors += len(set(state["ids"].values()) - seen)
    state_path.unlink()
    print(
        f"[batch] {state['batch_id']}: {len(state['ids']) - errors} recorded, {errors} failed",
        flush=True,
    )
    return {"errors": errors, "batch_id": state["batch_id"]}


BACKENDS = {
    "dry_run": run_dry,
    "vllm": run_vllm,
    "mlx": run_mlx,
    "openai": run_openai,
    "anthropic": run_anthropic,
    "gemini": run_gemini,
}


# ---------------------------------------------------------------- scoring


def score(
    rows: list[dict[str, Any]], responses: dict[str, dict[str, Any]], bootstrap: int
) -> dict[str, Any]:
    scored: list[dict[str, Any]] = []
    valid_by_variant: dict[str, list[int]] = {}
    by_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        kw = {
            "labels": r.get("labels"),
            "scale": tuple(r["scale"]) if "scale" in r else None,
        }
        pred = parse_answer(responses[row_key(r)]["text"], r["category"], **kw)
        valid_by_variant.setdefault(r["variant"], []).append(int(pred is not None))
        by_task.setdefault((r["variant"], r["metric"]), []).append({**r, "pred": pred})
    for task_rows in by_task.values():
        r0 = task_rows[0]
        kw = {
            "labels": r0.get("labels"),
            "scale": tuple(r0["scale"]) if "scale" in r0 else None,
        }
        filled = fill_invalid(
            [t["gold"] for t in task_rows],
            [t["pred"] for t in task_rows],
            r0["category"],
            **kw,
        )
        scored.extend({**t, "pred": p} for t, p in zip(task_rows, filled))

    ts = task_scores(scored)
    agg = aggregate(ts)
    lo, hi = (
        bootstrap_ci(scored, iterations=bootstrap, seed=0)
        if bootstrap > 0
        else (None, None)
    )
    n_valid = sum(sum(v) for v in valid_by_variant.values())
    rnd = lambda x: None if x is None else round(x, 4)
    return {
        "score": round(agg["score"], 2),
        "score_ci95": [
            None if lo is None else round(lo, 2),
            None if hi is None else round(hi, 2),
        ],
        "mean_kappa": rnd(agg["mean_kappa"]),
        "mean_spearman": rnd(agg["mean_spearman"]),
        "valid_pct": round(100.0 * n_valid / max(len(rows), 1), 1),
        "per_variant": {
            v: {
                "kappa": rnd(agg["per_variant_kappa"].get(v)),
                "spearman": rnd(agg["per_variant_spearman"].get(v)),
                "valid_pct": round(100.0 * sum(vals) / len(vals), 1),
            }
            for v, vals in sorted(valid_by_variant.items())
        },
        "tasks": [{**t, "score": round(t["score"], 4)} for t in ts],
    }


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(
        description="LLM-as-a-judge agreement with humans on the JUDGE-BENCH sample."
    )
    p.add_argument("--backend", choices=sorted(BACKENDS), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tier", default="unknown")
    p.add_argument("--out", required=True)
    p.add_argument("--sample-path", default=str(SAMPLE_DIR / "sample.jsonl"))
    p.add_argument(
        "--limit-per-variant",
        type=int,
        default=0,
        help="Judge only the first N prompts of each dataset variant (smoke tests)",
    )
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument(
        "--batch",
        action="store_true",
        help="openai/anthropic/gemini: submit as one discounted (50%% off) batch and wait",
    )
    p.add_argument(
        "--batch-poll", type=int, default=60, help="seconds between batch status checks"
    )
    p.add_argument(
        "--batch-chunk",
        type=int,
        default=0,
        help="with --batch: at most this many prompts per batch, submitted one at a time",
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--base-url",
        default="",
        help="OpenAI-compatible server URL, e.g. http://localhost:8000/v1",
    )
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--reasoning-effort", default="")
    p.add_argument("--service-tier", default="")
    p.add_argument("--gemini-thinking-budget", type=int, default=None)
    p.add_argument(
        "--anthropic-thinking",
        choices=["", "disabled", "between_tools", "adaptive"],
        default="",
    )
    p.add_argument(
        "--effort",
        choices=["", "low", "medium", "high", "xhigh", "max"],
        default="",
        help="Anthropic output_config.effort",
    )
    p.add_argument("--price-in", type=float, default=0.0)
    p.add_argument("--price-out", type=float, default=0.0)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--kv-cache-dtype", default="")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--vllm-extra-json", default="{}")
    args = p.parse_args()

    sample_path = Path(args.sample_path)
    rows = load_sample(sample_path)
    if args.limit_per_variant:
        seen: dict[str, int] = {}
        kept = []
        for r in rows:
            seen[r["variant"]] = seen.get(r["variant"], 0) + 1
            if seen[r["variant"]] <= args.limit_per_variant:
                kept.append(r)
        rows = kept

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp_path = out_path.with_suffix(".responses.jsonl")
    config = {
        "backend": args.backend,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "disable_thinking": args.disable_thinking,
        "reasoning_effort": args.reasoning_effort,
        "anthropic_thinking": args.anthropic_thinking,
        "effort": args.effort,
        "gemini_thinking_budget": args.gemini_thinking_budget,
        "sample_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
    }
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()[:16]

    responses: dict[str, dict[str, Any]] = {}
    if resp_path.exists():
        lines = [
            json.loads(line)
            for line in resp_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines or lines[0].get("config_hash") != config_hash:
            raise SystemExit(
                f"Config hash mismatch with existing {resp_path}; use a different --out"
            )
        responses = {line["key"]: line for line in lines[1:]}
    else:
        resp_path.write_text(
            json.dumps({"config_hash": config_hash, "config": config}) + "\n",
            encoding="utf-8",
        )

    todo = [r for r in rows if row_key(r) not in responses]
    lock = threading.Lock()
    fh = resp_path.open("a", encoding="utf-8")

    def record(key: str, text: str, tin: int, tout: int, tr: int) -> None:
        line = {"key": key, "text": text, "in": tin, "out": tout, "reason": tr}
        with lock:
            responses[key] = line
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            fh.flush()

    t0 = time.perf_counter()
    extra = BACKENDS[args.backend](args.model, todo, record, args=args) if todo else {}
    fh.close()
    elapsed = time.perf_counter() - t0
    run_sec = max(elapsed - extra.get("load_seconds", 0.0), 1e-6)

    missing = [row_key(r) for r in rows if row_key(r) not in responses]
    summary = {
        "prompts_run": len(todo) - len(missing),
        "prompts_resumed": len(rows) - len(todo),
        "prompts_missing": len(missing),
    }
    if missing:
        print(json.dumps(summary))
        raise SystemExit(
            f"{len(missing)} prompts failed; rerun the same command to retry them"
        )

    metrics = score(rows, responses, args.bootstrap)
    got = [responses[row_key(r)] for r in rows]
    avg_in = sum(g["in"] for g in got) / len(got)
    avg_out = sum(g["out"] for g in got) / len(got)
    avg_r = sum(g["reason"] for g in got) / len(got)
    prompts_per_sec = round(len(todo) / run_sec, 2) if todo else None
    est_sec = REF_ITEMS / prompts_per_sec if prompts_per_sec else None
    api_cost_usd = None
    if args.price_in > 0 or args.price_out > 0:
        billed_out = max(avg_out + avg_r, REF_OUT_TOKENS)
        api_cost_usd = round(
            REF_ITEMS * REF_IN_TOKENS / 1e6 * args.price_in
            + REF_ITEMS * billed_out / 1e6 * args.price_out,
            2,
        )

    result = {
        "benchmark": "JUDGE-BENCH sample (agreement with human judgements)",
        "manifest": json.loads(
            (sample_path.parent / "manifest.json").read_text("utf-8")
        )
        if (sample_path.parent / "manifest.json").exists()
        else None,
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "config": config,
        "num_prompts": len(rows),
        "metrics": metrics,
        "load_seconds": round(extra.get("load_seconds", 0.0), 2),
        "inference_seconds": round(run_sec, 2) if todo else None,
        "prompts_per_sec": prompts_per_sec,
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "avg_reasoning_tokens": round(avg_r, 1),
        "memory": {
            "nvidia_smi_used_gb": extra.get("nvidia_smi_used_gb", 0.0),
            "nvidia_smi_total_gb": extra.get("nvidia_smi_total_gb", 0.0),
            "mlx_peak_gb": extra.get("mlx_peak_gb", 0.0),
            "process_max_rss_gb": max_rss_gb(),
        },
        "reference_job": {
            "label": "10k items (800 in / 10 out)",
            "estimated_seconds": round(est_sec, 1) if est_sec else None,
            "runtime_human": fmt_duration(est_sec) if est_sec else None,
            "api_cost_usd": api_cost_usd,
            "cost_human": fmt_usd(api_cost_usd) if api_cost_usd is not None else None,
        },
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(json.dumps(summary))
    print(
        f"[done] {args.model} ({args.tier}): score={metrics['score']} CI95={metrics['score_ci95']} "
        f"kappa={metrics['mean_kappa']} rho={metrics['mean_spearman']} valid={metrics['valid_pct']}%",
        file=sys.stderr,
        flush=True,
    )


if __name__ == "__main__":
    main()
