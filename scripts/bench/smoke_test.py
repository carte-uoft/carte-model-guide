#!/usr/bin/env python3
"""Unified smoke-test runner for the Carte Model Guide (v1).

Supports embeddings, structured information extraction, and summarization across:
  - vllm                  (NVIDIA GPUs: carte-gpu01/02, Nibi H100)
  - sentence_transformers (NVIDIA / CPU / MPS embeddings)
  - mlx                   (Apple Silicon via mlx-lm / mlx-embeddings)
  - openai                (OpenAI API or OpenAI-compatible server: llama.cpp, vLLM serve, Voyage)
  - anthropic             (Anthropic Messages API)
  - gemini                (Google Gemini REST API)
  - dry_run               (Zero-dependency pipeline & schema validation self-test)

Writes resumable JSONL outputs with a config+input hash header so interrupted
jobs can resume cleanly without mixing stale rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent.parent
sys.path.insert(0, str(BENCH_DIR))

from estimate import estimate_reference_job

EXTRACTION_SYSTEM_PROMPT = (
    "You are a precise research metadata extractor. Extract structured information "
    "strictly from the provided text into the requested JSON schema. Do not invent "
    "facts: use null for unreported scalar fields and [] for unreported lists. "
    "Return valid JSON only."
)

SUMMARIZATION_PROMPT = (
    "Summarize the document below for a technical researcher. Capture the main "
    "objective, key methods or data, headline findings, and any explicit "
    "limitations in 150-250 words without inventing facts."
)


def approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_jsonl_header(path: Path, cfg: dict[str, Any], input_hash: str) -> set[str]:
    """Validate existing config/input hashes and return already-completed item IDs."""
    cfg_hash = sha256_json(cfg)
    completed: set[str] = set()
    if path.exists() and path.stat().st_size > 0:
        rows = load_jsonl(path)
        header = next((r for r in rows if r.get("__type__") == "header"), None)
        if not header:
            raise ValueError(f"{path}: missing __type__=header line; remove or rename first")
        if header.get("config_hash") != cfg_hash or header.get("input_hash") != input_hash:
            raise ValueError(
                f"{path}: config/input hash mismatch (expected {cfg_hash}/{input_hash}, "
                f"found {header.get('config_hash')}/{header.get('input_hash')}); remove or rename first"
            )
        for r in rows:
            if r.get("__type__") == "item" and "id" in r:
                completed.add(str(r["id"]))
        return completed

    path.parent.mkdir(parents=True, exist_ok=True)
    header_row = {
        "__type__": "header",
        "created_at": datetime.now(UTC).isoformat(),
        "config_hash": cfg_hash,
        "input_hash": input_hash,
        "config": cfg,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(header_row) + "\n")
    return completed


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def detect_peak_memory() -> dict[str, Any]:
    """Best-effort memory reporting (CUDA peak VRAM or process RSS)."""
    info: dict[str, Any] = {}
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            peak_bytes = torch.cuda.max_memory_allocated()
            reserved_bytes = torch.cuda.max_memory_reserved()
            info["cuda_peak_allocated_gb"] = round(peak_bytes / (1024**3), 2)
            info["cuda_peak_reserved_gb"] = round(reserved_bytes / (1024**3), 2)
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            info["mps_allocated_gb"] = round(torch.mps.current_allocated_memory() / (1024**3), 2)
    except Exception:
        pass

    try:
        import mlx.core as mx  # type: ignore

        peak_mlx = mx.get_peak_memory()
        if peak_mlx:
            info["mlx_peak_gb"] = round(peak_mlx / (1024**3), 2)
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            used_mb, total_mb = [float(x.strip()) for x in out.splitlines()[0].split(",")]
            info["nvidia_smi_used_gb"] = round(used_mb / 1024.0, 2)
            info["nvidia_smi_total_gb"] = round(total_mb / 1024.0, 2)
    except Exception:
        pass

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    rss_gb = rss / (1024**3) if sys.platform == "darwin" else rss / (1024**2)
    info["process_max_rss_gb"] = round(rss_gb, 2)
    return info


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def strip_code_fences(text: str) -> str:
    text = text.strip()
    # Strip optional <think>...</think> blocks if a reasoning model emits them.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def validate_extraction_obj(obj: Any, schema: dict[str, Any]) -> list[str]:
    """Dependency-free validator tailored to samples/extraction_schema.json."""
    errors: list[str] = []
    if not isinstance(obj, dict):
        return [f"root must be object, got {type(obj).__name__}"]

    required = schema.get("required", [])
    props = schema.get("properties", {})
    for key in required:
        if key not in obj:
            errors.append(f"missing required key '{key}'")
    if schema.get("additionalProperties") is False:
        extra = set(obj.keys()) - set(props.keys())
        if extra:
            errors.append(f"unexpected keys: {sorted(extra)}")

    def check_type(val: Any, spec: dict[str, Any], path_label: str) -> None:
        allowed = spec.get("type")
        allowed_list = allowed if isinstance(allowed, list) else [allowed]
        if val is None:
            if "null" not in allowed_list:
                errors.append(f"{path_label}: null not allowed")
            return
        type_ok = (
            ("string" in allowed_list and isinstance(val, str))
            or ("integer" in allowed_list and isinstance(val, int) and not isinstance(val, bool))
            or ("boolean" in allowed_list and isinstance(val, bool))
            or ("array" in allowed_list and isinstance(val, list))
            or ("object" in allowed_list and isinstance(val, dict))
        )
        if not type_ok:
            errors.append(f"{path_label}: expected {allowed_list}, got {type(val).__name__}")
            return
        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"{path_label}: '{val}' not in enum {spec['enum']}")
        if isinstance(val, list) and "items" in spec:
            for i, elem in enumerate(val):
                check_type(elem, spec["items"], f"{path_label}[{i}]")
        if isinstance(val, dict) and "properties" in spec:
            for rk in spec.get("required", []):
                if rk not in val:
                    errors.append(f"{path_label}: missing required key '{rk}'")
            if spec.get("additionalProperties") is False:
                extra_nested = set(val.keys()) - set(spec["properties"].keys())
                if extra_nested:
                    errors.append(f"{path_label}: unexpected keys {sorted(extra_nested)}")
            for nk, nspec in spec["properties"].items():
                if nk in val:
                    check_type(val[nk], nspec, f"{path_label}.{nk}")

    for key, spec in props.items():
        if key in obj:
            check_type(obj[key], spec, key)
    return errors


def check_extraction_sanity(obj: dict[str, Any], expect: dict[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    if "domain" in expect:
        checks["domain"] = obj.get("domain") == expect["domain"]
    if "sample_size" in expect:
        checks["sample_size"] = obj.get("sample_size") == expect["sample_size"]
    if "limitations_stated" in expect:
        checks["limitations_stated"] = obj.get("limitations_stated") == expect["limitations_stated"]
    if "has_funding" in expect:
        funding = obj.get("funding_sources")
        checks["has_funding"] = bool(funding) is bool(expect["has_funding"])
    return checks


def http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(5):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:600]}") from exc
    raise RuntimeError(f"Unreachable retry exhaustion for {url}")


def http_get_text(url: str, headers: dict[str, str]) -> str:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:600]}") from exc


# ---- Embedding backends ---------------------------------------------------

def run_embeddings(args: argparse.Namespace) -> dict[str, Any]:
    fixture_path = REPO_ROOT / "samples" / "embeddings.jsonl"
    rows = load_jsonl(fixture_path)
    passages = [r for r in rows if r["kind"] == "passage"]
    queries = [r for r in rows if r["kind"] == "query"]

    cfg = {
        "task": "embeddings",
        "backend": args.backend,
        "model": args.model,
        "tier": args.tier,
        "query_prefix": args.query_prefix,
        "quantization": args.quantization,
    }
    output_path = Path(args.output)
    ensure_jsonl_header(output_path, cfg, sha256_file(fixture_path))

    passage_texts = [p["text"] for p in passages]
    query_texts = [f"{args.query_prefix}{q['text']}" if args.query_prefix else q["text"] for q in queries]
    all_texts = passage_texts + query_texts
    est_in_tokens = sum(approx_tokens(t) for t in all_texts)

    t_load0 = time.perf_counter()
    vectors: list[list[float]] = []
    usage_tokens = 0

    if args.backend == "dry_run":
        load_sec = 0.0
        t_inf0 = time.perf_counter()
        # Deterministic bag-of-word-hash vector so retrieval sanity works in unit tests.
        dim = 256
        for text in all_texts:
            vec = [0.0] * dim
            for tok in re.findall(r"[a-z0-9]{3,}", text.lower()):
                idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        inf_sec = max(time.perf_counter() - t_inf0, 1e-4)
        usage_tokens = est_in_tokens

    elif args.backend == "sentence_transformers":
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer(args.model, trust_remote_code=args.trust_remote_code)
        load_sec = time.perf_counter() - t_load0
        t_inf0 = time.perf_counter()
        embs_p = model.encode(passage_texts, normalize_embeddings=True, batch_size=args.batch_size)
        if args.query_prompt_name:
            embs_q = model.encode(
                [q["text"] for q in queries],
                prompt_name=args.query_prompt_name,
                normalize_embeddings=True,
                batch_size=args.batch_size,
            )
        else:
            embs_q = model.encode(query_texts, normalize_embeddings=True, batch_size=args.batch_size)
        vectors = [e.tolist() for e in embs_p] + [e.tolist() for e in embs_q]
        inf_sec = time.perf_counter() - t_inf0
        usage_tokens = est_in_tokens

    elif args.backend == "vllm":
        import inspect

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
        if args.vllm_extra_json:
            llm_kwargs.update(json.loads(args.vllm_extra_json))
        llm = LLM(**llm_kwargs)
        load_sec = time.perf_counter() - t_load0
        t_inf0 = time.perf_counter()
        outputs = llm.embed(all_texts)
        vectors = [list(o.outputs.embedding) for o in outputs]
        inf_sec = time.perf_counter() - t_inf0
        usage_tokens = est_in_tokens

    elif args.backend == "openai":
        base_url = (args.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        api_key = os.environ.get(args.api_key_env or "OPENAI_API_KEY", "")
        if not api_key and "127.0.0.1" not in base_url and "localhost" not in base_url:
            raise RuntimeError(f"Set {args.api_key_env or 'OPENAI_API_KEY'} before running openai backend")
        load_sec = 0.0
        t_inf0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        resp = http_post_json(f"{base_url}/embeddings", {"model": args.model, "input": all_texts}, headers)
        data_sorted = sorted(resp["data"], key=lambda d: d["index"])
        vectors = [d["embedding"] for d in data_sorted]
        usage_tokens = int(resp.get("usage", {}).get("total_tokens") or est_in_tokens)
        inf_sec = time.perf_counter() - t_inf0

    elif args.backend == "gemini":
        api_key = os.environ.get(args.api_key_env or "GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running gemini backend")
        load_sec = 0.0
        t_inf0 = time.perf_counter()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:batchEmbedContents"
        requests_payload = [
            {
                "model": f"models/{args.model}",
                "taskType": "RETRIEVAL_DOCUMENT",
                "content": {"parts": [{"text": t}]},
            }
            for t in passage_texts
        ] + [
            {
                "model": f"models/{args.model}",
                "taskType": "RETRIEVAL_QUERY",
                "content": {"parts": [{"text": t}]},
            }
            for t in query_texts
        ]
        resp = http_post_json(url, {"requests": requests_payload}, {"x-goog-api-key": api_key})
        vectors = [e["values"] for e in resp["embeddings"]]
        usage_tokens = est_in_tokens
        inf_sec = time.perf_counter() - t_inf0

    else:
        raise ValueError(f"Unsupported embedding backend: {args.backend}")

    passage_vecs = vectors[: len(passages)]
    query_vecs = vectors[len(passages) :]
    dim = len(vectors[0]) if vectors else 0

    hits = 0
    query_results = []
    for q, qv in zip(queries, query_vecs):
        scored = sorted(
            ((p["id"], cosine_similarity(qv, pv)) for p, pv in zip(passages, passage_vecs)),
            key=lambda x: x[1],
            reverse=True,
        )
        top_id, top_score = scored[0]
        hit = top_id == q["target_id"]
        if hit:
            hits += 1
        rec = {
            "__type__": "item",
            "id": q["id"],
            "target_id": q["target_id"],
            "predicted_top1": top_id,
            "top1_score": round(top_score, 4),
            "hit": hit,
        }
        query_results.append(rec)
        append_jsonl(output_path, rec)

    est = estimate_reference_job(
        "embeddings",
        observed_items=len(all_texts),
        observed_input_tokens=usage_tokens,
        elapsed_seconds=inf_sec,
        input_price_per_1m=args.input_price_per_1m,
    )

    summary = {
        "__type__": "summary",
        "task": "embeddings",
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "dimensions": dim,
        "items_embedded": len(all_texts),
        "tokens_processed": usage_tokens,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 3),
        "tokens_per_sec": round(usage_tokens / max(inf_sec, 1e-6), 1),
        "items_per_sec": round(len(all_texts) / max(inf_sec, 1e-6), 2),
        "retrieval_top1_hits": f"{hits}/{len(queries)}",
        "memory": detect_peak_memory(),
        "reference_job": est.__dict__,
    }
    append_jsonl(output_path, summary)
    return summary


# ---- Generative backends (extraction & summarization) ---------------------

class TextGenerator:
    def __init__(self, args: argparse.Namespace, json_schema: dict[str, Any] | None = None):
        self.args = args
        self.json_schema = json_schema
        self.load_seconds = 0.0
        self._vllm = None
        self._mlx_model = None
        self._mlx_tokenizer = None

        t0 = time.perf_counter()
        if args.backend == "vllm":
            from vllm import LLM  # type: ignore

            llm_kwargs: dict[str, Any] = {
                "model": args.model,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "trust_remote_code": args.trust_remote_code,
            }
            if args.max_model_len:
                llm_kwargs["max_model_len"] = args.max_model_len
            if args.quantization:
                llm_kwargs["quantization"] = args.quantization
            if args.dtype:
                llm_kwargs["dtype"] = args.dtype
            if args.kv_cache_dtype:
                llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
            if args.max_num_seqs:
                llm_kwargs["max_num_seqs"] = args.max_num_seqs
            if args.enforce_eager:
                llm_kwargs["enforce_eager"] = True
            if args.tensor_parallel_size > 1:
                llm_kwargs["tensor_parallel_size"] = args.tensor_parallel_size
            if args.vllm_extra_json:
                llm_kwargs.update(json.loads(args.vllm_extra_json))
            self._vllm = LLM(**llm_kwargs)
            self.load_seconds = time.perf_counter() - t0

        elif args.backend == "mlx":
            from mlx_lm import load as mlx_load  # type: ignore

            self._mlx_model, self._mlx_tokenizer = mlx_load(args.model)
            self.load_seconds = time.perf_counter() - t0

    def generate_batch(
        self, system_prompt: str, user_prompts: list[str], max_tokens: int
    ) -> tuple[list[dict[str, Any]], float]:
        """Run a batch of prompts in one vLLM .chat() call when supported; else loop."""
        if self.args.backend == "vllm" and len(user_prompts) > 1:
            from vllm import SamplingParams  # type: ignore

            sp_kwargs: dict[str, Any] = {"temperature": 0.0, "max_tokens": max_tokens}
            if self.json_schema is not None:
                try:
                    from vllm.sampling_params import StructuredOutputsParams  # type: ignore

                    sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=self.json_schema)
                except ImportError:
                    from vllm.sampling_params import GuidedDecodingParams  # type: ignore

                    sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=self.json_schema)

            conversations = [
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": up},
                ]
                for up in user_prompts
            ]
            chat_kwargs: dict[str, Any] = {}
            if self.args.disable_thinking:
                chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

            t0 = time.perf_counter()
            outputs = self._vllm.chat(conversations, SamplingParams(**sp_kwargs), **chat_kwargs)  # type: ignore[union-attr]
            wall_sec = time.perf_counter() - t0
            per_item_sec = wall_sec / max(len(outputs), 1)
            results = [
                {
                    "text": out.outputs[0].text,
                    "input_tokens": len(out.prompt_token_ids),
                    "output_tokens": len(out.outputs[0].token_ids),
                    "reasoning_tokens": 0,
                    "latency_sec": per_item_sec,
                }
                for out in outputs
            ]
            return results, wall_sec

        if self.args.backend == "anthropic" and len(user_prompts) > 0:
            api_key = os.environ.get(self.args.api_key_env or "ANTHROPIC_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set ANTHROPIC_API_KEY before running anthropic backend")
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
            is_claude5 = any(
                self.args.model.startswith(p)
                for p in ("claude-haiku-5", "claude-sonnet-5", "claude-opus-5", "claude-fable-5")
            )
            clean_schema = (
                {k: v for k, v in self.json_schema.items() if k not in ("$schema", "title")}
                if self.json_schema is not None
                else None
            )
            batch_reqs = []
            for idx, up in enumerate(user_prompts):
                params: dict[str, Any] = {
                    "model": self.args.model,
                    "max_tokens": max_tokens,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": up}],
                }
                if not is_claude5:
                    params["temperature"] = 0
                if clean_schema is not None:
                    if is_claude5:
                        params["output_config"] = {
                            "format": {"type": "json_schema", "schema": clean_schema}
                        }
                    else:
                        params["tools"] = [
                            {
                                "name": "record_extraction",
                                "description": "Record the extracted study metadata matching the schema.",
                                "input_schema": self.json_schema,
                            }
                        ]
                        params["tool_choice"] = {"type": "tool", "name": "record_extraction"}
                batch_reqs.append({"custom_id": f"req-{idx}", "params": params})

            t0 = time.perf_counter()
            created = http_post_json(
                "https://api.anthropic.com/v1/messages/batches",
                {"requests": batch_reqs},
                headers,
            )
            batch_id = created["id"]
            status_obj = created
            while status_obj.get("processing_status") != "ended":
                time.sleep(5)
                status_obj = json.loads(
                    http_get_text(f"https://api.anthropic.com/v1/messages/batches/{batch_id}", headers)
                )
            results_url = status_obj.get("results_url")
            if not results_url:
                raise RuntimeError(f"Anthropic batch {batch_id} ended without results_url: {status_obj}")
            raw_jsonl = http_get_text(results_url, headers)
            wall_sec = time.perf_counter() - t0
            per_item_sec = wall_sec / max(len(user_prompts), 1)
            by_id: dict[str, dict[str, Any]] = {}
            for line in raw_jsonl.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = rec["custom_id"]
                res_obj = rec.get("result", {})
                if res_obj.get("type") != "succeeded":
                    raise RuntimeError(f"Anthropic batch item {cid} failed: {res_obj}")
                msg_obj = res_obj["message"]
                text = ""
                for block in msg_obj.get("content", []):
                    if block.get("type") == "tool_use":
                        text = json.dumps(block["input"])
                        break
                    if block.get("type") == "text":
                        text += block.get("text", "")
                usage = msg_obj.get("usage", {})
                by_id[cid] = {
                    "text": text,
                    "input_tokens": int(usage.get("input_tokens") or approx_tokens(system_prompt)),
                    "output_tokens": int(usage.get("output_tokens") or approx_tokens(text)),
                    "reasoning_tokens": 0,
                    "latency_sec": per_item_sec,
                }
            return [by_id[f"req-{idx}"] for idx in range(len(user_prompts))], wall_sec

        if self.args.backend == "gemini" and len(user_prompts) > 0:
            api_key = os.environ.get(self.args.api_key_env or "GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running gemini backend")
            headers = {"x-goog-api-key": api_key}
            clean_schema = (
                {k: v for k, v in self.json_schema.items() if k not in ("$schema", "title")}
                if self.json_schema is not None
                else None
            )
            gen_cfg: dict[str, Any] = {"temperature": 0.0, "maxOutputTokens": max_tokens}
            if clean_schema is not None:
                gen_cfg["responseMimeType"] = "application/json"
                gen_cfg["responseJsonSchema"] = clean_schema
            if self.args.disable_thinking:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            inlined_reqs = [
                {
                    "request": {
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": up}]}],
                        "generationConfig": gen_cfg,
                    },
                    "metadata": {"key": f"req-{idx}"},
                }
                for idx, up in enumerate(user_prompts)
            ]
            t0 = time.perf_counter()
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.args.model}:batchGenerateContent"
            try:
                created = http_post_json(
                    url,
                    {
                        "batch": {
                            "displayName": f"carte-smoke-{self.args.model}",
                            "inputConfig": {"requests": {"requests": inlined_reqs}},
                        }
                    },
                    headers,
                )
            except RuntimeError as exc:
                if "FAILED_PRECONDITION" in str(exc):
                    print(
                        f"NOTE: Gemini Batch API returned FAILED_PRECONDITION for {self.args.model}; "
                        "falling back to synchronous generateContent.",
                        file=sys.stderr,
                    )
                    results_sync = [self.generate(system_prompt, up, max_tokens) for up in user_prompts]
                    return results_sync, sum(r["latency_sec"] for r in results_sync)
                raise
            op_name = created["name"]
            status_obj = created
            while not status_obj.get("done"):
                state = status_obj.get("metadata", {}).get("state") or status_obj.get("state", "")
                if state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
                    break
                time.sleep(5)
                status_obj = json.loads(
                    http_get_text(f"https://generativelanguage.googleapis.com/v1beta/{op_name}", headers)
                )
            wall_sec = time.perf_counter() - t0
            if "error" in status_obj:
                raise RuntimeError(f"Gemini batch {op_name} failed: {status_obj['error']}")
            resp_container = status_obj.get("response") or status_obj.get("dest") or status_obj
            inlined = (
                resp_container.get("inlinedResponses", {}).get("inlinedResponses")
                or resp_container.get("inlined_responses", {}).get("inlined_responses")
                or []
            )
            if len(inlined) != len(user_prompts):
                raise RuntimeError(f"Gemini batch {op_name} returned {len(inlined)}/{len(user_prompts)} responses: {str(status_obj)[:500]}")
            per_item_sec = wall_sec / max(len(user_prompts), 1)
            results_out = []
            for item, up in zip(inlined, user_prompts):
                if "error" in item:
                    raise RuntimeError(f"Gemini batch item error: {item['error']}")
                r = item["response"]
                parts = r["candidates"][0]["content"].get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                usage = r.get("usageMetadata", {})
                results_out.append(
                    {
                        "text": text,
                        "input_tokens": int(usage.get("promptTokenCount") or approx_tokens(system_prompt + up)),
                        "output_tokens": int(usage.get("candidatesTokenCount") or approx_tokens(text)),
                        "reasoning_tokens": int(usage.get("thoughtsTokenCount") or 0),
                        "latency_sec": per_item_sec,
                    }
                )
            return results_out, wall_sec

        results = []
        t0 = time.perf_counter()
        for up in user_prompts:
            results.append(self.generate(system_prompt, up, max_tokens))
        return results, time.perf_counter() - t0

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int) -> dict[str, Any]:
        args = self.args
        t0 = time.perf_counter()

        if args.backend == "dry_run":
            if self.json_schema is not None:
                text = json.dumps(
                    {
                        "study_title": "Dry-run placeholder study",
                        "domain": "engineering",
                        "study_type": "empirical_experiment",
                        "sample_size": 42,
                        "methods": ["dry-run"],
                        "datasets_or_sites": ["Ontario"],
                        "headline_metric": {"name": "AUC", "value": "0.91", "unit": None},
                        "limitations_stated": True,
                        "funding_sources": ["NSERC"],
                    }
                )
            else:
                text = (
                    "This dry-run summary verifies the end-to-end summarization pipeline, "
                    "token accounting, and JSONL output structure without invoking a model."
                )
            return {
                "text": text,
                "input_tokens": approx_tokens(system_prompt + user_prompt),
                "output_tokens": approx_tokens(text),
                "reasoning_tokens": 0,
                "latency_sec": max(time.perf_counter() - t0, 1e-4),
            }

        if args.backend == "vllm":
            from vllm import SamplingParams  # type: ignore

            sp_kwargs: dict[str, Any] = {
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            if self.json_schema is not None:
                # Support both vLLM >=0.11 StructuredOutputsParams and earlier GuidedDecodingParams.
                try:
                    from vllm.sampling_params import StructuredOutputsParams  # type: ignore

                    sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=self.json_schema)
                except ImportError:
                    from vllm.sampling_params import GuidedDecodingParams  # type: ignore

                    sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=self.json_schema)

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            chat_kwargs: dict[str, Any] = {}
            if args.disable_thinking:
                chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

            outputs = self._vllm.chat([messages], SamplingParams(**sp_kwargs), **chat_kwargs)  # type: ignore[union-attr]
            out = outputs[0]
            text = out.outputs[0].text
            in_tok = len(out.prompt_token_ids)
            out_tok = len(out.outputs[0].token_ids)
            return {
                "text": text,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "reasoning_tokens": 0,
                "latency_sec": time.perf_counter() - t0,
            }

        if args.backend == "mlx":
            from mlx_lm import generate as mlx_generate  # type: ignore

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if args.disable_thinking:
                template_kwargs["enable_thinking"] = False
            try:
                prompt = self._mlx_tokenizer.apply_chat_template(messages, **template_kwargs)
            except TypeError:
                template_kwargs.pop("enable_thinking", None)
                prompt = self._mlx_tokenizer.apply_chat_template(messages, **template_kwargs)

            mlx_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "verbose": False,
            }
            try:
                from mlx_lm.sample_utils import make_sampler  # type: ignore

                mlx_kwargs["sampler"] = make_sampler(temp=0.0)
            except Exception:
                pass
            text = mlx_generate(self._mlx_model, self._mlx_tokenizer, **mlx_kwargs)
            try:
                in_tok = len(self._mlx_tokenizer.encode(prompt))
                out_tok = len(self._mlx_tokenizer.encode(text))
            except Exception:
                in_tok = approx_tokens(prompt)
                out_tok = approx_tokens(text)
            return {
                "text": text,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "reasoning_tokens": 0,
                "latency_sec": time.perf_counter() - t0,
            }

        if args.backend == "openai":
            base_url = (args.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            api_key = os.environ.get(args.api_key_env or "OPENAI_API_KEY", "")
            if not api_key and "127.0.0.1" not in base_url and "localhost" not in base_url:
                raise RuntimeError(f"Set {args.api_key_env or 'OPENAI_API_KEY'} before running openai backend")
            is_modern_openai = any(
                args.model.startswith(p) for p in ("gpt-5", "gpt-6", "o1", "o3", "o4")
            )
            payload: dict[str, Any] = {
                "model": args.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if is_modern_openai:
                payload["max_completion_tokens"] = max_tokens
                if args.reasoning_effort:
                    payload["reasoning_effort"] = args.reasoning_effort
                    if args.reasoning_effort == "none":
                        payload["temperature"] = 0
                elif args.disable_thinking:
                    payload["reasoning_effort"] = "none"
                    payload["temperature"] = 0
            else:
                payload["max_tokens"] = max_tokens
                payload["temperature"] = 0
                if args.disable_thinking and "api.openai.com" not in base_url:
                    # OpenAI-compatible hosts (NVIDIA, vLLM, llama.cpp) take the chat-template switch.
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
            if args.service_tier:
                payload["service_tier"] = args.service_tier
            if self.json_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "research_study_extraction",
                        "strict": True,
                        "schema": self.json_schema,
                    },
                }
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            resp: dict[str, Any] | None = None
            for _attempt in range(5):
                try:
                    resp = http_post_json(f"{base_url}/chat/completions", payload, headers)
                    break
                except RuntimeError as exc:
                    msg_err = str(exc)
                    if "HTTP 400" not in msg_err or _attempt == 4:
                        raise
                    changed = False
                    if "temperature" in msg_err and "temperature" in payload:
                        payload.pop("temperature", None)
                        changed = True
                    if "reasoning_effort" in msg_err and "reasoning_effort" in payload:
                        payload.pop("reasoning_effort", None)
                        changed = True
                    if "service_tier" in msg_err and "service_tier" in payload:
                        payload.pop("service_tier", None)
                        changed = True
                    if not changed:
                        raise
            assert resp is not None
            msg = resp["choices"][0]["message"]["content"] or ""  # null when the token budget runs out
            usage = resp.get("usage", {})
            comp_details = usage.get("completion_tokens_details") or {}
            reasoning_tok = int(comp_details.get("reasoning_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or approx_tokens(msg))
            return {
                "text": msg,
                "input_tokens": int(usage.get("prompt_tokens") or approx_tokens(system_prompt + user_prompt)),
                "output_tokens": max(0, out_tok - reasoning_tok),
                "reasoning_tokens": reasoning_tok,
                "latency_sec": time.perf_counter() - t0,
            }

        if args.backend == "anthropic":
            api_key = os.environ.get(args.api_key_env or "ANTHROPIC_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set ANTHROPIC_API_KEY before running anthropic backend")
            is_claude5 = any(
                args.model.startswith(p)
                for p in ("claude-haiku-5", "claude-sonnet-5", "claude-opus-5", "claude-fable-5")
            )
            payload = {
                "model": args.model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            if not is_claude5:
                payload["temperature"] = 0
            if self.json_schema is not None:
                if is_claude5:
                    clean_schema = {k: v for k, v in self.json_schema.items() if k not in ("$schema", "title")}
                    payload["output_config"] = {
                        "format": {"type": "json_schema", "schema": clean_schema}
                    }
                else:
                    payload["tools"] = [
                        {
                            "name": "record_extraction",
                            "description": "Record the extracted study metadata matching the schema.",
                            "input_schema": self.json_schema,
                        }
                    ]
                    payload["tool_choice"] = {"type": "tool", "name": "record_extraction"}
            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
            resp = http_post_json("https://api.anthropic.com/v1/messages", payload, headers)
            text = ""
            for block in resp.get("content", []):
                if block.get("type") == "tool_use":
                    text = json.dumps(block["input"])
                    break
                if block.get("type") == "text":
                    text += block.get("text", "")
            usage = resp.get("usage", {})
            return {
                "text": text,
                "input_tokens": int(usage.get("input_tokens") or approx_tokens(system_prompt + user_prompt)),
                "output_tokens": int(usage.get("output_tokens") or approx_tokens(text)),
                "reasoning_tokens": 0,
                "latency_sec": time.perf_counter() - t0,
            }

        if args.backend == "gemini":
            api_key = os.environ.get(args.api_key_env or "GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) before running gemini backend")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent"
            gen_cfg: dict[str, Any] = {"temperature": 0.0, "maxOutputTokens": max_tokens}
            if self.json_schema is not None:
                clean_schema = {k: v for k, v in self.json_schema.items() if k not in ("$schema", "title")}
                gen_cfg["responseMimeType"] = "application/json"
                gen_cfg["responseJsonSchema"] = clean_schema
            if args.disable_thinking:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            headers = {"x-goog-api-key": api_key}
            try:
                resp = http_post_json(url, payload, headers)
            except RuntimeError as exc:
                if "HTTP 400" in str(exc) and "thinkingConfig" in gen_cfg:
                    gen_cfg.pop("thinkingConfig", None)
                    resp = http_post_json(url, payload, headers)
                else:
                    raise
            parts = resp["candidates"][0]["content"].get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            usage = resp.get("usageMetadata", {})
            return {
                "text": text,
                "input_tokens": int(usage.get("promptTokenCount") or approx_tokens(system_prompt + user_prompt)),
                "output_tokens": int(usage.get("candidatesTokenCount") or approx_tokens(text)),
                "reasoning_tokens": int(usage.get("thoughtsTokenCount") or 0),
                "latency_sec": time.perf_counter() - t0,
            }

        raise ValueError(f"Unsupported backend: {args.backend}")


def run_extraction(args: argparse.Namespace) -> dict[str, Any]:
    fixture_path = REPO_ROOT / "samples" / "extraction.jsonl"
    schema_path = REPO_ROOT / "samples" / "extraction_schema.json"
    rows = load_jsonl(fixture_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    cfg = {
        "task": "extraction",
        "backend": args.backend,
        "model": args.model,
        "tier": args.tier,
        "quantization": args.quantization,
        "disable_thinking": args.disable_thinking,
        "max_tokens": args.max_tokens,
        "batched": args.batched,
    }
    input_hash = sha256_json([sha256_file(fixture_path), sha256_file(schema_path)])
    output_path = Path(args.output)
    completed = ensure_jsonl_header(output_path, cfg, input_hash)

    gen = TextGenerator(args, json_schema=schema)

    schema_prompt = (
        f"JSON Schema:\n{json.dumps(schema, indent=2)}\n\n"
        "Extract fields from the following text into a JSON object matching the schema:\n\n"
    )

    total_in = 0
    total_out = 0
    total_reasoning = 0
    total_sec = 0.0
    valid_json_count = 0
    valid_schema_count = 0
    sanity_passed = 0
    sanity_total = 0
    processed_now = 0

    pending_rows = [row for row in rows if str(row["id"]) not in completed]
    if args.batched and pending_rows:
        batch_results, wall_sec = gen.generate_batch(
            EXTRACTION_SYSTEM_PROMPT,
            [schema_prompt + r["text"] for r in pending_rows],
            args.max_tokens,
        )
        pairs = list(zip(pending_rows, batch_results))
        total_sec = wall_sec
    else:
        pairs = []
        for row in pending_rows:
            res = gen.generate(EXTRACTION_SYSTEM_PROMPT, schema_prompt + row["text"], args.max_tokens)
            total_sec += res["latency_sec"]
            pairs.append((row, res))

    for row, res in pairs:
        item_id = str(row["id"])
        cleaned = strip_code_fences(res["text"])
        parsed = None
        parse_error = None
        schema_errors: list[str] = []
        sanity: dict[str, bool] = {}
        try:
            parsed = json.loads(cleaned)
            valid_json_count += 1
            schema_errors = validate_extraction_obj(parsed, schema)
            if not schema_errors:
                valid_schema_count += 1
                sanity = check_extraction_sanity(parsed, row.get("expect", {}))
                sanity_passed += sum(1 for v in sanity.values() if v)
                sanity_total += len(sanity)
        except Exception as exc:
            parse_error = str(exc)

        total_in += res["input_tokens"]
        total_out += res["output_tokens"]
        total_reasoning += res["reasoning_tokens"]
        processed_now += 1

        append_jsonl(
            output_path,
            {
                "__type__": "item",
                "id": item_id,
                "notes": row.get("notes"),
                "parse_error": parse_error,
                "schema_errors": schema_errors,
                "sanity_checks": sanity,
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "latency_sec": round(res["latency_sec"], 3),
                "output": parsed if parsed is not None else cleaned,
            },
        )

    est = estimate_reference_job(
        "extraction",
        observed_items=processed_now,
        observed_input_tokens=total_in,
        observed_output_tokens=total_out,
        observed_reasoning_tokens=total_reasoning,
        elapsed_seconds=total_sec,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
        system_prompt_tokens=approx_tokens(EXTRACTION_SYSTEM_PROMPT + schema_prompt),
    )

    summary = {
        "__type__": "summary",
        "task": "extraction",
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "items_run": processed_now,
        "items_skipped_resume": len(completed),
        "valid_json": f"{valid_json_count}/{processed_now}",
        "valid_schema": f"{valid_schema_count}/{processed_now}",
        "sanity_checks": f"{sanity_passed}/{sanity_total}",
        "load_seconds": round(gen.load_seconds, 2),
        "inference_seconds": round(total_sec, 2),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "reasoning_tokens": total_reasoning,
        "output_tokens_per_sec": round((total_out + total_reasoning) / max(total_sec, 1e-6), 1),
        "memory": detect_peak_memory(),
        "reference_job": est.__dict__,
    }
    append_jsonl(output_path, summary)
    return summary


def run_summarization(args: argparse.Namespace) -> dict[str, Any]:
    fixture_path = REPO_ROOT / "samples" / "summarization.jsonl"
    rows = load_jsonl(fixture_path)

    cfg = {
        "task": "summarization",
        "backend": args.backend,
        "model": args.model,
        "tier": args.tier,
        "quantization": args.quantization,
        "disable_thinking": args.disable_thinking,
        "max_tokens": args.max_tokens,
        "batched": args.batched,
    }
    output_path = Path(args.output)
    completed = ensure_jsonl_header(output_path, cfg, sha256_file(fixture_path))

    gen = TextGenerator(args, json_schema=None)

    total_in = 0
    total_out = 0
    total_reasoning = 0
    total_sec = 0.0
    processed_now = 0

    pending_rows = [row for row in rows if str(row["id"]) not in completed]
    if args.batched and pending_rows:
        batch_results, wall_sec = gen.generate_batch(
            "You are a concise technical research assistant.",
            [f"{SUMMARIZATION_PROMPT}\n\nDocument:\n{r['text']}" for r in pending_rows],
            args.max_tokens,
        )
        pairs = list(zip(pending_rows, batch_results))
        total_sec = wall_sec
    else:
        pairs = []
        for row in pending_rows:
            res = gen.generate(
                "You are a concise technical research assistant.",
                f"{SUMMARIZATION_PROMPT}\n\nDocument:\n{row['text']}",
                args.max_tokens,
            )
            total_sec += res["latency_sec"]
            pairs.append((row, res))

    for row, res in pairs:
        item_id = str(row["id"])
        cleaned = strip_code_fences(res["text"])
        total_in += res["input_tokens"]
        total_out += res["output_tokens"]
        total_reasoning += res["reasoning_tokens"]
        processed_now += 1

        append_jsonl(
            output_path,
            {
                "__type__": "item",
                "id": item_id,
                "title": row["title"],
                "category": row["category"],
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "word_count": len(cleaned.split()),
                "latency_sec": round(res["latency_sec"], 3),
                "summary": cleaned,
            },
        )

    est = estimate_reference_job(
        "summarization",
        observed_items=processed_now,
        observed_input_tokens=total_in,
        observed_output_tokens=total_out,
        observed_reasoning_tokens=total_reasoning,
        elapsed_seconds=total_sec,
        input_price_per_1m=args.input_price_per_1m,
        output_price_per_1m=args.output_price_per_1m,
        system_prompt_tokens=approx_tokens(SUMMARIZATION_PROMPT),
    )

    summary = {
        "__type__": "summary",
        "task": "summarization",
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "items_run": processed_now,
        "items_skipped_resume": len(completed),
        "load_seconds": round(gen.load_seconds, 2),
        "inference_seconds": round(total_sec, 2),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "reasoning_tokens": total_reasoning,
        "output_tokens_per_sec": round((total_out + total_reasoning) / max(total_sec, 1e-6), 1),
        "memory": detect_peak_memory(),
        "reference_job": est.__dict__,
    }
    append_jsonl(output_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Carte Model Guide v1 smoke-test runner.")
    parser.add_argument("--task", required=True, choices=["embeddings", "extraction", "summarization"])
    parser.add_argument(
        "--backend",
        required=True,
        choices=["vllm", "sentence_transformers", "mlx", "openai", "anthropic", "gemini", "dry_run"],
    )
    parser.add_argument("--model", required=True, help="Official Hugging Face repo ID or dated API model ID.")
    parser.add_argument("--tier", required=True, help="Hardware tier ID from data/hardware.yaml.")
    parser.add_argument("--output", required=True, help="Path to resumable JSONL output file.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (e.g. llama.cpp or Voyage).")
    parser.add_argument("--api-key-env", default=None, help="Env var holding API key (default depends on backend).")
    parser.add_argument("--quantization", default=None, help="vLLM quantization flag (e.g. awq, fp8).")
    parser.add_argument("--dtype", default=None, help="vLLM dtype override (e.g. bfloat16, float16).")
    parser.add_argument("--kv-cache-dtype", default=None, help="vLLM KV cache dtype (e.g. fp8, nvfp4, auto).")
    parser.add_argument("--max-num-seqs", type=int, default=64, help="vLLM max_num_seqs (default 64; avoids Mamba cache block errors).")
    parser.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture in vLLM to save VRAM.")
    parser.add_argument("--batched", action="store_true", help="Submit all pending prompts in one vLLM batch call.")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--query-prefix", default="", help="Optional instruction/prefix prepended to embedding queries.")
    parser.add_argument("--query-prompt-name", default=None, help="Optional sentence-transformers prompt_name for queries.")
    parser.add_argument("--disable-thinking", action="store_true", help="Disable reasoning/thinking mode when supported.")
    parser.add_argument("--reasoning-effort", default=None, help="Optional OpenAI reasoning_effort (e.g. none, minimal, low, medium).")
    parser.add_argument("--service-tier", default=None, help="Optional OpenAI service_tier (e.g. flex for 50%% discount).")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--vllm-extra-json",
        default=None,
        help="Optional JSON object of extra kwargs merged into vllm.LLM(**kwargs).",
    )
    parser.add_argument("--input-price-per-1m", type=float, default=None)
    parser.add_argument("--output-price-per-1m", type=float, default=None)
    args = parser.parse_args()

    if args.task == "embeddings":
        summary = run_embeddings(args)
    elif args.task == "extraction":
        summary = run_extraction(args)
    else:
        summary = run_summarization(args)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
