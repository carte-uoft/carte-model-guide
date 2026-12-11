#!/usr/bin/env python3
"""Evaluate document parsing (PDF page -> Markdown) on olmOCR-Bench-30.

Dataset: allenai/olmOCR-bench (ODC-By). Samples 5 real PDF pages from each of
6 categories (arxiv_math, table_tests, multi_column, old_scans, headers_footers,
long_tiny_text) = 30 pages and ~180-250 deterministic unit tests.

Pages are pre-rendered to 150-DPI PNGs in results/benchmarks/olmocr_bench_30/
so every model sees identical page pixels and air-gapped cluster nodes run offline.

Reference workload: 500 PDFs x 20 pages = 10,000 pages.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import html.parser
import json
import os
import re
import resource
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "results" / "benchmarks" / "olmocr_bench_30"
REF_PAGES = 10_000

CATEGORIES = [
    ("arxiv_math", "arxiv_math.jsonl"),
    ("tables", "table_tests.jsonl"),
    ("multi_column", "multi_column.jsonl"),
    ("old_scans", "old_scans.jsonl"),
    ("headers_footers", "headers_footers.jsonl"),
    ("long_tiny_text", "long_tiny_text.jsonl"),
]

OCR_PROMPT = (
    "Convert this document page into clean GitHub-flavored Markdown. "
    "Preserve exact reading order across columns, render mathematical equations in LaTeX "
    "($...$ or $$...$$), preserve tables as Markdown or HTML tables, and omit running page headers "
    "and page-number footers. Output ONLY the extracted document content."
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


def ensure_dataset(cache_dir: Path, pages_per_cat: int = 5) -> dict[str, Any]:
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    import pypdfium2 as pdfium
    from huggingface_hub import hf_hub_download

    print("[dataset] Preparing olmOCR-Bench-30 from allenai/olmOCR-bench...", flush=True)
    pages_dir = cache_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    pages: list[dict[str, Any]] = []
    for cat_key, jsonl_name in CATEGORIES:
        local_jsonl = hf_hub_download("allenai/olmOCR-bench", f"bench_data/{jsonl_name}", repo_type="dataset")
        by_pdf: dict[str, list[dict[str, Any]]] = {}
        for line in Path(local_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("type") == "baseline":
                continue
            by_pdf.setdefault(row["pdf"], []).append(row)

        # Deterministic selection: pick PDFs with 3-15 tests first (good signal, fast)
        candidates = sorted(
            by_pdf.items(),
            key=lambda kv: (0 if 3 <= len(kv[1]) <= 15 else 1, kv[0]),
        )
        picked = 0
        for pdf_rel, tests in candidates:
            if picked >= pages_per_cat:
                break
            try:
                pdf_local = hf_hub_download("allenai/olmOCR-bench", f"bench_data/pdfs/{pdf_rel}", repo_type="dataset")
                doc = pdfium.PdfDocument(pdf_local)
                page_idx = max(0, int(tests[0].get("page", 1)) - 1)
                if page_idx >= len(doc):
                    page_idx = 0
                bitmap = doc[page_idx].render(scale=150 / 72.0)
                pil_img = bitmap.to_pil().convert("RGB")
                # Cap longest side at 1536px so every VLM/OCR model processes identically
                if max(pil_img.size) > 1536:
                    pil_img.thumbnail((1536, 1536))
                fname = f"{cat_key}_{picked:02d}_{Path(pdf_rel).stem}.png"
                out_img = pages_dir / fname
                pil_img.save(out_img, "PNG", optimize=True)
                doc.close()
                pages.append({
                    "id": f"{cat_key}_{picked:02d}",
                    "category": cat_key,
                    "pdf": pdf_rel,
                    "image_file": f"pages/{fname}",
                    "width": pil_img.width,
                    "height": pil_img.height,
                    "tests": tests[:12],  # cap per-page tests at 12 so no single page dominates
                })
                picked += 1
            except Exception as e:
                print(f"[warn] skipping {pdf_rel}: {e}", flush=True)

    total_tests = sum(len(p["tests"]) for p in pages)
    manifest = {
        "dataset": "allenai/olmOCR-bench",
        "licence": "ODC-By",
        "num_pages": len(pages),
        "num_tests": total_tests,
        "pages": pages,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[dataset] Cached {len(pages)} pages and {total_tests} unit tests at {cache_dir}", flush=True)
    return manifest


# ---- Deterministic olmOCR-bench unit test scoring -------------------------

def _norm_text(s: str, case_sensitive: bool = True) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if case_sensitive else s.lower()


def _fuzzy_contains(haystack: str, needle: str, max_diffs: int) -> bool:
    if not needle:
        return True
    if needle in haystack:
        return True
    if max_diffs <= 0:
        return False
    try:
        from rapidfuzz import fuzz
        # partial_ratio_alignment gives exact edit distance on best window
        aln = fuzz.partial_ratio_alignment(needle, haystack)
        if aln is None:
            return False
        # Approximate edit count from score
        est_diffs = round(len(needle) * (1.0 - aln.score / 100.0))
        return est_diffs <= max_diffs
    except ImportError:
        # Pure-stdlib sliding-window fallback when rapidfuzz is unavailable (e.g. HPC wheelhouse)
        import difflib
        nlen = len(needle)
        if len(haystack) < nlen:
            return False
        step = max(1, nlen // 8)
        threshold = 1.0 - (max_diffs / max(nlen, 1))
        for start in range(0, len(haystack) - nlen + 1, step):
            window = haystack[start : start + nlen + max_diffs]
            if difflib.SequenceMatcher(None, needle, window).ratio() >= threshold:
                return True
        return False
    except Exception:
        return False


def _find_pos(haystack: str, needle: str, max_diffs: int) -> int:
    idx = haystack.find(needle)
    if idx >= 0:
        return idx
    if max_diffs > 0:
        try:
            from rapidfuzz import fuzz
            aln = fuzz.partial_ratio_alignment(needle, haystack)
            if aln is not None and round(len(needle) * (1.0 - aln.score / 100.0)) <= max_diffs:
                return aln.dest_start
        except Exception:
            pass
    return -1


def _norm_math(s: str) -> str:
    s = s.replace(r"\rightarrow", r"\to").replace(r"\leftarrow", r"\gets")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\:", "").replace(r"\!", "")
    s = s.replace(r"\displaystyle", "").replace(r"\textstyle", "")
    s = re.sub(r"\s+", "", s)
    # Strip redundant single-token braces like {\mathcal{V}} -> \mathcal{V}
    s = re.sub(r"\{(\\[a-zA-Z]+(?:\{[^{}]*\})?)\}", r"\1", s)
    return s


class _HTMLTableParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._cur_table: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            self._in_table = True
            self._cur_table = []
        elif t == "tr" and self._in_table:
            self._cur_row = []
        elif t in ("td", "th") and self._cur_row is not None:
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._cur_cell is not None and self._cur_row is not None:
            self._cur_row.append(_norm_text("".join(self._cur_cell)))
            self._cur_cell = None
        elif t == "tr" and self._cur_row is not None:
            if any(self._cur_row):
                self._cur_table.append(self._cur_row)
            self._cur_row = None
        elif t == "table" and self._in_table:
            if self._cur_table:
                self.tables.append(self._cur_table)
            self._in_table = False

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell.append(data)


def _extract_tables(md: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    # HTML tables
    hp = _HTMLTableParser()
    try:
        hp.feed(md)
        tables.extend(hp.tables)
    except Exception:
        pass
    # Markdown pipe tables
    lines = md.splitlines()
    cur: list[list[str]] = []
    for line in lines:
        s = line.strip()
        if "|" in s and len(s.split("|")) >= 3:
            cells = [_norm_text(c) for c in s.strip("|").split("|")]
            if all(re.fullmatch(r"[:\-\s]+", c or "-") for c in cells):
                continue
            cur.append(cells)
        else:
            if len(cur) >= 2:
                tables.append(cur)
            cur = []
    if len(cur) >= 2:
        tables.append(cur)
    return tables


def _cell_match(val: str, target: str, max_diffs: int) -> bool:
    v = _norm_text(re.sub(r"[*$\\`]", "", val), case_sensitive=False)
    t = _norm_text(re.sub(r"[*$\\`]", "", target), case_sensitive=False)
    return _fuzzy_contains(v, t, max_diffs)


def evaluate_test(md: str, test: dict[str, Any]) -> bool:
    ttype = test.get("type")
    max_diffs = int(test.get("max_diffs", 0) or 0)

    if ttype in ("present", "absent"):
        cs = bool(test.get("case_sensitive", True))
        hay = _norm_text(md, case_sensitive=cs)
        if test.get("first_n"):
            hay = hay[: int(test["first_n"])]
        if test.get("last_n"):
            hay = hay[-int(test["last_n"]):]
        needle = _norm_text(str(test.get("text", "")), case_sensitive=cs)
        found = _fuzzy_contains(hay, needle, max_diffs)
        return found if ttype == "present" else (not found)

    if ttype == "order":
        hay = _norm_text(md, case_sensitive=False)
        b = _norm_text(str(test.get("before", "")), case_sensitive=False)
        a = _norm_text(str(test.get("after", "")), case_sensitive=False)
        pb = _find_pos(hay, b, max_diffs)
        pa = _find_pos(hay, a, max_diffs)
        return pb >= 0 and pa >= 0 and pb < pa

    if ttype == "math":
        target = _norm_math(str(test.get("math", "")))
        hay = _norm_math(md)
        if not target:
            return True
        if target in hay:
            return True
        return _fuzzy_contains(hay, target, max(1, int(len(target) * 0.08)))

    if ttype == "table":
        tables = _extract_tables(md)
        cell = str(test.get("cell", ""))
        for tbl in tables:
            for r_idx, row in enumerate(tbl):
                for c_idx, val in enumerate(row):
                    if not _cell_match(val, cell, max_diffs):
                        continue
                    ok = True
                    if test.get("up"):
                        ok = ok and r_idx > 0 and c_idx < len(tbl[r_idx - 1]) and _cell_match(tbl[r_idx - 1][c_idx], test["up"], max_diffs)
                    if test.get("down"):
                        ok = ok and r_idx + 1 < len(tbl) and c_idx < len(tbl[r_idx + 1]) and _cell_match(tbl[r_idx + 1][c_idx], test["down"], max_diffs)
                    if test.get("left"):
                        ok = ok and c_idx > 0 and _cell_match(row[c_idx - 1], test["left"], max_diffs)
                    if test.get("right"):
                        ok = ok and c_idx + 1 < len(row) and _cell_match(row[c_idx + 1], test["right"], max_diffs)
                    if test.get("top_heading"):
                        col_vals = [tbl[k][c_idx] for k in range(r_idx) if c_idx < len(tbl[k])]
                        ok = ok and any(_cell_match(v, test["top_heading"], max_diffs) for v in col_vals)
                    if test.get("left_heading"):
                        row_vals = row[:c_idx]
                        ok = ok and any(_cell_match(v, test["left_heading"], max_diffs) for v in row_vals)
                    if ok:
                        return True
        return False

    return False


# ---- Backends --------------------------------------------------------------

def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 180) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(6):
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


def prompt_for_style(style: str) -> str:
    if style == "glm":
        return "Text Recognition:"
    if style == "lighton":
        return ""
    if style == "mineru":
        return "Convert this document page into clean Markdown."
    return OCR_PROMPT


def run_mlx_vlm(model_id: str, image_paths: list[Path], max_tokens: int, prompt_style: str) -> tuple[list[str], float, float, dict[str, Any]]:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    t0 = time.perf_counter()
    model, processor = load(model_id)
    config = model.config
    load_sec = time.perf_counter() - t0

    prompt_text = prompt_for_style(prompt_style)
    outputs: list[str] = []
    t1 = time.perf_counter()
    for i, img_p in enumerate(image_paths):
        formatted = apply_chat_template(processor, config, prompt_text, num_images=1)
        res = generate(
            model,
            processor,
            formatted,
            image=[str(img_p)],
            max_tokens=max_tokens,
            temperature=0.0,
            verbose=False,
        )
        text = res.text if hasattr(res, "text") else str(res)
        outputs.append(text.strip())
        if (i + 1) % 5 == 0:
            print(f"[mlx_vlm] parsed {i + 1}/{len(image_paths)} pages", flush=True)
    inf_sec = time.perf_counter() - t1
    peak_gb = round(mx.get_peak_memory() / (1024 ** 3), 2)
    return outputs, load_sec, inf_sec, {"mlx_peak_gb": peak_gb}


def run_vllm(
    model_id: str,
    image_paths: list[Path],
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    enforce_eager: bool,
    kv_cache_dtype: str | None,
    disable_thinking: bool,
    prompt_style: str,
    vllm_extra: dict[str, Any],
) -> tuple[list[str], float, float, dict[str, Any]]:
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": enforce_eager,
        "trust_remote_code": True,
        "limit_mm_per_prompt": {"image": 1},
    }
    if kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = kv_cache_dtype
    llm_kwargs.update(vllm_extra)

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t0

    prompt_text = prompt_for_style(prompt_style)
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    conversations = []
    for img_p in image_paths:
        b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        ]
        if prompt_text:
            content.append({"type": "text", "text": prompt_text})
        conversations.append([{"role": "user", "content": content}])

    chat_kwargs: dict[str, Any] = {"messages": conversations, "sampling_params": sampling, "use_tqdm": False}
    if disable_thinking:
        chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

    t1 = time.perf_counter()
    outs = llm.chat(**chat_kwargs)
    inf_sec = time.perf_counter() - t1

    used_gb, total_gb = nvidia_smi_mem_gb()
    texts = [o.outputs[0].text.strip() for o in outs]
    avg_in = sum(len(o.prompt_token_ids or []) for o in outs) / len(outs)
    avg_out = sum(len(o.outputs[0].token_ids or []) for o in outs) / len(outs)
    return texts, load_sec, inf_sec, {
        "nvidia_smi_used_gb": used_gb,
        "nvidia_smi_total_gb": total_gb,
        "avg_in": avg_in,
        "avg_out": avg_out,
    }


def run_openai(model: str, image_paths: list[Path], max_tokens: int, workers: int, reasoning_effort: str | None = None) -> tuple[list[str], float, float, dict[str, Any]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def one(img_p: Path) -> tuple[str, int, int, int]:
        b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
        payload: dict[str, Any] = {
            "model": model,
            "max_completion_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        resp = _http_post_json(url, payload, headers)
        text = (resp["choices"][0]["message"]["content"] or "").strip()
        u = resp.get("usage", {})
        in_t = int(u.get("prompt_tokens", 0))
        out_t = int(u.get("completion_tokens", 0))
        r_t = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
        return text, in_t, max(0, out_t - r_t), r_t

    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, image_paths))
    inf_sec = time.perf_counter() - t1

    texts = [r[0] for r in results]
    return texts, 0.0, inf_sec, {
        "avg_in": sum(r[1] for r in results) / len(results),
        "avg_out": sum(r[2] for r in results) / len(results),
        "avg_reason": sum(r[3] for r in results) / len(results),
    }


def run_anthropic(model: str, image_paths: list[Path], max_tokens: int, workers: int) -> tuple[list[str], float, float, dict[str, Any]]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY")
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }

    def one(img_p: Path) -> tuple[str, int, int]:
        b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                        {"type": "text", "text": OCR_PROMPT},
                    ],
                }
            ],
        }
        resp = _http_post_json(url, payload, headers)
        parts = [b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text"]
        u = resp.get("usage", {})
        return "\n".join(parts).strip(), int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))

    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, image_paths))
    inf_sec = time.perf_counter() - t1

    texts = [r[0] for r in results]
    return texts, 0.0, inf_sec, {
        "avg_in": sum(r[1] for r in results) / len(results),
        "avg_out": sum(r[2] for r in results) / len(results),
        "avg_reason": 0.0,
    }


def run_gemini(model: str, image_paths: list[Path], max_tokens: int, workers: int) -> tuple[list[str], float, float, dict[str, Any]]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    def one(img_p: Path) -> tuple[str, int, int, int]:
        b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                        {"text": OCR_PROMPT},
                    ],
                }
            ],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        resp = _http_post_json(url, payload, headers)
        cands = resp.get("candidates", [])
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        um = resp.get("usageMetadata", {})
        return (
            text,
            int(um.get("promptTokenCount", 0)),
            int(um.get("candidatesTokenCount", 0)),
            int(um.get("thoughtsTokenCount", 0)),
        )

    t1 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, image_paths))
    inf_sec = time.perf_counter() - t1

    texts = [r[0] for r in results]
    return texts, 0.0, inf_sec, {
        "avg_in": sum(r[1] for r in results) / len(results),
        "avg_out": sum(r[2] for r in results) / len(results),
        "avg_reason": sum(r[3] for r in results) / len(results),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate document parsing on olmOCR-Bench-30.")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--backend", choices=["mlx_vlm", "vllm", "openai", "anthropic", "gemini"])
    p.add_argument("--model")
    p.add_argument("--tier", default="unknown")
    p.add_argument("--out")
    p.add_argument("--prompt-style", default="default", choices=["default", "lighton", "glm", "mineru"])
    p.add_argument("--reasoning-effort", default="")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--price-in", type=float, default=0.0)
    p.add_argument("--price-out", type=float, default=0.0)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--kv-cache-dtype", default="")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--vllm-extra-json", default="{}")
    p.add_argument("--cache-dir", default=str(CACHE_DIR))
    args = p.parse_args()

    cache_dir = Path(args.cache_dir)
    manifest = ensure_dataset(cache_dir)
    if args.prepare_only:
        return
    if not args.backend or not args.model or not args.out:
        p.error("--backend, --model, and --out are required unless --prepare-only is set.")

    pages = manifest["pages"]
    image_paths = [cache_dir / pg["image_file"] for pg in pages]

    if args.backend == "mlx_vlm":
        mds, load_sec, inf_sec, extra = run_mlx_vlm(args.model, image_paths, args.max_tokens, args.prompt_style)
    elif args.backend == "vllm":
        mds, load_sec, inf_sec, extra = run_vllm(
            args.model, image_paths, args.max_tokens, args.max_model_len,
            args.gpu_memory_utilization, args.enforce_eager,
            args.kv_cache_dtype or None, args.disable_thinking, args.prompt_style,
            json.loads(args.vllm_extra_json),
        )
    elif args.backend == "openai":
        mds, load_sec, inf_sec, extra = run_openai(args.model, image_paths, args.max_tokens, args.workers, args.reasoning_effort or None)
    elif args.backend == "anthropic":
        mds, load_sec, inf_sec, extra = run_anthropic(args.model, image_paths, args.max_tokens, args.workers)
    elif args.backend == "gemini":
        mds, load_sec, inf_sec, extra = run_gemini(args.model, image_paths, args.max_tokens, args.workers)
    else:
        raise ValueError(args.backend)

    # Score every unit test
    cat_passed: dict[str, int] = {}
    cat_total: dict[str, int] = {}
    total_pass = 0
    total_tests = 0
    for pg, md in zip(pages, mds):
        cat = pg["category"]
        for t in pg["tests"]:
            ok = evaluate_test(md, t)
            cat_total[cat] = cat_total.get(cat, 0) + 1
            cat_passed[cat] = cat_passed.get(cat, 0) + (1 if ok else 0)
            total_tests += 1
            total_pass += 1 if ok else 0

    pass_rate = round(total_pass / max(total_tests, 1) * 100, 1)
    by_cat = {
        cat: round(cat_passed.get(cat, 0) / max(cat_total.get(cat, 1), 1) * 100, 1)
        for cat in sorted(cat_total)
    }

    pages_per_sec = round(len(pages) / max(inf_sec, 1e-6), 3)
    est_sec = REF_PAGES / max(pages_per_sec, 1e-6)

    api_cost_usd = None
    cost_human = None
    if args.price_in > 0 or args.price_out > 0:
        avg_in = extra.get("avg_in", 1200.0)
        avg_out = extra.get("avg_out", 800.0) + extra.get("avg_reason", 0.0)
        api_cost_usd = round(
            (REF_PAGES * avg_in / 1e6) * args.price_in
            + (REF_PAGES * avg_out / 1e6) * args.price_out,
            2,
        )
        cost_human = fmt_usd(api_cost_usd)

    result = {
        "benchmark": "olmOCR-Bench-30 (30 pages across 6 categories)",
        "dataset": manifest["dataset"],
        "tier": args.tier,
        "backend": args.backend,
        "model": args.model,
        "num_pages": len(pages),
        "num_tests": total_tests,
        "tests_passed": total_pass,
        "pass_rate": pass_rate,
        "by_category": by_cat,
        "load_seconds": round(load_sec, 2),
        "inference_seconds": round(inf_sec, 2),
        "pages_per_sec": pages_per_sec,
        "avg_input_tokens": round(extra.get("avg_in", 0.0), 1),
        "avg_output_tokens": round(extra.get("avg_out", 0.0), 1),
        "avg_reasoning_tokens": round(extra.get("avg_reason", 0.0), 1),
        "memory": {
            "nvidia_smi_used_gb": extra.get("nvidia_smi_used_gb", 0.0),
            "nvidia_smi_total_gb": extra.get("nvidia_smi_total_gb", 0.0),
            "mlx_peak_gb": extra.get("mlx_peak_gb", 0.0),
            "process_max_rss_gb": max_rss_gb(),
        },
        "reference_job": {
            "label": "500 PDFs (20 pages each)",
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
        f"[done] {args.model} ({args.tier}): pass={pass_rate}% ({total_pass}/{total_tests}) "
        f"({pages_per_sec} pg/s, 500 PDFs={cost_human or result['reference_job']['runtime_human']}) "
        f"cats={by_cat}",
        flush=True,
    )


if __name__ == "__main__":
    main()
