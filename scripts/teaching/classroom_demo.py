#!/usr/bin/env python3
"""Carte Model Guide — Tested End-to-End Classroom Starter Script (8 GB RAM, CPU-only).

Runs any of the standardized 8 GB CPU classroom picks with safe memory defaults
(batch_size=8, float32 on CPU, num_ctx=4096 for Ollama):

  python scripts/teaching/classroom_demo.py --task embeddings
  python scripts/teaching/classroom_demo.py --task image_embeddings --image public/examples/captioning/cap01_battery_chart.png
  python scripts/teaching/classroom_demo.py --task classification
  python scripts/teaching/classroom_demo.py --task document_parsing --pdf path/to/file.pdf
  python scripts/teaching/classroom_demo.py --task extraction        # requires: ollama pull qwen3.5:2b
  python scripts/teaching/classroom_demo.py --task summarization     # requires: ollama pull qwen3.5:2b
  python scripts/teaching/classroom_demo.py --task image_captioning --image public/examples/captioning/cap01_battery_chart.png
"""
from __future__ import annotations

import argparse
import base64
import json
import urllib.request
from pathlib import Path

SAMPLE_PASSAGES = [
    "Preconditioning electric bus battery packs to 8 C before departure prevented lithium plating in sub-zero weather.",
    "Single-cell RNA sequencing revealed distinct T-cell exhaustion trajectories in refractory melanoma tumors.",
    "Automated layout parsing converts multi-column scientific PDFs into structured Markdown for retrieval pipelines.",
]

SAMPLE_ABSTRACT = (
    "We trained a graph neural network on 14,000 cortical electrophysiology recordings "
    "to decode spike-timing synchrony during working-memory tasks in awake mice."
)


def run_embeddings() -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        "ibm-granite/granite-embedding-small-english-r2",
        device="cpu",
        model_kwargs={"torch_dtype": torch.float32},
    )
    model.max_seq_length = 512

    doc_vecs = model.encode(SAMPLE_PASSAGES, batch_size=8, normalize_embeddings=True)
    query = "How do cold temperatures affect electric bus batteries?"
    q_vec = model.encode([query], batch_size=8, normalize_embeddings=True)
    scores = (q_vec @ doc_vecs.T)[0]
    best = int(np.argmax(scores))
    print(f"Query: {query}")
    print(f"Top match (cosine={scores[best]:.3f}): {SAMPLE_PASSAGES[best]}")


def run_image_embeddings(image_path: str) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    model_id = "google/siglip2-base-patch16-naflex"
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=torch.float32).to("cpu").eval()

    img = Image.open(image_path).convert("RGB")
    labels = ["a line chart of battery capacity", "a satellite map of a lake", "a portrait photo"]

    def _to_tensor(out: object) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        return getattr(out, "pooler_output", None) if getattr(out, "pooler_output", None) is not None else out[0]  # type: ignore[index]

    with torch.no_grad():
        img_f = _to_tensor(model.get_image_features(**proc(images=[img], return_tensors="pt")))
        txt_f = _to_tensor(
            model.get_text_features(**proc(text=labels, padding="max_length", max_length=64, truncation=True, return_tensors="pt"))
        )
        img_f = img_f / img_f.norm(dim=-1, keepdim=True)
        txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
        sims = (img_f @ txt_f.T)[0].tolist()

    for label, score in sorted(zip(labels, sims), key=lambda x: -x[1]):
        print(f"  {score:.3f}  {label}")


def run_classification() -> None:
    import torch
    from transformers import pipeline

    clf = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/ModernBERT-base-zeroshot-v2.0",
        device=-1,
        dtype=torch.float32,
    )
    labels = ["neuroscience", "cancer biology", "ecology", "bioinformatics"]
    out = clf(
        SAMPLE_ABSTRACT,
        candidate_labels=labels,
        hypothesis_template="This scientific abstract is about {}.",
        multi_label=False,
    )
    print(f"Predicted label: {out['labels'][0]} (score={out['scores'][0]:.3f})")


def run_document_parsing(pdf_path: str) -> None:
    import pymupdf4llm

    md = pymupdf4llm.to_markdown(pdf_path)
    print(md[:800])
    print(f"\n--- Parsed {len(md)} characters of Markdown ---")


def _ollama_chat(messages: list[dict], *, json_schema: dict | None = None, model: str = "qwen3.5:2b") -> str:
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    if json_schema is not None:
        payload["format"] = json_schema
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"]


def run_ollama_extraction() -> None:
    schema = {
        "type": "object",
        "properties": {
            "domain": {"type": "string"},
            "method": {"type": "string"},
            "sample_size": {"type": ["integer", "null"]},
        },
        "required": ["domain", "method", "sample_size"],
    }
    out = _ollama_chat(
        [{"role": "user", "content": f"Extract domain, method, and sample_size from:\n{SAMPLE_ABSTRACT}"}],
        json_schema=schema,
    )
    print(out)


def run_ollama_summarization() -> None:
    out = _ollama_chat(
        [{"role": "user", "content": f"Summarize this abstract in 2 concise sentences:\n{SAMPLE_ABSTRACT}"}]
    )
    print(out)


def run_ollama_captioning(image_path: str) -> None:
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    out = _ollama_chat(
        [{"role": "user", "content": "Describe this scientific figure in 2 concise sentences.", "images": [b64]}]
    )
    print(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Carte Model Guide — 8 GB CPU classroom starter demo.")
    p.add_argument(
        "--task",
        required=True,
        choices=[
            "embeddings",
            "image_embeddings",
            "classification",
            "document_parsing",
            "extraction",
            "summarization",
            "image_captioning",
        ],
    )
    p.add_argument("--image", default="public/examples/captioning/cap01_battery_chart.png")
    p.add_argument("--pdf", default="")
    args = p.parse_args()

    if args.task == "embeddings":
        run_embeddings()
    elif args.task == "image_embeddings":
        run_image_embeddings(args.image)
    elif args.task == "classification":
        run_classification()
    elif args.task == "document_parsing":
        if not args.pdf:
            raise SystemExit("Pass --pdf path/to/document.pdf")
        run_document_parsing(args.pdf)
    elif args.task == "extraction":
        run_ollama_extraction()
    elif args.task == "summarization":
        run_ollama_summarization()
    elif args.task == "image_captioning":
        run_ollama_captioning(args.image)


if __name__ == "__main__":
    main()
