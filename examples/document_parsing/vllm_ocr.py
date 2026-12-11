#!/usr/bin/env python3
"""PDF-to-Markdown OCR on NVIDIA GPUs with LightOnOCR-3 1B (12 GB) or olmOCR-2 7B (48 GB).

Install:
    pip install vllm pypdfium2 pillow

Run (Gaming PC, 12 GB VRAM):
    python examples/document_parsing/vllm_ocr.py paper.pdf --model lightonai/LightOnOCR-3-1B --enforce-eager

Run (ML Workstation, 48 GB VRAM):
    python examples/document_parsing/vllm_ocr.py paper.pdf --model allenai/olmOCR-2-7B-1025
"""
import argparse
import base64
import io
import pypdfium2 as pdfium
from vllm import LLM, SamplingParams

OLMOCR_PROMPT = (
    "Convert this document page to clean GitHub-Flavored Markdown. Preserve tables "
    "and LaTeX equations ($...$ / $$...$$), maintain reading order, and omit running headers/footers."
)


def render_pages_b64(pdf_path: str, dpi: int = 150) -> list[str]:
    doc = pdfium.PdfDocument(pdf_path)
    out = []
    for idx in range(len(doc)):
        img = doc[idx].render(scale=dpi / 72.0).to_pil()
        img.thumbnail((1536, 1536))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("pdf", help="Path to PDF file")
    p.add_argument("--model", default="allenai/olmOCR-2-7B-1025")
    p.add_argument("--enforce-eager", action="store_true", help="Required on 12 GB GPUs")
    args = p.parse_args()

    is_lighton = "lightonocr" in args.model.lower()
    llm = LLM(
        model=args.model,
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        enforce_eager=args.enforce_eager,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=4096)

    conversations = []
    for b64 in render_pages_b64(args.pdf):
        content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
        if not is_lighton:
            content.append({"type": "text", "text": OLMOCR_PROMPT})
        conversations.append([{"role": "user", "content": content}])

    outs = llm.chat(messages=conversations, sampling_params=sampling)
    print("\n\n---\n\n".join(o.outputs[0].text.strip() for o in outs))


if __name__ == "__main__":
    main()
