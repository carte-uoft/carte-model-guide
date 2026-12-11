#!/usr/bin/env python3
"""PDF-to-Markdown OCR via Anthropic API (Budget: claude-haiku-5-5, Frontier: claude-sonnet-5-5).

Install:
    pip install anthropic pypdfium2 pillow

Run (Budget API — $33 / 500 PDFs standard, $16.50 Batch):
    export ANTHROPIC_API_KEY=...
    python examples/document_parsing/claude_ocr.py paper.pdf --model claude-haiku-5-5

Run (Frontier API — $205 / 500 PDFs standard, $103 Batch):
    python examples/document_parsing/claude_ocr.py paper.pdf --model claude-sonnet-5-5
"""
import argparse
import base64
import io
import anthropic
import pypdfium2 as pdfium

OCR_PROMPT = (
    "Transcribe this page to clean GitHub-Flavored Markdown. Preserve tables as Markdown "
    "and math equations in LaTeX ($...$ / $$...$$). Follow multi-column reading order and "
    "omit running page headers and footers. Return only the Markdown."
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
    p.add_argument("--model", default="claude-haiku-5-5")
    args = p.parse_args()

    client = anthropic.Anthropic()
    pages = []
    for b64 in render_pages_b64(args.pdf):
        msg = client.messages.create(
            model=args.model,
            max_tokens=8192,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                        {"type": "text", "text": OCR_PROMPT},
                    ],
                }
            ],
        )
        pages.append("".join(b.text for b in msg.content if b.type == "text").strip())

    print("\n\n---\n\n".join(pages))


if __name__ == "__main__":
    main()
