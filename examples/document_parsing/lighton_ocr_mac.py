#!/usr/bin/env python3
"""PDF-to-Markdown OCR on MacBook Pro with LightOnOCR-2 1B (mlx-vlm).

Install:
    pip install mlx-vlm pypdfium2 pillow

Run:
    python examples/document_parsing/lighton_ocr_mac.py path/to/paper.pdf
"""
import sys
import tempfile
from pathlib import Path
import pypdfium2 as pdfium
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

MODEL_ID = "mlx-community/LightOnOCR-2-1B-bf16"


def render_pages(pdf_path: str, dpi: int = 150) -> list[Path]:
    doc = pdfium.PdfDocument(pdf_path)
    out_dir = Path(tempfile.mkdtemp(prefix="ocr_pages_"))
    paths = []
    for idx in range(len(doc)):
        img = doc[idx].render(scale=dpi / 72.0).to_pil()
        img.thumbnail((1536, 1536))
        p = out_dir / f"page_{idx + 1:03d}.png"
        img.save(p)
        paths.append(p)
    return paths


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python examples/document_parsing/lighton_ocr_mac.py path/to/file.pdf")

    model, processor = load(MODEL_ID)
    # LightOnOCR takes an empty text prompt with the rendered page image.
    prompt = apply_chat_template(processor, model.config, "", num_images=1)

    pages = []
    for img_path in render_pages(sys.argv[1]):
        res = generate(model, processor, prompt, [str(img_path)], max_tokens=4096, temperature=0.0, verbose=False)
        pages.append(res.text.strip())

    print("\n\n---\n\n".join(pages))


if __name__ == "__main__":
    main()
