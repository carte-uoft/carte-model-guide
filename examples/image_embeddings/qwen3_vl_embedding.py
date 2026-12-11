#!/usr/bin/env python3
"""Local image-text embeddings with Qwen3-VL-Embedding (MacBook Pro, 12 GB PC, or 48 GB Workstation).

Install:
    pip install transformers torch torchvision pillow numpy

Run (MacBook Pro / 12 GB Gaming PC):
    python examples/image_embeddings/qwen3_vl_embedding.py --model Qwen/Qwen3-VL-Embedding-2B

Run (48 GB ML Workstation):
    python examples/image_embeddings/qwen3_vl_embedding.py --model Qwen/Qwen3-VL-Embedding-8B
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

INSTRUCTION = "Retrieve the scientific figure or chart that answers the user's question."


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    idx = attention_mask.sum(dim=1) - 1
    pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), idx]
    return torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-VL-Embedding-2B")
    p.add_argument(
        "--images",
        nargs="+",
        default=[
            "public/examples/captioning/cap01_battery_chart.png",
            "public/examples/captioning/cap02_hpc_pipeline.png",
        ],
    )
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device != "cpu" else torch.float32

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, dtype=dtype, trust_remote_code=True).to(device).eval()

    img_vecs = []
    with torch.no_grad():
        for path in args.images:
            img = Image.open(path).convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}]}]
            prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            inputs = processor(text=[prompt], images=[img], return_tensors="pt", padding=True).to(device)
            out = model(**inputs)
            img_vecs.append(last_token_pool(out.last_hidden_state, inputs["attention_mask"]).cpu().numpy()[0])

        query = "Which chart shows electric bus battery capacity retention?"
        q_msgs = [
            {"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
            {"role": "user", "content": [{"type": "text", "text": query}]},
        ]
        q_prompt = processor.apply_chat_template(q_msgs, tokenize=False, add_generation_prompt=False)
        q_in = processor(text=[q_prompt], return_tensors="pt", padding=True).to(device)
        q_vec = last_token_pool(model(**q_in).last_hidden_state, q_in["attention_mask"]).cpu().numpy()[0]

    scores = np.stack(img_vecs) @ q_vec
    for path, score in sorted(zip(args.images, scores), key=lambda x: -x[1]):
        print(f"  {score:.3f}  {Path(path).name}")


if __name__ == "__main__":
    main()
