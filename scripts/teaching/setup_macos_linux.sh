#!/usr/bin/env bash
# Carte Model Guide — Classroom Setup (macOS & Linux, 8 GB RAM CPU-only)
# Creates an isolated Python virtual environment for all CPU-only classroom tasks.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv-classroom}"

echo "==> Checking Python ($PYTHON_BIN)"
"$PYTHON_BIN" --version

echo "==> Creating virtual environment in $VENV_DIR"
"$PYTHON_BIN" -m venv "$VENV_DIR"

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip

echo "==> Installing CPU-only classroom packages"
if [[ "$(uname -s)" == "Linux" ]]; then
  pip install --index-url https://download.pytorch.org/whl/cpu torch
else
  pip install torch
fi

pip install sentence-transformers transformers pillow pymupdf4llm rapidocr

echo "==> Verifying Python imports"
python -c "import torch, transformers, sentence_transformers, pymupdf4llm, rapidocr; print('Python stack OK — PyTorch', torch.__version__)"

if command -v ollama >/dev/null 2>&1; then
  echo "==> Ollama found. Pulling Qwen3.5 2B (2.5 GB Q4)..."
  ollama pull qwen3.5:2b
else
  echo "==> Optional (for extraction, summarization, and captioning):"
  echo "    Install Ollama from https://ollama.com/download, then run:"
  echo "    ollama pull qwen3.5:2b"
fi

echo ""
echo "Setup complete. Activate anytime with:"
echo "  source $VENV_DIR/bin/activate"
echo "  python scripts/teaching/classroom_demo.py --task embeddings"
