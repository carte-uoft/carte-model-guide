# Carte Model Guide — Classroom Setup (Windows 10/11 PowerShell, 8 GB RAM CPU-only)
# Creates an isolated Python virtual environment for all CPU-only classroom tasks.
$ErrorActionPreference = "Stop"

$VenvDir = ".venv-classroom"

Write-Host "==> Checking Python"
py -3 --version

Write-Host "==> Creating virtual environment in $VenvDir"
py -3 -m venv $VenvDir

& "$VenvDir\Scripts\Activate.ps1"
python -m pip install --upgrade pip

Write-Host "==> Installing CPU-only PyTorch and classroom packages"
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install sentence-transformers transformers pillow pymupdf4llm rapidocr

Write-Host "==> Verifying Python imports"
python -c "import torch, transformers, sentence_transformers, pymupdf4llm, rapidocr; print('Python stack OK - PyTorch', torch.__version__)"

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "==> Ollama found. Pulling Qwen3.5 2B (2.5 GB Q4)..."
    ollama pull qwen3.5:2b
} else {
    Write-Host "==> Optional (for extraction, summarization, and captioning):"
    Write-Host "    Install Ollama from https://ollama.com/download, then run:"
    Write-Host "    ollama pull qwen3.5:2b"
}

Write-Host ""
Write-Host "Setup complete. Activate anytime in PowerShell with:"
Write-Host "  .\$VenvDir\Scripts\Activate.ps1"
Write-Host "  python scripts\teaching\classroom_demo.py --task embeddings"
