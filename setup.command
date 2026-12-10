#!/bin/zsh
# One-time setup. Double-click, or run: ./setup.command
set -e
cd "$(dirname "$0")"
echo "1/4 Python environment"
python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
echo "2/4 On-device text recognition (Apple Vision)"
swiftc -O tools/ocr.swift -o tools/ocr
echo "3/4 LM Studio"
LMS=~/.lmstudio/bin/lms
[ -x "$LMS" ] || { echo "Install LM Studio from https://lmstudio.ai, open it once, then run this again."; exit 1; }
"$LMS" server start >/dev/null
echo "4/4 AI models (about 9 GB download)"
"$LMS" get https://huggingface.co/lmstudio-community/Qwen3-VL-8B-Instruct-MLX-4bit --yes
"$LMS" get https://huggingface.co/unsloth/medgemma-1.5-4b-it-GGUF@Q4_K_M --yes
echo "Done. Double-click start.command to open the app."
