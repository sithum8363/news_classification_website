#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install --no-cache-dir -r requirements.txt

# Use a disposable build environment so the web service only needs ONNX Runtime.
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
python -m venv "$work/convert"
py="$work/convert/bin/python"
"$py" -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
"$py" -m pip install --no-cache-dir 'numpy==2.2.6' 'transformers==4.57.3' 'onnx==1.20.1' 'onnxruntime==1.24.4' 'tokenizers==0.22.2'
export HF_HOME="$work/huggingface" HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
"$py" prepare_model.py
python -c 'from bert_news_api import classify; print("Test prediction", classify(["News in Kandy"]))'
