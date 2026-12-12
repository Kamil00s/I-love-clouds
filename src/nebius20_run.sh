#!/usr/bin/env bash
# Mit OpenAI Codex erstellt.
# Versuch 20 in der Serverumgebung ausführen.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Use your assigned GPU in a login shell}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$HOME/hackathon/bin/python"
export PYTHONPATH="$PWD/deps:$PWD"
if ! "$py" -c 'from transformers import Dinov2Model; import safetensors'; then
    "$py" -m pip install --target "$PWD/deps" --no-deps transformers==4.57.6 safetensors \
        huggingface-hub==0.36.2 tokenizers==0.22.2 regex tqdm requests pyyaml packaging filelock fsspec
fi
"$py" -u -m src.highres20 --device cuda --tta --batch 16
