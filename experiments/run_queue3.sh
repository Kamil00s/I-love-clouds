#!/bin/bash
# Ersetzt das HSV-CNN aus run_views.sh: wartet, bis das RGB-CNN fertig ist, dann Swin-B (in22k, nativ 384 px)
# mit Farb-Jitter 0.15 / Sättigung 0.15. Batch 8, damit es neben ViT-B-Merkmalen und Swin-T in 20 GB passt.
# Start aus einer Login-Shell (bash -l), damit CUDA_VISIBLE_DEVICES gesetzt ist.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
test -n "${CUDA_VISIBLE_DEVICES:-}" || { echo "CUDA_VISIBLE_DEVICES fehlt, bitte aus Login-Shell starten"; exit 1; }
while pgrep -u "$USER" -f "train_views.py --view rgb" > /dev/null; do sleep 30; done
echo "=== swin_base_384 $(date +%H:%M:%S)"
~/hackathon/bin/python baseline/train.py --model swin_base_patch4_window12_384.ms_in22k_ft_in1k --size 384 \
  --batch 8 --jitter 0.15 --saturation 0.15 > work/logs/train_swin_base_rgb.log 2>&1
tail -3 work/logs/train_swin_base_rgb.log
echo "=== fertig $(date +%H:%M:%S)"
