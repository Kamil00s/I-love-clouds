#!/bin/bash
# Zweite Warteschlange neben run_views.sh: wartet, bis Swin-T (RGB) fertig ist, dann
# DINOv2-ViT-B-Merkmale bei 448 px pro Filter, dann Swin-T auf dem Kontrast-Filter.
# Start aus einer Login-Shell (bash -l), damit CUDA_VISIBLE_DEVICES gesetzt ist.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
PY=~/hackathon/bin/python
test -n "${CUDA_VISIBLE_DEVICES:-}" || { echo "CUDA_VISIBLE_DEVICES fehlt, bitte aus Login-Shell starten"; exit 1; }
while pgrep -u "$USER" -f "baseline/train.py --model swin" > /dev/null; do sleep 30; done
echo "=== vitb448 $(date +%H:%M:%S)"
$PY experiments/view_features.py --model vit_base_patch14_dinov2.lvd142m --size 448 --batch 8 --tag _vitb448 \
  --weights work/dinov2_vitb14.safetensors --workers 2 > work/logs/features_vitb448.log 2>&1
tail -1 work/logs/features_vitb448.log
echo "=== swin_kontrast $(date +%H:%M:%S)"
$PY experiments/train_views.py --view kontrast --model swin_tiny_patch4_window7_224.ms_in22k_ft_in1k --size 448 \
  > work/logs/train_swin_kontrast.log 2>&1
tail -3 work/logs/train_swin_kontrast.log
echo "=== fertig $(date +%H:%M:%S)"
