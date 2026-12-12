#!/bin/bash
# Trainiert pro Farbfilter ein ConvNeXt-Small (5 Folds) nacheinander auf der zugewiesenen MIG-GPU.
# Start aus einer Login-Shell (bash -l), damit CUDA_VISIBLE_DEVICES gesetzt ist.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=.
test -n "${CUDA_VISIBLE_DEVICES:-}" || { echo "CUDA_VISIBLE_DEVICES fehlt, bitte aus Login-Shell starten"; exit 1; }
for view in ${VIEWS:-kontrast blaurot textur rgb hsv}; do
  echo "=== $view $(date +%H:%M:%S)"
  python experiments/train_views.py --view "$view" "$@" > "work/logs/train_${view}.log" 2>&1
  tail -3 "work/logs/train_${view}.log"
done
echo "=== fertig $(date +%H:%M:%S)"
