#!/bin/bash
# Runs on the GPU machine inside tmux. Waits for the DINOv2 run to finish, builds pseudo-labels
# (baseline + all 5 DINOv2 folds, reviewed label fixes applied), runs a short smoke test of the
# ConvNeXt setup, then the full 5 folds with label fixes + pseudo-labels.
cd ~/skyclass || exit 1
PY=${PY:-python3}
FIXES=runs/label_fixes.csv
echo "waiting for tmux session skyclass-ft to finish ($(date +%H:%M))"
while tmux has-session -t skyclass-ft 2>/dev/null; do sleep 20; done
echo "skyclass-ft finished ($(date +%H:%M))"
ls runs/ft_dinov2b/oof_fold{0,1,2,3,4}.npy >/dev/null || { echo "DINOv2 RUN INCOMPLETE, not starting"; exit 1; }

$PY code/pseudo_label.py --data data --runs runs --out runs/pseudo_labels.csv --label_fixes $FIXES || { echo "PSEUDO-LABELING FAILED"; exit 1; }

echo "smoke test ($(date +%H:%M))"
rm -rf runs/smoke_cnx
$PY code/finetune.py --data data --out runs/smoke_cnx --model convnext_small.fb_in22k_ft_in1k_384 \
    --size 448 --lr 1e-4 --layer_decay 0.8 --epochs 1 --folds 0 \
    --label_fixes $FIXES --pseudo runs/pseudo_labels.csv > runs/smoke_cnx.log 2>&1 \
    || { tail -20 runs/smoke_cnx.log; echo "SMOKE TEST FAILED"; exit 1; }
grep -E "train .* pseudo|peak" runs/smoke_cnx.log | tail -2
rm -rf runs/smoke_cnx
echo "smoke test ok; starting full ConvNeXt run ($(date +%H:%M))"

$PY code/finetune.py --data data --out runs/ft_convnext_s --model convnext_small.fb_in22k_ft_in1k_384 \
    --size 448 --lr 1e-4 --layer_decay 0.8 --epochs 30 \
    --label_fixes $FIXES --pseudo runs/pseudo_labels.csv
echo "ConvNeXt run finished ($(date +%H:%M))"
