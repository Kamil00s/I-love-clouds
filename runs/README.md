# Training runs (Selina)

All numbers are 5-fold cross-validation on the 1,381 labeled training images
(`StratifiedGroupKFold`, seed 0). Near-identical photos are grouped (complete linkage on the
central sky crop, correlation > 0.98), so a photo and its twin never sit in train and check
of the same fold. Without this grouping the scores are inflated.

| Run | What | Accuracy | Macro-F1 |
|---|---|---|---|
| `baseline/` | Frozen DINOv2-S + DINOv2-B + ConvNeXt-T features (8x rotation/flip averaged), logistic regression | 93.0% | 0.917 |
| `ft_dinov2b/` | Full fine-tune DINOv2-B, 448 px, 30 epochs, EMA, 8x TTA | in progress (fold 0: 93.9%, fold 1: 91.3%) | |

Averaging baseline and fine-tune probabilities gave 95.7% / 94.6% on folds 0 / 1.

## Files
- `baseline/results.json`: per-class F1 and confusion matrix; `submission_baseline.csv`: predictions for the 352 val/test images
- `ft_dinov2b/oof_fold{k}.npy`: class probabilities for the check images of fold k (same order as the fold split);
  `test_fold{k}.npy`: probabilities for the 352 val/test images in `sample_submission.csv` order; `args.json`: settings

## Reproduce
```sh
python src/baseline.py --data skyclass-dataset --out runs/baseline
python src/finetune.py --data skyclass-dataset --out runs/ft_dinov2b      # needs a GPU, ~20 min per fold
python src/verify_fold.py --run runs/ft_dinov2b --data skyclass-dataset --log <training log>
```
Needs `torch`, `torchvision`, `timm`, `scikit-learn`, `scipy`, `Pillow`.
