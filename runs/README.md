# Training runs (Selina)

All numbers are 5-fold cross-validation on the 1,381 labeled training images
(`StratifiedGroupKFold`, seed 0). Near-identical photos are grouped (complete linkage on the
central sky crop, correlation > 0.98), so a photo and its twin never sit in train and check
of the same fold. Without this grouping the scores are inflated.

| Run | What | Accuracy | Macro-F1 |
|---|---|---|---|
| `baseline/` | Frozen DINOv2-S + DINOv2-B + ConvNeXt-T features (8x rotation/flip averaged), logistic regression | 93.0% | 0.917 |
| `ft_dinov2b/` | Full fine-tune DINOv2-B, 448 px, 30 epochs, EMA, 8x TTA | 92.4% | 0.902 |
| baseline + DINOv2 (equal weights) | average of the two models' probabilities | **94.2%** | **0.930** |
| `ft_convnext_s/` | Full fine-tune ConvNeXt-S, 448 px, with reviewed labels + pseudo-labels | 94.1% | 0.928 |
| `views/` | Sami's five colour-filter views (frozen DINOv2-S per view + Heinle features), votes averaged | 93.8% | 0.922 |

Scores above are against the original labels. Fold accuracies, DINOv2: 93.9 / 91.3 / 92.8 / 92.8 / 91.3.

**Leaderboard (validation Macro-F1, 175 images):**
| Upload | Members (weights) | Score |
|---|---|---|
| `submission_ensemble_v1.csv` | baseline, DINOv2 | 95.79% |
| `submission_ensemble_v2.csv` | baseline, DINOv2, ConvNeXt fold 1 only | 95.91% |
| `submission_ensemble_v3pre.csv` | baseline ×2, DINOv2 ×2, colour views ×1 | **96.75%** |
| `submission_ensemble_v3.csv` | baseline ×2, ConvNeXt ×1, DINOv2 ×2, colour views ×1 | 95.79% |

v3pre and v3 differ in 2 of 352 images. `compare_v3.py` picks weights on the out-of-fold predictions
(average of Macro-F1 on original and reviewed labels), not on the leaderboard.

## Colour-filter views
`view_vote.py` runs the views from Sami's `experiments/views.py` (copied as `src/sami_views.py`) on our
grouped folds. Sami's own score (0.935) used folds without near-duplicate grouping; on grouped folds the
vote reaches 0.922, still the best frozen model.

## LightningChart
`lc_dashboard.py` draws training curves, F1 per class, model comparison and confusion matrix with
LightningChart Python (needs a license key in `.lightningchart_key`, which git ignores).
`runs/dashtera/*.csv` holds the same data for import into Dashtera.

## Label review
`review_candidates.py` lists training images whose label looks doubtful: near-identical twins with
different labels, or images where the out-of-fold models are confident about another class.
The 47 strongest cases were reviewed by hand in `label_review.py`: 32 labels changed, 15 kept.
- `review_items.json`: candidates with model suggestion and twins
- `label_review_decisions.json`: every decision; `label_fixes.csv`: only the changes (read by `--label_fixes`)

Most changes: Cirrostratus → Clear sky (8), Stratocumulus → Stratus (6), Clear sky → Cumulus (5).
The CV folds always come from the original labels, so runs stay comparable; `verify_fold.py`
reports accuracy against both the original and the reviewed labels.

## Pseudo-labels
`pseudo_label.py` labels val/test images where every model agrees and the averaged confidence is
≥ 0.9: 230 of 352 images (`pseudo_labels.csv`). `finetune.py --pseudo` adds them to training,
except in folds where a near-duplicate of the image is a check image.

## Files
- `baseline/results.json`: per-class F1 and confusion matrix; `submission_baseline.csv`
- `ft_*/oof_fold{k}.npy`, `views/oof_manifest_order.npy`: class probabilities for the check images of fold k (fold split order);
  `test_fold{k}.npy`: probabilities for the 352 val/test images in `sample_submission.csv` order;
  `results.json`, `submission.csv`, `args.json`: overall result, the run's own submission, settings

## Reproduce
```sh
python src/baseline.py --data skyclass-dataset --out runs/baseline
python src/finetune.py --data skyclass-dataset --out runs/ft_dinov2b                     # GPU, ~20 min/fold
python src/review_candidates.py --data skyclass-dataset --runs runs --out runs/review_items.json
SKYCLASS_DATA=skyclass-dataset python src/label_review.py                                # http://localhost:8765
python src/pseudo_label.py --data skyclass-dataset --runs runs --out runs/pseudo_labels.csv --label_fixes runs/label_fixes.csv
python src/finetune.py --data skyclass-dataset --out runs/ft_convnext_s --model convnext_small.fb_in22k_ft_in1k_384 \
    --lr 1e-4 --layer_decay 0.8 --label_fixes runs/label_fixes.csv --pseudo runs/pseudo_labels.csv
python src/view_vote.py --data skyclass-dataset --out runs/views                        # colour views
python src/compare_v3.py --data skyclass-dataset --runs runs --out runs/submission.csv --label_fixes runs/label_fixes.csv
python src/verify_fold.py --run runs/ft_dinov2b --data skyclass-dataset --log <training log>
```
`baseline.py` must run first: the other scripts reuse its cached features (`runs/baseline/feat_*.npy`,
kept out of git). Needs `torch`, `torchvision`, `timm`, `scikit-learn`, `scipy`, `Pillow`.
