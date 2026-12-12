"""Pick confidently predicted val/test images as extra training data (pseudo-labels).

  python code/pseudo_label.py --data data --runs runs --out runs/pseudo_labels.csv [--label_fixes runs/label_fixes.csv]

Models combined (equal weight): the baseline (logistic regression on the cached features, refit on
all labeled images, label fixes applied) and every fine-tune run in runs/ft_* (mean of its fold models).
An image becomes a pseudo-label only if the averaged confidence is >= --thr (default 0.9: label smoothing keeps confidences below ~0.95) AND every model picks the
same class. Feed the CSV to finetune.py --pseudo; it keeps pseudo images out of training whenever a
near-duplicate of them is a check image of that fold.
"""
import argparse, csv, glob, json, os
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--thr", type=float, default=0.9)
ap.add_argument("--label_fixes")
a = ap.parse_args()

rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
classes = json.load(open(f"{a.data}/classes.json"))
lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
if a.label_fixes and os.path.exists(a.label_fixes):
    idmap = {r["image_id"]: i for i, r in enumerate(rows)}
    for f in csv.DictReader(open(a.label_fixes)):
        lab[idmap[f["image_id"]]] = int(f["label"]) if int(f["label"]) >= 0 else -2  # -2 = dropped, not unlabeled
tr = lab >= 0
te = np.array([r["label"] == "" for r in rows])

models = {}
F = np.concatenate([np.load(f"{a.runs}/baseline/feat_{n}.npy") for n in ("dinov2_s", "dinov2_b", "convnext_t")], 1)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
models["baseline"] = clf.fit(F[tr], lab[tr]).predict_proba(F[te])
for run in sorted(glob.glob(f"{a.runs}/ft_*/")):
    fs = sorted(glob.glob(f"{run}test_fold*.npy"))
    if fs:
        models[f"{os.path.basename(run.rstrip('/'))} ({len(fs)} folds)"] = np.mean([np.load(f) for f in fs], 0)

P = np.mean(list(models.values()), 0)
votes = np.stack([m.argmax(1) for m in models.values()])
agree = (votes == votes[0]).all(0)
conf = P.max(1)
sel = agree & (conf >= a.thr)
ids = [r["image_id"] for r, t in zip(rows, te) if t]
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "label", "confidence"])
    for i in np.where(sel)[0]:
        w.writerow([ids[i], int(P[i].argmax()), round(float(conf[i]), 4)])

print("models:", ", ".join(models))
print(f"{te.sum()} unlabeled images; all models agree on {agree.sum()}; selected {sel.sum()} with confidence >= {a.thr}")
c = Counter(P[sel].argmax(1).tolist())
print("selected per class:", {f"{k} {classes[k]}": c.get(k, 0) for k in range(7)})
for t in (0.8, 0.9, 0.95, 0.98):
    print(f"  at threshold {t}: {(agree & (conf >= t)).sum()} images")
print("wrote", a.out)
