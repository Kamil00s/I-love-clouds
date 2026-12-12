"""Build a submission from every finished model (equal-weight average of class probabilities).

  python code/ensemble.py --data data --runs runs --out runs/submission_ensemble.csv [--label_fixes runs/label_fixes.csv]

Models: the baseline (logistic regression on cached DINOv2-S/B + ConvNeXt-T features, refit on all
labeled images with the reviewed labels) and every runs/ft_* run whose 5 fold models are all done
(mean of their test predictions). Equal weights: on out-of-fold data a 50/50 baseline/DINOv2 mix
was best (94.2% vs 93.0% / 92.4% alone).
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
ap.add_argument("--label_fixes")
ap.add_argument("--allow_partial", action="store_true", help="also use runs where only some folds are done")
a = ap.parse_args()

rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
classes = json.load(open(f"{a.data}/classes.json"))
lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
te = np.array([r["label"] == "" for r in rows])
if a.label_fixes and os.path.exists(a.label_fixes):
    idmap = {r["image_id"]: i for i, r in enumerate(rows)}
    for f in csv.DictReader(open(a.label_fixes)):
        lab[idmap[f["image_id"]]] = int(f["label"]) if int(f["label"]) >= 0 else -2
tr = lab >= 0

models = {}
F = np.concatenate([np.load(f"{a.runs}/baseline/feat_{n}.npy") for n in ("dinov2_s", "dinov2_b", "convnext_t")], 1)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
models["baseline"] = clf.fit(F[tr], lab[tr]).predict_proba(F[te])
for run in sorted(glob.glob(f"{a.runs}/ft_*/")):
    fs = [f"{run}test_fold{k}.npy" for k in range(5)]
    if all(os.path.exists(f) for f in fs):
        models[os.path.basename(run.rstrip("/"))] = np.mean([np.load(f) for f in fs], 0)
    elif any(os.path.exists(f) for f in fs):
        done = [f for f in fs if os.path.exists(f)]
        if a.allow_partial:
            models[f"{os.path.basename(run.rstrip('/'))} ({len(done)}/5 folds)"] = np.mean([np.load(f) for f in done], 0)
        else:
            print(f"skipping {run}: only {len(done)}/5 folds done (use --allow_partial)")

P = np.mean(list(models.values()), 0)
pred = P.argmax(1)
ids = [r["image_id"] for r, t in zip(rows, te) if t]
order = [r["image_id"] for r in csv.DictReader(open(f"{a.data}/sample_submission.csv"))]
assert ids == order, "row order differs from sample_submission.csv"
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "prediction"])
    for i, p in zip(ids, pred):
        w.writerow([i, int(p)])
np.save(a.out.replace(".csv", "_probs.npy"), P)
print("models:", ", ".join(models))
for n, m in models.items():
    print(f"  agreement of {n} with ensemble: {(m.argmax(1) == pred).mean():.3f}")
c = Counter(pred.tolist())
print("predicted per class:", {f"{k} {classes[k]}": c.get(k, 0) for k in range(7)})
print("wrote", a.out, f"({len(ids)} rows)")
