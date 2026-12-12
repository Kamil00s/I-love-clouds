"""Pick the final ensemble on out-of-fold predictions, then write its submission.

Members: baseline (frozen features + LogReg), every finished ft_* run, and the colour-view vote
(runs/views, if present). All out-of-fold on the same grouped 5-fold split. Weights 0/1/2 per member are
scored on Macro-F1, averaged over the original and the reviewed labels. Equal weights are kept unless
another combination beats them by more than 0.3 points (smaller gains are likely noise on 1,381 images).

  python code/compare_v3.py --data data --runs runs --out runs/submission_ensemble_v3.csv
"""
import argparse, csv, glob, itertools, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
sys.path.insert(0, os.path.dirname(__file__))
from baseline import dup_groups

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--runs", default="runs")
ap.add_argument("--label_fixes", default="runs/label_fixes.csv"); ap.add_argument("--out", required=True)
ap.add_argument("--weights", help="force weights, e.g. baseline=2,ft_convnext_s=1,ft_dinov2b=2,views=1")
a = ap.parse_args()

rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
tr = np.where(lab >= 0)[0]; te = np.where(lab < 0)[0]; y = lab[tr]
g = dup_groups([f"{a.data}/{r['path']}" for r in rows])
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g[tr]))
labf = lab.copy(); idx = {r["image_id"]: i for i, r in enumerate(rows)}
for f in csv.DictReader(open(a.label_fixes)): labf[idx[f["image_id"]]] = int(f["label"])
yf = labf[tr]; keep = labf >= 0; trf = np.where(keep & (lab >= 0))[0]

oof, test = {}, {}
F = np.concatenate([np.load(f"{a.runs}/baseline/feat_{n}.npy") for n in ("dinov2_s", "dinov2_b", "convnext_t")], 1)
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
oof["baseline"] = np.zeros((len(y), 7))
for t, v in folds: oof["baseline"][v] = clf().fit(F[tr][t], y[t]).predict_proba(F[tr][v])
test["baseline"] = clf().fit(F[trf], labf[trf]).predict_proba(F[te])
for run in sorted(glob.glob(f"{a.runs}/ft_*/")):
    if all(os.path.exists(f"{run}oof_fold{k}.npy") and os.path.exists(f"{run}test_fold{k}.npy") for k in range(5)):
        n = os.path.basename(run.rstrip("/")); oof[n] = np.zeros((len(y), 7))
        for k, (_, v) in enumerate(folds): oof[n][v] = np.load(f"{run}oof_fold{k}.npy")
        test[n] = np.mean([np.load(f"{run}test_fold{k}.npy") for k in range(5)], 0)
if os.path.exists(f"{a.runs}/views/test.npy"):
    oof["views"] = np.load(f"{a.runs}/views/oof_manifest_order.npy"); test["views"] = np.load(f"{a.runs}/views/test.npy")

names = list(oof)
def score(P):
    p = P.argmax(1)
    return (f1_score(y, p, average="macro") + f1_score(yf, p, average="macro")) / 2 * 100
print("single models:")
for n in names:
    p = oof[n].argmax(1)
    print(f"  {n:16s} orig acc {accuracy_score(y, p)*100:5.1f} F1 {f1_score(y, p, average='macro')*100:5.1f} | reviewed acc {accuracy_score(yf, p)*100:5.1f} F1 {f1_score(yf, p, average='macro')*100:5.1f}")
results = []
for w in itertools.product((0, 1, 2), repeat=len(names)):
    if sum(w) == 0 or (max(w) == 2 and min(x for x in w if x) == 2): continue
    P = sum(wi * oof[n] for wi, n in zip(w, names)) / sum(w)
    results.append((score(P), w))
results.sort(reverse=True)
eq = tuple(1 for _ in names); eq_s = score(sum(oof[n] for n in names) / len(names))
v1 = tuple(1 if n in ("baseline", "ft_dinov2b") else 0 for n in names)
v1_s = score(sum(w * oof[n] for w, n in zip(v1, names)) / sum(v1))
print(f"\nv1 (baseline + DINOv2): {v1_s:.2f}   all equal: {eq_s:.2f}")
print("best weightings (" + ", ".join(names) + "):")
for s, w in results[:8]: print(f"  {s:.2f}  {w}")
best_s, best_w = results[0]
pick = best_w if best_s > max(eq_s, v1_s) + 0.3 else (eq if eq_s >= v1_s else v1)
if a.weights:
    forced = {k: int(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    pick = tuple(forced.get(n, 0) for n in names)
pick_s = score(sum(w * oof[n] for w, n in zip(pick, names)) / sum(pick))
print(f"\npicked {dict(zip(names, pick))}  score {pick_s:.2f}")

P = sum(w * test[n] for w, n in zip(pick, names)) / sum(pick)
ids = [rows[i]["image_id"] for i in te]
assert ids == [r["image_id"] for r in csv.DictReader(open(f"{a.data}/sample_submission.csv"))]
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image_id", "prediction"]); w.writerows(zip(ids, P.argmax(1)))
json.dump({"members": names, "weights": pick, "oof_score": round(pick_s, 2), "v1_score": round(v1_s, 2)},
          open(a.out.replace(".csv", ".json"), "w"), indent=1)
print(f"wrote {a.out}  predicted per class {np.bincount(P.argmax(1), minlength=7).tolist()}")
