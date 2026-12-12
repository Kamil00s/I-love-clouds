"""Find training labels worth a human look.

  python code/review_candidates.py --data data --runs runs --out runs/review_items.json

Two kinds of candidates:
  twin  - near-identical photos (sky-crop correlation > 0.97) that carry different labels
  model - the out-of-fold ensemble (baseline + finished fine-tune folds) is confident the label is wrong
"""
import argparse, csv, glob, json, os, sys
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(__file__))
from baseline import dup_groups

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--twin_thr", type=float, default=0.97)
a = ap.parse_args()

rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
classes = json.load(open(f"{a.data}/classes.json"))
paths = [f"{a.data}/{r['path']}" for r in rows]
lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
tr_idx = np.where(lab >= 0)[0]
y = lab[tr_idx]
groups = dup_groups(paths)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, groups[tr_idx]))

# out-of-fold probabilities: baseline (all folds) averaged with each finished fine-tune fold
F = np.concatenate([np.load(f"{a.runs}/baseline/feat_{n}.npy") for n in ("dinov2_s", "dinov2_b", "convnext_t")], 1)[tr_idx]
P = np.zeros((len(y), 7))
for tri, vai in folds:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
    P[vai] = clf.fit(F[tri], y[tri]).predict_proba(F[vai])
used = ["baseline"]
for run in sorted(glob.glob(f"{a.runs}/ft_*/")):
    done = [k for k in range(5) if os.path.exists(f"{run}oof_fold{k}.npy")]
    if not done:
        continue
    for k in done:  # sum probabilities; normalising below gives an equal-weight average
        P[folds[k][1]] += np.load(f"{run}oof_fold{k}.npy")
    used.append(f"{os.path.basename(run.rstrip('/'))} folds {[k + 1 for k in done]}")
P = P / P.sum(1, keepdims=True)
pred = P.argmax(1)
print(f"ensemble out-of-fold accuracy {np.mean(pred == y):.4f} ({'+'.join(used)})")

# near-identical twins on the central sky crop
V = []
for i in tr_idx:
    g = Image.open(paths[i]).convert("RGB").crop((200, 200, 569, 569)).resize((24, 24)).convert("L")
    v = np.asarray(g, np.float32).ravel()
    V.append((v - v.mean()) / (v.std() + 1e-6))
V = np.array(V) / 24.0
S = V @ V.T
np.fill_diagonal(S, -1)

items = {}
def add(n, reason, **extra):
    it = items.setdefault(n, dict(image_id=rows[tr_idx[n]]["image_id"], path=rows[tr_idx[n]]["path"], label=int(y[n]),
                                  model_pred=int(pred[n]), model_conf=round(float(P[n].max()), 3),
                                  label_prob=round(float(P[n, y[n]]), 3), reasons=[], twins=[]))
    if reason not in it["reasons"]:
        it["reasons"].append(reason)
    for t in extra.get("twins", []):
        if t not in it["twins"]:
            it["twins"].append(t)

for i, j in zip(*np.where(np.triu(S, 1) > a.twin_thr)):
    if y[i] != y[j]:
        add(i, "twin", twins=[rows[tr_idx[j]]["image_id"]])
        add(j, "twin", twins=[rows[tr_idx[i]]["image_id"]])
for n in np.where((P[np.arange(len(y)), y] < 0.15) & (P.max(1) > 0.6))[0]:
    add(n, "model")

out = sorted(items.values(), key=lambda it: (it["label_prob"]))
json.dump(dict(classes=classes, items=out), open(a.out, "w"), indent=1)
print(f"{len(out)} images to review: {sum('twin' in i['reasons'] for i in out)} in contradictory twin pairs, "
      f"{sum('model' in i['reasons'] for i in out)} where the models confidently disagree")
from collections import Counter
print("label -> model suggestion:", Counter((i["label"], i["model_pred"]) for i in out).most_common(8))
