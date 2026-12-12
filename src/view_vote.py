"""Sami's colour-filter votes (experiments/views.py on sami/experiments), evaluated on OUR grouped folds.

Stage 1: frozen DINOv2-S at 224 px, CLS + mean patch token, 8 rotations/flips, for each of the five views
         (rgb, blaurot, kontrast, hsv, textur) -> runs/views/feat_<view>.npy, plus heinle.npy.
Stage 2: one logistic-regression vote per view + Heinle features (C as in Sami's vote.py), out-of-fold on
         StratifiedGroupKFold (near-duplicates grouped, same split as baseline.py), averaged
         -> runs/views/oof.npy (train rows, fold order like oof_fold*) and test.npy (352 rows, sample order;
         votes refit on all labeled images with the reviewed labels).
"""
import argparse, csv, os, sys, time
import numpy as np, torch, timm
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
sys.path.insert(0, os.path.dirname(__file__))
from sami_views import VIEW_NAMES, heinle_features, load_rgba, make_views
from baseline import dup_groups

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", default="runs/views")
ap.add_argument("--label_fixes", default="runs/label_fixes.csv")
ap.add_argument("--size", type=int, default=224); ap.add_argument("--c", type=float, default=0.2)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
paths = [f"{a.data}/{r['path']}" for r in rows]

if not os.path.exists(f"{a.out}/heinle.npy"):
    dev = "cuda" if torch.cuda.is_available() else "mps"
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=a.size).eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    def prep(p):
        rgb, sky = load_rgba(p); v = make_views(rgb, sky)
        return {n: np.asarray(Image.fromarray(i).resize((a.size, a.size), Image.BICUBIC)) for n, i in v.items()}, heinle_features(rgb, sky)
    feats = {n: [] for n in VIEW_NAMES}; hein = []; t0 = time.time()
    with torch.no_grad(), ThreadPoolExecutor(4) as pool:
        for s in range(0, len(paths), 32):
            prepared = list(pool.map(prep, paths[s:s + 32])); hein += [h for _, h in prepared]
            for n in VIEW_NAMES:
                b = (torch.from_numpy(np.stack([v[n] for v, _ in prepared])).permute(0, 3, 1, 2).float().to(dev) / 255 - mean) / std
                out = []
                for flip in (False, True):
                    bb = torch.flip(b, dims=[3]) if flip else b
                    for k in range(4):
                        t = model.forward_features(torch.rot90(bb, k, dims=[2, 3]))
                        out.append(torch.cat([t[:, 0], t[:, model.num_prefix_tokens:].mean(1)], 1))
                feats[n].append(torch.stack(out, 1).half().cpu().numpy())
            if s % 320 == 0: print(f"features {s}/{len(paths)} {time.time() - t0:.0f}s", flush=True)
    for n in VIEW_NAMES: np.save(f"{a.out}/feat_{n}.npy", np.concatenate(feats[n]))
    np.save(f"{a.out}/heinle.npy", np.stack(hein)); print(f"features done {time.time() - t0:.0f}s", flush=True)

lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
tr = np.where(lab >= 0)[0]; te = np.where(lab < 0)[0]; y = lab[tr]
g = dup_groups(paths)
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g[tr]))
labf = lab.copy()
if a.label_fixes and os.path.exists(a.label_fixes):
    idx = {r["image_id"]: i for i, r in enumerate(rows)}
    for f in csv.DictReader(open(a.label_fixes)): labf[idx[f["image_id"]]] = int(f["label"])
keep = labf >= 0; trf = np.where(keep & (lab >= 0))[0]

def probe_rot(xtr, ytr, xte, c):
    n, r, d = xtr.shape; sc = StandardScaler().fit(xtr.reshape(-1, d))
    clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(sc.transform(xtr.reshape(-1, d)), np.repeat(ytr, r))
    return clf.predict_proba(sc.transform(xte.reshape(-1, d))).reshape(len(xte), r, 7).mean(1)
def probe_flat(xtr, ytr, xte, c):
    sc = StandardScaler().fit(xtr)
    return LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(sc.transform(xtr), ytr).predict_proba(sc.transform(xte))

X = {}
for n in VIEW_NAMES:
    f = np.load(f"{a.out}/feat_{n}.npy").astype(np.float32); X[n] = f / np.linalg.norm(f, axis=2, keepdims=True)
H = np.load(f"{a.out}/heinle.npy")
oof = np.zeros((len(tr), 7)); test = np.zeros((len(te), 7)); per = {}
order = np.concatenate([va for _, va in folds])
for k, (t, v) in enumerate(folds):
    for n in VIEW_NAMES:
        p = probe_rot(X[n][tr][t], y[t], X[n][tr][v], a.c); oof[v] += p / 6; per.setdefault(n, np.zeros((len(tr), 7)))[v] = p
    p = probe_flat(H[tr][t], y[t], H[tr][v], 1.0); oof[v] += p / 6; per.setdefault("heinle", np.zeros((len(tr), 7)))[v] = p
    print(f"fold {k} done", flush=True)
for n in VIEW_NAMES: test += probe_rot(X[n][trf], labf[trf], X[n][te], a.c) / 6
test += probe_flat(H[trf], labf[trf], H[te], 1.0) / 6
for n, p in per.items(): print(f"  {n:9s} F1 {f1_score(y, p.argmax(1), average='macro')*100:5.1f}")
print(f"vote (all 6)  acc {accuracy_score(y, oof.argmax(1))*100:5.1f}  F1 {f1_score(y, oof.argmax(1), average='macro')*100:5.1f}")
np.save(f"{a.out}/oof_manifest_order.npy", oof)   # rows = train images in manifest order
np.save(f"{a.out}/test.npy", test)
