"""SkyClass baseline: frozen pretrained features + logistic regression.

Run on the Spark:  python code/baseline.py --data ~/skyclass/data --out ~/skyclass/runs/baseline
Steps:
  1. group near-duplicate images (so twins never sit in train AND check fold)
  2. extract features with several pretrained backbones (rotation/flip TTA averaged)
  3. 5-fold StratifiedGroupKFold, logistic regression with balanced class weights
  4. report accuracy, macro F1, per-class F1, confusion matrix; write a baseline submission
"""
import argparse, csv, json, os, time
import numpy as np
import torch, timm
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

BACKBONES = {  # name -> (timm id, input size)
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 448),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 448),
    "convnext_t": ("convnext_tiny.fb_in22k_ft_in1k_384", 384),
}


def load_rgb(path):
    # transparent corners are already black in RGB; just drop alpha
    return Image.open(path).convert("RGB")


def dup_groups(paths, thr=0.98):
    """Group near-identical images (central sky crop correlation > thr).

    Complete linkage: every member must be near-identical to every other member.
    (Transitive union-find chained all similar-looking clear skies into one giant
    group, which put the whole class in a single CV fold.)
    """
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    V = []
    for p in paths:
        g = load_rgb(p).crop((200, 200, 569, 569)).resize((24, 24)).convert("L")
        v = np.asarray(g, np.float32).ravel()
        V.append((v - v.mean()) / (v.std() + 1e-6))
    V = np.array(V) / 24.0
    D = np.clip(1 - V @ V.T, 0, None)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="complete")
    return fcluster(Z, t=1 - thr, criterion="distance")


@torch.no_grad()
def extract(paths, timm_id, size, dev, bs=32):
    model = timm.create_model(timm_id, pretrained=True, num_classes=0,
                              **({"img_size": size} if "dinov2" in timm_id else {}))
    model.eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
    feats = []
    for k in range(0, len(paths), bs):
        x = np.stack([np.asarray(load_rgb(p).resize((size, size), Image.BICUBIC)) for p in paths[k:k + bs]])
        x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float().div(255)
        x = (x - mean) / std
        f = 0
        # sky is rotation invariant: average 4 rotations x 2 flips
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            for flip in (False, True):
                xf = x.flip(3) if flip else x
                for r in range(4):
                    f = f + model(torch.rot90(xf, r, (2, 3))).float()
        feats.append((f / 8).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(f"{a.data}/manifest.csv")))
    classes = json.load(open(f"{a.data}/classes.json"))
    paths = [f"{a.data}/{r['path']}" for r in rows]
    lab = np.array([int(r["label"]) if r["label"] else -1 for r in rows])
    tr = lab >= 0

    groups = dup_groups(paths)
    sizes = np.bincount(groups)
    print(f"{len(rows)} images, {len(set(groups))} duplicate groups, largest {sorted(sizes)[-3:][::-1]}", flush=True)

    feats = {}
    for name, (tid, size) in BACKBONES.items():
        fp = f"{a.out}/feat_{name}.npy"
        if os.path.exists(fp):
            feats[name] = np.load(fp)
        else:
            t = time.time()
            feats[name] = extract(paths, tid, size, dev)
            np.save(fp, feats[name])
            print(f"features {name}: {feats[name].shape} in {time.time() - t:.0f}s", flush=True)
    feats["all"] = np.concatenate([feats[n] for n in BACKBONES], 1)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(cv.split(np.zeros(tr.sum()), lab[tr], groups[tr]))
    y = lab[tr]
    results = {}
    for name, F in feats.items():
        X = F[tr]
        best = None
        for C in (0.01, 0.1, 1.0):
            oof = np.zeros(len(y), int)
            for tri, vai in folds:
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
                clf.fit(X[tri], y[tri])
                oof[vai] = clf.predict(X[vai])
            f1 = f1_score(y, oof, average="macro")
            if best is None or f1 > best[0]:
                best = (f1, C, oof)
        f1, C, oof = best
        results[name] = dict(macro_f1=round(f1, 4), acc=round(accuracy_score(y, oof), 4), C=C,
                             per_class_f1=dict(zip(classes, f1_score(y, oof, average=None).round(3).tolist())),
                             confusion=confusion_matrix(y, oof).tolist())
        print(f"{name:11s} macroF1={f1:.3f} acc={results[name]['acc']:.3f} C={C}", flush=True)

    bestname = max(results, key=lambda n: results[n]["macro_f1"])
    r = results[bestname]
    print(f"\nbest: {bestname}\nper-class F1: {r['per_class_f1']}\nconfusion (rows=true, cols=pred):")
    for i, row in enumerate(r["confusion"]):
        print(f"  {i} {row}")
    json.dump(dict(results=results, best=bestname), open(f"{a.out}/results.json", "w"), indent=1)

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=r["C"], max_iter=3000, class_weight="balanced"))
    clf.fit(feats[bestname][tr], y)
    pred = clf.predict(feats[bestname][~tr])
    with open(f"{a.out}/submission_baseline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "prediction"])
        for row, p in zip([r_ for r_, t in zip(rows, tr) if not t], pred):
            w.writerow([row["image_id"], int(p)])
    print("wrote", f"{a.out}/submission_baseline.csv")


if __name__ == "__main__":
    main()
