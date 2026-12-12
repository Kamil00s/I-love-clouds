import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
WORK = ROOT / "work"
N_CLASSES = 7


def load(name):
    feats = np.load(WORK / f"feat_{name}.npy").astype(np.float32)
    meta = json.loads((WORK / f"feat_{name}.json").read_text())
    feats /= np.linalg.norm(feats, axis=2, keepdims=True)
    return feats, meta["ids"]


def fit_predict(train_x, train_y, test_x, c):
    n, views, dim = train_x.shape
    scaler = StandardScaler().fit(train_x.reshape(-1, dim))
    clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
    clf.fit(scaler.transform(train_x.reshape(-1, dim)), np.repeat(train_y, views))
    m = test_x.shape[0]
    probs = clf.predict_proba(scaler.transform(test_x.reshape(-1, dim)))
    return probs.reshape(m, views, N_CLASSES).mean(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="vit_small_patch14_dinov2_448")
    parser.add_argument("--c", type=float, nargs="+", default=[0.05, 0.2, 1.0])
    args = parser.parse_args()

    feats, ids = load(args.name)
    manifest = pd.read_csv(DATA / "manifest.csv").set_index("image_id").loc[ids].reset_index()
    train_mask = (manifest.split == "train").to_numpy()
    hidden_mask = manifest.split.isin(["validation", "test"]).to_numpy()
    x, y = feats[train_mask], manifest.label[train_mask].astype(int).to_numpy()

    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(x, y))
    best = None
    for c in args.c:
        oof = np.zeros((len(y), N_CLASSES))
        for tr, va in folds:
            oof[va] = fit_predict(x[tr], y[tr], x[va], c)
        score = f1_score(y, oof.argmax(1), average="macro", labels=range(N_CLASSES), zero_division=0)
        print(f"C={c}: macro-F1 {score:.4f}", flush=True)
        if best is None or score > best[0]:
            best = (score, c, oof)

    score, c, oof = best
    pred = oof.argmax(1)
    print(f"best C={c} macro-F1 {score:.4f}")
    print("per class F1", np.round(f1_score(y, pred, average=None, labels=range(N_CLASSES)), 3).tolist())
    print(confusion_matrix(y, pred, labels=range(N_CLASSES)))

    hidden_probs = fit_predict(x, y, feats[hidden_mask], c)
    np.save(WORK / f"oof_{args.name}.npy", oof)
    np.save(WORK / f"hidden_{args.name}.npy", hidden_probs)
    submission = pd.DataFrame({"image_id": manifest.image_id[hidden_mask].to_numpy(), "prediction": hidden_probs.argmax(1)})
    assert len(submission) == 352 and submission.prediction.between(0, N_CLASSES - 1).all()
    path = WORK / f"submission_{args.name}.csv"
    submission.to_csv(path, index=False)
    print("wrote", path, submission.prediction.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
