"""Eine DINOv2-Probe pro Farbfilter: OOF-Wahrscheinlichkeiten (5 Folds wie train.py) und Val/Test-Wahrscheinlichkeiten.

Aufruf: python experiments/probe_voters.py --tag _vitb
Schreibt work/views/voters<tag>.npz mit oof_<ansicht> und hidden_<ansicht>, Grundlage für experiments/ensemble.py.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.views import VIEW_NAMES
from experiments.vote import DATA, N_CLASSES, ROOT, VIEWS, load_view, macro_f1, probe_view

C = 0.2  # wie in vote.py, nicht getunt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--views", nargs="+", default=list(VIEW_NAMES), choices=VIEW_NAMES)
    args = parser.parse_args()

    manifest = pd.read_csv(DATA / "manifest.csv")
    assert json.loads((VIEWS / "ids.json").read_text()) == manifest.image_id.tolist()
    train = (manifest.split == "train").to_numpy()
    hidden = manifest.split.isin(["validation", "test"]).to_numpy()
    y = manifest.label[train].astype(int).to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))

    out = {}
    for name in args.views:
        x = load_view(name, args.size, args.tag)
        oof = np.zeros((len(y), N_CLASSES))
        for tr, va in folds:
            oof[va] = probe_view(x[train][tr], y[tr], x[train][va], C)
        out[f"oof_{name}"] = oof
        out[f"hidden_{name}"] = probe_view(x[train], y, x[hidden], C)
        print(f"{name}{args.tag}: macro-F1 {macro_f1(y, oof.argmax(1)):.4f}", flush=True)
        if args.tag:
            save_as_run(f"dinov2{args.tag}_{name}_probe", oof, out[f"hidden_{name}"], manifest.image_id[train].to_numpy())
    np.savez(VIEWS / f"voters{args.tag}.npz", **out)


def save_as_run(name, oof, hidden, train_ids):
    """Gleiches Format wie baseline/train.py, damit baseline/ensemble_all.py die Stimme automatisch aufnimmt."""
    run = ROOT / "work" / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    np.save(run / "oof.npy", oof)
    np.save(run / "oof_ids.npy", train_ids)
    np.save(run / "hidden.npy", hidden)


if __name__ == "__main__":
    main()
