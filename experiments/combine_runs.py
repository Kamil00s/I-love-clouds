"""Legt die Stimmen fertig trainierter Läufe zusammen (Mittel der Wahrscheinlichkeiten) und schreibt eine Abgabe.

Aufruf: python experiments/combine_runs.py work/runs/convnext_small_384_kontrast_s0 work/runs/... [--out name]
Jeder Lauf braucht oof.npy, oof_ids.npy und hidden.npy aus baseline/train.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
N_CLASSES = 7


def macro_f1(y, probs):
    return round(float(f1_score(y, probs.argmax(1), average="macro", labels=range(N_CLASSES), zero_division=0)), 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="filter_vote")
    args = parser.parse_args()

    manifest = pd.read_csv(DATA / "manifest.csv")
    train = manifest[manifest.split == "train"]
    hidden_ids = manifest.image_id[manifest.split.isin(["validation", "test"])].to_numpy()
    y = train.label.astype(int).to_numpy()

    oofs, hiddens, report = [], [], {"einzeln": {}}
    for run in map(Path, args.runs):
        # allow_pickle nur, weil train.py die IDs als Objekt-Array speichert; die Dateien stammen aus unseren eigenen Läufen.
        ids = np.load(run / "oof_ids.npy", allow_pickle=True)
        assert (ids == train.image_id.to_numpy()).all(), f"{run}: OOF-Reihenfolge passt nicht"
        oofs.append(np.load(run / "oof.npy"))
        hiddens.append(np.load(run / "hidden.npy"))
        report["einzeln"][run.name] = macro_f1(y, oofs[-1])

    vote = np.mean(oofs, axis=0)
    report["soft_vote"] = macro_f1(y, vote)
    report["fehler_soft_vote"] = int((vote.argmax(1) != y).sum())
    report["f1_pro_klasse"] = np.round(f1_score(y, vote.argmax(1), average=None, labels=range(N_CLASSES)), 3).tolist()
    report["konfusion"] = confusion_matrix(y, vote.argmax(1), labels=range(N_CLASSES)).tolist()
    print(json.dumps(report, indent=2, ensure_ascii=False))

    out = ROOT / "work" / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    prediction = np.mean(hiddens, axis=0).argmax(1)
    submission = pd.DataFrame({"image_id": hidden_ids, "prediction": prediction})
    assert len(submission) == 352 and submission.prediction.between(0, N_CLASSES - 1).all()
    submission.to_csv(out / f"{args.out}.csv", index=False)
    (out / f"{args.out}.json").write_text(json.dumps({"runs": args.runs, **report}, indent=2, ensure_ascii=False))
    print("geschrieben:", out / f"{args.out}.csv", submission.prediction.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
