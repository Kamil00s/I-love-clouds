"""Vergleicht alle Stimmen und Modellfamilien nebeneinander und schreibt die Abgabe der besten festen Mischung.

Quellen: --voters work/views/voters<tag>.npz (DINOv2-Proben pro Filter), --runs work/runs/<lauf> (fine-tunte CNNs),
--heinle (12 Heinle-Merkmale, logistische Regression). Alle OOF auf denselben 5 Folds wie train.py.
Zwei feste Mischungen, keine Gewichte auf OOF getunt: alle Stimmen gleich, oder jede Familie gleich.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from experiments.vote import DATA, N_CLASSES, ROOT, VIEWS, probe_flat

OUT = ROOT / "work" / "submissions"


def macro_f1(y, probs):
    return round(float(f1_score(y, probs.argmax(1), average="macro", labels=range(N_CLASSES), zero_division=0)), 4)


def load_voters(path):
    data = np.load(path)
    family = Path(path).stem
    return {f"{family}:{key[4:]}": (data[key], data["hidden_" + key[4:]]) for key in data.files if key.startswith("oof_")}


def load_run(path, train_ids):
    run = Path(path)
    # allow_pickle nur, weil train.py die IDs als Objekt-Array speichert; die Dateien stammen aus unseren eigenen Läufen.
    assert (np.load(run / "oof_ids.npy", allow_pickle=True) == train_ids).all(), f"{run}: Reihenfolge passt nicht"
    return {f"cnn:{run.name}": (np.load(run / "oof.npy"), np.load(run / "hidden.npy"))}


def heinle_voter(manifest, y, folds):
    feats = np.load(VIEWS / "heinle.npy")
    train = (manifest.split == "train").to_numpy()
    hidden = manifest.split.isin(["validation", "test"]).to_numpy()
    oof = np.zeros((len(y), N_CLASSES))
    for tr, va in folds:
        oof[va] = probe_flat(feats[train][tr], y[tr], feats[train][va], 1.0)
    return {"voters:heinle": (oof, probe_flat(feats[train], y, feats[hidden], 1.0))}  # gehört zur DINOv2-Abstimmung (0.935 mit Heinle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voters", nargs="*", default=[])
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--heinle", action="store_true")
    parser.add_argument("--out", default="ensemble")
    args = parser.parse_args()

    manifest = pd.read_csv(DATA / "manifest.csv")
    train = manifest[manifest.split == "train"]
    y = train.label.astype(int).to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))

    voters = {}
    for path in args.voters:
        voters.update(load_voters(path))
    for path in args.runs:
        voters.update(load_run(path, train.image_id.to_numpy()))
    if args.heinle:
        voters.update(heinle_voter(manifest, y, folds))

    families = sorted({name.split(":")[0] for name in voters})
    report = {"stimmen": {name: macro_f1(y, oof) for name, (oof, _) in voters.items()}}
    family_oof, family_hidden = {}, {}
    for fam in families:
        members = [v for name, v in voters.items() if name.split(":")[0] == fam]
        family_oof[fam] = np.mean([m[0] for m in members], axis=0)
        family_hidden[fam] = np.mean([m[1] for m in members], axis=0)
    report["familien"] = {fam: macro_f1(y, family_oof[fam]) for fam in families}

    mixes = {
        "alle_stimmen_gleich": (np.mean([v[0] for v in voters.values()], axis=0), np.mean([v[1] for v in voters.values()], axis=0)),
        "familien_gleich": (np.mean(list(family_oof.values()), axis=0), np.mean(list(family_hidden.values()), axis=0)),
    }
    report["mischungen"] = {name: macro_f1(y, oof) for name, (oof, _) in mixes.items()}
    report["fehler"] = {name: int((oof.argmax(1) != y).sum()) for name, (oof, _) in mixes.items()}
    print(json.dumps(report, indent=2, ensure_ascii=False))

    OUT.mkdir(parents=True, exist_ok=True)
    hidden_ids = manifest.image_id[manifest.split.isin(["validation", "test"])].to_numpy()
    for name, (_, hidden) in mixes.items():
        submission = pd.DataFrame({"image_id": hidden_ids, "prediction": hidden.argmax(1)})
        assert len(submission) == 352 and submission.prediction.between(0, N_CLASSES - 1).all()
        submission.to_csv(OUT / f"{args.out}_{name}.csv", index=False)
    (OUT / f"{args.out}.json").write_text(json.dumps({"quellen": vars(args), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
