"""Kombinationssuche über alle Stimmen: Mischungen, Gewichte und Ketten mit Rückfall-Modellen.

Kette: Die Mischung entscheidet; liegen ihre zwei besten Klassen näher als die Schwelle beieinander,
entscheidet das erste Rückfall-Modell, das selbst sicher ist (Abstand >= Schwelle), sonst das erste.
Die Stimmen kommen aus baseline/ensemble_all.collect (work/runs/* und work/views/voters.npz).
Achtung: Auswahl nach OOF-Score ist optimistisch; Kandidaten wurden zusätzlich auf der Val-Rangliste verglichen.

Aufruf: python experiments/kombinationen.py [--top 10]
Schreibt work/submissions/kombinationen_tabelle.csv und work/submissions/kombi_<rang>.csv.
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import baseline.ensemble_all as E

SINGLES = {"Selina": "team_ft_vitb448", "CNN-RGB": "convnext_small_384_rgb_s0", "CNN-Kontrast": "convnext_small_384_kontrast_s0",
           "CNN-Blaurot": "convnext_small_384_blaurot_s0", "Swin-T": "swin_tiny_patch4_window7_224_448_s0", "CNN-448": "convnext_small_448_j15_s1",
           "ViTB-RGB": "dinov2_vitb448_rgb_probe", "DINO448": "dino448_rgb"}
THRESHOLDS = (0.18, 0.2, 0.22, 0.25, 0.28, 0.3)


def mean(voters, names, weights=None):
    weights = weights or {}
    total = sum(weights.get(n, 1) for n in names)
    return [np.sum([voters[n][k] * weights.get(n, 1) for n in names], 0) / total for k in (1, 2)]


def chain(first, backups, thr):
    out = []
    for k in (0, 1):
        pred = first[k].argmax(1)
        top = np.sort(first[k], 1)
        unsure = (top[:, -1] - top[:, -2]) < thr
        for backup in backups:
            b = np.sort(backup[k], 1)
            sure = (b[:, -1] - b[:, -2]) >= thr
            take = unsure & sure
            pred[take] = backup[k][take].argmax(1)
            unsure &= ~sure
        pred[unsure] = backups[0][k][unsure].argmax(1)
        out.append(pred)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    manifest = pd.read_csv(E.DATA / "manifest.csv")
    train = manifest[manifest.split == "train"]
    hidden = manifest[manifest.split.isin(["validation", "test"])]
    y = train.label.astype(int).to_numpy()
    voters = E.collect(train.image_id.to_numpy())
    base = json.load(open(E.WORK / "submissions" / "ensemble_3.json"))["stimmen"]
    all11 = base + [SINGLES["CNN-448"], SINGLES["Selina"]]
    one = lambda n: [voters[n][1], voters[n][2]]
    bases = {
        "Mischung": mean(voters, base),
        "alle 11": mean(voters, all11),
        "alle 11 CNN doppelt": mean(voters, all11, {SINGLES[k]: 2 for k in ("CNN-Kontrast", "CNN-Blaurot", "CNN-RGB")}),
    }
    variants = {}
    for (name, mix), r in itertools.product(bases.items(), (1, 2, 3)):
        for combo in itertools.permutations(SINGLES, r):
            for thr in THRESHOLDS:
                variants[f"{name} > {' > '.join(combo)} @{thr}"] = chain(mix, [one(SINGLES[c]) for c in combo], thr)

    rows = [(n, f1_score(y, p[0], average="macro")) for n, p in variants.items()]
    table = pd.DataFrame(rows, columns=["variante", "oof_macro_f1"]).sort_values("oof_macro_f1", ascending=False)
    out = E.WORK / "submissions"
    table.to_csv(out / "kombinationen_tabelle.csv", index=False)
    for rank, name in enumerate(table.variante.head(args.top), start=1):
        pd.DataFrame({"image_id": hidden.image_id, "prediction": variants[name][1]}).to_csv(out / f"kombi_{rank:02d}.csv", index=False)
    print(table.head(args.top).to_string(index=False))


if __name__ == "__main__":
    main()
