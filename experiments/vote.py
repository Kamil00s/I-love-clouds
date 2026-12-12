"""Mehrere Stimmen pro Bild: eine Probe pro Farbfilter plus Heinle-Merkmale, Abstimmung, Fallback-Prüfer.

Alle Werte sind Out-of-Fold auf denselben 5 Folds wie baseline/train.py
(StratifiedKFold, shuffle, random_state=0, Train-Bilder in Manifest-Reihenfolge).
Regeln und Schwellen sind vorab fest, nichts wird auf den OOF-Werten getunt.
"""
import argparse
import warnings
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from experiments.views import VIEW_NAMES

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
VIEWS = ROOT / "work" / "views"
N_CLASSES = 7
warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10: C wird zu alpha, Verhalten gleich


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", labels=range(N_CLASSES), zero_division=0)


def load_view(name, size, tag=""):
    feats = np.load(VIEWS / f"feat_{name}_{size}{tag}.npy").astype(np.float32)
    return feats / np.linalg.norm(feats, axis=2, keepdims=True)


def probe_view(x_tr, y_tr, x_te, c):
    """Probe auf allen 8 Drehungen, Vorhersage als Mittel über die Drehungen."""
    n, rot, dim = x_tr.shape
    scaler = StandardScaler().fit(x_tr.reshape(-1, dim))
    clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
    clf.fit(scaler.transform(x_tr.reshape(-1, dim)), np.repeat(y_tr, rot))
    probs = clf.predict_proba(scaler.transform(x_te.reshape(-1, dim)))
    return probs.reshape(len(x_te), rot, N_CLASSES).mean(1)


def probe_flat(x_tr, y_tr, x_te, c):
    scaler = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
    clf.fit(scaler.transform(x_tr), y_tr)
    return clf.predict_proba(scaler.transform(x_te))


def majority(prob_list, soft):
    votes = np.zeros_like(soft)
    for probs in prob_list:
        votes[np.arange(len(probs)), probs.argmax(1)] += 1
    return (votes + soft * 1e-3).argmax(1)


def fallback(soft, fused, y, tr, va, margin, c):
    """Bei knapper Abstimmung entscheidet ein Spezialist nur zwischen den zwei besten Klassen."""
    pred = soft[va].argmax(1)
    top2 = np.argsort(-soft[va], axis=1)[:, :2]
    gap = np.take_along_axis(soft[va], top2, axis=1)
    unsure = np.where(gap[:, 0] - gap[:, 1] < margin)[0]
    specialists = {}
    for i in unsure:
        pair = tuple(sorted(top2[i]))
        if pair not in specialists:
            sel = tr[np.isin(y[tr], pair)]
            specialists[pair] = probe_flat(fused[sel], y[sel], fused[va], c)
        pred[i] = pair[specialists[pair][i].argmax()]
    return pred, len(unsure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--c", type=float, default=0.2)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--main-oof", default=str(ROOT / "work" / "oof_vit_small_patch14_dinov2_448.npy"))
    args = parser.parse_args()

    ids = json.loads((VIEWS / "ids.json").read_text())
    manifest = pd.read_csv(DATA / "manifest.csv")
    assert ids == manifest.image_id.tolist(), "Merkmale passen nicht zur Manifest-Reihenfolge"
    train = (manifest.split == "train").to_numpy()
    y = manifest.label[train].astype(int).to_numpy()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))

    views = {name: load_view(name, args.size)[train] for name in VIEW_NAMES}
    heinle = np.load(VIEWS / "heinle.npy")[train]
    fused = np.concatenate([v.mean(1) for v in views.values()], axis=1)

    oof = {name: np.zeros((len(y), N_CLASSES)) for name in [*VIEW_NAMES, "heinle", "alle_filter_verkettet"]}
    for k, (tr, va) in enumerate(folds):
        for name, x in views.items():
            oof[name][va] = probe_view(x[tr], y[tr], x[va], args.c)
        oof["heinle"][va] = probe_flat(heinle[tr], y[tr], heinle[va], 1.0)
        oof["alle_filter_verkettet"][va] = probe_flat(fused[tr], y[tr], fused[va], args.c)
        print(f"Fold {k + 1}/5 fertig", flush=True)

    report = {"einzeln": {name: round(macro_f1(y, p.argmax(1)), 4) for name, p in oof.items()}}
    voters = [oof[name] for name in [*VIEW_NAMES, "heinle"]]
    soft = np.mean(voters, axis=0)
    report["soft_vote_alle"] = round(macro_f1(y, soft.argmax(1)), 4)
    report["mehrheit_alle"] = round(macro_f1(y, majority(voters, soft)), 4)

    pred_fb, triggered = np.zeros(len(y), dtype=int), 0
    for tr, va in folds:
        pred_fb[va], n = fallback(soft, fused, y, tr, va, args.margin, args.c)
        triggered += n
    report["soft_vote_mit_fallback"] = round(macro_f1(y, pred_fb), 4)
    report["fallback_ausgeloest"] = int(triggered)
    report["fallback_repariert"] = int(((pred_fb == y) & (soft.argmax(1) != y)).sum())
    report["fallback_kaputt"] = int(((pred_fb != y) & (soft.argmax(1) == y)).sum())

    stack_x = np.concatenate(voters, axis=1)
    stack = cross_val_predict(LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"), stack_x, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")
    report["stacking_alle"] = round(macro_f1(y, stack.argmax(1)), 4)

    best_subset = max((s for r in range(2, len(voters) + 1) for s in combinations(range(len(voters)), r)),
                      key=lambda s: macro_f1(y, np.mean([voters[i] for i in s], axis=0).argmax(1)))
    names = [*VIEW_NAMES, "heinle"]
    report["beste_teilmenge_optimistisch"] = {
        "stimmen": [names[i] for i in best_subset],
        "macro_f1": round(macro_f1(y, np.mean([voters[i] for i in best_subset], axis=0).argmax(1)), 4),
    }

    main_oof = np.load(args.main_oof)
    report["hauptmodell_448_rgb"] = round(macro_f1(y, main_oof.argmax(1)), 4)
    with_main = np.mean([main_oof, main_oof, *voters], axis=0)
    report["hauptmodell_plus_filterstimmen"] = round(macro_f1(y, with_main.argmax(1)), 4)

    best = soft.argmax(1)
    report["soft_vote_f1_pro_klasse"] = np.round(f1_score(y, best, average=None, labels=range(N_CLASSES)), 3).tolist()
    report["soft_vote_konfusion"] = confusion_matrix(y, best, labels=range(N_CLASSES)).tolist()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    (VIEWS / f"vote_report_{args.size}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    np.savez(VIEWS / f"vote_oof_{args.size}.npz", y=y, **oof)


if __name__ == "__main__":
    main()
