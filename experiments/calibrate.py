"""Temperatur pro Stimme und Klassen-Bias für Macro-F1, verschachtelt geprüft.

Für jeden der 5 Folds werden Temperatur und Bias nur auf den OOF-Werten der anderen 4 Folds
angepasst und auf dem fünften angewendet. So misst der Wert, was auch auf neuen Bildern zu erwarten ist.
"""
import argparse

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

N_CLASSES = 7
BIAS_GRID = np.round(np.arange(-1.0, 1.01, 0.1), 2)


def macro_f1(y, scores):
    return f1_score(y, scores.argmax(1), average="macro", labels=range(N_CLASSES), zero_division=0)


def fit_temperature(probs, y):
    logits = np.log(np.clip(probs, 1e-7, 1))

    def nll(t):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        return -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()

    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def softmax_t(probs, t):
    z = np.log(np.clip(probs, 1e-7, 1)) / t
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_bias(scores, y, passes=2):
    """Koordinatenweise Suche über 7 additive Log-Bias-Werte, Startpunkt 0."""
    log_scores = np.log(np.clip(scores, 1e-7, 1))
    bias = np.zeros(N_CLASSES)
    for _ in range(passes):
        for c in range(N_CLASSES):
            best = (macro_f1(y, log_scores + bias), bias[c])
            for value in BIAS_GRID:
                trial = bias.copy()
                trial[c] = value
                score = macro_f1(y, log_scores + trial)
                if score > best[0] + 1e-9:
                    best = (score, value)
            bias[c] = best[1]
    return bias


def evaluate(voters, y, folds):
    plain = np.mean(voters, axis=0)
    calibrated, biased = np.zeros_like(plain), np.zeros_like(plain)
    for tr, va in folds:
        temps = [fit_temperature(v[tr], y[tr]) for v in voters]
        mixed = np.mean([softmax_t(v, t) for v, t in zip(voters, temps)], axis=0)
        calibrated[va] = mixed[va]
        bias = fit_bias(mixed[tr], y[tr])
        biased[va] = np.log(np.clip(mixed[va], 1e-7, 1)) + bias
    return {
        "mitteln": round(macro_f1(y, plain), 4),
        "temperatur_dann_mitteln": round(macro_f1(y, calibrated), 4),
        "temperatur_plus_klassenbias": round(macro_f1(y, biased), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", default="work/views/vote_oof_224.npz")
    parser.add_argument("--voters", nargs="+", default=["rgb", "blaurot", "kontrast", "hsv", "textur", "heinle"])
    args = parser.parse_args()
    data = np.load(args.oof)
    y = data["y"]
    voters = [data[name] for name in args.voters]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    print(evaluate(voters, y, folds))


if __name__ == "__main__":
    main()
