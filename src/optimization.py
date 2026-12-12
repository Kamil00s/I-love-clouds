# Mit OpenAI Codex erstellt.
# Masken und Helligkeitsvarianten für die Versuche 08 und 09 gemeinsam konfigurieren.
"""Shared feature settings and grouped scoring for experiments 08 and 09."""
import csv
from itertools import product

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.artifacts import DATA, EXCLUDE, SKY, measure, read_image
from src.sklearn_baseline import ROOT, color_texture

OUT = ROOT / 'experiments/results/optimization'
SETTINGS = list(product((False, True), (None, 240, 245, 250, 255)))
STRENGTHS = (1, 5, 10, 20)


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def vectors(row, settings):
    rgb = read_image(row)
    minimum = rgb.min(2)
    blocks = measure(row)
    result = []
    for mask, threshold in settings:
        base = blocks['masked' if mask else 'base']
        if threshold is None:
            result.append(base)
        else:
            valid = SKY & (minimum < threshold)
            if mask:
                valid &= ~EXCLUDE
            result.append(np.r_[color_texture(rgb, valid), base[77:]])
    return np.stack(result)


def extract_grid(rows, settings=SETTINGS):
    X = np.stack(Parallel(n_jobs=5)(delayed(vectors)(row, settings) for row in rows))
    assert X.shape == (len(rows), len(settings), 188) and np.isfinite(X).all()
    return X


def classifier(C):
    params = {'alpha': 1/C} if 'alpha' in LogisticRegression().get_params() else {'C': C}
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))


def evaluate(X, y, folds, setting, C):
    pred = np.full_like(y, -1)
    scores = []
    with threadpool_limits(limits=1):
        for k in range(5):
            val = folds == k
            model = classifier(C).fit(X[~val], y[~val])
            pred[val] = model.predict(X[val])
            scores.append(float(f1_score(y[val], pred[val], average='macro',
                                         labels=range(7), zero_division=0)))
    return dict(mask=setting[0], threshold=setting[1], C=C,
                pooled=float(f1_score(y, pred, average='macro')),
                mean=float(np.mean(scores)), worst=min(scores),
                **{f'fold_{k}':v for k,v in enumerate(scores)})


def search(X, y, folds):
    return Parallel(n_jobs=5)(delayed(evaluate)(X[:,i], y, folds, setting, C)
                              for i, setting in enumerate(SETTINGS) for C in STRENGTHS)
