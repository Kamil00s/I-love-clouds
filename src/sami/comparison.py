# Mit OpenAI Codex erstellt.
# Samis 71 Merkmale mit den 188 Merkmalen aus Versuch 09 kombinieren.
"""Combine Sami's 71 descriptors with experiment 09's 188 features."""
from joblib import Parallel, delayed
import numpy as np
from threadpoolctl import threadpool_limits

from src.optimization import DATA, ROOT, extract_grid, classifier, read
from .hand_features import hand_features
from .views import load_rgba, make_views

SOURCE = ROOT / 'skyclass-dataset'
OUT = ROOT / 'experiments/results/sami'


def prepare(refresh=False):
    rows = read(SOURCE/'manifest.csv')
    assert rows == read(DATA/'manifest.csv')
    cache = DATA.parent/'sami_combined.npz'
    ids = np.array([r['image_id'] for r in rows])
    if not cache.exists() or refresh:
        sami = np.stack(Parallel(n_jobs=5)(delayed(hand_features)(r['path']) for r in rows))
        ours = extract_grid(rows, [(False,250)])[:,0]
        np.savez(cache, ids=ids, sami=sami, ours=ours)
    with np.load(cache) as data:
        assert np.array_equal(data['ids'],ids)
        ours, sami = data['ours'], data['sami']
    assert ours.shape == (len(ids),188) and sami.shape == (len(ids),71)
    assert np.isfinite(ours).all() and np.isfinite(sami).all()
    return rows, ours, sami


def compare(rows, ours, sami):
    saved = read(OUT.parent/'advanced/predictions.csv')
    train = np.array([r['split']=='train' for r in rows])
    assert [(r['image_id'],r['label']) for r in rows if r['split']=='train'] == [
        (r['image_id'],r['label']) for r in saved]
    y = np.array([int(r['label']) for r in saved])
    folds = np.array([int(r['fold']) for r in saved])
    groups = np.array([r['group'] for r in saved])
    assert set(folds) == set(range(5))
    runs = {}
    with threadpool_limits(limits=1):
        for name, X in [('Ours',ours), ('Sami',sami), ('Joined',np.column_stack((ours,sami)))]:
            p = np.zeros((len(y),7))
            for k in range(5):
                val = folds == k
                assert set(groups[val]).isdisjoint(groups[~val])
                p[val] = classifier(10).fit(X[train][~val],y[~val]).predict_proba(X[train][val])
            hidden = classifier(10).fit(X[train],y).predict_proba(X[~train])
            runs[name] = (p,hidden)
    runs['Average'] = tuple((a+b)/2 for a,b in zip(runs['Ours'],runs['Sami']))
    return y, folds, runs
