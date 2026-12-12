# Mit OpenAI Codex erstellt.
# Für den Vergleich der Bildansichten die Aufteilung in Trainings- und Prüfgruppen konstant halten.
"""Use identical grouped splits for every frozen representation."""
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.dino_views import CACHE, VIEWS, ROOT, read
from src.sami.comparison import prepare

OUT = ROOT/'experiments/results/dino15'


def probe(X, train, y, folds):
    # C = 0.01 for every probe, without per-view tuning.
    params = {'alpha':100.} if 'alpha' in LogisticRegression().get_params() else {'C':.01}
    model = make_pipeline(StandardScaler(), LogisticRegression(
        **params, class_weight='balanced', max_iter=1500))
    fit = X[train]
    held = np.empty((len(y),7))
    with threadpool_limits(limits=1):
        for k in range(5):
            val = folds == k
            model.fit(fit[~val], y[~val])
            held[val] = model.predict_proba(fit[val])
        hidden = model.fit(fit,y).predict_proba(X[~train])
    return held,hidden


def compare(size=224):
    rows, hand, _ = prepare()
    ids = np.array([r['image_id'] for r in rows])
    train = np.array([r['split']=='train' for r in rows])
    saved = read(OUT.parent/'advanced/predictions.csv')
    assert list(ids[train]) == [r['image_id'] for r in saved]
    y = np.array([int(r['label']) for r in rows if r['split']=='train'])
    assert np.array_equal(y,[int(r['label']) for r in saved])
    folds = np.array([int(r['fold']) for r in saved])
    groups = np.array([r['group'] for r in saved])
    assert set(folds) == set(range(5))
    for k in range(5):
        val = folds == k
        assert set(groups[val]).isdisjoint(groups[~val])
    features = {}
    for view in VIEWS:
        with np.load(CACHE/f'{view}_{size}.npz') as data:
            assert np.array_equal(ids,data['ids'])
            features[view] = data['X'].astype(float)
    features['rgb + 188'] = np.column_stack((features['rgb'],hand))
    features['rgb + contrast'] = np.column_stack((features['rgb'],features['contrast']))
    features['rgb + highlights + camera'] = np.column_stack(
        [features[v] for v in ('rgb','highlights','camera')])
    runs = {name:probe(X,train,y,folds) for name,X in features.items()}
    for name, members in [('average natural', ('rgb','camera','highlights')),
                          ('average rgb contrast highlights', ('rgb','contrast','highlights')),
                          ('average all', VIEWS)]:
        runs[name] = tuple(np.mean([runs[v][i] for v in members],axis=0) for i in (0,1))
    OUT.mkdir(exist_ok=True,parents=True)
    scores = {}
    with (OUT/f'scores_{size}.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view','pooled_macro_f1',*range(5)])
        for name,(p,h) in runs.items():
            assert np.allclose(p.sum(1),1) and np.allclose(h.sum(1),1)
            pred = p.argmax(1)
            scores[name] = f1_score(y,pred,average='macro')
            writer.writerow([name,scores[name],*[f1_score(y[folds==k],pred[folds==k],
                             average='macro') for k in range(5)]])
    best = max(scores,key=scores.get)
    np.savez_compressed(OUT/f'best_{size}.npz', name=best,train_ids=ids[train],
                        hidden_ids=ids[~train],y=y,folds=folds,oof=runs[best][0],hidden=runs[best][1])
    return scores


def candidate(size=224):
    with np.load(OUT/f'best_{size}.npz') as result:
        pred = dict(zip(result['hidden_ids'],result['hidden'].argmax(1)))
        name = str(result['name'])
    order = [r['image_id'] for r in read(ROOT/'sample_submission.csv')]
    assert len(order)==len(pred)==352 and set(order)==set(pred)
    path = ROOT/f'experiments/submissions/dino15_{size}/submission.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id','prediction'])
        writer.writerows((i,pred[i]) for i in order)
    assert read(path)==[dict(image_id=i,prediction=str(pred[i])) for i in order]
    return name,path
