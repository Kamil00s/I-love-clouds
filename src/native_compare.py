# Mit OpenAI Codex erstellt.
# Auflösungen und gewichtete Vorhersagen auf denselben Gruppen vergleichen.
"""Grouped comparisons for RGB resolution and fixed probability blends."""
import csv
import numpy as np
from sklearn.metrics import f1_score

from src.dino_compare import probe, ROOT, read
from src.native_rgb import SOURCE, CACHE, SIZES

RESULTS = ROOT/'experiments/results'
OUT = RESULTS/'native18'
PREVIOUS = ROOT/'experiments/submissions/ensemble17_small80/submission.csv'


def compare():
    rows = read(SOURCE/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    split = np.array([r['split'] for r in rows])
    train = split=='train'
    y = np.array([int(r['label']) for r in rows if r['split']=='train'])
    saved = read(RESULTS/'advanced/predictions.csv')
    folds = np.array([int(r['fold']) for r in saved])
    groups = np.array([r['group'] for r in saved])
    assert np.array_equal(ids[train],[r['image_id'] for r in saved])
    assert set(folds)==set(range(5))
    for k in range(5):
        val = folds==k
        assert set(groups[val]).isdisjoint(groups[~val])
    with np.load(RESULTS/'dino15/best_224.npz') as s, np.load(RESULTS/'dino16/8views/predictions.npz') as b:
        for key,data in [('train_ids',ids[train]),('hidden_ids',ids[~train]),('folds',folds),('y',y)]:
            assert np.array_equal(s[key],data) and np.array_equal(b[key],data)
        j = list(b['models']).index('Base + 188')
        old = .8*np.vstack((s['oof'],s['hidden'])) + .2*np.vstack((b['oof'][j],b['hidden'][j]))
    baseline = old[len(y):].argmax(1)
    assert dict(zip(ids[~train],baseline)) == {r['image_id']:int(r['prediction']) for r in read(PREVIOUS)}
    def fit(X):
        return np.vstack(probe(X,train,y,folds))
    preds = {'Experiment 17':old}
    for size in sorted(SIZES):
        with np.load(CACHE/f'rgb_{size}.npz') as data:
            assert np.array_equal(ids,data['ids'])
            X = data['X'].astype(float)
        assert X.shape==(1733,768) and np.isfinite(X).all()
        label = '769 native' if size==770 else str(size)
        preds['RGB '+label] = fit(X)
    preds['RGB average'] = np.mean([preds[k] for k in preds if k.startswith('RGB ')],axis=0)
    for name,p in list(preds.items()):
        if name.startswith('RGB ') and name!='RGB 224':
            preds['80/20 + '+name] = .8*old+.2*p
    OUT.mkdir(parents=True,exist_ok=True)
    scores = {}
    with (OUT/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','pooled_macro_f1',*range(5),'validation_changes','test_changes'])
        for name,p in preds.items():
            assert p.shape==(1733,7) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
            pred = p.argmax(1)
            scores[name] = f1_score(y,pred[:len(y)],average='macro')
            changed = pred[len(y):]!=baseline
            writer.writerow([name,scores[name],*[f1_score(y[folds==k],pred[:len(y)][folds==k],average='macro')
                           for k in range(5)],*[int(changed[split[~train]==v].sum()) for v in ('validation','test')]])
    np.savez_compressed(OUT/'probabilities.npz',names=list(preds),train_ids=ids[train],hidden_ids=ids[~train],
                        y=y,folds=folds,probabilities=np.stack(list(preds.values())))
    return scores


def export(name,folder):
    with np.load(OUT/'probabilities.npz') as a:
        p = a['probabilities'][list(a['names']).index(name),len(a['y']):]
        by_id = dict(zip(a['hidden_ids'],p.argmax(1)))
    order = [r['image_id'] for r in read(ROOT/'sample_submission.csv')]
    assert len(order)==len(by_id)==352 and set(order)==set(by_id)
    path=ROOT/'experiments/submissions'/folder/'submission.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['image_id','prediction'])
        writer.writerows((key,by_id[key]) for key in order)
    assert read(path)==[dict(image_id=k,prediction=str(by_id[k])) for k in order]
    print(name,path.relative_to(ROOT))
