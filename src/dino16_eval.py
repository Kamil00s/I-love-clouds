# Mit OpenAI Codex erstellt.
# DINOv2 Base mit denselben Bildgruppen vergleichen und CSV-Dateien erzeugen.
"""Grouped DINOv2 Base comparisons and local competition CSVs."""
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from src.dino_base import CACHE, ROOT, SOURCE, read
from src.dino_compare import probe

RESULTS = ROOT/'experiments/results'
OUT = RESULTS/'dino16'
PREVIOUS = ROOT/'experiments/submissions/dino15_224/submission.csv'


def predictions(n=8):
    if n not in (1,2,4,8):
        raise ValueError('Use 1, 2, 4 or 8 orientations')
    rows = read(SOURCE/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    train = np.array([r['split']=='train' for r in rows])
    y = np.array([int(r['label']) for r in rows if r['split']=='train'])
    saved = read(RESULTS/'advanced/predictions.csv')
    folds = np.array([int(r['fold']) for r in saved])
    groups = np.array([r['group'] for r in saved])
    assert np.array_equal(ids[train],[r['image_id'] for r in saved])
    assert set(folds)==set(range(5))
    for k in range(5):
        assert set(groups[folds==k]).isdisjoint(groups[folds!=k])
    with np.load(RESULTS/'dino15/best_224.npz') as prev:
        for key,array in [('train_ids',ids[train]),('hidden_ids',ids[~train]),('y',y),('folds',folds)]:
            assert np.array_equal(prev[key],array),key
        small = prev['oof'],prev['hidden']
    old = {r['image_id']:int(r['prediction']) for r in read(PREVIOUS)}
    assert dict(zip(ids[~train],small[1].argmax(1))) == old
    features = []
    for j in range(n):
        with np.load(CACHE/f'rgb_448_{j}.npz') as data:
            assert np.array_equal(data['ids'],ids)
            features.append(data['X'])
    features = np.stack(features)
    assert features.shape==(n,len(ids),1536) and np.isfinite(features).all()
    pooled = features.mean(0,dtype=np.float64)
    def fit(X):
        return probe(X.astype(float,copy=False),train,y,folds)
    runs = {'Small ensemble':small,'Base upright':fit(features[0])}
    if n>1:
        runs['Base TTA'] = fit(pooled)
        runs['Base CLS'] = fit(pooled[:,:768])
        from src.sami.comparison import prepare
        hand_rows, hand, _ = prepare()
        assert rows==hand_rows
        runs['Base + 188'] = fit(np.column_stack((pooled,hand)))
    base = runs.get('Base TTA',runs['Base upright'])
    runs['Base + Small'] = tuple((a+b)/2 for a,b in zip(base,small))
    for oof, hidden in runs.values():
        for probs,count in [(oof,len(y)),(hidden,352)]:
            assert probs.shape==(count,7) and np.isfinite(probs).all()
            assert np.allclose(probs.sum(1),1)
    return rows,train,y,folds,runs


def evaluate(n=8):
    rows,train,y,folds,runs = predictions(n)
    out = OUT/f'{n}views'
    out.mkdir(exist_ok=True,parents=True)
    scores = {}
    with (out/'scores.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model','pooled_macro_f1',*range(5)])
        for name,(p,_) in runs.items():
            pred = p.argmax(1)
            scores[name] = f1_score(y,pred,average='macro')
            writer.writerow([name,scores[name],*[f1_score(y[folds==k],pred[folds==k],average='macro')
                                                  for k in range(5)]])
    best = max(scores,key=scores.get)
    ids = np.array([r['image_id'] for r in rows])
    splits = np.array([r['split'] for r in rows])[~train]
    assert (splits=='validation').sum()==175 and (splits=='test').sum()==177
    np.savez_compressed(out/'predictions.npz',train_ids=ids[train],hidden_ids=ids[~train],
                        folds=folds,y=y,models=list(runs),best=best,
                        oof=np.stack([r[0] for r in runs.values()]),
                        hidden=np.stack([r[1] for r in runs.values()]))
    order = [r['image_id'] for r in read(ROOT/'sample_submission.csv')]
    assert len(set(order))==len(order)==352 and set(order)==set(ids[~train])
    pred = runs[best][1].argmax(1)
    changes = pred!=runs['Small ensemble'][1].argmax(1)
    by_id = dict(zip(ids[~train],pred))
    path = ROOT/f'experiments/submissions/dino16_{n}views/submission.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id','prediction'])
        writer.writerows((key,by_id[key]) for key in order)
    assert read(path)==[dict(image_id=k,prediction=str(by_id[k])) for k in order]
    print('Selected',best, '·',path.relative_to(ROOT))
    for split in ('validation','test'):
        print(split, int(changes[splits==split].sum()), 'predictions changed from #16')
    return scores
