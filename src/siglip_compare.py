# Mit OpenAI Codex erstellt.
# Vergleich für den abgebrochenen SigLIP-Versuch vorbereiten.
"""Experiment 20. Compare linear probes and fixed probability blends."""
import csv
import numpy as np
from sklearn.metrics import f1_score
from src.siglip20 import CACHE, VIEWS, SOURCE, ROOT, read
from src.dino_compare import probe

RESULTS = ROOT/'experiments/results'
OUT = RESULTS/'siglip20'
REFERENCE = 'Experiment 18'


def evaluate():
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
    with np.load(RESULTS/'native18/probabilities.npz') as data:
        for key,expected in [('train_ids',ids[train]),('hidden_ids',ids[~train]),('folds',folds),('y',y)]:
            assert np.array_equal(data[key],expected)
        ref = data['probabilities'][list(data['names']).index('80/20 + RGB 769 native')]
    n = len(y)
    old = ref[n:].argmax(1)
    original = read(ROOT/'experiments/submissions/native18_selected/submission.csv')
    assert dict(zip(ids[~train],old))=={r['image_id']:int(r['prediction']) for r in original}
    feats = {}
    for view in VIEWS:
        with np.load(CACHE/f'{view}.npz') as data:
            assert np.array_equal(ids,data['ids'])
            feats[view] = data['X'].astype(float)
    def fit(X):
        return np.vstack(probe(X,train,y,folds))
    preds = {REFERENCE:ref}
    for key in ('rgb','contrast','highlights','texture'):
        preds[key] = fit(feats[key])
    preds['RGB + flip'] = fit((feats['rgb']+feats['flip'])/2)
    preds['Four views'] = np.mean([preds[k] for k in ('RGB + flip','contrast','highlights','texture')],axis=0)
    for name in ('RGB + flip','Four views'):
        for weight in (.2,.5):
            preds[f'{weight:.0%} {name} + DINO'] = (1-weight)*ref + weight*preds[name]
    OUT.mkdir(parents=True,exist_ok=True)
    scores = {}
    with (OUT/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','pooled_macro_f1',*range(5),'validation_changes','test_changes','fixed','introduced'])
        for name,p in preds.items():
            assert p.shape==(1733,7) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
            pred = p.argmax(1)
            scores[name] = f1_score(y,pred[:n],average='macro')
            changed = pred[n:]!=old
            correct, before = pred[:n]==y,ref[:n].argmax(1)==y
            writer.writerow([name,scores[name],*[f1_score(y[folds==k],pred[:n][folds==k],average='macro')
                           for k in range(5)],*[int(changed[split[~train]==v].sum()) for v in ('validation','test')],
                           int(sum(correct & ~before)),int(sum(~correct & before))])
    np.savez_compressed(OUT/'probabilities.npz',names=list(preds),train_ids=ids[train],hidden_ids=ids[~train],
                        y=y,folds=folds,probabilities=np.stack(list(preds.values())))
    return scores


def export(name):
    with np.load(OUT/'probabilities.npz') as data:
        p = data['probabilities'][list(data['names']).index(name),len(data['y']):]
        by_id = dict(zip(data['hidden_ids'],p.argmax(1)))
    order = [r['image_id'] for r in read(ROOT/'sample_submission.csv')]
    assert len(order)==len(by_id)==352 and set(order)==set(by_id)
    path=ROOT/'experiments/submissions/siglip20/submission.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['image_id','prediction'])
        writer.writerows((key,by_id[key]) for key in order)
    assert read(path)==[dict(image_id=k,prediction=str(by_id[k])) for k in order]
    print(name,path.relative_to(ROOT))
