# Mit OpenAI Codex erstellt.
# Sechs Bildansichten bei 448 Pixeln mit DINOv2 Small vergleichen.
"""Six DINOv2 Small views at 448 px, optionally with eight GPU symmetries."""
import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from src.dino_views import CACHE, MODEL, SOURCE, ROOT, DATA, VIEWS, read, image
from src.dino_compare import probe

RESULTS = ROOT/'experiments/results'


def paths(tta):
    tag = 'highres20_tta' if tta else 'highres20'
    return (DATA.parent/tag if tta else CACHE), RESULTS/tag, ROOT/'experiments/submissions'/tag


@torch.inference_mode()
def encode(model, x, tta):
    features = []
    for view in ((x,x.flip(3)) if tta else (x,)):
        for k in range(4 if tta else 1):
            t = model(pixel_values=view.rot90(k,(2,3))).last_hidden_state
            features.append(torch.cat((t[:,0],t[:,1:].mean(1)),1).float())
    return torch.stack(features).mean(0)


def extract(device, tta=False, batch=8):
    from transformers import Dinov2Model
    torch.set_num_threads(1)
    rows = read(SOURCE/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    cache,_,_ = paths(tta)
    cache.mkdir(exist_ok=True,parents=True)
    dtype = torch.float16 if device=='cuda' else torch.float32
    model = Dinov2Model.from_pretrained(MODEL,local_files_only=True).eval().to(device,dtype)
    mean = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    with ThreadPoolExecutor(4) as pool:
        for view in VIEWS:
            file = cache/f'{view}_448.npz'
            if file.exists():
                with np.load(file) as data:
                    assert np.array_equal(data['ids'],ids) and np.isfinite(data['X']).all()
                continue
            start = time.monotonic()
            chunks = []
            for i in range(0,len(ids),batch):
                pixels = np.stack(list(pool.map(lambda row:image(row,view,448),rows[i:i+batch])))
                x = torch.from_numpy(pixels).to(device).permute(0,3,1,2).float()/255
                z = encode(model,((x-mean)/std).to(dtype),tta).cpu().numpy()
                assert np.isfinite(z).all()
                chunks.append(z)
                if i%(32*batch)==0:
                    print(view,i+len(z),round(time.monotonic()-start,1),'s',flush=True)
            tmp = file.with_suffix('.tmp.npz')
            np.savez(tmp,ids=ids,X=np.vstack(chunks))
            tmp.replace(file)


def evaluate(tta=False):
    cache,out,sub = paths(tta)
    rows = read(SOURCE/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    split = np.array([r['split'] for r in rows])
    train = split=='train'
    y = np.array([int(r['label']) for r in rows if r['split']=='train'])
    n = len(y)
    saved = read(RESULTS/'advanced/predictions.csv')
    folds = np.array([int(r['fold']) for r in saved])
    groups = np.array([r['group'] for r in saved])
    assert np.array_equal(ids[train],[r['image_id'] for r in saved])
    assert set(folds)==set(range(5))
    for k in range(5):
        val = folds==k
        assert set(groups[val]).isdisjoint(groups[~val])
    with np.load(RESULTS/'native18/probabilities.npz') as data, np.load(RESULTS/'dino15/best_224.npz') as small:
        for key,expected in [('train_ids',ids[train]),('hidden_ids',ids[~train]),('folds',folds),('y',y)]:
            assert np.array_equal(data[key],expected) and np.array_equal(small[key],expected)
        ref = data['probabilities'][list(data['names']).index('80/20 + RGB 769 native')]
        low = np.vstack((small['oof'],small['hidden']))
    original = read(ROOT/'experiments/submissions/native18_selected/submission.csv')
    assert dict(zip(ids[~train],ref[n:].argmax(1)))=={r['image_id']:int(r['prediction']) for r in original}
    predictions = {'Exp18':ref,'Small 224':low}
    for view in VIEWS:
        with np.load(cache/f'{view}_448.npz') as data:
            assert np.array_equal(data['ids'],ids)
            X = data['X'].astype(float)
        assert X.shape==(len(ids),768) and np.isfinite(X).all()
        predictions[view] = np.vstack(probe(X,train,y,folds))
    high = np.mean([predictions[v] for v in VIEWS],0)
    predictions['Small 448'] = high
    # Exp18 = 64% Small 224 + 16% Base hybrid + 20% native Small.
    predictions['Replace 224'] = ref + .64*(high-low)
    predictions['Split 224 and 448'] = ref + .32*(high-low)
    predictions['80% Exp18 + 20% 448'] = .8*ref + .2*high
    from sklearn.metrics import f1_score
    out.mkdir(parents=True,exist_ok=True)
    scores = {}
    with (out/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','pooled_macro_f1',*range(5),'validation_changes','test_changes'])
        for name,p in predictions.items():
            assert np.allclose(p.sum(1),1) and p.min()>=-1e-10
            pred = p.argmax(1)
            scores[name] = f1_score(y,pred[:n],average='macro')
            changed = pred[n:]!=ref[n:].argmax(1)
            writer.writerow([name,scores[name],*[f1_score(y[folds==k],pred[:n][folds==k],average='macro')
                        for k in range(5)],*[int(changed[split[~train]==v].sum()) for v in ('validation','test')]])
    np.savez_compressed(out/'probabilities.npz',names=list(predictions),train_ids=ids[train],hidden_ids=ids[~train],
                        y=y,folds=folds,probabilities=np.stack(list(predictions.values())))
    order = [r['image_id'] for r in read(ROOT/'sample_submission.csv')]
    assert len(order)==len(set(order))==352 and set(order)==set(ids[~train])
    winner = max(list(predictions)[2:],key=scores.get)
    sub.mkdir(parents=True,exist_ok=True)
    for label,filename in [(winner,'submission.csv'),('Replace 224','replace224.csv')]:
        by_id = dict(zip(ids[~train],predictions[label][n:].argmax(1)))
        path=sub/filename
        with path.open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['image_id','prediction'])
            writer.writerows((i,by_id[i]) for i in order)
        assert read(path)==[dict(image_id=i,prediction=str(by_id[i])) for i in order]
    print('Best new candidate',winner,format(scores[winner],'.2%'),sub/'submission.csv')
    return scores


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tta',action='store_true')
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cuda')
    parser.add_argument('--batch',type=int,default=8)
    args = parser.parse_args()
    extract(args.device,args.tta,args.batch)
    evaluate(args.tta)
