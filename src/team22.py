# Mit OpenAI Codex erstellt.
# Vorhersagen von Selina und Sami mit Versuch 20 kombinieren. Die Modellgewichte bleiben unverändert.
"""Combine existing team predictions. No checkout or network connection needed."""
import csv
import io
import subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT/'experiments'
REV = 'e7a00b40541e53c7c20ec731dc631d199daf9074'


def blob(name):
    return subprocess.check_output(['git','show',f'{REV}:{name}'],cwd=ROOT)


def arr(name):
    return np.load(io.BytesIO(blob('runs/'+name+'.npy')),allow_pickle=False)


def metric(p,y):
    return f1_score(y,p[:len(y)].argmax(1),average='macro')


def run():
    rows = list(csv.DictReader(io.StringIO(blob('skyclass-dataset/manifest.csv').decode())))
    with np.load(EXP/'results/highres20/probabilities.npz') as data:
        ids,hidden,y,folds = [data[k] for k in ('train_ids','hidden_ids','y','folds')]
        old = data['probabilities'][list(data['names']).index('80% Exp18 + 20% 448')]
    assert list(ids)==[r['image_id'] for r in rows if r['split']=='train']
    assert list(hidden)==[r['image_id'] for r in rows if r['split']!='train']
    assert list(y)==[int(r['label']) for r in rows if r['split']=='train']
    assert list(hidden)==[r['image_id'] for r in csv.DictReader(open(ROOT/'sample_submission.csv'))]
    n=len(y)
    def member(name):
        oof=np.zeros((n,7))
        for k in range(5):
            oof[folds==k]=arr(f'{name}/oof_fold{k}')
        test=np.mean([arr(f'{name}/test_fold{k}') for k in range(5)],axis=0)
        assert np.allclose(test,arr(f'{name}/test_ensemble'))
        return np.vstack((oof,test))
    dino=member('ft_dinov2b')
    conv=member('ft_convnext_s')
    views=np.vstack((arr('views/oof_manifest_order'),arr('views/test')))
    models={'Exp20':old,'Fine-tuned DINO':dino,'ConvNeXt':conv,'Colour views':views}
    for name,p in models.items():
        assert p.shape==(1733,7) and np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(1),1,atol=.002)
        print(name,format(metric(p,y),'.3%'))
    assert np.allclose([metric(p,y) for p in (old,dino,conv,views)],[.914,.902,.928,.922],atol=.001)
    stack=np.stack(list(models.values()))
    models['Equal mean']=stack.mean(0)
    geo=np.exp(np.log(stack.clip(1e-7)).mean(0))
    models['Geometric mean']=geo/geo.sum(1,keepdims=True)
    models['Frozen plus tuned']=(old+views+dino)/3
    models['CNN plus views']=(old+views+conv)/3
    out=EXP/'results/team22'
    out.mkdir(parents=True,exist_ok=True)
    scores={}
    with (out/'scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','pooled',*range(5)])
        for name,p in models.items():
            scores[name]=metric(p,y)
            writer.writerow([name,scores[name],*[metric(p[:n][folds==k],y[folds==k]) for k in range(5)]])
    best=max(scores,key=scores.get)
    print('Selected',best)
    labels=models[best][n:].argmax(1)
    path=EXP/'submissions/team22/submission.csv'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['image_id','prediction'])
        w.writerows(zip(hidden,labels))
    assert len(set(hidden))==352 and list(csv.DictReader(path.open()))==[dict(image_id=k,prediction=str(v)) for k,v in zip(hidden,labels)]
    split=np.array([r['split'] for r in rows if r['split']!='train'])
    for name,prev in [('Exp20',old[n:].argmax(1)),('Team v3pre',np.array([int(r['prediction']) for r in csv.DictReader(io.StringIO(blob('runs/submission_ensemble_v3pre.csv').decode()))]))]:
        print(name,[(s,int(sum((split==s)&(labels!=prev)))) for s in ('validation','test')])
    return scores


if __name__=='__main__':
    run()
