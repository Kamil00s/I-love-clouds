# Mit OpenAI Codex erstellt.
# Netzvarianten und Vorverarbeitung für Versuch 11 vergleichen.
"""Run experiment 11 with python -m src.neural_comparison."""
import argparse
import csv
import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score

from src.neural_baseline import grouped_predictions
from src.neural_inputs import DATA, ROOT, prepare, training

OUT = ROOT / 'experiments/results/neural_comparison'


class SkyCNN(nn.Module):
    """Learn color and texture filters and pool their spatial moments."""
    def __init__(self):
        super().__init__()
        layers = []
        for a,b,k,s in [(3,16,5,4),(16,24,3,2),(24,48,3,2),(48,64,3,1)]:
            layers.extend([nn.Conv2d(a,b,k,stride=s,padding=k//2,bias=False),
                           nn.BatchNorm2d(b), nn.ReLU()])
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(.25), nn.Linear(128,7))

    def forward(self, x):
        h = self.features(x)
        mean = h.mean((2,3))
        std = (h.square().mean((2,3))-mean.square()).clamp_min(1e-6).sqrt()
        return self.head(torch.cat([mean,std],1))


def cnn_fold(images, y, val, device, epochs):
    torch.manual_seed(42)
    model = SkyCNN().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs)
    labels = torch.tensor(y,device=device)
    weights = torch.bincount(labels[~torch.tensor(val,device=device)]).float().rsqrt()
    loss = nn.CrossEntropyLoss(weight=weights)
    train = torch.tensor(np.flatnonzero(~val))
    def batch(idx):
        return images[idx].to(device,dtype=torch.float32).permute(0,3,1,2)/127.5-1
    for _ in range(epochs):
        for idx in train[torch.randperm(len(train))].split(64):
            x = batch(idx)
            if torch.rand(()) < .5:
                x = x.flip(3)
            x = torch.rot90(x,int(torch.randint(4,())),(2,3))
            optimizer.zero_grad(set_to_none=True)
            loss(model(x),labels[idx.to(device)]).backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch(idx)).softmax(1).cpu()
                          for idx in torch.tensor(np.flatnonzero(val)).split(64)]).numpy()


def run(kind, size=96, epochs=15, device='cpu', sources=(384,769)):
    rows,y,folds = training()
    ids = [r['image_id'] for r in rows]
    OUT.mkdir(parents=True,exist_ok=True)
    tag = 'mlp' if kind=='mlp' else f'cnn_{size}_{epochs}'
    torch.set_num_threads(2)
    for n in sources:
        folder = DATA.parent/f'rgb_{n}_trim0'
        with np.load(prepare(folder,size)) as cache:
            inputs = cache['features' if kind=='mlp' else 'images']
        for j,mode in enumerate(('original','filtered')):
            start = time.monotonic()
            if kind=='mlp':
                p = grouped_predictions(inputs[:,j],y,folds).mean(0)
            else:
                images = torch.from_numpy(inputs[:,j].copy())
                p = np.zeros((len(y),7))
                for k in range(5):
                    p[folds==k] = cnn_fold(images,y,folds==k,device,epochs)
            assert np.allclose(p.sum(1),1)
            pred = p.argmax(1)
            score = f1_score(y,pred,average='macro')
            name = f'{tag}_{n}_{mode}'
            np.savez(OUT/f'{name}.npz',ids=ids,folds=folds,y=y,p=p)
            print(f'{name} {score:.2%} ({time.monotonic()-start:.1f}s)',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['cnn','mlp','both'],default='both')
    parser.add_argument('--size',type=int,default=96)
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = parser.parse_args()
    for kind in ('cnn','mlp'):
        if args.model in ('both',kind):
            run(kind,args.size,args.epochs,args.device)
