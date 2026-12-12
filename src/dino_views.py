# Mit OpenAI Codex erstellt.
# Merkmale mit eingefrorenen DINOv2-Small-Gewichten extrahieren.
"""Frozen DINOv2-S/14 embeddings for experiment 15."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import torch

from src.residual_cnn import Config, preprocess
from src.sami.views import blue_red, contrast, texture
from src.optimization import read, ROOT, DATA

VIEWS = ('rgb','highlights','camera','blue_red','contrast','texture')
CACHE = DATA.parent/'dino15'
MODEL = ROOT/'checkpoints/dino15'
SOURCE = DATA.parent/'rgb_769_trim0'


def image(row, view, size=224):
    cfg = Config(size=size, highlights=view=='highlights', camera=view=='camera')
    rgb = preprocess(SOURCE/row['path'],cfg)
    if view in ('blue_red','contrast','texture'):
        y,x = np.ogrid[:size,:size]
        sky = np.hypot(y-(size-1)/2,x-(size-1)/2) < size/2
        if view == 'blue_red':
            rgb = blue_red(rgb)
        elif view == 'contrast':
            rgb = contrast(rgb,sky)
        else:
            rgb = texture(rgb)
        rgb[~sky] = 0
    return rgb


@torch.inference_mode()
def extract(device, size=224, batch=32):
    from transformers import Dinov2Model
    assert size%14==0
    rows = read(SOURCE/'manifest.csv')
    assert rows == read(DATA/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    model = Dinov2Model.from_pretrained(MODEL,local_files_only=True).eval().to(device)
    mean = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    CACHE.mkdir(parents=True,exist_ok=True)
    print('Device',device,flush=True)
    with ThreadPoolExecutor(4) as pool:
        for view in VIEWS:
            file = CACHE/f'{view}_{size}.npz'
            if file.exists():
                with np.load(file) as data:
                    assert np.array_equal(data['ids'],ids)
                continue
            start = time.monotonic()
            chunks = []
            for i in range(0,len(rows),batch):
                pixels = np.stack(list(pool.map(lambda row:image(row,view,size),rows[i:i+batch])))
                x = torch.from_numpy(pixels).to(device).permute(0,3,1,2).float()/255
                tokens = model(pixel_values=(x-mean)/std).last_hidden_state
                chunks.append(torch.cat([tokens[:,0],tokens[:,1:].mean(1)],dim=1).cpu().numpy())
                if i%512==0:
                    print(view,i+len(pixels),round(time.monotonic()-start,1),flush=True)
            X = np.vstack(chunks)
            assert X.shape==(len(ids),768) and np.isfinite(X).all()
            np.savez(file,ids=ids,X=X)
            print(view,'complete',round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    torch.set_num_threads(3)
    extract('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
