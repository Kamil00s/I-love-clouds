# Mit OpenAI Codex erstellt.
# Acht Orientierungen pro RGB-Bild mit DINOv2 Base auswerten und zwischenspeichern.
"""Extract and cache all eight symmetries of native RGB with DINOv2-B/14."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch

from src.dino_views import ROOT, DATA, SOURCE, image, read

CACHE = DATA.parent/'dino16'
MODEL = ROOT/'checkpoints/dino16'
VIEWS = [(False,0),(True,0),(False,2),(True,2),(False,1),(True,1),(False,3),(True,3)]


@torch.inference_mode()
def extract(batch=8):
    from transformers import Dinov2Model
    torch.set_num_threads(3)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dtype = torch.float32 if device=='cpu' else torch.float16
    model = Dinov2Model.from_pretrained(MODEL,local_files_only=True,
                                        attn_implementation='sdpa').eval().to(device,dtype)
    rows = read(SOURCE/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    mean = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    CACHE.mkdir(exist_ok=True,parents=True)
    print(device,dtype,len(ids),flush=True)
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for j,(flip,k) in enumerate(VIEWS):
            path = CACHE/f'rgb_448_{j}.npz'
            if path.exists():
                with np.load(path) as a:
                    assert np.array_equal(a['ids'],ids)
                continue
            chunks = []
            for i in range(0,len(ids),batch):
                pixels = np.stack(list(pool.map(lambda r:image(r,'rgb',448),rows[i:i+batch])))
                x = torch.from_numpy(pixels).to(device).permute(0,3,1,2).float()/255
                x = ((x-mean)/std).to(dtype)
                if flip:
                    x = x.flip(3)
                tokens = model(pixel_values=x.rot90(k,(2,3))).last_hidden_state
                out = torch.cat((tokens[:,0],tokens[:,1:].mean(1)),1).float().cpu().numpy()
                assert np.isfinite(out).all()
                chunks.append(out)
                if i%400==0 or i==80:
                    print(j,i+len(out),round(time.monotonic()-start,1),flush=True)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp,X=np.concatenate(chunks),ids=ids)
            tmp.replace(path)
            print('done',j,round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    extract()
