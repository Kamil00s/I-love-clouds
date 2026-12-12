# Mit OpenAI Codex erstellt.
# Die RGB-Auflösung variieren und den DINOv2-Small-Encoder konstant halten.
"""Frozen DINOv2 Small RGB resolution series with a native pixel endpoint."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import torch

from src.dino_views import MODEL, SOURCE, DATA, read

CACHE = DATA.parent/'dino18'
SIZES = (448,770,518,224)


def frame(row,size):
    with Image.open(SOURCE/row['path']) as im:
        assert im.size==(769,769) and im.mode=='RGB'
        if size==770:
            return np.pad(np.asarray(im),((0,1),(0,1),(0,0)))
        return np.asarray(im.resize((size,size),Image.Resampling.LANCZOS))


@torch.inference_mode()
def extract():
    from transformers import Dinov2Model
    torch.set_num_threads(3)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dtype = torch.float32 if device=='cpu' else torch.float16
    model = Dinov2Model.from_pretrained(MODEL,local_files_only=True,
                                        attn_implementation='sdpa').eval().to(device,dtype)
    rows = read(SOURCE/'manifest.csv')
    assert rows == read(DATA/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    assert len(set(ids))==len(ids)==1733
    mean = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    CACHE.mkdir(exist_ok=True,parents=True)
    print(device,dtype,len(ids),flush=True)
    with ThreadPoolExecutor(4) as pool:
        for size in SIZES:
            path = CACHE/f'rgb_{size}.npz'
            if path.exists():
                with np.load(path) as a:
                    assert np.array_equal(a['ids'],ids)
                continue
            start = time.monotonic()
            batch = {770:2,518:8,448:8,224:32}[size]
            chunks = []
            for i in range(0,len(ids),batch):
                pixels = np.stack(list(pool.map(lambda row:frame(row,size),rows[i:i+batch])))
                x = torch.from_numpy(pixels).to(device).permute(0,3,1,2).float()/255
                tokens = model(pixel_values=((x-mean)/std).to(dtype)).last_hidden_state
                assert tokens.shape[1]==1+(size//14)**2
                out = torch.cat((tokens[:,0],tokens[:,1:].mean(1)),1).float().cpu().numpy()
                assert np.isfinite(out).all()
                chunks.append(out)
                if i%256==0 or i==32:
                    print(size,i+len(out),round(time.monotonic()-start,1),flush=True)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp,X=np.concatenate(chunks),ids=ids)
            tmp.replace(path)
            print('done',size,round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    extract()
