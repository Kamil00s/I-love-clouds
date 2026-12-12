# Mit OpenAI Codex erstellt.
# Unvollständiger SigLIP-Versuch. Die Ergebnisse von Versuch 20 stammen aus highres20.py.
"""Frozen Google SigLIP 2 Base image features on the SkyClass camera views."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import torch

from src.dino_views import DATA, ROOT, SOURCE, read, image

MODEL = ROOT/'checkpoints/siglip20'
CACHE = DATA.parent/'siglip20'
VIEWS = ('rgb','flip','contrast','highlights','texture')


def frame(row, view):
    if view in ('rgb','flip'):
        with Image.open(SOURCE/row['path']) as im:
            rgb = np.asarray(im.convert('RGB').resize((224,224), Image.Resampling.BILINEAR))
        return rgb if view=='rgb' else rgb[:,::-1]
    return image(row,view,224)


@torch.inference_mode()
def extract():
    from transformers import SiglipVisionModel
    torch.set_num_threads(3)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dtype = torch.float32 if device=='cpu' else torch.float16
    model, info = SiglipVisionModel.from_pretrained(MODEL,local_files_only=True,
        output_loading_info=True,attn_implementation='sdpa')
    assert not info['missing_keys'] and not info['mismatched_keys'], info['missing_keys']
    model.eval().to(device,dtype)
    rows = read(SOURCE/'manifest.csv')
    assert rows == read(DATA/'manifest.csv')
    ids = np.array([r['image_id'] for r in rows])
    assert len(set(ids))==len(ids)==1733
    CACHE.mkdir(exist_ok=True,parents=True)
    print(device,dtype,len(ids),flush=True)
    with ThreadPoolExecutor(4) as pool:
        for view in VIEWS:
            path = CACHE/f'{view}.npz'
            if path.exists():
                with np.load(path) as a:
                    assert np.array_equal(a['ids'],ids)
                continue
            start = time.monotonic()
            chunks = []
            for i in range(0,len(ids),24):
                pixels = np.stack(list(pool.map(lambda row:frame(row,view),rows[i:i+24])))
                x = torch.from_numpy(pixels).to(device).permute(0,3,1,2).float()/127.5-1
                result = model(pixel_values=x.to(dtype))
                out = torch.cat((result.pooler_output,result.last_hidden_state.mean(1)),1).float().cpu().numpy()
                assert np.isfinite(out).all()
                chunks.append(out)
                if i%480==0:
                    print(view,i+len(out),round(time.monotonic()-start,1),flush=True)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp,X=np.concatenate(chunks),ids=ids)
            tmp.replace(path)
            print('done',view,round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    extract()
