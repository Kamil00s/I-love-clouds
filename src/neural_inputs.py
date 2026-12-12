# Mit OpenAI Codex erstellt.
# Zusammengehörige Eingaben für die CPU- und GPU-Versuche vorbereiten.
"""Paired CPU and CUDA inputs for the SkyClass neural comparison."""
from pathlib import Path
import numpy as np
from PIL import Image
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter
from src.advanced_features import descriptors
from src.sklearn_baseline import DATA, ROOT, color_texture
from src.optimization import read

CACHE = DATA.parent / 'neural_inputs'


def training():
    rows = [r for r in read(DATA/'manifest.csv') if r['split']=='train']
    saved = read(ROOT/'experiments/results/advanced/predictions.csv')
    assert [(r['image_id'],r['label']) for r in rows] == [(r['image_id'],r['label']) for r in saved]
    folds = np.array([int(r['fold']) for r in saved])
    groups = np.array([r['group'] for r in saved])
    assert set(folds) == set(range(5))
    for k in range(5):
        assert set(groups[folds==k]).isdisjoint(groups[folds!=k])
    return rows, np.array([int(r['label']) for r in rows]), folds


def fill_highlights(rgb):
    """Normalized Gaussian interpolation, excluding corners and near-white pixels."""
    n = len(rgb)
    y,x = np.ogrid[:n,:n]
    center = (n-1)/2
    disk = np.hypot(y-center,x-center) < n*.49
    bright = (rgb.min(2) >= 250) & disk
    valid = disk & ~bright
    if not bright.any() or not valid.any():
        return rgb.copy()
    sigma = n/14
    weights = gaussian_filter(valid.astype(np.float32), sigma)
    total = gaussian_filter(rgb.astype(np.float32)*valid[:,:,None], (sigma,sigma,0))
    result = rgb.copy()
    values = total[bright]/np.maximum(weights[bright,None], 1e-6)
    values[weights[bright]<1e-6] = rgb[valid].mean(0)
    result[bright] = np.clip(np.rint(values),0,255).astype(np.uint8)
    return result


def inputs(path, size):
    with Image.open(path) as im:
        rgb = np.asarray(im.resize((192,192)),dtype=np.float32)
        pixels = np.asarray(im.resize((size,size)))
    vec = np.concatenate(descriptors(path))
    filtered = vec.copy()
    y,x = np.ogrid[:192,:192]
    valid = (np.hypot(y-95.5,x-95.5)<94) & (rgb.min(2)<250)
    filtered[:77] = color_texture(rgb,valid)
    return np.stack((vec,filtered)), np.stack((pixels,fill_highlights(pixels)))


def prepare(folder, size, refresh=False):
    rows, _, _ = training()
    assert read(folder/'manifest.csv') == read(DATA/'manifest.csv')
    paths = [folder/r['path'] for r in rows]
    CACHE.mkdir(parents=True,exist_ok=True)
    file = CACHE/f'{folder.name}_{size}.npz'
    stamp = max(p.stat().st_mtime_ns for p in paths+[Path(__file__),folder/'manifest.csv'])
    if refresh or not file.exists() or file.stat().st_mtime_ns < stamp:
        pairs = Parallel(n_jobs=5)(delayed(inputs)(p,size) for p in paths)
        features, images = zip(*pairs)
        np.savez(file, features=np.stack(features), images=np.stack(images))
    return file


if __name__ == '__main__':
    for n in (384,769):
        print(prepare(DATA.parent/f'rgb_{n}_trim0', 96),flush=True)
