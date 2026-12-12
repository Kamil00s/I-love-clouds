# Mit OpenAI Codex erstellt.
# Texturmerkmale und gruppierte Auswertung. load_rgb und dup_groups stammen von Selina.
"""CPU descriptors and grouped evaluation for experiment 05."""
import csv
from functools import lru_cache

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from scipy.signal import fftconvolve
from sklearn.model_selection import StratifiedGroupKFold

from src.sklearn_baseline import DATA, ROOT, image_features


# Same crop, precision and linkage as Selina's src/baseline.py (be67f5b).

def load_rgb(path):
    # transparent corners are already black in RGB; just drop alpha
    return Image.open(path).convert("RGB")


def dup_groups(paths, thr=0.98):
    """Group near-identical images (central sky crop correlation > thr).

    Complete linkage: every member must be near-identical to every other member.
    (Transitive union-find chained all similar-looking clear skies into one giant
    group, which put the whole class in a single CV fold.)
    """
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    V = []
    for p in paths:
        g = load_rgb(p).crop((200, 200, 569, 569)).resize((24, 24)).convert("L")
        v = np.asarray(g, np.float32).ravel()
        V.append((v - v.mean()) / (v.std() + 1e-6))
    V = np.array(V) / 24.0
    D = np.clip(1 - V @ V.T, 0, None)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method="complete")
    return fcluster(Z, t=1 - thr, criterion="distance")



def grouped_data():
    source = ROOT / 'skyclass-dataset'
    with (source / 'manifest.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    with (DATA / 'manifest.csv').open(newline='') as f:
        assert rows == list(csv.DictReader(f))
    groups = dup_groups([source / r['path'] for r in rows])
    train = np.array([r['split'] == 'train' for r in rows])
    rows = [r for r in rows if r['split'] == 'train']
    y = np.array([int(r['label']) for r in rows])
    groups = groups[train]
    folds = np.full(len(y), -1)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (fit, val) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        assert not set(groups[fit]).intersection(groups[val])
        folds[val] = k
    assert min(folds) == 0
    return rows, y, groups, folds


@lru_cache
def kernels():
    """Zero-mean complex Gabor filters with unit energy."""
    bank = []
    for period in (4, 8, 16):
        y, x = np.mgrid[-period:period+1, -period:period+1]
        window = np.exp(-(x*x+y*y)/(2*(period*.45)**2))
        for theta in np.arange(4)*np.pi/4:
            axis = x*np.cos(theta) + y*np.sin(theta)
            wave = np.exp(2j*np.pi*axis/period)
            kernel = window*(wave - (wave*window).sum()/window.sum())
            bank.append((period, (kernel/np.linalg.norm(kernel)).astype(np.complex64)))
    return bank


def descriptors(path):
    with Image.open(path) as im:
        rgb = np.asarray(im.convert('RGB').resize((192, 192)), dtype=np.float32)
    y, x = np.ogrid[:192, :192]
    radius = np.hypot(y-95.5, x-95.5)
    gray = rgb.mean(2)
    red, _, blue = rgb.transpose(2, 0, 1)
    ratio = (blue-red)/(blue+red+1)
    gradient = np.hypot(*np.gradient(gray))
    rings = []
    for lo, hi in [(0, 32), (32, 64), (64, 93)]:
        region = (radius >= lo) & (radius < hi)
        for channel in (gray, ratio, gradient):
            v = channel[region]
            rings.extend([v.mean(), v.std(), *np.percentile(v, [10, 50, 90])])

    # Uniform rotation-invariant binary patterns on square neighborhoods.
    lbp = []
    for d in (1, 2, 4):
        directions = [(-d, 0), (-d, d), (0, d), (d, d),
                      (d, 0), (d, -d), (0, -d), (-d, -d)]
        bits = np.stack([np.roll(gray, shift, axis=(0, 1)) >= gray for shift in directions])
        changes = (bits != np.roll(bits, 1, axis=0)).sum(0)
        code = np.where(changes <= 2, bits.sum(0), 9)
        counts = np.bincount(code[radius < 94-d*np.sqrt(2)], minlength=10)
        lbp.extend(counts/counts.sum())

    gabor = []
    for period, kernel in kernels():
        # Exclude responses whose support crosses the disk boundary.
        v = np.abs(fftconvolve(gray, kernel, mode='same'))[radius < 94-period*np.sqrt(2)]
        gabor.extend([v.mean(), v.std(), np.percentile(v, 90)])
    return image_features(path), lbp, gabor, rings


def extract(rows):
    results = Parallel(n_jobs=5)(delayed(descriptors)(DATA / r['path']) for r in rows)
    return dict(zip(('Base', 'LBP', 'Gabor', 'Rings'), map(np.asarray, zip(*results))))


def evaluate_variant(name, X, y, folds):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    params = {'alpha': .1} if 'alpha' in LogisticRegression().get_params() else {'C': 10}
    models = {
        'Logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params)),
        'RBF SVM': make_pipeline(StandardScaler(), SVC(C=10, class_weight='balanced')),
        'Boosting': HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=9,
                    max_bins=64, early_stopping=False, random_state=0),
    }
    output = []
    with threadpool_limits(limits=1):
        for model_name, model in models.items():
            pred = np.full_like(y, -1)
            scores = []
            for k in range(5):
                val = folds == k
                model.fit(X[~val], y[~val])
                pred[val] = model.predict(X[val])
                scores.append(f1_score(y[val], pred[val], labels=range(7),
                                       average='macro', zero_division=0))
            output.append((name, model_name, f1_score(y, pred, average='macro'), scores, pred))
    return output


def compare(blocks, y, folds):
    base = blocks['Base']
    variants = {'Base': base}
    for name in ('LBP', 'Gabor', 'Rings'):
        variants['Base + '+name] = np.column_stack((base, blocks[name]))
    variants['All'] = np.column_stack(list(blocks.values()))
    runs = Parallel(n_jobs=5)(delayed(evaluate_variant)(name, X, y, folds)
                              for name, X in variants.items())
    return [result for run in runs for result in run]
