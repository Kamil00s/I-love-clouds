"""Handmerkmale gegen unsere häufigsten Verwechslungen (Sc/St, Cs/Clear, Sc/Cu).

Quellen (work/research/arch/runde2_verwechslungen.md):
- Cheng & Yu 2015, AMT 8, 1173: uniformes, drehinvariantes LBP-Histogramm (P=8, R=1)
- Boyd et al. 2019, AMT 12, 4241: ACR = B^2 / (G * R) trennt Clear von Cirrostratus
- Ghonima et al. 2012, AMT 5, 2881: Blau-Rot-Verhältnis; ohne Clear-Sky-Library hier als Radialprofil
- Ylivinkka et al. 2020, AMT 13, 5595: Helligkeit und räumliche Streuung (Patchiness) je Zenitring
- Calbó & Sabburg 2008: Fourier-Spektrum (hier radiale Bänder plus Steigung)
Schreibt work/views/hand.npy (N, D) in Manifest-Reihenfolge.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label

from experiments.views import heinle_features, load_rgba

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
SIZE = 384
RINGS = ((0.0, 0.33), (0.33, 0.66), (0.66, 0.9))  # Anteil des Bildkreis-Radius, Horizont ausgelassen
NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def radius_map(size):
    yy, xx = np.mgrid[0:size, 0:size]
    centre = (size - 1) / 2
    return np.hypot(yy - centre, xx - centre) / centre


def lbp_uniform(gray):
    """Drehinvariantes uniformes LBP (riu2): 0..8 = Anzahl gesetzter Bits, 9 = nicht uniform."""
    core = gray[1:-1, 1:-1]
    bits = np.stack([gray[1 + dy:gray.shape[0] - 1 + dy, 1 + dx:gray.shape[1] - 1 + dx] >= core for dy, dx in NEIGHBORS])
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(0)
    codes = np.where(transitions <= 2, bits.sum(0), 9)
    return np.pad(codes, 1, constant_values=-1)


def power_bands(gray, n_bands=6):
    """Radiales Leistungsspektrum des inneren Quadrats, in log-Bändern, plus log-log-Steigung."""
    half = int(gray.shape[0] * 0.35)
    c = gray.shape[0] // 2
    patch = gray[c - half:c + half, c - half:c + half]
    patch = patch - patch.mean()
    power = np.abs(np.fft.fftshift(np.fft.fft2(patch))) ** 2
    freq = radius_map(power.shape[0]) * power.shape[0] / 2
    edges = np.geomspace(1, power.shape[0] / 2, n_bands + 1)
    bands = np.array([power[(freq >= lo) & (freq < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    bands = bands / bands.sum()
    centres = np.sqrt(edges[:-1] * edges[1:])
    slope = np.polyfit(np.log(centres), np.log(bands + 1e-12), 1)[0]
    return [*bands.tolist(), float(slope)]


def cloud_pieces(cloud):
    """Anzahl, Größe und Lückenanteil zusammenhängender Wolkenstücke (Cu zerrissen, St geschlossen)."""
    pieces, n = label(cloud)
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0]
    sizes = np.bincount(pieces.ravel())[1:] / cloud.size
    return [float(np.log1p(n)), float(np.median(sizes)), float(sizes.max()), float(cloud.mean())]


def hand_features(path):
    rgb_full, sky_full = load_rgba(DATA / path)
    base = heinle_features(rgb_full, sky_full)
    rgb = np.asarray(Image.fromarray(rgb_full).resize((SIZE, SIZE), Image.BILINEAR)).astype(np.float32)
    rad = radius_map(SIZE)
    sky = rad < 0.9
    r, g, b = rgb[..., 0] + 1, rgb[..., 1] + 1, rgb[..., 2] + 1
    gray = rgb.mean(2)
    ratio = (b - r) / (b + r)
    acr = b ** 2 / (g * r)
    codes = lbp_uniform(gray)

    feats = list(np.percentile(ratio[sky], [5, 25, 50, 75, 95])) + [float(acr[sky].mean())]
    for lo, hi in RINGS:
        ring = (rad >= lo) & (rad < hi)
        hist = np.bincount(codes[ring & (codes >= 0)], minlength=10)[:10]
        feats += [float(ratio[ring].mean()), float(acr[ring].mean()), float(gray[ring].mean() / 255),
                  float(gray[ring].std() / 255), *(hist / hist.sum()).tolist()]
    feats += power_bands(gray / 255)
    feats += cloud_pieces((ratio < 0.1) & sky)
    return np.concatenate([base, np.array(feats, dtype=np.float32)])


def main():
    manifest = pd.read_csv(DATA / "manifest.csv")
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        feats = np.stack(list(pool.map(hand_features, manifest.path)))
    out = ROOT / "work" / "views" / "hand.npy"
    np.save(out, feats)
    print(f"{feats.shape} in {time.time() - t0:.0f}s nach {out}; NaN: {int(np.isnan(feats).sum())}")


if __name__ == "__main__":
    main()
