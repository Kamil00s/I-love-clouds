"""Copied unchanged from experiments/views.py on the sami/experiments branch (by sami-mag07).

Used by src/view_vote.py to run the colour-filter votes on our grouped folds.
"""
"""Farbfilter-Ansichten und Heinle-Merkmale für Fischaugen-Himmelsbilder.

Jede Ansicht ist ein uint8-Bild (H, W, 3), außerhalb des Bildkreises schwarz,
damit ein vortrainiertes Netz sie wie ein Foto verarbeiten kann.
"""
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, sobel

VIEW_NAMES = ("rgb", "blaurot", "kontrast", "hsv", "textur")


def load_rgba(path):
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    rgb = rgba[..., :3].copy()
    sky = rgba[..., 3] > 0
    rgb[~sky] = 0
    return rgb, sky


def _to_uint8(x):
    return (np.clip(x, 0.0, 1.0) * 255).astype(np.uint8)


def blue_red(rgb):
    """Normalisiertes Blau-Rot-Verhältnis, Standard der Wolkenmaske bei Himmelskameras."""
    r, b = rgb[..., 0].astype(np.float32), rgb[..., 2].astype(np.float32)
    ratio = (b - r) / (b + r + 1.0)
    gray = _to_uint8((ratio + 0.02) / 0.32)  # 1. bis 99. Perzentil dieser Kamera
    return np.repeat(gray[..., None], 3, axis=2)


def contrast(rgb, sky):
    """Histogramm-Ausgleich nur über den Bildkreis, hebt dünne Schleier hervor."""
    mask = Image.fromarray((sky * 255).astype(np.uint8))
    return np.array(ImageOps.equalize(Image.fromarray(rgb), mask=mask))


def hsv(rgb):
    return np.array(Image.fromarray(rgb).convert("HSV"))


def texture(rgb):
    """Hochpass-Energie, Kantenstärke und Helligkeit: feine Zellen (Ac) und Fasern (Ci)."""
    gray = rgb.astype(np.float32).mean(axis=2) / 255.0
    highpass = np.abs(gray - gaussian_filter(gray, sigma=3))
    edges = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
    return np.stack([_to_uint8(highpass * 20), _to_uint8(edges * 2), _to_uint8(gray)], axis=2)


def make_views(rgb, sky):
    views = {
        "rgb": rgb,
        "blaurot": blue_red(rgb),
        "kontrast": contrast(rgb, sky),
        "hsv": hsv(rgb),
        "textur": texture(rgb),
    }
    for view in views.values():
        view[~sky] = 0
    return views


def _glcm_stats(channel, sky, levels=16):
    """Grauwert-Matrix für horizontale Nachbarn innerhalb des Bildkreises (Heinle 2010)."""
    q = np.minimum(channel.astype(np.int32) * levels // 256, levels - 1)
    pair = sky[:, :-1] & sky[:, 1:]
    a, b = q[:, :-1][pair], q[:, 1:][pair]
    glcm = np.bincount(a * levels + b, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    glcm = glcm + glcm.T
    glcm /= glcm.sum()
    i, j = np.indices(glcm.shape)
    nonzero = glcm[glcm > 0]
    return [
        float((glcm ** 2).sum()),
        float(-(nonzero * np.log2(nonzero)).sum()),
        float((glcm * (i - j) ** 2).sum()),
        float((glcm / (1 + np.abs(i - j))).sum()),
    ]


def heinle_features(rgb, sky):
    """12 Farb- und Texturmerkmale nach Heinle et al. 2010, AMT 3, 557."""
    px = rgb[sky].astype(np.float32)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    b_std = b.std() + 1e-6
    skew = float(((b - b.mean()) ** 3).mean() / b_std ** 3)
    ratio = (b - r) / (b + r + 1.0)
    cloud_cover = float((ratio < 0.12).mean())
    color = [r.mean(), b.mean(), b_std, skew, (r - g).mean(), (r - b).mean(), (g - b).mean(), cloud_cover]
    return np.array(color + _glcm_stats(rgb[..., 2], sky), dtype=np.float32)
