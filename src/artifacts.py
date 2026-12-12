# Mit OpenAI Codex erstellt.
# Kamera und helle Bildbereiche auf einem gemeinsamen 192-Pixel-Raster untersuchen.
"""SkyClass experiment 07. All masks and geometry use a 192 px grid."""
import numpy as np
from PIL import Image
from joblib import Parallel, delayed
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from src.advanced_features import DATA, kernels
from src.sklearn_baseline import color_texture

Y, X = np.indices((192, 192))
R = np.hypot(X-95.5, Y-95.5)
SKY = R < 94
# Approximate positions from the training mean. Do not black out pixels.
WIRE = (X >= 116) & (X <= 161) & (np.abs(Y - (219 - 1.27*X)) < 3)
RIM = (X < 32) & (Y < 105) & (Y > 32) & (R > 86)
EXCLUDE = WIRE | RIM
SAFE = {d: ~ndi.maximum_filter(EXCLUDE, size=2*d+1) for d in (1, 2, 4, 8, 16)}
RINGS = [(R >= a) & (R < b) for a,b in [(0,32),(32,64),(64,93)]]
theta = np.arange(360)*np.pi/180
rho = np.arange(94)[:,None]
POLAR = np.array([95.5+rho*np.sin(theta), 95.5+rho*np.cos(theta)])


def read_image(row):
    with Image.open(DATA / row['path']) as im:
        return np.asarray(im.resize((192,192)), dtype=np.float32)


def bright_regions(rgb):
    bright = (rgb.min(2) >= 250) & SKY
    labels, n = ndi.label(bright, structure=np.ones((3,3)))
    sizes = np.bincount(labels.ravel())[1:]
    if not n:
        return bright, np.zeros(7)
    largest = labels == 1+sizes.argmax()
    y,x = np.nonzero(largest)
    halo = ndi.binary_dilation(largest, iterations=4) & SKY & ~largest
    return bright, np.array([bright.sum()/SKY.sum(), np.log1p(n), (sizes >= 8).sum(),
        sizes.max()/SKY.sum(), sizes.max()/sizes.sum(), np.hypot(y.mean()-95.5,x.mean()-95.5)/94,
        rgb[halo].mean() if halo.any() else 0])


def polar_image(gray):
    return ndi.map_coordinates(gray, POLAR, order=1)


def stats(v):
    return [v.mean(), v.std(), np.percentile(v,90)]


def histogram(v):
    h = np.bincount(v, minlength=10)
    return h/h.sum()


def texture(gray):
    global_features, masked, regional = [], [], []
    for d in (1,2,4):
        shifts = [(-d,0),(-d,d),(0,d),(d,d),(d,0),(d,-d),(0,-d),(-d,-d)]
        bits = np.stack([np.roll(gray, s, axis=(0,1)) >= gray for s in shifts])
        changes = (bits != np.roll(bits,1,axis=0)).sum(0)
        code = np.where(changes <= 2, bits.sum(0), 9)
        valid = R < 94-d*np.sqrt(2)
        global_features.extend(histogram(code[valid]))
        masked.extend(histogram(code[valid & SAFE[d]]))
        for ring in RINGS:
            regional.extend(histogram(code[valid & ring]))
    for d, kernel in kernels():
        response = np.abs(fftconvolve(gray, kernel, mode='same'))
        valid = R < 94-d*np.sqrt(2)
        global_features.extend(stats(response[valid]))
        masked.extend(stats(response[valid & SAFE[d]]))
        for ring in RINGS:
            regional.extend(stats(response[valid & ring]))
    return global_features, masked, regional


def measure(row):
    rgb = read_image(row)
    gray = rgb.mean(2)
    red, _, blue = rgb.transpose(2,0,1)
    gradient = np.hypot(*np.gradient(gray))
    rings, clean = [], []
    for region in RINGS:
        for ch in (gray, (blue-red)/(blue+red+1), gradient):
            for dest, zone in [(rings,region),(clean,region & SAFE[1])]:
                v = ch[zone]
                dest.extend([v.mean(), v.std(), *np.percentile(v,[10,50,90])])
    full, masked, regional = texture(gray)
    bright, components = bright_regions(rgb)
    polar = []
    for strip in np.split(polar_image(gray), [32,64]):
        for d in (1,4,12):
            polar.extend(stats(np.abs(strip[d:]-strip[:-d])))
            polar.extend(stats(np.abs(strip-np.roll(strip,d,axis=1))))
    # Local contrast via unsharp masking, avoiding the black background.
    blur = ndi.gaussian_filter(gray*SKY, 3)/np.maximum(ndi.gaussian_filter(SKY.astype(float),3),1e-6)
    enhanced = np.clip(rgb + (gray-blur)[:,:,None],0,255)
    with Image.open(DATA / row['path']) as im:
        large = np.asarray(im,dtype=np.float32)
    return dict(base=np.r_[color_texture(rgb,SKY),full,rings],
                masked=np.r_[color_texture(rgb,SKY & ~EXCLUDE),masked,clean],
                bright=components, regional=regional, polar=polar,
                no_glare=color_texture(rgb, SKY & ~bright),
                contrast=color_texture(enhanced, SKY),
                fine=color_texture(large, np.hypot(*[v-191.5 for v in np.ogrid[:384,:384]]) < 188))


def extract(rows):
    results = Parallel(n_jobs=5)(delayed(measure)(row) for row in rows)
    return {k:np.stack([r[k] for r in results]) for k in results[0]}
