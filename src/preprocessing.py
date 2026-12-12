"""Build an RGB dataset while preserving the original SkyClass splits.

Optional cleaning steps (all off by default, so the default output is unchanged):
  --trim N        mask the outer N% of the sky radius (horizon clutter)
  --sun-mask      mask the sun and its glare with a circular disk (texture + colour ratio)
  --static-mask   mask fixed obstructions (the rod and mast) found from the whole dataset
  --cloud-map     also save a grayscale cloudiness map per image under cloud/ (red/blue ratio)
  --preview K     also save a sheet of K before/after examples for checking the masks
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "skyclass-dataset"

# Sun-mask thresholds, chosen by inspecting the dataset (pixel values 0-255).
SUN_CORE_MIN = 240        # every channel at least this bright: saturated
SUN_SMOOTH_MAX = 4.0      # local std below this: smooth glare, not textured cloud
SUN_MIN_AREA = 0.005      # core must cover at least this share of the sky circle
SKY_CHECK_FROM = 2.0      # check for blue sky beyond this many core radii (closer is still glare)
BLUE_RB_MAX = 0.85        # red/blue below this counts as blue sky (glare and cloud are ~1)
BLUE_SHARE_MIN = 0.30     # share of blue-sky pixels needed there; overcast has almost none
SUN_DISK_SCALE = 1.5      # disk radius as a multiple of the core radius, to cover the glare falloff
SUN_DISK_MAX = 0.25       # disk radius cap, as a share of the image width

# Cloud map: red/blue ratio mapped linearly so blue sky is dark and white/grey cloud is bright.
CLOUD_RB_SKY = 0.78       # this camera's clear sky is pale: red/blue mostly 0.68-0.85
CLOUD_RB_CLOUD = 1.00     # neutral white or grey cloud
CLOUD_BLUR = 1.0          # Gaussian sigma in pixels, smooths JPEG block artefacts
CLOUD_MIN_BRIGHTNESS = 10 # darker pixels (black outside the circle, masked areas) count as no cloud

STATIC_DIFF_MIN = 2.0     # mean image differs this much from its local median: a fixed object
STATIC_MIN_PIXELS = 15    # drop specks smaller than this


def _local_std(gray: np.ndarray, size: int = 7) -> np.ndarray:
    mean = ndimage.uniform_filter(gray, size)
    return np.sqrt(np.maximum(ndimage.uniform_filter(gray * gray, size) - mean * mean, 0))


def find_sun(rgb: np.ndarray, sky: np.ndarray) -> tuple[float, float, float] | None:
    """Return the sun disk as (row, column, radius) in pixels, or None when no sun is visible.

    Glare and cloud both have red/blue near 1, so colour ratio alone cannot separate them.
    The core is the largest smooth, saturated blob (clouds are textured). It counts as the
    sun only when the sky beyond the glare contains blue (low red/blue): under overcast the
    bright smooth patch is cloud and the rest of the sky is grey.
    """
    rgb = rgb.astype(np.float32)
    gray = rgb.mean(-1)
    core = sky & (rgb.min(-1) >= SUN_CORE_MIN) & (_local_std(gray) < SUN_SMOOTH_MAX)
    labels, count = ndimage.label(core)
    if not count:
        return None
    areas = np.bincount(labels.ravel())[1:]
    biggest = int(areas.argmax()) + 1
    area = areas[biggest - 1]
    if area / sky.sum() < SUN_MIN_AREA:
        return None

    cy, cx = ndimage.center_of_mass(labels == biggest)
    core_radius = np.sqrt(area / np.pi)
    height, width = gray.shape
    yy, xx = np.mgrid[:height, :width]
    distance = np.hypot(yy - cy, xx - cx)
    beyond = sky & (distance > SKY_CHECK_FROM * core_radius)
    if not beyond.any():
        return None
    rb = (rgb[..., 0] + 1) / (rgb[..., 2] + 1)
    if (rb[beyond] < BLUE_RB_MAX).mean() < BLUE_SHARE_MIN:
        return None
    return cy, cx, min(SUN_DISK_SCALE * core_radius, SUN_DISK_MAX * width)


def sun_mask(rgb: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Boolean mask of a circular disk over the sun and its glare (all False when no sun)."""
    sun = find_sun(rgb, sky)
    if sun is None:
        return np.zeros_like(sky)
    cy, cx, radius = sun
    yy, xx = np.mgrid[: sky.shape[0], : sky.shape[1]]
    return sky & ((yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2)


def cloud_map(image: Image.Image) -> Image.Image:
    """Per-pixel cloudiness from the red/blue ratio, as a grayscale image (0 = blue sky, 255 = cloud).

    Blue sky scatters blue light, so its red/blue ratio is low (about 0.7-0.85 for this
    camera); clouds scatter all colours equally (about 1). Thin cirrus raises the ratio even
    when it is hard to see.
    Black pixels (outside the circle, or masked sun and obstructions) are set to 0.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    ratio = ndimage.gaussian_filter((rgb[..., 0] + 1) / (rgb[..., 2] + 1), CLOUD_BLUR)
    cloudiness = np.clip((ratio - CLOUD_RB_SKY) / (CLOUD_RB_CLOUD - CLOUD_RB_SKY), 0, 1)
    cloudiness[rgb.max(-1) < CLOUD_MIN_BRIGHTNESS] = 0
    return Image.fromarray(np.round(cloudiness * 255).astype(np.uint8))


def build_static_mask(paths: list[Path], size: int) -> np.ndarray:
    """Find fixed obstructions (rod, mast) at the output size.

    Clouds move between images, so the dataset's mean image is smooth sky except where an
    object sits in the same place every time. Those objects stand out as sharp lines
    against the local median of the mean image.
    """
    total = None
    for path in paths:
        with Image.open(SOURCE / path) as image:
            rgba = np.asarray(image.convert("RGBA").resize((size, size), Image.Resampling.BILINEAR),
                              dtype=np.float64)
        total = rgba if total is None else total + rgba
    mean = total / len(paths)
    sky = mean[..., 3] > 127
    gray = mean[..., :3].mean(-1)
    window = max(3, size // 25) | 1
    difference = np.abs(gray - ndimage.median_filter(gray, size=window))
    mask = ndimage.binary_erosion(sky, iterations=3) & (difference > STATIC_DIFF_MIN)
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = np.isin(labels, np.flatnonzero(sizes >= STATIC_MIN_PIXELS))
    return ndimage.binary_dilation(mask, iterations=2) & sky


def preprocess_image(
    image: Image.Image,
    size: int = 384,
    trim: int = 0,
    mask_sun: bool = False,
    static_mask: np.ndarray | None = None,
) -> Image.Image:
    """Composite onto black, optionally trim the radius and mask sun and obstructions, then resize."""
    return preprocess_with_stats(image, size, trim, mask_sun, static_mask)[0]


def preprocess_with_stats(
    image: Image.Image,
    size: int = 384,
    trim: int = 0,
    mask_sun: bool = False,
    static_mask: np.ndarray | None = None,
) -> tuple[Image.Image, dict]:
    """Like preprocess_image, also returning the share of the sky masked by each step."""
    if size <= 0 or not 0 <= trim < 100:
        raise ValueError("Size must be positive and trim must be between 0 and 99.")
    if image.width != image.height:
        raise ValueError("Expected a square sky image.")

    rgba = image.convert("RGBA")
    rgb = Image.new("RGB", image.size, "black")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    visible = rgba.getchannel("A")

    if trim:
        # Keep the center fixed so that the field of view stays comparable.
        edge = image.width - 1
        inset = round(edge * trim / 200)
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).ellipse((inset, inset, edge - inset, edge - inset), fill=255)
        rgb = Image.composite(rgb, Image.new("RGB", image.size), mask)
        visible = Image.composite(visible, Image.new("L", image.size), mask)

    rgb = rgb.resize((size, size), Image.Resampling.LANCZOS)
    stats = {"sun_found": 0, "sun_share": 0.0, "static_share": 0.0}
    if not mask_sun and static_mask is None:
        return rgb, stats

    pixels = np.asarray(rgb).copy()
    sky = np.asarray(visible.resize((size, size), Image.Resampling.BILINEAR)) > 127
    sky_area = max(int(sky.sum()), 1)
    removed = np.zeros_like(sky)
    if mask_sun:
        sun = sun_mask(pixels, sky)
        stats["sun_found"] = int(sun.any())
        stats["sun_share"] = round(float(sun.sum()) / sky_area, 4)
        removed |= sun
    if static_mask is not None:
        stats["static_share"] = round(float((static_mask & sky).sum()) / sky_area, 4)
        removed |= static_mask
    pixels[removed] = 0
    return Image.fromarray(pixels), stats


def save_preview(paths: list[Path], output: Path, count: int, size: int, trim: int,
                 mask_sun: bool, static: np.ndarray | None) -> None:
    """Save before/after pairs for the images with the largest sun masks, to check the thresholds."""
    tile = 256
    rows = []
    for path in paths:
        with Image.open(SOURCE / path) as image:
            after, stats = preprocess_with_stats(image, size, trim, mask_sun, static)
            before = preprocess_image(image, size)
        rows.append((stats["sun_share"], before, after))
    rows.sort(key=lambda row: -row[0])
    picks = rows[: count // 2] + rows[len(rows) // 2 : len(rows) // 2 + count - count // 2]
    sheet = Image.new("RGB", (2 * tile, tile * len(picks)))
    for i, (_, before, after) in enumerate(picks):
        sheet.paste(before.resize((tile, tile)), (0, i * tile))
        sheet.paste(after.resize((tile, tile)), (tile, i * tile))
    sheet.save(output / "preview.png")


def build_dataset(size: int, trim: int, mask_sun: bool = False, mask_static: bool = False,
                  preview: int = 0, with_cloud_map: bool = False) -> Path:
    name = f"rgb_{size}_trim{trim}" + ("_sun" if mask_sun else "") + ("_static" if mask_static else "")
    output = ROOT / "data" / "processed" / name
    with (SOURCE / "manifest.csv").open(newline="", encoding="utf-8") as file:
        paths = [Path(row["path"]) for row in csv.DictReader(file)]

    for path in paths:
        if path.parent != Path("images") or path.suffix != ".png":
            raise ValueError(f"Unexpected image path in manifest: {path}")

    (output / "images").mkdir(parents=True, exist_ok=True)
    if with_cloud_map:
        (output / "cloud" / "images").mkdir(parents=True, exist_ok=True)
    static = None
    if mask_static:
        static = build_static_mask(paths, size)
        Image.fromarray(static.astype(np.uint8) * 255).save(output / "static_mask.png")

    with (output / "mask_stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "sun_found", "sun_share", "static_share"])
        writer.writeheader()
        for path in paths:
            with Image.open(SOURCE / path) as image:
                processed, stats = preprocess_with_stats(image, size, trim, mask_sun, static)
            processed.save(output / path, compress_level=2)
            if with_cloud_map:
                cloud_map(processed).save(output / "cloud" / path, compress_level=2)
            writer.writerow({"path": str(path), **stats})

    for name in ("classes.json", "sample_submission.csv", "manifest.csv"):
        shutil.copyfile(SOURCE / name, output / name)
    if preview:
        save_preview(paths, output, preview, size, trim, mask_sun, static)
    print(f"Saved {len(paths)} images to {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=384, help="Output side length in pixels")
    parser.add_argument("--trim", type=int, default=0, help="Percentage of sky radius to mask")
    parser.add_argument("--sun-mask", action="store_true", help="Mask the sun and its glare")
    parser.add_argument("--static-mask", action="store_true", help="Mask fixed obstructions")
    parser.add_argument("--cloud-map", action="store_true", help="Also save a red/blue cloudiness map per image")
    parser.add_argument("--preview", type=int, default=0, help="Save a before/after sheet of this many images")
    args = parser.parse_args()
    build_dataset(args.size, args.trim, args.sun_mask, args.static_mask, args.preview, args.cloud_map)
