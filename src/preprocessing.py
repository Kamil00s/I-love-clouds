# Mit OpenAI Codex erstellt.
# RGB-Bilder verlustfrei speichern und die vorgegebenen Datensplits beibehalten.
"""Build a lossless RGB dataset while preserving the original SkyClass splits."""

import argparse
import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "skyclass-dataset"


def preprocess_image(image: Image.Image, size: int = 384, trim: int = 0) -> Image.Image:
    """Composite onto black and optionally trim a percentage of the sky radius."""
    if size <= 0 or not 0 <= trim < 100:
        raise ValueError("Size must be positive and trim must be between 0 and 99.")
    if image.width != image.height:
        raise ValueError("Expected a square sky image.")

    rgba = image.convert("RGBA") 
    rgb = Image.new("RGB", image.size, "black")
    rgb.paste(rgba, mask=rgba.getchannel("A"))

    if trim:
        # Keep the center fixed so that the field of view stays comparable.
        edge = image.width - 1
        inset = round(edge * trim / 200)
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).ellipse((inset, inset, edge - inset, edge - inset), fill=255)
        rgb = Image.composite(rgb, Image.new("RGB", image.size), mask)

    return rgb.resize((size, size), Image.Resampling.LANCZOS)


def build_dataset(size: int, trim: int) -> Path:
    output = ROOT / "data" / "processed" / f"rgb_{size}_trim{trim}"
    with (SOURCE / "manifest.csv").open(newline="", encoding="utf-8") as file:
        paths = [Path(row["path"]) for row in csv.DictReader(file)]

    for path in paths:
        if path.parent != Path("images") or path.suffix != ".png":
            raise ValueError(f"Unexpected image path in manifest: {path}")

    (output / "images").mkdir(parents=True, exist_ok=True)
    for path in paths:
        with Image.open(SOURCE / path) as image:
            processed = preprocess_image(image, size, trim)
        processed.save(output / path, compress_level=2)

    for name in ("classes.json", "sample_submission.csv", "manifest.csv"):
        shutil.copyfile(SOURCE / name, output / name)
    print(f"Saved {len(paths)} images to {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=384, help="Output side length in pixels")
    parser.add_argument("--trim", type=int, default=0, help="Percentage of sky radius to mask")
    args = parser.parse_args()
    build_dataset(args.size, args.trim)
