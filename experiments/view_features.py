"""DINOv2-Merkmale pro Farbfilter-Ansicht (8 Drehungen/Spiegelungen) plus Heinle-Merkmale.

Schreibt nach work/views/: feat_<ansicht>_<size>.npy (N, 8, 768), heinle.npy (N, 12), ids.json.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

from baseline.features import MEAN, STD, dihedral_views, embed
from experiments.views import VIEW_NAMES, heinle_features, load_rgba, make_views

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
OUT = ROOT / "work" / "views"


def prepare(path, size):
    rgb, sky = load_rgba(DATA / path)
    views = make_views(rgb, sky)
    resized = {name: np.asarray(Image.fromarray(img).resize((size, size), Image.BICUBIC)) for name, img in views.items()}
    return resized, heinle_features(rgb, sky)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--weights", default=None, help="lokale Gewichte; ohne Angabe lädt timm sie herunter")
    parser.add_argument("--tag", default="", help="Zusatz im Dateinamen, z. B. _vitb, damit nichts überschrieben wird")
    parser.add_argument("--workers", type=int, default=4, help="Threads zum Bildladen (Server-Regel: höchstens 5 CPUs)")
    parser.add_argument("--views", nargs="+", default=list(VIEW_NAMES), choices=VIEW_NAMES)
    args = parser.parse_args()
    if args.weights is None and args.model.startswith("vit_small_patch14_dinov2"):
        args.weights = str(ROOT / "work" / "dinov2_vits14.safetensors")

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    overlay = {"file": args.weights} if args.weights else None
    model = timm.create_model(args.model, pretrained=True, num_classes=0, img_size=args.size,
                              pretrained_cfg_overlay=overlay).eval().to(device)
    mean, std = MEAN.to(device), STD.to(device)
    manifest = pd.read_csv(DATA / "manifest.csv")
    feats = {name: [] for name in args.views}
    heinle = []
    t0 = time.time()
    with torch.no_grad(), ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(manifest), args.batch):
            paths = manifest.path.iloc[start:start + args.batch]
            prepared = list(pool.map(lambda p: prepare(p, args.size), paths))
            heinle.extend(h for _, h in prepared)
            for name in args.views:
                batch = torch.from_numpy(np.stack([v[name] for v, _ in prepared])).permute(0, 3, 1, 2).float().to(device) / 255.0
                batch = (batch - mean) / std
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    per_view = [embed(model, view).float() for view in dihedral_views(batch)]
                feats[name].append(torch.stack(per_view, dim=1).half().cpu().numpy())
            if start % 160 == 0:
                print(f"{start}/{len(manifest)} nach {time.time() - t0:.0f}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.views:
        np.save(OUT / f"feat_{name}_{args.size}{args.tag}.npy", np.concatenate(feats[name]))
    np.save(OUT / "heinle.npy", np.stack(heinle))
    (OUT / "ids.json").write_text(json.dumps(manifest.image_id.tolist()))
    print(f"fertig nach {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
