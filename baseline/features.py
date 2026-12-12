import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "skyclass-dataset"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_rgb(path, size):
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    rgb = rgba[..., :3].copy()
    rgb[rgba[..., 3] == 0] = 0
    image = Image.fromarray(rgb).resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float() / 255.0


def dihedral_views(batch):
    views = []
    for flip in (False, True):
        base = torch.flip(batch, dims=[3]) if flip else batch
        for k in range(4):
            views.append(torch.rot90(base, k, dims=[2, 3]))
    return views


def embed(model, batch):
    tokens = model.forward_features(batch)
    cls = tokens[:, 0]
    patches = tokens[:, model.num_prefix_tokens:].mean(1)
    return torch.cat([cls, patches], dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", default=str(ROOT / "work"))
    parser.add_argument("--weights", default=None)
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    overlay = {"file": args.weights} if args.weights else None
    model = timm.create_model(args.model, pretrained=True, num_classes=0, img_size=args.size,
                              pretrained_cfg_overlay=overlay).eval().to(device)
    manifest = pd.read_csv(DATA / "manifest.csv")
    mean, std = MEAN.to(device), STD.to(device)

    features = []
    with torch.no_grad():
        for start in range(0, len(manifest), args.batch):
            paths = manifest.path.iloc[start:start + args.batch]
            batch = torch.stack([load_rgb(DATA / p, args.size) for p in paths]).to(device)
            batch = (batch - mean) / std
            per_view = [embed(model, view) for view in dihedral_views(batch)]
            features.append(torch.stack(per_view, dim=1).half().cpu().numpy())
            if start % 160 == 0:
                print(f"{start}/{len(manifest)}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.model.split('.')[0]}_{args.size}"
    np.save(out / f"feat_{name}.npy", np.concatenate(features))
    (out / f"feat_{name}.json").write_text(json.dumps({"model": args.model, "size": args.size, "ids": manifest.image_id.tolist()}))
    print("saved", out / f"feat_{name}.npy")


if __name__ == "__main__":
    main()
