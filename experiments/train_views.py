"""Fine-Tuning wie baseline/train.py, aber auf einer Farbfilter-Ansicht statt RGB.

Aufruf: python experiments/train_views.py --view blaurot [alle Optionen von baseline/train.py]
baseline/train.py bleibt unverändert: nur das Bildladen wird ersetzt, Folds,
Augmentation, TTA und Ausgabe (work/runs/<modell>_<size>_<ansicht>_s<seed>/) sind identisch.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

import baseline.train as base
from experiments.views import VIEW_NAMES, load_rgba, make_views


def view_loader(view):
    def load_one(path, size):
        rgb, sky = load_rgba(base.DATA / path)
        image = make_views(rgb, sky)[view]
        return np.asarray(Image.fromarray(image).resize((size, size), Image.LANCZOS))

    def load_all(paths, size):
        with ThreadPoolExecutor(4) as pool:  # Server-Regel: höchstens 5 CPUs pro Nutzer
            images = list(pool.map(lambda p: load_one(p, size), paths))
        return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()

    return load_all


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--view", choices=VIEW_NAMES, required=True)
    args, rest = parser.parse_known_args()
    base.load_all = view_loader(args.view)
    if "--tag" not in rest:
        rest += ["--tag", f"_{args.view}"]
    sys.argv = [sys.argv[0], *rest]
    base.main()


if __name__ == "__main__":
    main()
