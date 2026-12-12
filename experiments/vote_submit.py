"""Abgabe der Filter-Abstimmung: jede Stimme auf allen Train-Bildern trainieren, Val+Test vorhersagen, mitteln.

Schreibt work/submissions/dinov2_filter_vote.csv und die Wahrscheinlichkeiten pro Stimme (für spätere Ensembles).
"""
import json

import numpy as np
import pandas as pd

from experiments.views import VIEW_NAMES
from experiments.vote import DATA, ROOT, VIEWS, load_view, probe_flat, probe_view

C = 0.2  # wie in vote.py, nicht getunt


def main():
    ids = json.loads((VIEWS / "ids.json").read_text())
    manifest = pd.read_csv(DATA / "manifest.csv")
    assert ids == manifest.image_id.tolist(), "Merkmale passen nicht zur Manifest-Reihenfolge"
    train = (manifest.split == "train").to_numpy()
    hidden = manifest.split.isin(["validation", "test"]).to_numpy()
    y = manifest.label[train].astype(int).to_numpy()

    probs = {}
    for name in VIEW_NAMES:
        x = load_view(name, 224)
        probs[name] = probe_view(x[train], y, x[hidden], C)
        print(name, "fertig", flush=True)
    heinle = np.load(VIEWS / "heinle.npy")
    probs["heinle"] = probe_flat(heinle[train], y, heinle[hidden], 1.0)

    vote = np.mean(list(probs.values()), axis=0)
    out = ROOT / "work" / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "dinov2_filter_vote_hidden.npz", ids=manifest.image_id[hidden].to_numpy().astype(str), **probs)
    submission = pd.DataFrame({"image_id": manifest.image_id[hidden].to_numpy(), "prediction": vote.argmax(1)})
    assert len(submission) == 352 and submission.prediction.between(0, 6).all()
    submission.to_csv(out / "dinov2_filter_vote.csv", index=False)
    print("geschrieben", out / "dinov2_filter_vote.csv", submission.prediction.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
