# Mit OpenAI Codex erstellt.
# Klassifikatoren mit derselben Aufteilung der gelabelten Bilder vergleichen.
"""Compare classifiers on the labeled SkyClass images using shared folds."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/rgb_384_trim0"
SEED = 42


def image_features(path, size=192):
    """Summarize color and texture inside the sky disk at several scales."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB").resize((size, size)), dtype=np.float32)
    y, x = np.ogrid[:size, :size]
    center = (size - 1) / 2
    sky = (x - center)**2 + (y - center)**2 < (94 * size / 192)**2
    return color_texture(rgb, sky)


def color_texture(rgb, sky):
    """Compute the 77 baseline statistics on a valid-pixel mask."""
    red, green, blue = rgb.transpose(2, 0, 1)
    gray = rgb.mean(axis=2)
    channels = [red, green, blue, gray, (blue - red) / (blue + red + 1)]
    for step in (1, 4, 12):
        # Only compare pixels when both ends lie inside the circle.
        valid = sky[:, step:] & sky[:, :-step]
        channels.append(np.abs(gray[:, step:] - gray[:, :-step])[valid])
        valid = sky[step:] & sky[:-step]
        channels.append(np.abs(gray[step:] - gray[:-step])[valid])
    features = []
    for channel in channels:
        values = channel[sky] if channel.ndim == 2 else channel
        features.extend([values.mean(), values.std(), *np.percentile(values, [5, 25, 50, 75, 95])])
    return np.array(features)


def load_training(data=DATA):
    with (data / "manifest.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["split"] == "train"]
    ids = np.array([r["image_id"] for r in rows])
    X = np.stack([image_features(data / r["path"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    return ids, X, y


def compare(X, y):
    """Return fold assignments, held-out predictions and fold Macro-F1 scores."""
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RBF SVM": make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=2),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_ids = np.zeros(len(y), dtype=int)
    predictions = {name: np.empty_like(y) for name in models}
    scores = {name: [] for name in models}
    for fold, (train, valid) in enumerate(folds.split(X, y), start=1):
        fold_ids[valid] = fold
        for name, model in models.items():
            model.fit(X[train], y[train])
            pred = model.predict(X[valid])
            predictions[name][valid] = pred
            scores[name].append(f1_score(y[valid], pred, average="macro"))
    return fold_ids, predictions, scores


def run(data=DATA):
    ids, X, y = load_training(data)
    folds, predictions, scores = compare(X, y)
    output = ROOT / "experiments/results" / data.name
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "label", "fold", *predictions])
        writer.writerows(zip(ids, y, folds, *predictions.values()))
    with (output / "scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "mean_macro_f1", "std", *range(1, 6)])
        for name, values in scores.items():
            writer.writerow([name, np.mean(values), np.std(values), *values])
            print(f"{name:22} {np.mean(values):.2%} ± {np.std(values):.2%}")
    return y, predictions, scores


if __name__ == "__main__":
    run()
