# Mit OpenAI Codex erstellt.
# Logistische Regression mit mehreren Bildauflösungen testen.
"""Run from the repository root with python experiments/04_resolution.py."""
import csv
import sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sklearn_baseline import DATA, ROOT, image_features


def extract(row):
    path = row["path"]
    return np.stack([image_features(DATA / path),
                     image_features(DATA.parent / "rgb_769_trim0" / path, 769)])


if __name__ == "__main__":
    with (DATA / "manifest.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["split"] == "train"]
    features = Parallel(n_jobs=5, verbose=5)(delayed(extract)(r) for r in rows)
    np.savez(ROOT / "data/processed/resolution.npz", features=features,
             ids=[r["image_id"] for r in rows])

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    results = ROOT / "experiments/results"
    with (results / DATA.name / "predictions.csv").open(newline="") as file:
        saved = list(csv.DictReader(file))
    assert [r["image_id"] for r in rows] == [r["image_id"] for r in saved]
    folds = np.array([int(r["fold"]) for r in saved])
    y = np.array([int(r["label"]) for r in rows])
    low, high = np.stack(features).transpose(1, 0, 2)
    variants = {"384 to 192": low, "769 native": high,
                "both": np.column_stack((low, high))}
    with threadpool_limits(limits=1), (results / "resolution.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["features", "C", "mean_macro_f1", *range(1, 6)])
        for strength in (1, 10):
            for name, X in variants.items():
                scores = []
                for k in range(1, 6):
                    test = folds == k
                    params = ({"alpha": 1 / strength} if "alpha" in LogisticRegression().get_params()
                              else {"C": strength})
                    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
                    model.fit(X[~test], y[~test])
                    pred = model.predict(X[test])
                    scores.append(f1_score(y[test], pred, average="macro"))
                writer.writerow([name, strength, np.mean(scores), *scores])
                print(f"{name:12} C={strength:2}  {np.mean(scores):.2%}")
