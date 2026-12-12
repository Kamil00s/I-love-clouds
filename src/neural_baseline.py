# Mit OpenAI Codex erstellt.
# Ein neuronales Netz auf 188 vorberechneten Merkmalen trainieren.
"""CPU neural baseline for the 188 SkyClass features."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

SEEDS = (7, 42, 137)


def network(n_inputs):
    return nn.Sequential(
        nn.Linear(n_inputs, 96), nn.BatchNorm1d(96), nn.ReLU(), nn.Dropout(.3),
        nn.Linear(96, 48), nn.BatchNorm1d(48), nn.ReLU(), nn.Dropout(.2),
        nn.Linear(48, 7),
    )


def fit_predict(train, labels, test, seed, epochs=45):
    """Fit for a fixed duration without using held-out labels."""
    scaler = StandardScaler()
    x = torch.tensor(scaler.fit_transform(train), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    z = torch.tensor(scaler.transform(test), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = network(x.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        loss = nn.CrossEntropyLoss()
        for _ in range(epochs):
            # Even batches avoid single-sample batch normalization.
            for idx in torch.randperm(len(x)).chunk((len(x)+63)//64):
                optimizer.zero_grad(set_to_none=True)
                loss(model(x[idx]), y[idx]).backward()
                optimizer.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            return model(z).softmax(dim=1).numpy()


def grouped_predictions(X, y, folds):
    predictions = np.full((len(SEEDS), len(y), 7), np.nan)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for k in range(5):
            val = folds == k
            for i, seed in enumerate(SEEDS):
                predictions[i, val] = fit_predict(X[~val], y[~val], X[val], seed)
    finally:
        torch.set_num_threads(threads)
    assert np.allclose(predictions.sum(axis=2), 1)
    return predictions
