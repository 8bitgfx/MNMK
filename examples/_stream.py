"""Synthetic drifting stream shared by the examples."""

import numpy as np


def make_stream(n_train=3000, n_stream=3000, n_features=6, task="binary", seed=0):
    """Return (X_train, y_train, X_stream, y_stream).

    The training data is stationary. In the stream, the target changes inside one
    region (x2 > 0.5) and the overall level shifts slightly, the kind of local
    drift a frozen model cannot fix on its own.
    """
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(n_train, n_features)).astype(np.float32)
    X_stream = rng.normal(size=(n_stream, n_features)).astype(np.float32)

    def signal(X, drifted):
        s = 1.5 * X[:, 0] - X[:, 1] + 0.5 * X[:, 3] * X[:, 4]
        if drifted:
            region = X[:, 2] > 0.5
            s = np.where(region, -s + 1.0, s) + 0.3
        return s

    if task == "binary":
        def draw(X, drifted):
            p = 1.0 / (1.0 + np.exp(-signal(X, drifted)))
            return (rng.random(len(X)) < p).astype(np.float64)
    else:
        def draw(X, drifted):
            return signal(X, drifted) + 0.3 * rng.normal(size=len(X))

    return X_train, draw(X_train, False), X_stream, draw(X_stream, True)


def log_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))
