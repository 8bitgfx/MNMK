"""Residual Memory Adapter on a frozen LightGBM model (classification and regression).

Run: python examples/lightgbm_quickstart.py
"""

import lightgbm as lgb
import numpy as np

from residual_memory_adapter import ResidualMemoryAdapter
from _stream import log_loss, make_stream, rmse

BATCH = 100


def run_stream(adapter, X, y):
    """Prequential loop: predict a batch, then learn from its labels."""
    preds, ids = [], []
    for start in range(0, len(X), BATCH):
        xb, yb = X[start:start + BATCH], y[start:start + BATCH]
        t = np.arange(start, start + len(xb), dtype=float)
        pb, diag = adapter.predict_with_diagnostics(xb, t=t)
        preds.append(pb)
        ids.append(adapter.update(xb, yb, t=t, expert_preds=diag["expert_preds"]))
    return np.concatenate(preds), np.concatenate(ids)


def classification():
    X_tr, y_tr, X_st, y_st = make_stream(task="binary", seed=1)
    frozen = lgb.LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=0.05, verbose=-1, random_state=0)
    frozen.fit(X_tr, y_tr)
    base = frozen.predict_proba(X_st)[:, 1]

    adapter = ResidualMemoryAdapter(frozen, X_tr, task="binary", window_size=2000)
    adapted, ids = run_stream(adapter, X_st, y_st)

    ll_base, ll_adapted = log_loss(y_st, base), log_loss(y_st, adapted)
    print(f"[LightGBM classification] LogLoss frozen {ll_base:.4f} -> adapter {ll_adapted:.4f}")
    assert ll_adapted < ll_base, "adapter should beat the frozen model on a drifting stream"

    # Forget the 50 most recent rows exactly, then roll back to the exact frozen model.
    removed = adapter.evict(ids[-50:])
    assert removed == 50
    adapter.disable()
    assert np.allclose(adapter.predict_proba(X_st)[:, 1], base, atol=1e-9)
    print("[LightGBM classification] evict() and disable() OK")


def regression():
    X_tr, y_tr, X_st, y_st = make_stream(task="regression", seed=2)
    frozen = lgb.LGBMRegressor(n_estimators=150, num_leaves=15, learning_rate=0.05, verbose=-1, random_state=0)
    frozen.fit(X_tr, y_tr)
    base = frozen.predict(X_st)

    adapter = ResidualMemoryAdapter(frozen, X_tr, task="regression", window_size=2000)
    adapted, _ = run_stream(adapter, X_st, y_st)

    e_base, e_adapted = rmse(y_st, base), rmse(y_st, adapted)
    print(f"[LightGBM regression] RMSE frozen {e_base:.4f} -> adapter {e_adapted:.4f}")
    assert e_adapted < e_base, "adapter should beat the frozen model on a drifting stream"


if __name__ == "__main__":
    classification()
    regression()
