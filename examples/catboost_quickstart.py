"""Residual Memory Adapter on a frozen CatBoost model.

Run: python examples/catboost_quickstart.py
"""

import numpy as np
from catboost import CatBoostClassifier

from residual_memory_adapter import ResidualMemoryAdapter
from _stream import log_loss, make_stream

BATCH = 100


def main():
    X_tr, y_tr, X_st, y_st = make_stream(task="binary", seed=3)
    frozen = CatBoostClassifier(
        iterations=200, depth=5, learning_rate=0.08, random_seed=0,
        verbose=False, allow_writing_files=False,
    )
    frozen.fit(X_tr, y_tr)
    base = frozen.predict_proba(X_st)[:, 1]

    adapter = ResidualMemoryAdapter(frozen, X_tr, task="binary", window_size=2000)
    adapted, ids = [], []
    for start in range(0, len(X_st), BATCH):
        xb, yb = X_st[start:start + BATCH], y_st[start:start + BATCH]
        t = np.arange(start, start + len(xb), dtype=float)
        pb, diag = adapter.predict_with_diagnostics(xb, t=t)
        adapted.append(pb)
        ids.append(adapter.update(xb, yb, t=t, expert_preds=diag["expert_preds"]))
    adapted, ids = np.concatenate(adapted), np.concatenate(ids)

    ll_base, ll_adapted = log_loss(y_st, base), log_loss(y_st, adapted)
    print(f"[CatBoost classification] LogLoss frozen {ll_base:.4f} -> adapter {ll_adapted:.4f}")
    assert ll_adapted < ll_base, "adapter should beat the frozen model on a drifting stream"

    assert adapter.evict(ids[-50:]) == 50
    adapter.disable()
    assert np.allclose(adapter.predict_proba(X_st)[:, 1], base, atol=1e-9)
    print("[CatBoost classification] evict() and disable() OK")


if __name__ == "__main__":
    main()
