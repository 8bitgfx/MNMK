"""Reviewer's check: is the regression gain additive on top of retraining AND recalibration?

The repo's retrain matrix (benchmarks/streaming/retrain_matrix/) compares LightGBM retrained on all
data every 10 batches with the adapter wrapped around that same model. As in the classification
matrix, the LightGBM arm receives no label feedback between retrains. This adds the missing middle
arm for the seven regression streams: the same model with the adapter's own stand-alone global
recalibration expert (half-life 200 or 800), refreshed every batch.

Protocol copied from the repo: init 25%, per-stream batch size, window 4000, seed 42, retrain on all
labels every 10 batches, rebase with kept weights. One seed. All arms reported.
"""
import json
import sys
import time
import types
from pathlib import Path
from unittest import mock

import lightgbm as lgb
import numpy as np

# The repo's suite imports catboost and xgboost at module level; only its data loader is needed here.
for name in ("catboost", "xgboost"):
    sys.modules.setdefault(name, mock.MagicMock())
_BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
for _suite in (_BENCH / "tabular" / "streaming", _BENCH / "streaming"):  # current layout, then the one at c0ccd4c
    if _suite.is_dir():
        sys.path.insert(0, str(_suite))
        break
from run_regression_drift_suite import load_regression_dataset  # noqa: E402

from residual_memory_adapter import ResidualMemoryAdapter  # noqa: E402

WINDOW, RETRAIN_EVERY = 4000, 10
PARAMS = {"objective": "regression", "metric": "rmse", "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 20, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1,
          "verbose": -1, "seed": 42, "num_threads": 8}


def fit(Xa, ya, cats):
    es = int(0.85 * len(ya))
    cf = cats if cats else "auto"
    dtr = lgb.Dataset(Xa[:es], label=ya[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(Xa[es:], label=ya[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    m = lgb.train(PARAMS, dtr, num_boost_round=600, valid_sets=[des], callbacks=[lgb.early_stopping(35, verbose=False)])
    return m, es


def run_base(X, y, cats, n_init, bs, retrain):
    base, es = fit(X[:n_init], y[:n_init], cats)
    rma = ResidualMemoryAdapter(base, X[:n_init], task="regression", cat_features=cats, window_size=WINDOW, seed=42)
    rma.update(X[es:n_init], y[es:n_init], t=np.arange(es, n_init, dtype=float), update_meta=False)
    names = [e.name for e in rma.experts]
    gf, gm = names.index("global_fast"), names.index("global_med")
    P = {k: [] for k in ("bare", "recal_fast", "recal_med", "adapter")}
    for b, s in enumerate(range(n_init, len(y), bs)):
        e = min(s + bs, len(y))
        if retrain and b > 0 and b % RETRAIN_EVERY == 0:
            m, es_rel = fit(X[:s], y[:s], cats)
            a = max(es_rel, s - WINDOW)
            rma.rebase(m, X[max(0, s - 10000):s], X_mem=X[a:s], y_mem=y[a:s],
                       t_mem=np.arange(a, s, dtype=float), keep_weights=True)
        tb = np.arange(s, e, dtype=float)
        p, diag = rma.predict_with_diagnostics(X[s:e], t=tb)
        P["bare"].append(diag["base_pred"])
        P["recal_fast"].append(diag["expert_preds"][gf])
        P["recal_med"].append(diag["expert_preds"][gm])
        P["adapter"].append(p)
        rma.update(X[s:e], y[s:e], t=tb, expert_preds=diag["expert_preds"])
    ye = y[n_init:]
    return {k: round(float(np.sqrt(np.mean((np.concatenate(v) - ye) ** 2))), 4) for k, v in P.items()}


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in sys.argv[2:]:
        if name in results:
            continue
        t0 = time.time()
        try:
            X, y, cats, meta = load_regression_dataset(name)
            n_init, bs = int(len(y) * 0.25), int(meta["batch_size"])
            r = {"frozen": run_base(X, y, cats, n_init, bs, False), "retrained": run_base(X, y, cats, n_init, bs, True)}
        except Exception as ex:  # report and continue with the next stream
            print(f"FAILED {name}: {type(ex).__name__}: {ex}", flush=True)
            continue
        r["seconds"] = round(time.time() - t0, 1)
        results[name] = r
        out_path.write_text(json.dumps(results, indent=1))
        print(name, json.dumps(r), flush=True)
