"""Reviewer's check of the flagship regression claim (Bike_Sharing_Demand, -49.6% RMSE).

Same protocol as benchmarks/streaming/run_regression_drift_suite.py: init 25%, batch 168 rows
(one week of hourly data), window 4000, labels revealed after each batch.

Added baselines (settings fixed before running, all reported):
  seasonal_naive      y[t-168]: the label of the row one batch (about one week) earlier
  frozen_plus_lag     frozen(x_t) + (y[t-168] - frozen(x_{t-168})): last week's residual carried over
  recal_hl{50,168}    the repo's global linear recalibration with a shorter half-life
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from residual_memory_adapter import ResidualMemoryAdapter
from residual_memory_adapter.online import _fit_global_recal_regression

d = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff")
df = d.data.copy()
cats = []
for i, c in enumerate(df.columns):
    if str(df[c].dtype) in ("category", "object", "string", "bool"):
        df[c] = df[c].astype("category").cat.codes.astype(np.float32)
        cats.append(i)
    else:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
X = df.to_numpy(dtype=np.float32)
y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True)
print("columns:", list(d.data.columns), "n =", len(y))

n = len(y)
n_init, bs, window = int(n * 0.25), 168, 4000
es = int(0.85 * n_init)
params = {"objective": "regression", "metric": "rmse", "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 20, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1,
          "verbose": -1, "seed": 42, "num_threads": 8}
cf = cats if cats else "auto"
dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
des = lgb.Dataset(X[es:n_init], label=y[es:n_init], reference=dtr, categorical_feature=cf, free_raw_data=False)
base = lgb.train(params, dtr, num_boost_round=600, valid_sets=[des], callbacks=[lgb.early_stopping(35, verbose=False)])
m0 = base.predict(X)

rma = ResidualMemoryAdapter(base, X[:n_init], task="regression", cat_features=cats, window_size=window, seed=42)
rma.update(X[es:n_init], y[es:n_init], t=np.arange(es, n_init, dtype=float), update_meta=False)

hls = (50.0, 168.0, 500.0)
ab = {h: _fit_global_recal_regression(m0[es:n_init], y[es:n_init], np.arange(es, n_init, dtype=float), h) for h in hls}
P = {k: [] for k in ["frozen", "rma", "seasonal_naive", "frozen_plus_lag"] + [f"recal_hl{int(h)}" for h in hls]}
for s in range(n_init, n, bs):
    e = min(s + bs, n)
    tb = np.arange(s, e, dtype=float)
    P["frozen"].append(m0[s:e])
    p, diag = rma.predict_with_diagnostics(X[s:e], t=tb)
    P["rma"].append(p)
    P["seasonal_naive"].append(y[s - bs:e - bs])
    P["frozen_plus_lag"].append(m0[s:e] + (y[s - bs:e - bs] - m0[s - bs:e - bs]))
    for h in hls:
        P[f"recal_hl{int(h)}"].append(ab[h][0] * m0[s:e] + ab[h][1])
    rma.update(X[s:e], y[s:e], t=tb, expert_preds=diag["expert_preds"])
    lo = max(es, e - window)
    for h in hls:
        ab[h] = _fit_global_recal_regression(m0[lo:e], y[lo:e], np.arange(lo, e, dtype=float), h)

ye = y[n_init:]
out = {k: round(float(np.sqrt(np.mean((np.concatenate(v) - ye) ** 2))), 2) for k, v in P.items()}
out["y_mean_init"], out["y_mean_eval"] = round(float(y[:n_init].mean()), 1), round(float(ye.mean()), 1)
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
