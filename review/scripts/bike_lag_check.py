"""Reviewer's check: does the regression gain on bike sharing survive the baselines a forecaster would use?

Protocol as benchmarks/streaming/run_regression_drift_suite.py: init 25%, batch 168 rows (one week
of hourly data), window 4000, labels revealed after each batch, seed 42. One stream, one seed.

Base models (2 feature sets x 2 schedules):
  plain / lag features        lag features use only labels revealed before the row's batch:
                              y[t-168] (same hour last week), mean of the last revealed week,
                              mean of the last revealed day
  frozen / retrained          retrained = refit on ALL data seen so far every 10 batches
                              (the repo's own retraining arm refits on the last <=4000 rows only)

For each base model, four read-outs from one adapter wrapped around it:
  bare          the base model alone
  recal_fast    the adapter's stand-alone global recalibration expert, half-life 200
  recal_med     the adapter's stand-alone global recalibration expert, half-life 800
  adapter       the full adapter

Plus one model-free forecaster's baseline:
  ridge_on_lags recency-weighted ridge (half-life 500, window 4000) on
                [frozen plain prediction, y[t-168], last-week mean, last-day mean], refit each batch

All settings were fixed before running; every arm is reported.
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from residual_memory_adapter import ResidualMemoryAdapter

BS, WINDOW, RETRAIN_EVERY = 168, 4000, 10
PARAMS = {"objective": "regression", "metric": "rmse", "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 20, "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1,
          "verbose": -1, "seed": 42, "num_threads": 8}


def load():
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
    return X, y, cats


def lag_features(y, n_init):
    n = len(y)
    t = np.arange(n)
    s = n_init + np.floor((t - n_init) / BS).astype(int) * BS  # start of each row's batch
    fill = float(np.mean(y[:BS]))
    csum = np.concatenate([[0.0], np.cumsum(y)])

    def mean_before(start, width):
        lo = np.maximum(start - width, 0)
        hi = np.maximum(start, 0)
        cnt = hi - lo
        return np.where(cnt > 0, (csum[hi] - csum[lo]) / np.maximum(cnt, 1), fill)

    l1 = np.where(t - BS >= 0, y[np.maximum(t - BS, 0)], fill)
    return np.column_stack([l1, mean_before(s, BS), mean_before(s, 24)]).astype(np.float32)


def fit(Xa, ya, cats):
    es = int(0.85 * len(ya))
    cf = cats if cats else "auto"
    dtr = lgb.Dataset(Xa[:es], label=ya[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(Xa[es:], label=ya[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    m = lgb.train(PARAMS, dtr, num_boost_round=600, valid_sets=[des], callbacks=[lgb.early_stopping(35, verbose=False)])
    return m, es


def run_base(X, y, cats, n_init, retrain):
    base, es = fit(X[:n_init], y[:n_init], cats)
    rma = ResidualMemoryAdapter(base, X[:n_init], task="regression", cat_features=cats, window_size=WINDOW, seed=42)
    rma.update(X[es:n_init], y[es:n_init], t=np.arange(es, n_init, dtype=float), update_meta=False)
    names = [e.name for e in rma.experts]
    gf, gm = names.index("global_fast"), names.index("global_med")
    P = {k: [] for k in ("bare", "recal_fast", "recal_med", "adapter")}
    for b, s in enumerate(range(n_init, len(y), BS)):
        e = min(s + BS, len(y))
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
    return {k: np.concatenate(v) for k, v in P.items()}, base, es


def ridge_on_lags(m0, L, y, n_init, es):
    Z = np.column_stack([m0, L]).astype(np.float64)
    out = []
    for s in range(n_init, len(y), BS):
        e = min(s + BS, len(y))
        lo = max(es, s - WINDOW)
        Zw, yw = Z[lo:s], y[lo:s]
        w = np.exp(-np.log(2.0) / 500.0 * (s - 1 - np.arange(lo, s)))
        mu = np.average(Zw, axis=0, weights=w)
        sd = np.sqrt(np.average((Zw - mu) ** 2, axis=0, weights=w)) + 1e-9
        A = (Zw - mu) / sd
        ym = np.average(yw, weights=w)
        G = (A * w[:, None]).T @ A + 1.0 * np.eye(A.shape[1])
        beta = np.linalg.solve(G, (A * w[:, None]).T @ (yw - ym))
        out.append(ym + ((Z[s:e] - mu) / sd) @ beta)
    return np.concatenate(out)


if __name__ == "__main__":
    X, y, cats = load()
    n_init = int(len(y) * 0.25)
    L = lag_features(y, n_init)
    Xl = np.hstack([X, L])
    ye = y[n_init:]
    rmse = lambda p: round(float(np.sqrt(np.mean((p - ye) ** 2))), 2)  # noqa: E731
    out = {}
    frozen_plain_all = None
    for feat, XX in (("plain", X), ("lag", Xl)):
        for sched in ("frozen", "retrained"):
            P, base, es = run_base(XX, y, cats, n_init, retrain=(sched == "retrained"))
            out[f"{feat}_{sched}"] = {k: rmse(v) for k, v in P.items()}
            print(f"{feat}_{sched}", out[f"{feat}_{sched}"], flush=True)
            if feat == "plain" and sched == "frozen":
                frozen_plain_all, es_plain = base.predict(X), es
    out["ridge_on_lags"] = rmse(ridge_on_lags(frozen_plain_all, L, y, n_init, es_plain))
    out["same_hour_last_week"] = rmse(L[n_init:, 0].astype(np.float64))
    print(json.dumps(out, indent=1))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
