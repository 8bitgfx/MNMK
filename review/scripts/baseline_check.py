"""Reviewer's check: rerun the repo's Suite A protocol (init 20%, batch 250, window 5000,
labels revealed after each batch) and add baselines the repo does not report.

All baseline settings below were fixed before the first run; every variant run is reported.

  frozen        frozen LightGBM (repo's fit function and parameters)
  recal         repo's online global Platt recalibration, half-life 500
  rma           repo's default ResidualMemoryAdapter
  rma_no_tree   repo's adapter with the 7 tree-kernel "local" experts removed
                (frozen + 2 global recalibrators + 2 "escape" kNN experts)
  rma_no_escape repo's adapter with the 2 "escape" experts removed
  knn5000       plain sliding-window kNN on z-scored raw features, last 5000 labelled rows,
                k=32, Laplace-smoothed vote. No frozen model, no time decay.
  knn1000       same with the last 1000 labelled rows
  label_rate    feature-free: exponentially weighted mean of recent labels (half-life 100 rows)
  avg_recal_knn 50/50 probability average of recal and knn1000
"""
import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype, fetch_openml
from sklearn.metrics import roc_auc_score

from residual_memory_adapter import ResidualMemoryAdapter
from residual_memory_adapter.multiscale import default_lgb_params
from residual_memory_adapter.online import DEFAULT_EXPERTS, _fit_global_recal_binary


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _df_to_numpy(df):
    df = df.copy()
    cats = []
    for i, c in enumerate(df.columns):
        dt = str(df[c].dtype)
        if dt in ("category", "object", "string", "bool"):
            df[c] = df[c].astype("category").cat.codes.astype(np.float32)
            cats.append(i)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
    return df.to_numpy(dtype=np.float32), cats


def load(name):
    # Copied from benchmarks/streaming/run_streaming_benchmark.py::load_binary_stream
    if name == "electricity":
        d = fetch_openml(data_id=151, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str).str.upper() == "UP").astype(np.float64).to_numpy()
    elif name == "airlines":
        d = fetch_openml(data_id=1169, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data.iloc[:40000])
        y = (d.target.iloc[:40000].astype(str) == "1").astype(np.float64).to_numpy()
    elif name == "bank_marketing":
        d = fetch_openml(data_id=1461, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "2").astype(np.float64).to_numpy()
    elif name in ("insects_abrupt", "insects_gradual"):
        from river import datasets as river_datasets
        ds = river_datasets.Insects(variant=name.split("_")[1] + "_balanced")
        xs, ys = [], []
        for x_d, y_v in ds:
            xs.append(list(x_d.values()))
            ys.append(1.0 if str(y_v) in ("2", "3", "4") else 0.0)
        X, y, cats = np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float64), []
    elif name == "covertype":
        X_raw, y_raw = fetch_covtype(return_X_y=True)
        X = X_raw[:40000].astype(np.float32)
        y = (y_raw[:40000] == 2).astype(np.float64)
        cats = []
    elif name == "house_16H_stationary":
        d = fetch_openml(data_id=821, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "P").astype(np.float64).to_numpy()
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
    elif name == "nomao_stationary":
        d = fetch_openml(data_id=1486, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "2").astype(np.float64).to_numpy()
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
    else:
        raise ValueError(name)
    return X, y, cats


def fit_lgb_binary(X, y, cats, seed=42):
    es = int(0.85 * len(y))
    cf = cats if cats else "auto"
    dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X[es:], label=y[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    model = lgb.train(default_lgb_params(seed=seed, n_jobs=8), dtr, num_boost_round=800,
                      valid_sets=[des], callbacks=[lgb.early_stopping(40, verbose=False)])
    return model, es


def knn_predict(Zq, Zref, yref, k=32):
    if len(yref) == 0:
        return np.full(len(Zq), 0.5)
    k = min(k, len(yref))
    d2 = (Zq ** 2).sum(1)[:, None] + (Zref ** 2).sum(1)[None, :] - 2.0 * Zq @ Zref.T
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(yref) else np.broadcast_to(np.arange(len(yref)), (len(Zq), len(yref)))
    return (yref[idx].sum(1) + 1.0) / (k + 2.0)


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def run(name, init_frac=0.20, batch=250, window=5000):
    X, y, cats = load(name)
    n = len(y)
    n_init = int(n * init_frac)
    base, es = fit_lgb_binary(X[:n_init], y[:n_init], cats)
    mu, sd = X[:n_init].mean(0), X[:n_init].std(0) + 1e-6
    Z = ((X - mu) / sd).astype(np.float32)
    m0_all = base.predict(X, raw_score=True)

    no_tree = tuple(e for e in DEFAULT_EXPERTS if e.kind != "local")
    no_escape = tuple(e for e in DEFAULT_EXPERTS if e.kind != "escape")
    rmas = {
        "rma": ResidualMemoryAdapter(base, X[:n_init], task="binary", cat_features=cats, window_size=window, seed=42),
        "rma_no_tree": ResidualMemoryAdapter(base, X[:n_init], task="binary", cat_features=cats, window_size=window, seed=42, experts=no_tree),
        "rma_no_escape": ResidualMemoryAdapter(base, X[:n_init], task="binary", cat_features=cats, window_size=window, seed=42, experts=no_escape),
    }
    vt = np.arange(es, n_init, dtype=np.float64)
    for r in rmas.values():
        r.update(X[es:n_init], y[es:n_init], t=vt, update_meta=False)

    ab = np.array([1.0, 0.0])
    names = ["frozen", "recal", "rma", "rma_no_tree", "rma_no_escape", "knn5000", "knn1000", "label_rate", "avg_recal_knn"]
    P = {k: [] for k in names}
    decay = math.log(2.0) / 100.0
    for s in range(n_init, n, batch):
        e = min(s + batch, n)
        tb = np.arange(s, e, dtype=np.float64)
        m0 = m0_all[s:e]
        P["frozen"].append(sigmoid(m0))
        p_recal = sigmoid(ab[0] * m0 + ab[1])
        P["recal"].append(p_recal)
        diags = {}
        for k, r in rmas.items():
            p, d = r.predict_with_diagnostics(X[s:e], t=tb)
            P[k].append(p)
            diags[k] = d
        # baselines see exactly the labels revealed so far: rows [0, s)
        lo5, lo1 = max(0, s - 5000), max(0, s - 1000)
        P["knn5000"].append(knn_predict(Z[s:e], Z[lo5:s], y[lo5:s]))
        p_k1 = knn_predict(Z[s:e], Z[lo1:s], y[lo1:s])
        P["knn1000"].append(p_k1)
        w = np.exp(-decay * (s - 1 - np.arange(lo1, s)))
        rate = (float((w * y[lo1:s]).sum()) + 0.5) / (float(w.sum()) + 1.0)
        P["label_rate"].append(np.full(e - s, rate))
        P["avg_recal_knn"].append(0.5 * p_recal + 0.5 * p_k1)
        # reveal labels
        for k, r in rmas.items():
            r.update(X[s:e], y[s:e], t=tb, expert_preds=diags[k]["expert_preds"])
        lo = max(es, e - window)
        ab = _fit_global_recal_binary(m0_all[lo:e], y[lo:e], np.arange(lo, e, dtype=np.float64), half_life=500.0, init_ab=ab)

    ye = y[n_init:]
    out = {"dataset": name, "n_eval": int(len(ye)), "pos_rate_init": float(y[:n_init].mean()), "pos_rate_eval": float(ye.mean())}
    for k in names:
        p = np.concatenate(P[k])
        auc = float(roc_auc_score(ye, p)) if len(np.unique(p)) > 1 else 0.5
        out[k] = {"ll": round(logloss(ye, p), 4), "auc": round(auc, 4)}
    out["rma_top_experts"] = sorted(rmas["rma"].report_weights().items(), key=lambda kv: -kv[1])[:3]
    return out


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    streams = sys.argv[2:]
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["dataset"] for r in results}
    for name in streams:
        if name in done:
            continue
        t0 = time.time()
        try:
            r = run(name)
        except Exception as ex:  # report, do not hide
            print(f"FAILED {name}: {type(ex).__name__}: {ex}", flush=True)
            continue
        r["seconds"] = round(time.time() - t0, 1)
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))
        print(json.dumps(r), flush=True)
