"""CapyMOA Streaming GBDT SOTA Showdown (SGBT, SGBR, SOKNL) vs. RMA v0.3.0.

Designed to run in Google Colab (where Java JDK 11+ is pre-installed) or any machine
with Java + `pip install capymoa`. Evaluates strictly prequentially with identical
train/stream splits and warm-starting as `run_streaming_benchmark.py` and
`run_regression_drift_suite.py`:

  Classification (LogLoss ↓, ROC-AUC ↑, ms/row):
    - CapyMOA StreamingGradientBoostedTrees (SGBT, Gunasekara et al. 2024)
    - RMA v0.3.0 (100% Frozen LightGBM Base)
    Streams: electricity, bank_marketing, insects_gradual, covertype, house_16H_stationary

  Regression (RMSE ↓, MAE ↓, R² ↑, ms/row):
    - CapyMOA StreamingGradientBoostedRegression (SGBR, Gunasekara et al. 2025)
    - CapyMOA SOKNL (Self-Optimising K-Nearest Leaves, Sun et al. DMKD 2022)
    - RMA-Reg v0.3.0 (100% Frozen LightGBM Base)
    Streams: bike_sharing_demand, king_county_house_sales, elevators_stationary
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

if "JAVA_HOME" not in os.environ:
    for _cand in ("/usr/lib/jvm/java-21-openjdk-amd64", "/usr/lib/jvm/java-17-openjdk-amd64", "/usr/lib/jvm/default-java"):
        if Path(_cand).exists():
            os.environ["JAVA_HOME"] = _cand
            break

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype, fetch_openml
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error

from capymoa.classifier import StreamingGradientBoostedTrees
from capymoa.regressor import SOKNL, StreamingGradientBoostedRegression
from capymoa.stream import NumpyStream
from river import datasets as river_datasets

from residual_memory_adapter import ResidualMemoryAdapter, binary_logloss, sigmoid
from residual_memory_adapter.multiscale import default_lgb_params


def _df_to_numpy(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    df = df.copy()
    cats: list[int] = []
    for i, c in enumerate(df.columns):
        if str(df[c].dtype) in ("category", "object", "string", "bool"):
            df[c] = df[c].astype("category").cat.codes.astype(np.float32)
            cats.append(i)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
    return df.to_numpy(dtype=np.float32), cats


def load_clf_stream(name: str):
    if name == "electricity":
        d = fetch_openml(data_id=151, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str).str.upper() == "UP").astype(np.int64).to_numpy(copy=True)
    elif name == "bank_marketing":
        d = fetch_openml(data_id=1461, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "2").astype(np.int64).to_numpy(copy=True)
    elif name == "insects_gradual":
        ds = river_datasets.Insects(variant="gradual_balanced")
        xs, ys = [], []
        for xd, yv in ds:
            xs.append(list(xd.values()))
            ys.append(1 if str(yv) in ("2", "3", "4") else 0)
        X, y, cats = np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), []
    elif name == "covertype":
        Xr, yr = fetch_covtype(return_X_y=True)
        X, y, cats = Xr[:40000].astype(np.float32), (yr[:40000] == 2).astype(np.int64), []
    elif name == "house_16H_stationary":
        d = fetch_openml(data_id=821, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "P").astype(np.int64).to_numpy(copy=True)
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
    else:
        raise ValueError(name)
    return X, y, cats


def load_reg_stream(name: str):
    if name == "bike_sharing_demand":
        d = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        return X, y, cats, 168
    elif name == "king_county_house_sales":
        d = fetch_openml(data_id=42092, as_frame=True, parser="liac-arff")
        df = d.data.copy()
        y_s = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        if "date" in df.columns:
            order = np.argsort(df["date"].astype(str).to_numpy())
            df = df.iloc[order].drop(columns=["date"]).reset_index(drop=True)
            y_s = y_s[order]
        X, cats = _df_to_numpy(df)
        return X, y_s / 1000.0, cats, 200
    elif name == "elevators_stationary":
        d = fetch_openml(data_id=216, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True) * 1000.0
        perm = np.random.default_rng(42).permutation(len(y))
        return X[perm], y[perm], cats, 200
    raise ValueError(name)


def eval_capymoa_clf(X: np.ndarray, y: np.ndarray, n_init: int, batch_size: int = 250) -> dict[str, Any]:
    stream = NumpyStream(X=X.astype(np.float64), y=y, target_type="categorical")
    sgbt = StreamingGradientBoostedTrees(
        schema=stream.get_schema(),
        random_seed=42,
        boosting_iterations=50,
    )
    preds = []
    t_eval = 0.0
    ws_start = max(0, n_init - 5000)
    buf = []
    for i, inst in enumerate(stream):
        if i < ws_start:
            continue
        if i < n_init:
            sgbt.train(inst)
        else:
            t0 = time.perf_counter()
            pr = sgbt.predict_proba(inst)
            p1 = float(pr[1]) if (pr is not None and len(pr) >= 2 and np.isfinite(pr[1])) else 0.5
            t_eval += time.perf_counter() - t0
            preds.append(np.clip(p1, 1e-6, 1.0 - 1e-6))
            buf.append(inst)
            if len(buf) >= batch_size:
                t0 = time.perf_counter()
                for b_inst in buf:
                    sgbt.train(b_inst)
                t_eval += time.perf_counter() - t0
                buf.clear()
    ye = y[n_init:].astype(np.float64)
    pe = np.asarray(preds, dtype=np.float64)
    return {
        "ll": round(float(binary_logloss(ye, pe)), 5),
        "auc": round(float(roc_auc_score(ye, pe)), 5),
        "ms_per_row": round(1000.0 * t_eval / len(ye), 4),
    }


def eval_capymoa_reg(X: np.ndarray, y: np.ndarray, n_init: int, cls_ctor, batch_size: int = 200) -> dict[str, Any]:
    stream = NumpyStream(X=X.astype(np.float64), y=y.astype(np.float64), target_type="numeric")
    learner = cls_ctor(stream.get_schema())
    preds = []
    t_eval = 0.0
    ws_start = max(0, n_init - 3000)
    buf = []
    for i, inst in enumerate(stream):
        if i < ws_start:
            continue
        if i < n_init:
            learner.train(inst)
        else:
            t0 = time.perf_counter()
            pr = learner.predict(inst)
            val = float(pr) if (pr is not None and np.isfinite(pr)) else float(np.mean(y[:n_init]))
            t_eval += time.perf_counter() - t0
            preds.append(val)
            buf.append(inst)
            if len(buf) >= batch_size:
                t0 = time.perf_counter()
                for b_inst in buf:
                    learner.train(b_inst)
                t_eval += time.perf_counter() - t0
                buf.clear()
    ye = y[n_init:]
    pe = np.asarray(preds, dtype=np.float64)
    return {
        "rmse": round(float(root_mean_squared_error(ye, pe)), 4),
        "mae": round(float(mean_absolute_error(ye, pe)), 4),
        "r2": round(float(r2_score(ye, pe)), 4),
        "ms_per_row": round(1000.0 * t_eval / len(ye), 4),
    }


def main():
    out: dict[str, Any] = {"classification": {}, "regression": {}}

    print("=== CAPYMOA SGBT CLASSIFICATION SHOWDOWN (FAIR BATCHED PREQUENTIAL) ===")
    for name in ["electricity", "bank_marketing", "insects_gradual", "covertype", "house_16H_stationary"]:
        X, y, cats = load_clf_stream(name)
        n_init = int(len(y) * 0.20)
        bs = 250
        res_sgbt = eval_capymoa_clf(X, y, n_init, batch_size=bs)

        # Also run RMA v0.3.0 on the exact same machine for direct latency parity
        es = int(0.85 * n_init)
        cf = cats if cats else "auto"
        dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
        des = lgb.Dataset(X[es:n_init], label=y[es:n_init], reference=dtr, categorical_feature=cf, free_raw_data=False)
        model = lgb.train(
            default_lgb_params(seed=42, n_jobs=4), dtr, num_boost_round=800,
            valid_sets=[des], callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        om = ResidualMemoryAdapter(model, X[:n_init], task="binary", cat_features=cats, window_size=5000, seed=42)
        om.update(X[es:n_init], y[es:n_init].astype(np.float64), t=np.arange(es, n_init, dtype=np.float64), update_meta=False)
        po = []
        t0 = time.perf_counter()
        for s in range(n_init, len(y), bs):
            e = min(s + bs, len(y))
            tb = np.arange(s, e, dtype=np.float64)
            p, d = om.predict_with_diagnostics(X[s:e], t=tb)
            po.append(p)
            om.update(X[s:e], y[s:e].astype(np.float64), t=tb, expert_preds=d["expert_preds"])
        dt_om = time.perf_counter() - t0
        ye = y[n_init:].astype(np.float64)
        pe = np.concatenate(po)
        res_om = {
            "ll": round(float(binary_logloss(ye, pe)), 5),
            "auc": round(float(roc_auc_score(ye, pe)), 5),
            "ms_per_row": round(1000.0 * dt_om / len(ye), 4),
        }
        out["classification"][name] = {"CapyMOA SGBT": res_sgbt, "RMA (Frozen)": res_om}
        print(f"  {name:22s} | SGBT={res_sgbt['ll']:.4f}/{res_sgbt['auc']:.4f} ({res_sgbt['ms_per_row']:.2f}ms) | ResidualMemoryAdapter={res_om['ll']:.4f}/{res_om['auc']:.4f} ({res_om['ms_per_row']:.2f}ms)")

    print("\n=== CAPYMOA SGBR & SOKNL REGRESSION SHOWDOWN (FAIR BATCHED PREQUENTIAL) ===")
    for name in ["bike_sharing_demand", "king_county_house_sales", "elevators_stationary"]:
        X, y, cats, bs = load_reg_stream(name)
        n_init = int(len(y) * 0.25)
        res_sgbr = eval_capymoa_reg(X, y, n_init, lambda sc: StreamingGradientBoostedRegression(schema=sc, random_seed=42), batch_size=bs)
        res_soknl = eval_capymoa_reg(X, y, n_init, lambda sc: SOKNL(schema=sc, random_seed=42, ensemble_size=30), batch_size=bs)

        es = int(0.85 * n_init)
        cf = cats if cats else "auto"
        params = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=31, verbose=-1, seed=42, num_threads=4)
        dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
        des = lgb.Dataset(X[es:n_init], label=y[es:n_init], reference=dtr, categorical_feature=cf, free_raw_data=False)
        model = lgb.train(params, dtr, num_boost_round=600, valid_sets=[des], callbacks=[lgb.early_stopping(35, verbose=False)])
        om = ResidualMemoryAdapter(model, X[:n_init], task="regression", cat_features=cats, window_size=4000, seed=42)
        om.update(X[es:n_init], y[es:n_init], t=np.arange(es, n_init, dtype=np.float64), update_meta=False)
        po = []
        t0 = time.perf_counter()
        for s in range(n_init, len(y), bs):
            e = min(s + bs, len(y))
            tb = np.arange(s, e, dtype=np.float64)
            p, d = om.predict_with_diagnostics(X[s:e], t=tb)
            po.append(p)
            om.update(X[s:e], y[s:e], t=tb, expert_preds=d["expert_preds"])
        dt_om = time.perf_counter() - t0
        ye = y[n_init:]
        pe = np.concatenate(po)
        res_om = {
            "rmse": round(float(root_mean_squared_error(ye, pe)), 4),
            "mae": round(float(mean_absolute_error(ye, pe)), 4),
            "r2": round(float(r2_score(ye, pe)), 4),
            "ms_per_row": round(1000.0 * dt_om / len(ye), 4),
        }
        out["regression"][name] = {"CapyMOA SGBR": res_sgbr, "CapyMOA SOKNL": res_soknl, "RMA-Reg (Frozen)": res_om}
        print(
            f"  {name:24s} | SGBR={res_sgbr['rmse']:.2f} ({res_sgbr['ms_per_row']:.2f}ms) | "
            f"SOKNL={res_soknl['rmse']:.2f} ({res_soknl['ms_per_row']:.2f}ms) | "
            f"ResidualMemoryAdapter={res_om['rmse']:.2f} ({res_om['ms_per_row']:.2f}ms)"
        )

    out_path = Path("results_capymoa_sgbt.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nJSON_START")
    print(json.dumps(out, indent=2))
    print("JSON_END")


if __name__ == "__main__":
    main()
