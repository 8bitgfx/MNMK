"""Multi-Dataset Real Temporal Regression Drift SOTA Benchmark for RMA v0.3.0.

Tests the Socratic hypothesis that ResidualMemoryAdapter's -50.0% RMSE win on Bike_Sharing_Demand
is a general structural advantage across diverse real-world temporal regression streams —
NOT a single-dataset fluke — while preserving zero harm on a stationary regression control.

Evaluates ONE single zero-tuning ResidualMemoryAdapter default config across 7 real datasets:
  1. bike_sharing_demand    (OpenML 42712, 17.4k hourly rows, 2011 -> 2012)
  2. uk_air_quality_pm10    (OpenML 42207, 25k chronological hourly UK sensor rows, 2017)
  3. king_county_house_sales(OpenML 42092, 21.6k sales sorted chronologically by date, $k)
  4. toulouse_bikes_live    (River Bikes, 25k chronological live dock readings, 2016)
  5. nyc_yellow_taxis       (River Taxis, 25k chronological NYC trip ETAs in minutes, 2016)
  6. online_news_popularity (OpenML 4545, 30k Mashable articles sorted oldest->newest, log1p shares)
  7. elevators_stationary   (OpenML 216, 16.6k shuffled IID rows — Zero-Drift Regression Control)

Compares against:
  - Frozen LGBM-Reg (0-retraining baseline)
  - Global Linear Recal (recency-weighted online ridge a*m0 + b)
  - Wt-Retrain (every 10b) (periodic recency-weighted full LightGBM retrain)
  - River ARF-Reg (Adaptive Random Forest w/ ADWIN, warm-started)
  - River SRP-Reg (Streaming Random Patches w/ ADWIN, warm-started)
  - River AMF-Reg (Aggregated Mondrian Forest, warm-started)
  - RMA-Reg (100% Frozen LGBM Base)

Also validates model-agnostic regression parity on Frozen CatBoostRegressor & XGBRegressor.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from river import datasets as river_datasets
from river.ensemble import SRPRegressor
from river.forest import AMFRegressor, ARFRegressor
from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from residual_memory_adapter import ResidualMemoryAdapter
from residual_memory_adapter.online import _fit_global_recal_regression

OUT_PATH = Path(__file__).resolve().parent / "results_regression_sota.json"


def _df_to_numpy(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    df = df.copy()
    cat_cols: list[int] = []
    for i, c in enumerate(df.columns):
        dt = str(df[c].dtype)
        if dt in ("category", "object", "string", "bool"):
            df[c] = df[c].astype("category").cat.codes.astype(np.float32)
            cat_cols.append(i)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
    return df.to_numpy(dtype=np.float32), cat_cols


def load_regression_dataset(name: str) -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    meta: dict[str, Any] = {"name": name}
    if name == "bike_sharing_demand":
        d = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        meta["regime"] = "Hourly urban demand growth + seasonal drift (2011->2012)"
        meta["unit"] = "bikes/hr"
        meta["batch_size"] = 168
    elif name == "uk_air_quality_pm10":
        d = fetch_openml(data_id=42207, as_frame=True, parser="liac-arff")
        df = d.data.copy()
        y_s = pd.to_numeric(d.target, errors="coerce").to_numpy(dtype=np.float64, copy=True)
        # Sort chronologically by datetime string if present, then drop raw datetime string
        if "datetime" in df.columns:
            order = np.argsort(df["datetime"].astype(str).to_numpy())
            df = df.iloc[order].drop(columns=["datetime"]).reset_index(drop=True)
            y_s = y_s[order]
        valid = np.isfinite(y_s)
        df = df.iloc[valid].iloc[:25000].reset_index(drop=True)
        y = y_s[valid][:25000]
        X, cats = _df_to_numpy(df)
        meta["regime"] = "Real hourly UK PM10 air-quality sensor drift (2017)"
        meta["unit"] = "ug/m3"
        meta["batch_size"] = 200
    elif name == "king_county_house_sales":
        d = fetch_openml(data_id=42092, as_frame=True, parser="liac-arff")
        df = d.data.copy()
        y_s = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        if "date" in df.columns:
            order = np.argsort(df["date"].astype(str).to_numpy())
            df = df.iloc[order].drop(columns=["date"]).reset_index(drop=True)
            y_s = y_s[order]
        # Scale to $k (thousands USD) for readable RMSE
        y = y_s / 1000.0
        X, cats = _df_to_numpy(df)
        meta["regime"] = "Chronological Seattle home sales price drift (2014->2015)"
        meta["unit"] = "$k USD"
        meta["batch_size"] = 200
    elif name == "toulouse_bikes_live":
        ds = river_datasets.Bikes()
        rows, ys = [], []
        station_map: dict[str, int] = {}
        desc_map: dict[str, int] = {}
        for i, (x_d, y_v) in enumerate(ds):
            if i >= 25000:
                break
            m = x_d["moment"]
            st = station_map.setdefault(str(x_d["station"]), len(station_map))
            de = desc_map.setdefault(str(x_d["description"]), len(desc_map))
            rows.append([
                m.hour + m.minute / 60.0,
                m.weekday(),
                st,
                de,
                float(x_d["clouds"]),
                float(x_d["humidity"]),
                float(x_d["pressure"]),
                float(x_d["temperature"]),
                float(x_d["wind"]),
            ])
            ys.append(float(y_v))
        X = np.asarray(rows, dtype=np.float32)
        y = np.asarray(ys, dtype=np.float64)
        cats = [2, 3]
        meta["regime"] = "Real-time Toulouse bike dock availability stream (2016)"
        meta["unit"] = "bikes"
        meta["batch_size"] = 200
    elif name == "nyc_yellow_taxis":
        ds = river_datasets.Taxis()
        rows, ys = [], []
        for x_d, y_v in ds:
            dur = float(y_v)
            if dur <= 10.0 or dur > 7200.0:
                continue  # exclude obvious GPS/meter anomalies > 2h
            dt = x_d["pickup_datetime"]
            px, py = float(x_d["pickup_longitude"]), float(x_d["pickup_latitude"])
            dx, dy = float(x_d["dropoff_longitude"]), float(x_d["dropoff_latitude"])
            dist = math.hypot(dx - px, dy - py)
            rows.append([
                dt.hour + dt.minute / 60.0,
                dt.weekday(),
                float(x_d["passenger_count"]),
                px, py, dx, dy, dist,
                1.0 if str(x_d["vendor_id"]) == "2" else 0.0,
            ])
            ys.append(dur / 60.0)  # minutes
            if len(ys) >= 25000:
                break
        X = np.asarray(rows, dtype=np.float32)
        y = np.asarray(ys, dtype=np.float64)
        cats = [8]
        meta["regime"] = "Chronological NYC taxi trip ETA drift (Jan 2016)"
        meta["unit"] = "minutes"
        meta["batch_size"] = 200
    elif name == "online_news_popularity":
        d = fetch_openml(data_id=4545, as_frame=True, parser="liac-arff")
        df = d.data.copy()
        y_raw = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        # timedelta = days between publication and acquisition -> sort DESCENDING for oldest->newest!
        if "timedelta" in df.columns:
            td = pd.to_numeric(df["timedelta"], errors="coerce").fillna(0.0).to_numpy()
            order = np.argsort(-td)
            df = df.iloc[order].reset_index(drop=True)
            y_raw = y_raw[order]
        drop_cols = [c for c in ("url", "timedelta") if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        df = df.iloc[:30000].reset_index(drop=True)
        y = np.log1p(np.maximum(y_raw[:30000], 0.0))
        X, cats = _df_to_numpy(df)
        meta["regime"] = "Chronological Mashable article virality drift (2013->2015)"
        meta["unit"] = "log1p(shares)"
        meta["batch_size"] = 250
    elif name == "elevators_stationary":
        d = fetch_openml(data_id=216, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True) * 1000.0
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
        meta["regime"] = "Zero-drift stationary regression control (18 feats)"
        meta["unit"] = "goal*1e3"
        meta["batch_size"] = 200
    else:
        raise ValueError(f"Unknown regression dataset: {name}")

    meta["n_total"] = int(len(y))
    meta["n_features"] = int(X.shape[1])
    meta["y_std"] = round(float(np.std(y)), 3)
    return X, y, cats, meta


def fit_lgb_reg(X: np.ndarray, y: np.ndarray, cats: list[int], seed: int = 42, n_jobs: int = 8):
    es = int(0.85 * len(y))
    cf = cats if cats else "auto"
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": seed,
        "num_threads": n_jobs,
    }
    dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X[es:], label=y[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    m = lgb.train(
        params, dtr, num_boost_round=600, valid_sets=[des],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    return m, es, params


def run_one_regression_stream(name: str) -> dict[str, Any]:
    X, y, cats, meta = load_regression_dataset(name)
    n = len(y)
    n_init = int(n * 0.25)
    bs = int(meta["batch_size"])
    window_size = 4000
    X_init, y_init = X[:n_init], y[:n_init]

    frozen_lgb, es, params = fit_lgb_reg(X_init, y_init, cats, seed=42)
    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_lgb.predict(val_X)
    val_t = np.arange(es, n_init, dtype=np.float64)

    om = ResidualMemoryAdapter(frozen_lgb, X_init, task="regression", cat_features=cats, window_size=window_size, seed=42)
    om.update(val_X, val_y, t=val_t, update_meta=False)

    retrain_m = frozen_lgb
    ab_g = _fit_global_recal_regression(val_m0, val_y, val_t, 500.0)
    hist_X, hist_y, hist_m0, hist_t = [val_X], [val_y], [val_m0], [val_t]

    # Warm-start streaming SOTA regression ensembles on newest min(n_init, 3000) initial rows
    fnames = [f"f{j}" for j in range(X.shape[1])]
    arf = ARFRegressor(n_models=10, seed=42)
    srp = SRPRegressor(n_models=10, seed=42)
    amf = AMFRegressor(n_estimators=10, seed=42)
    ws_start = max(0, n_init - 3000)
    for i in range(ws_start, n_init):
        xd = dict(zip(fnames, X[i].tolist()))
        yi = float(y[i])
        arf.learn_one(xd, yi)
        srp.learn_one(xd, yi)
        amf.learn_one(xd, yi)

    methods = [
        "Frozen LGBM-Reg",
        "Global Linear Recal",
        "Wt-Retrain (every 10b)",
        "River ARF-Reg",
        "River SRP-Reg",
        "River AMF-Reg",
        "RMA-Reg (Frozen)",
    ]
    preds = {k: [] for k in methods}
    times = {k: 0.0 for k in methods}
    ys_eval = []
    cf = cats if cats else "auto"

    bi = 0
    for s in range(n_init, n, bs):
        e = min(s + bs, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)
        xl = Xb.tolist()

        t0 = time.perf_counter()
        m0 = frozen_lgb.predict(Xb)
        times["Frozen LGBM-Reg"] += time.perf_counter() - t0
        preds["Frozen LGBM-Reg"].append(m0)

        preds["Global Linear Recal"].append(ab_g[0] * m0 + ab_g[1])

        t0 = time.perf_counter()
        preds["Wt-Retrain (every 10b)"].append(retrain_m.predict(Xb))
        times["Wt-Retrain (every 10b)"] += time.perf_counter() - t0

        for mname, rmod in [("River ARF-Reg", arf), ("River SRP-Reg", srp), ("River AMF-Reg", amf)]:
            t0 = time.perf_counter()
            pr = [float(rmod.predict_one(dict(zip(fnames, r)))) for r in xl]
            times[mname] += time.perf_counter() - t0
            preds[mname].append(np.asarray(pr, dtype=np.float64))

        t0 = time.perf_counter()
        p_om, d_om = om.predict_with_diagnostics(Xb, t=tb)
        times["RMA-Reg (Frozen)"] += time.perf_counter() - t0
        preds["RMA-Reg (Frozen)"].append(p_om)

        ys_eval.append(yb)

        # --- Update ---
        hist_X.append(Xb); hist_y.append(yb); hist_m0.append(m0); hist_t.append(tb)
        ay = np.concatenate(hist_y)
        if len(ay) > window_size:
            aX = np.vstack(hist_X)[-window_size:]
            ay = ay[-window_size:]
            am0 = np.concatenate(hist_m0)[-window_size:]
            at = np.concatenate(hist_t)[-window_size:]
            hist_X, hist_y, hist_m0, hist_t = [aX], [ay], [am0], [at]
        else:
            aX = np.vstack(hist_X); am0 = np.concatenate(hist_m0); at = np.concatenate(hist_t)

        t0 = time.perf_counter()
        ab_g = _fit_global_recal_regression(am0, ay, at, 500.0)
        times["Global Linear Recal"] += time.perf_counter() - t0

        for mname, rmod in [("River ARF-Reg", arf), ("River SRP-Reg", srp), ("River AMF-Reg", amf)]:
            t0 = time.perf_counter()
            for r, yi in zip(xl, yb):
                rmod.learn_one(dict(zip(fnames, r)), float(yi))
            times[mname] += time.perf_counter() - t0

        t0 = time.perf_counter()
        om.update(Xb, yb, t=tb, expert_preds=d_om["expert_preds"])
        times["RMA-Reg (Frozen)"] += time.perf_counter() - t0

        if (bi + 1) % 10 == 0 and len(ay) >= 400:
            t0 = time.perf_counter()
            w_rec = np.exp(-(math.log(2.0) / 1000.0) * np.maximum(at[-1] - at, 0.0))
            w_rec /= np.mean(w_rec)
            cut = int(0.85 * len(ay))
            dtr_r = lgb.Dataset(aX[:cut], label=ay[:cut], weight=w_rec[:cut], categorical_feature=cf, free_raw_data=False)
            des_r = lgb.Dataset(aX[cut:], label=ay[cut:], weight=w_rec[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
            retrain_m = lgb.train(
                {**params, "seed": 42 + bi}, dtr_r, num_boost_round=400,
                valid_sets=[des_r], callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            times["Wt-Retrain (every 10b)"] += time.perf_counter() - t0
        bi += 1

    ye = np.concatenate(ys_eval)
    res: dict[str, Any] = {"meta": {**meta, "n_eval": int(len(ye))}, "methods": {}}
    print(f"\n=== [REGRESSION SUITE] {name} (n_eval={len(ye)}, d={X.shape[1]}, unit={meta['unit']}) ===")
    for mname in methods:
        p = np.nan_to_num(np.concatenate(preds[mname]), nan=float(np.mean(ye)))
        rmse = float(root_mean_squared_error(ye, p))
        mae = float(mean_absolute_error(ye, p))
        r2 = float(r2_score(ye, p))
        ms = 1000.0 * times[mname] / len(ye)
        res["methods"][mname] = {
            "rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4), "ms_per_row": round(ms, 4)
        }
        print(f"  {mname:26s} | RMSE={rmse:8.3f} | MAE={mae:8.3f} | R2={r2:+.4f} | {ms:.3f} ms/row")
    res["end_weights"] = om.report_weights()
    print("  End weights:", {k: v for k, v in res["end_weights"].items() if v >= 0.01})
    return res


def run_model_agnostic_regression() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ["bike_sharing_demand", "toulouse_bikes_live", "elevators_stationary"]:
        X, y, cats, meta = load_regression_dataset(name)
        n = len(y); n_init = int(n * 0.25); bs = int(meta["batch_size"])
        X_init, y_init = X[:n_init], y[:n_init]
        es = int(0.85 * n_init)
        val_X, val_y = X_init[es:], y_init[es:]
        val_t = np.arange(es, n_init, dtype=np.float64)

        lgb_m, _, _ = fit_lgb_reg(X_init, y_init, cats, seed=42)

        Xdf_tr = pd.DataFrame(X_init[:es])
        Xdf_es = pd.DataFrame(X_init[es:])
        for c in cats:
            Xdf_tr[c] = Xdf_tr[c].astype(int)
            Xdf_es[c] = Xdf_es[c].astype(int)
        cb_m = CatBoostRegressor(
            iterations=600, depth=6, learning_rate=0.05, random_seed=42,
            verbose=False, allow_writing_files=False, thread_count=8,
        )
        cb_m.fit(Xdf_tr if cats else X_init[:es], y_init[:es], cat_features=cats or None,
                 eval_set=(Xdf_es if cats else X_init[es:], y_init[es:]), early_stopping_rounds=35)

        xgb_m = xgb.XGBRegressor(
            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, random_state=42, n_jobs=8,
            eval_metric="rmse", early_stopping_rounds=35,
        )
        xgb_m.fit(X_init[:es], y_init[:es], eval_set=[(X_init[es:], y_init[es:])], verbose=False)

        out[name] = {}
        print(f"\n=== [REGRESSION MODEL-AGNOSTIC] {name} ===")
        for bname, model in [("LightGBM", lgb_m), ("CatBoost", cb_m), ("XGBoost", xgb_m)]:
            om = ResidualMemoryAdapter(model, X_init, task="regression", cat_features=cats, window_size=4000, seed=42)
            om.update(val_X, val_y, t=val_t, update_meta=False)
            p_f, p_o, ys = [], [], []
            t0 = time.perf_counter()
            for s in range(n_init, n, bs):
                e = min(s + bs, n)
                Xb, yb = X[s:e], y[s:e]; tb = np.arange(s, e, dtype=np.float64)
                p, d = om.predict_with_diagnostics(Xb, t=tb)
                p_f.append(d["base_pred"]); p_o.append(p); ys.append(yb)
                om.update(Xb, yb, t=tb, expert_preds=d["expert_preds"])
            dt = time.perf_counter() - t0
            ye = np.concatenate(ys)
            rf = float(root_mean_squared_error(ye, np.concatenate(p_f)))
            ro = float(root_mean_squared_error(ye, np.concatenate(p_o)))
            ms = 1000.0 * dt / len(ye)
            out[name][bname] = {
                "frozen_rmse": round(rf, 4), "rma_rmse": round(ro, 4),
                "pct_change": round(100.0 * (ro - rf) / rf, 2), "ms_per_row": round(ms, 4),
            }
            print(f"  {bname:10s} | Frozen={rf:8.3f} -> ResidualMemoryAdapter={ro:8.3f} ({100*(ro-rf)/rf:+.1f}%) | {ms:.3f} ms/row")
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Multi-dataset real temporal regression drift benchmark")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Subset of datasets to run (default: all 7)",
    )
    parser.add_argument(
        "--skip-model-agnostic",
        action="store_true",
        help="Skip CatBoost/XGBoost regression parity section",
    )
    parser.add_argument(
        "--only-model-agnostic",
        action="store_true",
        help="Run only CatBoost/XGBoost regression parity section",
    )
    args = parser.parse_args()

    results: dict[str, Any] = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    results.setdefault("streams", {})

    datasets_order = args.datasets or [
        "bike_sharing_demand",
        "uk_air_quality_pm10",
        "king_county_house_sales",
        "toulouse_bikes_live",
        "nyc_yellow_taxis",
        "online_news_popularity",
        "elevators_stationary",
    ]
    if not args.only_model_agnostic:
        for name in datasets_order:
            results["streams"][name] = run_one_regression_stream(name)
            OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not args.skip_model_agnostic:
        results["model_agnostic_regression"] = run_model_agnostic_regression()
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved complete regression drift suite to {OUT_PATH}")


if __name__ == "__main__":
    main()
