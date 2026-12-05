"""Real Financial Markets & Money Streaming Benchmark (Suite F — Zero Look-Ahead Leakage).

Evaluates OnlineMNMK (100% Frozen, ZERO tuning) vs. institutional & streaming SOTA across
6 REAL chronological financial market benchmarks spanning Equities, Crypto, and US Credit:

  Regression (3 real streams):
    1. us_equities_vol_panel     — 16 US equities/ETFs 5d realized vol (Yahoo Finance, 5d lag)
    2. crypto_hourly_vol         — BTC/ETH/SOL/BNB hourly 24h realized vol + order flow (Binance, 24h lag)
    3. fred_credit_spread_macro  — US High-Yield Corporate Credit Spread 5d OAS (FRED, 5d lag)

  Binary Classification (3 real streams):
    4. equity_tail_risk_alert       — 5d drawdown <= -3.5% or vol >= 30% alert (Yahoo Finance, 5d lag)
    5. crypto_extreme_move_alert    — 24h liquidation/extreme-move risk alert (Binance, 24h lag)
    6. equity_cross_sectional_alpha — Low-SNR Stress Test: 5d stock outperformance vs SPY (Yahoo, 5d lag)

STRICT PHYSICAL SETTLEMENT DELAY INVARIANT:
  Every forward target is enqueued upon prediction and NEVER revealed to ANY method
  (`Global Recal`, `LGBM.refit`, `Wt-Retrain`, `River ARF/SRP/AMF`, `OnlineMNMK`)
  until its real physical settlement horizon (5 trading days or 24 hours) has elapsed!
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from river.ensemble import SRPClassifier, SRPRegressor
from river.forest import AMFClassifier, AMFRegressor, ARFClassifier, ARFRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score

from mnmk import OnlineMNMK, binary_logloss, sigmoid
from tree_kernel_newton.online import (
    _fit_global_recal_binary,
    _fit_global_recal_regression,
)

from real_market_data import load_real_finance_dataset

OUT_PATH = Path(__file__).resolve().parent / "results_finance_sota.json"


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def qlike_from_log_vol(y_log_vol: np.ndarray, pred_log_vol: np.ndarray) -> float:
    """Patton (2011) QLIKE volatility loss on variance = exp(2 * log_vol)."""
    diff = np.clip(2.0 * (y_log_vol - pred_log_vol), -8.0, 8.0)
    return float(np.mean(np.exp(diff) - diff - 1.0))


def fit_lgb_reg(X: np.ndarray, y: np.ndarray, cats: list[int], seed: int = 42):
    es = int(0.85 * len(y))
    cf = cats if cats else "auto"
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 25,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": seed,
        "num_threads": 8,
    }
    dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X[es:], label=y[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    m = lgb.train(
        params, dtr, num_boost_round=600, valid_sets=[des],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    return m, es, params


def fit_lgb_bin(X: np.ndarray, y: np.ndarray, cats: list[int], seed: int = 42):
    es = int(0.85 * len(y))
    cf = cats if cats else "auto"
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 25,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": seed,
        "num_threads": 8,
    }
    dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X[es:], label=y[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    m = lgb.train(
        params, dtr, num_boost_round=600, valid_sets=[des],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    return m, es, params


def run_finance_regression(name: str) -> dict[str, Any]:
    X, y, cats, meta = load_real_finance_dataset(name)
    dates = meta.pop("dates")
    n = len(y)
    n_init = int(n * 0.25)
    bs = int(meta["batch_size"])
    lag = int(meta["settlement_lag_rows"])
    window_size = 5000

    # Strictly respect settlement lag even at the train/test boundary:
    # Base model only sees rows whose targets settled before n_init!
    n_train_end = max(200, n_init - lag)
    X_init, y_init = X[:n_train_end], y[:n_train_end]
    frozen_lgb, es, params = fit_lgb_reg(X_init, y_init, cats, seed=42)

    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_lgb.predict(val_X)
    val_t = np.arange(es, n_train_end, dtype=np.float64)

    om = OnlineMNMK(frozen_lgb, X_init, task="regression", cat_features=cats, window_size=window_size, seed=42)
    om.update(val_X, val_y, t=val_t, update_meta=False)

    retrain_m = frozen_lgb
    ab_g = _fit_global_recal_regression(val_m0, val_y, val_t, 500.0)
    hist_X, hist_y, hist_m0, hist_t = [val_X], [val_y], [val_m0], [val_t]

    fnames = [f"f{j}" for j in range(X.shape[1])]
    arf = ARFRegressor(n_models=10, seed=42)
    srp = SRPRegressor(n_models=10, seed=42)
    amf = AMFRegressor(n_estimators=10, seed=42)
    ws_start = max(0, n_train_end - 3000)
    for i in range(ws_start, n_train_end):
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
        "OnlineMNMK-Reg (Frozen)",
    ]
    preds = {k: [] for k in methods}
    times = {k: 0.0 for k in methods}
    ys_eval = []
    dates_eval = []
    cf = cats if cats else "auto"

    # FIFO physical settlement queue
    pending: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[float]]]] = deque()
    settled_batches = 0

    for s in range(n_init, n, bs):
        e = min(s + bs, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)
        xl = Xb.tolist()

        # 1. Reveal ONLY labels whose physical horizon has actually settled by time s!
        while pending and pending[0][0] <= s:
            _, pX, py, pt, pm0, pexp, pxl = pending.popleft()
            hist_X.append(pX); hist_y.append(py); hist_m0.append(pm0); hist_t.append(pt)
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
                for r, yi in zip(pxl, py):
                    rmod.learn_one(dict(zip(fnames, r)), float(yi))
                times[mname] += time.perf_counter() - t0

            t0 = time.perf_counter()
            om.update(pX, py, t=pt, expert_preds=pexp)
            times["OnlineMNMK-Reg (Frozen)"] += time.perf_counter() - t0

            settled_batches += 1
            if settled_batches % 10 == 0 and len(ay) >= 350:
                t0 = time.perf_counter()
                w_rec = np.exp(-(math.log(2.0) / 1000.0) * np.maximum(at[-1] - at, 0.0))
                w_rec /= np.mean(w_rec)
                cut = int(0.85 * len(ay))
                dtr_r = lgb.Dataset(aX[:cut], label=ay[:cut], weight=w_rec[:cut], categorical_feature=cf, free_raw_data=False)
                des_r = lgb.Dataset(aX[cut:], label=ay[cut:], weight=w_rec[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
                retrain_m = lgb.train(
                    {**params, "seed": 42 + settled_batches}, dtr_r, num_boost_round=400,
                    valid_sets=[des_r], callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                times["Wt-Retrain (every 10b)"] += time.perf_counter() - t0

        # 2. Strictly prequential prediction on X[s:e]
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
        times["OnlineMNMK-Reg (Frozen)"] += time.perf_counter() - t0
        preds["OnlineMNMK-Reg (Frozen)"].append(p_om)

        ys_eval.append(yb)
        dates_eval.append(dates[s:e])
        pending.append((e + lag, Xb, yb, tb, m0, d_om["expert_preds"], xl))

    ye = np.concatenate(ys_eval)
    de = np.concatenate(dates_eval)
    n_eval = len(ye)
    var_y = float(np.var(ye))
    is_log_vol = "vol" in name

    out_m: dict[str, Any] = {}
    for k in methods:
        pr = np.concatenate(preds[k])
        rmse = float(np.sqrt(np.mean((ye - pr) ** 2)))
        mae = float(np.mean(np.abs(ye - pr)))
        r2 = float(1.0 - np.mean((ye - pr) ** 2) / max(var_y, 1e-12))
        rec = {
            "rmse": round(rmse, 5),
            "mae": round(mae, 5),
            "r2": round(r2, 4),
            "ms_per_row": round(1000.0 * times[k] / n_eval, 4),
        }
        if is_log_vol:
            rec["qlike"] = round(qlike_from_log_vol(ye, pr), 5)
        out_m[k] = rec

    # Yearly/chronological slice breakdown for timeline plots
    years = np.array([d[:4] for d in de])
    timeline = []
    p_frz = np.concatenate(preds["Frozen LGBM-Reg"])
    p_glb = np.concatenate(preds["Global Linear Recal"])
    p_srp = np.concatenate(preds["River SRP-Reg"])
    p_om_all = np.concatenate(preds["OnlineMNMK-Reg (Frozen)"])
    for yr in sorted(set(years.tolist())):
        msk = years == yr
        if int(np.sum(msk)) < 50:
            continue
        timeline.append({
            "period": yr,
            "n": int(np.sum(msk)),
            "frozen_rmse": round(float(np.sqrt(np.mean((ye[msk] - p_frz[msk]) ** 2))), 5),
            "global_rmse": round(float(np.sqrt(np.mean((ye[msk] - p_glb[msk]) ** 2))), 5),
            "srp_rmse": round(float(np.sqrt(np.mean((ye[msk] - p_srp[msk]) ** 2))), 5),
            "mnmk_rmse": round(float(np.sqrt(np.mean((ye[msk] - p_om_all[msk]) ** 2))), 5),
        })

    return {
        "meta": {**meta, "n_init": n_init, "n_eval": n_eval, "eval_span": f"{de[0]} -> {de[-1]}"},
        "methods": out_m,
        "timeline": timeline,
    }


def run_finance_binary(name: str) -> dict[str, Any]:
    X, y, cats, meta = load_real_finance_dataset(name)
    dates = meta.pop("dates")
    n = len(y)
    n_init = int(n * 0.25)
    bs = int(meta["batch_size"])
    lag = int(meta["settlement_lag_rows"])
    window_size = 5000

    n_train_end = max(200, n_init - lag)
    X_init, y_init = X[:n_train_end], y[:n_train_end]
    frozen_lgb, es, params = fit_lgb_bin(X_init, y_init, cats, seed=42)

    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_lgb.predict(val_X, raw_score=True)
    val_t = np.arange(es, n_train_end, dtype=np.float64)

    om = OnlineMNMK(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=window_size, seed=42)
    om.update(val_X, val_y, t=val_t, update_meta=False)

    refit_m = frozen_lgb
    retrain_m = frozen_lgb
    ab_g = np.array([1.0, 0.0], dtype=np.float64)
    ab_ret = np.array([1.0, 0.0], dtype=np.float64)
    hist_X, hist_y, hist_m0, hist_mret, hist_t = [val_X], [val_y], [val_m0], [val_m0], [val_t]

    fnames = [f"f{j}" for j in range(X.shape[1])]
    arf = ARFClassifier(n_models=10, seed=42)
    srp = SRPClassifier(n_models=10, seed=42)
    amf = AMFClassifier(n_estimators=10, seed=42)
    ws_start = max(0, n_train_end - 3000)
    for i in range(ws_start, n_train_end):
        xd = dict(zip(fnames, X[i].tolist()))
        yi = int(y[i])
        arf.learn_one(xd, yi)
        srp.learn_one(xd, yi)
        amf.learn_one(xd, yi)

    methods = [
        "Frozen LGBM",
        "Online Global Recal",
        "LGBM.refit (every b)",
        "Wt-Retrain (every 10b)",
        "River ARFClassifier",
        "River SRPClassifier",
        "River AMFClassifier",
        "OnlineMNMK (Frozen)",
    ]
    preds = {k: [] for k in methods}
    times = {k: 0.0 for k in methods}
    ys_eval = []
    dates_eval = []
    cf = cats if cats else "auto"

    pending: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[float]]]] = deque()
    settled_batches = 0

    for s in range(n_init, n, bs):
        e = min(s + bs, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)
        xl = Xb.tolist()

        # 1. Reveal ONLY physically settled batches
        while pending and pending[0][0] <= s:
            _, pX, py, pt, pm0, pmret, pexp, pxl = pending.popleft()
            hist_X.append(pX); hist_y.append(py); hist_m0.append(pm0); hist_mret.append(pmret); hist_t.append(pt)
            ay = np.concatenate(hist_y)
            if len(ay) > window_size:
                aX = np.vstack(hist_X)[-window_size:]
                ay = ay[-window_size:]
                am0 = np.concatenate(hist_m0)[-window_size:]
                amret = np.concatenate(hist_mret)[-window_size:]
                at = np.concatenate(hist_t)[-window_size:]
                hist_X, hist_y, hist_m0, hist_mret, hist_t = [aX], [ay], [am0], [amret], [at]
            else:
                aX = np.vstack(hist_X); am0 = np.concatenate(hist_m0); amret = np.concatenate(hist_mret); at = np.concatenate(hist_t)

            t0 = time.perf_counter()
            ab_g = _fit_global_recal_binary(am0, ay, at, half_life=500.0, init_ab=ab_g)
            times["Online Global Recal"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            if len(ay) >= 250:
                try:
                    refit_m = refit_m.refit(pX, py, decay_rate=0.85)
                except Exception:
                    pass
            times["LGBM.refit (every b)"] += time.perf_counter() - t0

            for mname, rmod in [("River ARFClassifier", arf), ("River SRPClassifier", srp), ("River AMFClassifier", amf)]:
                t0 = time.perf_counter()
                for r, yi in zip(pxl, py):
                    rmod.learn_one(dict(zip(fnames, r)), int(yi))
                times[mname] += time.perf_counter() - t0

            t0 = time.perf_counter()
            om.update(pX, py, t=pt, expert_preds=pexp)
            times["OnlineMNMK (Frozen)"] += time.perf_counter() - t0

            settled_batches += 1
            if settled_batches % 10 == 0 and len(ay) >= 350:
                t0 = time.perf_counter()
                w_rec = np.exp(-(math.log(2.0) / 1000.0) * np.maximum(at[-1] - at, 0.0))
                w_rec /= np.mean(w_rec)
                cut = int(0.85 * len(ay))
                dtr_r = lgb.Dataset(aX[:cut], label=ay[:cut], weight=w_rec[:cut], categorical_feature=cf, free_raw_data=False)
                des_r = lgb.Dataset(aX[cut:], label=ay[cut:], weight=w_rec[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
                retrain_m = lgb.train(
                    {**params, "seed": 42 + settled_batches}, dtr_r, num_boost_round=400,
                    valid_sets=[des_r], callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                ab_ret = np.array([1.0, 0.0], dtype=np.float64)
                times["Wt-Retrain (every 10b)"] += time.perf_counter() - t0
            else:
                ab_ret = _fit_global_recal_binary(amret, ay, at, half_life=500.0, init_ab=ab_ret)

        # 2. Strictly prequential prediction
        t0 = time.perf_counter()
        m0 = frozen_lgb.predict(Xb, raw_score=True)
        times["Frozen LGBM"] += time.perf_counter() - t0
        preds["Frozen LGBM"].append(sigmoid(m0))

        preds["Online Global Recal"].append(sigmoid(ab_g[0] * m0 + ab_g[1]))

        t0 = time.perf_counter()
        preds["LGBM.refit (every b)"].append(sigmoid(refit_m.predict(Xb, raw_score=True)))
        times["LGBM.refit (every b)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        m_ret = retrain_m.predict(Xb, raw_score=True)
        preds["Wt-Retrain (every 10b)"].append(sigmoid(ab_ret[0] * m_ret + ab_ret[1]))
        times["Wt-Retrain (every 10b)"] += time.perf_counter() - t0

        for mname, rmod in [("River ARFClassifier", arf), ("River SRPClassifier", srp), ("River AMFClassifier", amf)]:
            t0 = time.perf_counter()
            pb = np.array([rmod.predict_proba_one(dict(zip(fnames, r))).get(1, 0.5) for r in xl], dtype=np.float64)
            times[mname] += time.perf_counter() - t0
            preds[mname].append(np.clip(pb, 1e-6, 1.0 - 1e-6))

        t0 = time.perf_counter()
        p_om, d_om = om.predict_with_diagnostics(Xb, t=tb)
        times["OnlineMNMK (Frozen)"] += time.perf_counter() - t0
        preds["OnlineMNMK (Frozen)"].append(p_om)

        ys_eval.append(yb)
        dates_eval.append(dates[s:e])
        pending.append((e + lag, Xb, yb, tb, m0, m_ret, d_om["expert_preds"], xl))

    ye = np.concatenate(ys_eval)
    de = np.concatenate(dates_eval)
    n_eval = len(ye)

    out_m: dict[str, Any] = {}
    for k in methods:
        pr = np.clip(np.concatenate(preds[k]), 1e-6, 1.0 - 1e-6)
        out_m[k] = {
            "ll": round(float(binary_logloss(ye, pr)), 5),
            "brier": round(float(brier_score_loss(ye, pr)), 5),
            "auc": round(float(roc_auc_score(ye, pr)), 5),
            "ece": round(expected_calibration_error(ye, pr), 5),
            "ms_per_row": round(1000.0 * times[k] / n_eval, 4),
        }

    years = np.array([d[:4] for d in de])
    timeline = []
    p_frz = np.clip(np.concatenate(preds["Frozen LGBM"]), 1e-6, 1.0 - 1e-6)
    p_ref = np.clip(np.concatenate(preds["LGBM.refit (every b)"]), 1e-6, 1.0 - 1e-6)
    p_srp = np.clip(np.concatenate(preds["River SRPClassifier"]), 1e-6, 1.0 - 1e-6)
    p_om_all = np.clip(np.concatenate(preds["OnlineMNMK (Frozen)"]), 1e-6, 1.0 - 1e-6)
    for yr in sorted(set(years.tolist())):
        msk = years == yr
        if int(np.sum(msk)) < 50 or len(np.unique(ye[msk])) < 2:
            continue
        timeline.append({
            "period": yr,
            "n": int(np.sum(msk)),
            "pos_rate": round(float(np.mean(ye[msk])), 3),
            "frozen_ll": round(float(binary_logloss(ye[msk], p_frz[msk])), 5),
            "refit_ll": round(float(binary_logloss(ye[msk], p_ref[msk])), 5),
            "srp_ll": round(float(binary_logloss(ye[msk], p_srp[msk])), 5),
            "mnmk_ll": round(float(binary_logloss(ye[msk], p_om_all[msk])), 5),
        })

    return {
        "meta": {**meta, "n_init": n_init, "n_eval": n_eval, "eval_span": f"{de[0]} -> {de[-1]}"},
        "methods": out_m,
        "timeline": timeline,
    }


def run_model_agnostic_finance() -> dict[str, Any]:
    """Prove LightGBM, CatBoost, and XGBoost parity on flagship real US Equities vol & tail-risk."""
    out: dict[str, Any] = {}
    for name in ["us_equities_vol_panel", "equity_tail_risk_alert"]:
        X, y, cats, meta = load_real_finance_dataset(name)
        meta.pop("dates")
        task = meta["task"]
        n = len(y)
        n_init = int(n * 0.25)
        bs = int(meta["batch_size"])
        lag = int(meta["settlement_lag_rows"])
        n_train_end = max(200, n_init - lag)
        X_init, y_init = X[:n_train_end], y[:n_train_end]
        es = int(0.85 * n_train_end)
        val_X, val_y = X_init[es:], y_init[es:]
        val_t = np.arange(es, n_train_end, dtype=np.float64)

        if task == "regression":
            lgb_m, _, _ = fit_lgb_reg(X_init, y_init, cats, seed=42)
            cb_m = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, random_seed=42, thread_count=8, verbose=False, allow_writing_files=False)
            cb_m.fit(X_init[:es], y_init[:es], eval_set=(val_X, val_y), early_stopping_rounds=35, verbose=False)
            xgb_m = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.85, early_stopping_rounds=35, random_state=42, n_jobs=8, tree_method="hist")
            xgb_m.fit(X_init[:es], y_init[:es], eval_set=[(val_X, val_y)], verbose=False)
            bases = [("LightGBM", lgb_m, cats), ("CatBoost", cb_m, []), ("XGBoost", xgb_m, [])]
        else:
            lgb_m, _, _ = fit_lgb_bin(X_init, y_init, cats, seed=42)
            cb_m = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, random_seed=42, thread_count=8, verbose=False, allow_writing_files=False)
            cb_m.fit(X_init[:es], y_init[:es], eval_set=(val_X, val_y), early_stopping_rounds=35, verbose=False)
            xgb_m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", early_stopping_rounds=35, random_state=42, n_jobs=8, tree_method="hist")
            xgb_m.fit(X_init[:es], y_init[:es], eval_set=[(val_X, val_y)], verbose=False)
            bases = [("LightGBM", lgb_m, cats), ("CatBoost", cb_m, []), ("XGBoost", xgb_m, [])]

        ds_res: dict[str, Any] = {}
        for bname, model, bcats in bases:
            om = OnlineMNMK(model, X_init, task=task, cat_features=bcats, window_size=5000, seed=42)
            om.update(val_X, val_y, t=val_t, update_meta=False)
            p_frz, p_om, ys = [], [], []
            pending: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()
            t_tot = 0.0
            for s in range(n_init, n, bs):
                e = min(s + bs, n)
                Xb, yb = X[s:e], y[s:e]
                tb = np.arange(s, e, dtype=np.float64)
                while pending and pending[0][0] <= s:
                    _, pX, py, pt, pexp = pending.popleft()
                    t0 = time.perf_counter()
                    om.update(pX, py, t=pt, expert_preds=pexp)
                    t_tot += time.perf_counter() - t0
                t0 = time.perf_counter()
                pred, diag = om.predict_with_diagnostics(Xb, t=tb)
                t_tot += time.perf_counter() - t0
                p_om.append(pred)
                p_frz.append(diag["base_pred"])
                ys.append(yb)
                pending.append((e + lag, Xb, yb, tb, diag["expert_preds"]))
            ye = np.concatenate(ys)
            pf = np.concatenate(p_frz)
            po = np.concatenate(p_om)
            if task == "regression":
                rf = float(np.sqrt(np.mean((ye - pf) ** 2)))
                ro = float(np.sqrt(np.mean((ye - po) ** 2)))
                ds_res[bname] = {
                    "frozen_rmse": round(rf, 5),
                    "online_mnmk_rmse": round(ro, 5),
                    "pct_change": round(100.0 * (ro - rf) / rf, 2),
                    "ms_per_row": round(1000.0 * t_tot / len(ye), 4),
                }
            else:
                lf = float(binary_logloss(ye, np.clip(pf, 1e-6, 1.0 - 1e-6)))
                lo = float(binary_logloss(ye, np.clip(po, 1e-6, 1.0 - 1e-6)))
                ds_res[bname] = {
                    "frozen_ll": round(lf, 5),
                    "online_mnmk_ll": round(lo, 5),
                    "pct_change": round(100.0 * (lo - lf) / lf, 2),
                    "ms_per_row": round(1000.0 * t_tot / len(ye), 4),
                }
        out[name] = ds_res
    return out


def evaluate_safety_envelope_all(results: dict[str, Any]) -> None:
    """Evaluate DelayedSafetyEnvelope(OnlineMNMK) on all 7 real financial markets."""
    from mnmk import DelayedSafetyEnvelope

    for nm, entry in results.get("regression_markets", {}).items():
        X, y, cats, meta = load_real_finance_dataset(nm)
        n = len(y)
        n_init = int(n * 0.25)
        lag = int(meta["settlement_lag_rows"])
        bs = int(meta["batch_size"])
        n_train_end = max(200, n_init - lag)
        frozen_lgb, es, _ = fit_lgb_reg(X[:n_train_end], y[:n_train_end], cats, seed=42)
        om = OnlineMNMK(frozen_lgb, X[:n_train_end], task="regression", cat_features=cats, window_size=5000, seed=42)
        om.update(X[es:n_train_end], y[es:n_train_end], t=np.arange(es, n_train_end, dtype=np.float64), update_meta=False)
        env = DelayedSafetyEnvelope(om, eta=0.05, fixed_share_rate=1e-4)

        pending: deque = deque()
        preds, t_tot = [], 0.0
        for s in range(n_init, n, bs):
            e = min(s + bs, n)
            while pending and pending[0][0] <= s:
                _, tkt, py = pending.popleft()
                t0 = time.perf_counter()
                env.observe_batch(tkt, py)
                t_tot += time.perf_counter() - t0
            Xb, yb = X[s:e], y[s:e]
            tb = np.arange(s, e, dtype=np.float64)
            t0 = time.perf_counter()
            p, tkt = env.predict_batch(Xb, t=tb)
            t_tot += time.perf_counter() - t0
            preds.append(p)
            pending.append((e + lag, tkt, yb))

        ye = y[n_init:].astype(np.float64)
        pe = np.concatenate(preds).astype(np.float64)
        ss_res = float(np.sum((ye - pe) ** 2))
        ss_tot = float(np.sum((ye - np.mean(ye)) ** 2))
        rec = {
            "rmse": round(float(np.sqrt(np.mean((ye - pe) ** 2))), 5),
            "mae": round(float(np.mean(np.abs(ye - pe))), 5),
            "r2": round(float(1.0 - ss_res / max(ss_tot, 1e-12)), 4),
            "ms_per_row": round(1000.0 * t_tot / len(ye), 4),
            "final_w_adaptive": round(float(env.adaptive_weight), 4),
        }
        if "log(" in meta.get("unit", ""):
            rec["qlike"] = round(qlike_from_log_vol(ye, pe), 5)
        entry["methods"]["OnlineMNMK-Reg + SafetyEnv"] = rec
        print(f"  [SafetyEnv REG] {nm:28s} -> rmse={rec['rmse']:.5f} (w={rec['final_w_adaptive']:.2f})")

    for nm, entry in results.get("binary_markets", {}).items():
        X, y, cats, meta = load_real_finance_dataset(nm)
        n = len(y)
        n_init = int(n * 0.25)
        lag = int(meta["settlement_lag_rows"])
        bs = int(meta["batch_size"])
        n_train_end = max(200, n_init - lag)
        frozen_lgb, es, _ = fit_lgb_bin(X[:n_train_end], y[:n_train_end], cats, seed=42)
        om = OnlineMNMK(frozen_lgb, X[:n_train_end], task="binary", cat_features=cats, window_size=5000, seed=42)
        om.update(X[es:n_train_end], y[es:n_train_end], t=np.arange(es, n_train_end, dtype=np.float64), update_meta=False)
        env = DelayedSafetyEnvelope(om, eta=0.05, fixed_share_rate=1e-4)

        pending: deque = deque()
        preds, t_tot = [], 0.0
        for s in range(n_init, n, bs):
            e = min(s + bs, n)
            while pending and pending[0][0] <= s:
                _, tkt, py = pending.popleft()
                t0 = time.perf_counter()
                env.observe_batch(tkt, py)
                t_tot += time.perf_counter() - t0
            Xb, yb = X[s:e], y[s:e]
            tb = np.arange(s, e, dtype=np.float64)
            t0 = time.perf_counter()
            p, tkt = env.predict_batch(Xb, t=tb)
            t_tot += time.perf_counter() - t0
            preds.append(p)
            pending.append((e + lag, tkt, yb))

        ye = y[n_init:].astype(np.float64)
        pe = np.clip(np.concatenate(preds), 1e-6, 1.0 - 1e-6)
        rec = {
            "ll": round(float(binary_logloss(ye, pe)), 5),
            "brier": round(float(brier_score_loss(ye, pe)), 5),
            "auc": round(float(roc_auc_score(ye, pe)), 5),
            "ece": round(expected_calibration_error(ye, pe), 5),
            "ms_per_row": round(1000.0 * t_tot / len(ye), 4),
            "final_w_adaptive": round(float(env.adaptive_weight), 4),
        }
        entry["methods"]["OnlineMNMK + SafetyEnv"] = rec
        print(f"  [SafetyEnv BIN] {nm:28s} -> ll={rec['ll']:.5f}, auc={rec['auc']:.4f}, ece={rec['ece']:.4f} (w={rec['final_w_adaptive']:.2f})")


def main():
    resume = "--resume" in sys.argv
    add_env_only = "--add-envelope" in sys.argv
    if (resume or add_env_only) and OUT_PATH.exists():
        results: dict[str, Any] = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        results.setdefault("regression_markets", {})
        results.setdefault("binary_markets", {})
        results.setdefault("model_agnostic_finance", {})
    else:
        results = {
            "regression_markets": {},
            "binary_markets": {},
            "model_agnostic_finance": {},
        }

    if add_env_only:
        evaluate_safety_envelope_all(results)
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nUpdated {OUT_PATH} with DelayedSafetyEnvelope metrics")
        return

    print("=" * 108)
    print("SUITE F (PART 1): REAL FINANCIAL MARKETS REGRESSION (ZERO LOOK-AHEAD PHYSICAL SETTLEMENT LAG)")
    print("=" * 108)
    for nm in ["us_equities_vol_panel", "macro_credit_bonds_vol", "crypto_hourly_vol", "fred_credit_spread_macro"]:
        if resume and nm in results["regression_markets"]:
            print(f"{nm:28s} [RESUMED from {OUT_PATH.name}]")
            continue
        res = run_finance_regression(nm)
        results["regression_markets"][nm] = res
        m = res["methods"]
        frz = m["Frozen LGBM-Reg"]["rmse"]
        om_r = m["OnlineMNMK-Reg (Frozen)"]["rmse"]
        pct = 100.0 * (om_r - frz) / frz
        print(
            f"{nm:28s} [{res['meta']['eval_span']}] | "
            f"Frz={frz:.4f} | Glb={m['Global Linear Recal']['rmse']:.4f} | "
            f"Ret={m['Wt-Retrain (every 10b)']['rmse']:.4f} | "
            f"ARF={m['River ARF-Reg']['rmse']:.4f} | SRP={m['River SRP-Reg']['rmse']:.4f} | "
            f"AMF={m['River AMF-Reg']['rmse']:.4f} | "
            f"OnlineMNMK={om_r:.4f} ({pct:+.1f}%, {m['OnlineMNMK-Reg (Frozen)']['ms_per_row']:.2f}ms)"
        )
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 108)
    print("SUITE F (PART 2): REAL FINANCIAL MARKETS CLASSIFICATION (ZERO LOOK-AHEAD PHYSICAL SETTLEMENT LAG)")
    print("=" * 108)
    for nm in ["equity_tail_risk_alert", "crypto_extreme_move_alert", "equity_cross_sectional_alpha"]:
        if resume and nm in results["binary_markets"]:
            print(f"{nm:28s} [RESUMED from {OUT_PATH.name}]")
            continue
        res = run_finance_binary(nm)
        results["binary_markets"][nm] = res
        m = res["methods"]
        print(
            f"{nm:28s} [{res['meta']['eval_span']}] | "
            f"Frz={m['Frozen LGBM']['ll']:.4f} | Glb={m['Online Global Recal']['ll']:.4f} | "
            f"Ref={m['LGBM.refit (every b)']['ll']:.4f} | Ret={m['Wt-Retrain (every 10b)']['ll']:.4f} | "
            f"ARF={m['River ARFClassifier']['ll']:.4f} | SRP={m['River SRPClassifier']['ll']:.4f} | "
            f"AMF={m['River AMFClassifier']['ll']:.4f} | "
            f"OnlineMNMK={m['OnlineMNMK (Frozen)']['ll']:.4f} (AUC={m['OnlineMNMK (Frozen)']['auc']:.4f}, ECE={m['OnlineMNMK (Frozen)']['ece']:.4f})"
        )
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 108)
    print("SUITE F (PART 3): MODEL-AGNOSTIC FINANCE PARITY (LIGHTGBM / CATBOOST / XGBOOST)")
    print("=" * 108)
    if not (resume and results["model_agnostic_finance"]):
        results["model_agnostic_finance"] = run_model_agnostic_finance()
    for nm, ds in results["model_agnostic_finance"].items():
        print(f"  {nm}:")
        for bn, rec in ds.items():
            print(f"    {bn:10s} -> {rec}")

    print("\n" + "=" * 108)
    print("SUITE F (PART 4): DELAYED SAFETY ENVELOPE (GENERALIZED FROZEN-ADAPTIVE MIXTURE)")
    print("=" * 108)
    evaluate_safety_envelope_all(results)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Real Financial Markets benchmark to {OUT_PATH}")


if __name__ == "__main__":
    main()
