"""Phase 2: Comprehensive Real Streaming SOTA Benchmark for ResidualMemoryAdapter.

Evaluates zero-tuning ResidualMemoryAdapter (single fixed default config across ALL datasets) across:
  - Suite A: 9 Real Benchmarks (7 real drifting streams + 2 stationary zero-drift controls)
             vs. Frozen LGBM, Online Global Recal, LGBM.refit, Wt-Retrain (every 10b),
             River ARFClassifier (ADWIN streaming SOTA), and Wt-Retrain + RMA hybrid.
  - Suite B: Model-Agnostic Proof across LightGBM, CatBoost, and XGBoost frozen bases.
  - Suite C: Delayed Feedback Robustness Sweep (D in {0, 50, 250, 1000, 2500} rows).
  - Suite D: Component Ablation (Frozen -> Global -> 1-Step Newton -> Untempered L2 IRLS -> Full RMA).
  - Suite E: Real Temporal Regression Drift (Bike_Sharing_Demand hourly stream, 2011 -> 2012).

Outputs structured JSON to `benchmarks/tabular/streaming/results_streaming_sota.json`.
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
from catboost import CatBoostClassifier
from river import datasets as river_datasets
from river.forest import ARFClassifier, ARFRegressor
from sklearn.datasets import fetch_covtype, fetch_openml
from sklearn.metrics import mean_absolute_error, roc_auc_score, root_mean_squared_error

from residual_memory_adapter import ResidualMemoryAdapter, binary_logloss, sigmoid
from residual_memory_adapter.multiscale import default_lgb_params
from residual_memory_adapter.online import (
    DEFAULT_EXPERTS,
    _ExpertSpec,
    _fit_global_recal_binary,
    _fit_global_recal_regression,
    exact_local_irls_step,
)
import residual_memory_adapter.online as online_mod

OUT_PATH = Path(__file__).resolve().parent / "results_streaming_sota.json"


# ---------------------------------------------------------------------------
# Dataset Loaders (all deterministic, chronological unless explicitly control)
# ---------------------------------------------------------------------------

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


def load_binary_stream(name: str) -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    meta: dict[str, Any] = {"name": name}
    if name == "electricity":
        d = fetch_openml(data_id=151, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str).str.upper() == "UP").astype(np.float64).to_numpy()
        meta["regime"] = "Real market temporal + seasonal drift (NSW 30-min)"
    elif name == "airlines":
        d = fetch_openml(data_id=1169, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data.iloc[:40000])
        y = (d.target.iloc[:40000].astype(str) == "1").astype(np.float64).to_numpy()
        meta["regime"] = "Real flight delay chronological stream (40k)"
    elif name == "bank_marketing":
        d = fetch_openml(data_id=1461, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "2").astype(np.float64).to_numpy()
        meta["regime"] = "Real macroeconomic crisis drift (2008-2010)"
    elif name == "insects_abrupt":
        ds = river_datasets.Insects(variant="abrupt_balanced")
        xs, ys = [], []
        for x_d, y_v in ds:
            xs.append(list(x_d.values()))
            ys.append(1.0 if str(y_v) in ("2", "3", "4") else 0.0)
        X = np.asarray(xs, dtype=np.float32)
        y = np.asarray(ys, dtype=np.float64)
        cats = []
        meta["regime"] = "Real optical-sensor abrupt temperature drift (USP)"
    elif name == "insects_gradual":
        ds = river_datasets.Insects(variant="gradual_balanced")
        xs, ys = [], []
        for x_d, y_v in ds:
            xs.append(list(x_d.values()))
            ys.append(1.0 if str(y_v) in ("2", "3", "4") else 0.0)
        X = np.asarray(xs, dtype=np.float32)
        y = np.asarray(ys, dtype=np.float64)
        cats = []
        meta["regime"] = "Real optical-sensor gradual temperature drift (USP)"
    elif name == "covertype":
        X_raw, y_raw = fetch_covtype(return_X_y=True)
        X = X_raw[:40000].astype(np.float32)
        y = (y_raw[:40000] == 2).astype(np.float64)  # Lodgepole Pine vs rest
        cats = []
        meta["regime"] = "Spatial/elevation forest transect drift (40k)"
    elif name == "churn_burst":
        d = fetch_openml(data_id=41283, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "1").astype(np.float64).to_numpy(copy=True)
        # Localized 20%-slice segment flip during middle 50% of stream (fraud-ring style)
        n_init = int(len(y) * 0.25)
        q80 = float(np.quantile(X[:n_init, 0], 0.80))
        sl_start = n_init + (len(y) - n_init) // 4
        sl_end = n_init + 3 * (len(y) - n_init) // 4
        flip = np.zeros(len(y), dtype=bool)
        flip[sl_start:sl_end] = X[sl_start:sl_end, 0] >= q80
        y[flip] = 1.0 - y[flip]
        meta["regime"] = "Localized 20%-slice abrupt burst drift"
    elif name == "house_16H_stationary":
        d = fetch_openml(data_id=821, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "P").astype(np.float64).to_numpy()
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
        meta["regime"] = "Zero-drift stationary control (16 feats)"
    elif name == "nomao_stationary":
        d = fetch_openml(data_id=1486, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "2").astype(np.float64).to_numpy()
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
        meta["regime"] = "Zero-drift high-dim stationary control (118 feats)"
    else:
        raise ValueError(f"Unknown binary stream: {name}")

    meta["n_total"] = int(len(y))
    meta["n_features"] = int(X.shape[1])
    meta["pos_rate"] = round(float(np.mean(y)), 4)
    return X, y, cats, meta


def load_regression_stream() -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    d = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff")
    X, cats = _df_to_numpy(d.data)
    y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    meta = {
        "name": "bike_sharing_demand",
        "regime": "Real hourly demand growth + seasonal drift (2011 -> 2012)",
        "n_total": int(len(y)),
        "n_features": int(X.shape[1]),
        "y_std": round(float(np.std(y)), 2),
    }
    return X, y, cats, meta


# ---------------------------------------------------------------------------
# Model Training Helpers
# ---------------------------------------------------------------------------

def fit_lgb_binary(X: np.ndarray, y: np.ndarray, cats: list[int], seed: int = 42) -> tuple[lgb.Booster, int]:
    es = int(0.85 * len(y))
    cf = cats if cats else "auto"
    dtr = lgb.Dataset(X[:es], label=y[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X[es:], label=y[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    model = lgb.train(
        default_lgb_params(seed=seed, n_jobs=8),
        dtr,
        num_boost_round=800,
        valid_sets=[des],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    return model, es


def fit_catboost_binary(X: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[CatBoostClassifier, int]:
    es = int(0.85 * len(y))
    cb = CatBoostClassifier(
        iterations=600,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        random_seed=seed,
        thread_count=8,
        verbose=False,
        allow_writing_files=False,
    )
    cb.fit(X[:es], y[:es], eval_set=(X[es:], y[es:]), early_stopping_rounds=40, verbose=False)
    return cb, es


def fit_xgboost_binary(X: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[xgb.XGBClassifier, int]:
    es = int(0.85 * len(y))
    xm = xgb.XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=8,
        tree_method="hist",
    )
    xm.fit(X[:es], y[:es], eval_set=[(X[es:], y[es:])], verbose=False)
    return xm, es


# ---------------------------------------------------------------------------
# Suite A: Main 9-Stream SOTA Showdown
# ---------------------------------------------------------------------------

def run_suite_a_stream(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    cats: list[int],
    meta: dict[str, Any],
    init_frac: float = 0.20,
    batch_size: int = 250,
    window_size: int = 5000,
    retrain_every: int = 10,
) -> dict[str, Any]:
    n = len(y)
    n_init = int(n * init_frac)
    if name == "churn_burst":
        n_init = int(n * 0.25)
        batch_size = 150
    X_init, y_init = X[:n_init], y[:n_init]
    frozen_lgb, es = fit_lgb_binary(X_init, y_init, cats, seed=42)

    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_lgb.predict(val_X, raw_score=True)
    val_t = np.arange(es, n_init, dtype=np.float64)

    # ResidualMemoryAdapter (ZERO TUNING — identical default config across ALL datasets)
    om_frozen = ResidualMemoryAdapter(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=window_size, seed=42)
    om_frozen.update(val_X, val_y, t=val_t, update_meta=False)

    # Periodic Retrain + ResidualMemoryAdapter hybrid
    retrain_model = frozen_lgb
    om_retrain = ResidualMemoryAdapter(retrain_model, X_init, task="binary", cat_features=cats, window_size=window_size, seed=42)
    om_retrain.update(val_X, val_y, t=val_t, update_meta=False)

    # Competitors
    refit_model = frozen_lgb
    ab_global = np.array([1.0, 0.0], dtype=np.float64)
    ab_retrain = np.array([1.0, 0.0], dtype=np.float64)
    hist_X, hist_y, hist_m0, hist_mret, hist_t = [val_X], [val_y], [val_m0], [val_m0], [val_t]

    # River ARFClassifier (warm-started on initial split for fair comparison!)
    arf = ARFClassifier(n_models=10, seed=42)
    fnames = [f"f{j}" for j in range(X.shape[1])]
    t_arf_init0 = time.perf_counter()
    # Warm-start ARF on newest min(n_init, 5000) initial rows
    arf_start = max(0, n_init - 5000)
    for i in range(arf_start, n_init):
        arf.learn_one(dict(zip(fnames, X[i].tolist())), int(y[i]))
    _ = time.perf_counter() - t_arf_init0

    methods = [
        "Frozen LGBM",
        "Online Global Recal",
        "LGBM.refit (every b)",
        "Wt-Retrain (every 10b)",
        "River ARF (SOTA stream)",
        "RMA (Frozen)",
        "Wt-Retrain + RMA",
    ]
    preds = {k: [] for k in methods}
    times = {k: 0.0 for k in methods}
    ys_eval = []
    cf = cats if cats else "auto"

    bi = 0
    for s in range(n_init, n, batch_size):
        e = min(s + batch_size, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)

        # --- Predict (strictly prequential, before seeing yb) ---
        t0 = time.perf_counter()
        m0_b = frozen_lgb.predict(Xb, raw_score=True)
        times["Frozen LGBM"] += time.perf_counter() - t0
        preds["Frozen LGBM"].append(sigmoid(m0_b))

        preds["Online Global Recal"].append(sigmoid(ab_global[0] * m0_b + ab_global[1]))

        t0 = time.perf_counter()
        preds["LGBM.refit (every b)"].append(sigmoid(refit_model.predict(Xb, raw_score=True)))
        times["LGBM.refit (every b)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        m_ret_b = retrain_model.predict(Xb, raw_score=True)
        preds["Wt-Retrain (every 10b)"].append(sigmoid(ab_retrain[0] * m_ret_b + ab_retrain[1]))
        times["Wt-Retrain (every 10b)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        p_arf = np.empty(len(yb), dtype=np.float64)
        X_list = Xb.tolist()
        for i, row in enumerate(X_list):
            pr = arf.predict_proba_one(dict(zip(fnames, row)))
            p_arf[i] = pr.get(1, 0.5)
        times["River ARF (SOTA stream)"] += time.perf_counter() - t0
        preds["River ARF (SOTA stream)"].append(np.clip(p_arf, 1e-6, 1.0 - 1e-6))

        t0 = time.perf_counter()
        p_om, d_om = om_frozen.predict_with_diagnostics(Xb, t=tb)
        times["RMA (Frozen)"] += time.perf_counter() - t0
        preds["RMA (Frozen)"].append(p_om)

        t0 = time.perf_counter()
        p_hyb, d_hyb = om_retrain.predict_with_diagnostics(Xb, t=tb)
        times["Wt-Retrain + RMA"] += time.perf_counter() - t0
        preds["Wt-Retrain + RMA"].append(p_hyb)

        ys_eval.append(yb)

        # --- Update (now labels yb arrive) ---
        hist_X.append(Xb); hist_y.append(yb); hist_m0.append(m0_b); hist_mret.append(m_ret_b); hist_t.append(tb)
        all_y = np.concatenate(hist_y)
        if len(all_y) > window_size:
            all_X = np.vstack(hist_X)[-window_size:]
            all_y = all_y[-window_size:]
            all_m0 = np.concatenate(hist_m0)[-window_size:]
            all_mret = np.concatenate(hist_mret)[-window_size:]
            all_t = np.concatenate(hist_t)[-window_size:]
            hist_X, hist_y, hist_m0, hist_mret, hist_t = [all_X], [all_y], [all_m0], [all_mret], [all_t]
        else:
            all_X = np.vstack(hist_X)
            all_m0 = np.concatenate(hist_m0)
            all_mret = np.concatenate(hist_mret)
            all_t = np.concatenate(hist_t)

        t0 = time.perf_counter()
        ab_global = _fit_global_recal_binary(all_m0, all_y, all_t, half_life=500.0, init_ab=ab_global)
        times["Online Global Recal"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        if len(all_y) >= 300:
            try:
                refit_model = refit_model.refit(Xb, yb, decay_rate=0.85)
            except Exception:
                pass
        times["LGBM.refit (every b)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        for row, yi in zip(X_list, yb):
            arf.learn_one(dict(zip(fnames, row)), int(yi))
        times["River ARF (SOTA stream)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        om_frozen.update(Xb, yb, t=tb, expert_preds=d_om["expert_preds"])
        times["RMA (Frozen)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        om_retrain.update(Xb, yb, t=tb, expert_preds=d_hyb["expert_preds"])
        times["Wt-Retrain + RMA"] += time.perf_counter() - t0

        if (bi + 1) % retrain_every == 0 and len(all_y) >= 500:
            t0 = time.perf_counter()
            w_rec = np.exp(-(math.log(2.0) / 1000.0) * np.maximum(all_t[-1] - all_t, 0.0))
            w_rec /= np.mean(w_rec)
            cut = int(0.85 * len(all_y))
            dtr_r = lgb.Dataset(all_X[:cut], label=all_y[:cut], weight=w_rec[:cut], categorical_feature=cf, free_raw_data=False)
            des_r = lgb.Dataset(all_X[cut:], label=all_y[cut:], weight=w_rec[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
            retrain_model = lgb.train(
                default_lgb_params(seed=42 + bi, n_jobs=8),
                dtr_r, num_boost_round=500, valid_sets=[des_r],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            ab_retrain = _fit_global_recal_binary(all_mret, all_y, all_t, half_life=500.0, init_ab=ab_retrain)
            dt_ret = time.perf_counter() - t0
            times["Wt-Retrain (every 10b)"] += dt_ret
            times["Wt-Retrain + RMA"] += dt_ret

            t0 = time.perf_counter()
            # Re-anchor ResidualMemoryAdapter onto the newly retrained base with recent validation slice
            om_retrain = ResidualMemoryAdapter(retrain_model, all_X, task="binary", cat_features=cats, window_size=window_size, seed=42)
            om_retrain.update(all_X[cut:], all_y[cut:], t=all_t[cut:], update_meta=False)
            times["Wt-Retrain + RMA"] += time.perf_counter() - t0

        bi += 1

    ye = np.concatenate(ys_eval)
    res: dict[str, Any] = {"meta": {**meta, "n_eval": int(len(ye))}, "methods": {}}
    print(f"\n=== [SUITE A] {name} (n_eval={len(ye)}, d={X.shape[1]}, {meta['regime']}) ===")
    for mname in methods:
        p = np.concatenate(preds[mname])
        ll = float(binary_logloss(ye, p))
        auc = float(roc_auc_score(ye, p))
        ms_row = 1000.0 * times[mname] / len(ye)
        res["methods"][mname] = {"ll": round(ll, 5), "auc": round(auc, 5), "ms_per_row": round(ms_row, 4)}
        print(f"  {mname:26s} | LL={ll:.4f} | AUC={auc:.4f} | {ms_row:.3f} ms/row")
    top_w = sorted(om_frozen.report_weights().items(), key=lambda kv: -kv[1])[:3]
    res["top_experts_end"] = top_w
    print(f"  ResidualMemoryAdapter top experts: {top_w}")
    return res


# ---------------------------------------------------------------------------
# Suite B: Model-Agnostic Proof (LightGBM vs CatBoost vs XGBoost)
# ---------------------------------------------------------------------------

def run_suite_b(datasets_dict: dict[str, tuple[np.ndarray, np.ndarray, list[int], dict]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ["electricity", "bank_marketing", "insects_abrupt", "house_16H_stationary"]:
        X, y, cats, _ = datasets_dict[name]
        n = len(y); n_init = int(n * 0.20)
        X_init, y_init = X[:n_init], y[:n_init]
        out[name] = {}
        print(f"\n=== [SUITE B: MODEL-AGNOSTIC] {name} ===")
        for bname in ["LightGBM", "CatBoost", "XGBoost"]:
            if bname == "LightGBM":
                model, es = fit_lgb_binary(X_init, y_init, cats, seed=42)
                use_cats = cats
            elif bname == "CatBoost":
                model, es = fit_catboost_binary(X_init, y_init, seed=42)
                use_cats = []
            else:
                model, es = fit_xgboost_binary(X_init, y_init, seed=42)
                use_cats = []

            om = ResidualMemoryAdapter(model, X_init, task="binary", cat_features=use_cats, window_size=5000, seed=42)
            om.update(X_init[es:], y_init[es:], t=np.arange(es, n_init, dtype=np.float64), update_meta=False)

            p_frz, p_glob, p_om, ys = [], [], [], []
            t0 = time.perf_counter()
            for s in range(n_init, n, 250):
                e = min(s + 250, n)
                Xb, yb = X[s:e], y[s:e]
                tb = np.arange(s, e, dtype=np.float64)
                p, d = om.predict_with_diagnostics(Xb, t=tb)
                p_frz.append(d["base_pred"])
                p_glob.append(d["expert_preds"][2])  # global_med
                p_om.append(p)
                ys.append(yb)
                om.update(Xb, yb, t=tb, expert_preds=d["expert_preds"])
            dt = time.perf_counter() - t0
            ye = np.concatenate(ys)
            pf, pg, po = np.concatenate(p_frz), np.concatenate(p_glob), np.concatenate(p_om)
            ll_f, ll_g, ll_o = binary_logloss(ye, pf), binary_logloss(ye, pg), binary_logloss(ye, po)
            auc_f, auc_g, auc_o = roc_auc_score(ye, pf), roc_auc_score(ye, pg), roc_auc_score(ye, po)
            ms = 1000.0 * dt / len(ye)
            out[name][bname] = {
                "frozen_ll": round(ll_f, 5), "frozen_auc": round(auc_f, 5),
                "global_ll": round(ll_g, 5), "global_auc": round(auc_g, 5),
                "rma_ll": round(ll_o, 5), "rma_auc": round(auc_o, 5),
                "ms_per_row": round(ms, 4),
            }
            print(f"  {bname:10s} | Frozen={ll_f:.4f}/{auc_f:.4f} | Global={ll_g:.4f}/{auc_g:.4f} | ResidualMemoryAdapter={ll_o:.4f}/{auc_o:.4f} | {ms:.3f} ms/row")
    return out


# ---------------------------------------------------------------------------
# Suite C: Delayed Feedback Sweep (D in {0, 50, 250, 1000, 2500} rows)
# ---------------------------------------------------------------------------

def run_suite_c(datasets_dict: dict[str, tuple[np.ndarray, np.ndarray, list[int], dict]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    delays = [0, 50, 250, 1000, 2500]
    bs = 50
    for name in ["electricity", "bank_marketing"]:
        X, y, cats, _ = datasets_dict[name]
        n = len(y); n_init = int(n * 0.20)
        X_init, y_init = X[:n_init], y[:n_init]
        frozen_lgb, es = fit_lgb_binary(X_init, y_init, cats, seed=42)
        val_X, val_y = X_init[es:], y_init[es:]
        val_t = np.arange(es, n_init, dtype=np.float64)
        out[name] = {}
        print(f"\n=== [SUITE C: DELAYED FEEDBACK SWEEP] {name} ===")
        for D in delays:
            delay_b = D // bs
            om = ResidualMemoryAdapter(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=5000, seed=42)
            om.update(val_X, val_y, t=val_t, update_meta=False)
            refit_m = frozen_lgb

            p_frz, p_glob, p_ref, p_om, ys = [], [], [], [], []
            pend = []
            bi = 0
            for s in range(n_init, n, bs):
                e = min(s + bs, n)
                Xb, yb = X[s:e], y[s:e]; tb = np.arange(s, e, dtype=np.float64)
                while pend and pend[0][0] <= bi:
                    _, pX, py, pt, pep = pend.pop(0)
                    om.update(pX, py, t=pt, expert_preds=pep)
                    try:
                        refit_m = refit_m.refit(pX, py, decay_rate=0.85)
                    except Exception:
                        pass
                p, d = om.predict_with_diagnostics(Xb, t=tb)
                p_frz.append(d["base_pred"])
                p_glob.append(d["expert_preds"][2])  # global_med
                p_ref.append(sigmoid(refit_m.predict(Xb, raw_score=True)))
                p_om.append(p)
                ys.append(yb)
                pend.append((bi + 1 + delay_b, Xb, yb, tb, d["expert_preds"]))
                bi += 1
            ye = np.concatenate(ys)
            lf = binary_logloss(ye, np.concatenate(p_frz))
            lg = binary_logloss(ye, np.concatenate(p_glob))
            lr = binary_logloss(ye, np.concatenate(p_ref))
            lo = binary_logloss(ye, np.concatenate(p_om))
            out[name][str(D)] = {
                "frozen_ll": round(lf, 5), "global_ll": round(lg, 5),
                "refit_ll": round(lr, 5), "rma_ll": round(lo, 5),
            }
            print(f"  D={D:4d} rows | Frozen={lf:.4f} | Global={lg:.4f} | LGBM.refit={lr:.4f} | ResidualMemoryAdapter={lo:.4f}")
    return out


# ---------------------------------------------------------------------------
# Suite D: Component Ablation Study
# ---------------------------------------------------------------------------

def _l2_irls_step(W, y_nb, m_nb, lam=1.0, n_iter=4, clip_r=6.0):
    r = np.zeros(W.shape[0], dtype=np.float64)
    for _ in range(n_iter):
        p = sigmoid(m_nb + r[:, None])
        g = np.sum(W * (y_nb - p), axis=1) - lam * r
        h = np.sum(W * np.maximum(p * (1.0 - p), 1e-4), axis=1) + lam
        r = np.clip(r + np.clip(g / h, -2.5, 2.5), -clip_r, clip_r)
    return r


def run_suite_d(datasets_dict: dict[str, tuple[np.ndarray, np.ndarray, list[int], dict]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    v1_experts = tuple(e for e in DEFAULT_EXPERTS if not e.name.startswith("local_raw_"))
    orig_fn = online_mod.exact_local_irls_step

    configs = [
        ("1. Frozen Base", "frozen"),
        ("2. Global Recal Only", "global"),
        ("3. 1-Step Local Newton (naive)", "1step"),
        ("4. L2 Exact IRLS + Untempered BMA", "l2_untemp"),
        ("5. Full RMA (Huber+Dual+SafeBayes)", "full"),
    ]

    for name in ["electricity", "bank_marketing", "insects_abrupt", "churn_burst", "house_16H_stationary"]:
        X, y, cats, _ = datasets_dict[name]
        n = len(y)
        n_init = int(n * (0.25 if name == "churn_burst" else 0.20))
        bs = 50 if name == "electricity" else (150 if name == "churn_burst" else 250)
        delay_b = 1 if name == "electricity" else 0
        X_init, y_init = X[:n_init], y[:n_init]
        frozen_lgb, es = fit_lgb_binary(X_init, y_init, cats, seed=42)
        val_X, val_y = X_init[es:], y_init[es:]
        val_t = np.arange(es, n_init, dtype=np.float64)

        out[name] = {}
        print(f"\n=== [SUITE D: ABLATION] {name} (bs={bs}, delay_b={delay_b}) ===")
        for cname, mode in configs:
            if mode == "frozen":
                p_all = sigmoid(frozen_lgb.predict(X[n_init:], raw_score=True))
                ye = y[n_init:]
            else:
                if mode == "global":
                    exps = DEFAULT_EXPERTS[:3]
                    om = ResidualMemoryAdapter(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=5000, experts=exps, seed=42)
                    online_mod.exact_local_irls_step = orig_fn
                elif mode == "1step":
                    om = ResidualMemoryAdapter(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=5000, experts=v1_experts, n_irls=1, meta_eta=1.0, seed=42)
                    online_mod.exact_local_irls_step = _l2_irls_step
                elif mode == "l2_untemp":
                    om = ResidualMemoryAdapter(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=5000, experts=v1_experts, n_irls=4, meta_eta=1.0, seed=42)
                    online_mod.exact_local_irls_step = _l2_irls_step
                else:
                    om = ResidualMemoryAdapter(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=5000, seed=42)
                    online_mod.exact_local_irls_step = orig_fn

                om.update(val_X, val_y, t=val_t, update_meta=False)
                preds, ys, pend = [], [], []
                bi = 0
                for s in range(n_init, n, bs):
                    e = min(s + bs, n)
                    Xb, yb = X[s:e], y[s:e]; tb = np.arange(s, e, dtype=np.float64)
                    while pend and pend[0][0] <= bi:
                        _, pX, py, pt, pep = pend.pop(0)
                        om.update(pX, py, t=pt, expert_preds=pep)
                    p, d = om.predict_with_diagnostics(Xb, t=tb)
                    preds.append(p); ys.append(yb)
                    pend.append((bi + 1 + delay_b, Xb, yb, tb, d["expert_preds"]))
                    bi += 1
                p_all = np.concatenate(preds); ye = np.concatenate(ys)

            ll = float(binary_logloss(ye, p_all))
            auc = float(roc_auc_score(ye, p_all))
            out[name][cname] = {"ll": round(ll, 5), "auc": round(auc, 5)}
            print(f"  {cname:42s} | LL={ll:.4f} | AUC={auc:.4f}")

    online_mod.exact_local_irls_step = orig_fn
    return out


# ---------------------------------------------------------------------------
# Suite E: Real Temporal Regression Drift (Bike_Sharing_Demand)
# ---------------------------------------------------------------------------

def run_suite_e() -> dict[str, Any]:
    X, y, cats, meta = load_regression_stream()
    n = len(y); n_init = int(n * 0.25)
    X_init, y_init = X[:n_init], y[:n_init]
    es = int(0.85 * n_init)
    cf = cats if cats else "auto"
    params = dict(objective="regression", metric="rmse", learning_rate=0.05,
                  num_leaves=31, min_data_in_leaf=20, verbose=-1, seed=42, num_threads=8)
    dtr = lgb.Dataset(X_init[:es], label=y_init[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X_init[es:], label=y_init[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    frozen_reg = lgb.train(params, dtr, num_boost_round=600, valid_sets=[des], callbacks=[lgb.early_stopping(35, verbose=False)])

    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_reg.predict(val_X)
    val_t = np.arange(es, n_init, dtype=np.float64)

    om = ResidualMemoryAdapter(frozen_reg, X_init, task="regression", cat_features=cats, window_size=4000, seed=42)
    om.update(val_X, val_y, t=val_t, update_meta=False)

    retrain_reg = frozen_reg
    ab_g = np.array([1.0, 0.0], dtype=np.float64)
    hist_X, hist_y, hist_m0, hist_t = [val_X], [val_y], [val_m0], [val_t]

    arf_r = ARFRegressor(n_models=10, seed=42)
    fnames = [f"f{j}" for j in range(X.shape[1])]
    for i in range(n_init):
        arf_r.learn_one(dict(zip(fnames, X[i].tolist())), float(y[i]))

    methods = ["Frozen LGBM-Reg", "Global Linear Recal", "Wt-Retrain (every 10b)", "River ARF-Reg", "RMA-Reg (Frozen)"]
    preds = {k: [] for k in methods}
    times = {k: 0.0 for k in methods}
    ys = []
    bs = 168  # 1 week of hourly observations!

    bi = 0
    for s in range(n_init, n, bs):
        e = min(s + bs, n)
        Xb, yb = X[s:e], y[s:e]; tb = np.arange(s, e, dtype=np.float64)

        m0_b = frozen_reg.predict(Xb)
        preds["Frozen LGBM-Reg"].append(m0_b)
        preds["Global Linear Recal"].append(ab_g[0] * m0_b + ab_g[1])
        preds["Wt-Retrain (every 10b)"].append(retrain_reg.predict(Xb))

        t0 = time.perf_counter()
        X_list = Xb.tolist()
        p_arf = np.array([arf_r.predict_one(dict(zip(fnames, r))) for r in X_list], dtype=np.float64)
        times["River ARF-Reg"] += time.perf_counter() - t0
        preds["River ARF-Reg"].append(p_arf)

        t0 = time.perf_counter()
        p_om, d_om = om.predict_with_diagnostics(Xb, t=tb)
        times["RMA-Reg (Frozen)"] += time.perf_counter() - t0
        preds["RMA-Reg (Frozen)"].append(p_om)
        ys.append(yb)

        # Updates
        hist_X.append(Xb); hist_y.append(yb); hist_m0.append(m0_b); hist_t.append(tb)
        all_y = np.concatenate(hist_y)
        if len(all_y) > 4000:
            all_X = np.vstack(hist_X)[-4000:]; all_y = all_y[-4000:]
            all_m0 = np.concatenate(hist_m0)[-4000:]; all_t = np.concatenate(hist_t)[-4000:]
            hist_X, hist_y, hist_m0, hist_t = [all_X], [all_y], [all_m0], [all_t]
        else:
            all_X = np.vstack(hist_X); all_m0 = np.concatenate(hist_m0); all_t = np.concatenate(hist_t)

        ab_g = _fit_global_recal_regression(all_m0, all_y, all_t, half_life=600.0)
        t0 = time.perf_counter()
        for r, yi in zip(X_list, yb):
            arf_r.learn_one(dict(zip(fnames, r)), float(yi))
        times["River ARF-Reg"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        om.update(Xb, yb, t=tb, expert_preds=d_om["expert_preds"])
        times["RMA-Reg (Frozen)"] += time.perf_counter() - t0

        if (bi + 1) % 10 == 0 and len(all_y) >= 500:
            t0 = time.perf_counter()
            w_rec = np.exp(-(math.log(2.0) / 1000.0) * np.maximum(all_t[-1] - all_t, 0.0))
            w_rec /= np.mean(w_rec)
            cut = int(0.85 * len(all_y))
            dtr_r = lgb.Dataset(all_X[:cut], label=all_y[:cut], weight=w_rec[:cut], categorical_feature=cf, free_raw_data=False)
            des_r = lgb.Dataset(all_X[cut:], label=all_y[cut:], weight=w_rec[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
            retrain_reg = lgb.train(params, dtr_r, num_boost_round=400, valid_sets=[des_r], callbacks=[lgb.early_stopping(25, verbose=False)])
            times["Wt-Retrain (every 10b)"] += time.perf_counter() - t0
        bi += 1

    ye = np.concatenate(ys)
    res: dict[str, Any] = {"meta": {**meta, "n_eval": int(len(ye))}, "methods": {}}
    print(f"\n=== [SUITE E: REAL REGRESSION DRIFT] Bike_Sharing_Demand (n_eval={len(ye)}) ===")
    for mname in methods:
        p = np.concatenate(preds[mname])
        rmse = float(root_mean_squared_error(ye, p))
        mae = float(mean_absolute_error(ye, p))
        ms_row = 1000.0 * times[mname] / len(ye)
        res["methods"][mname] = {"rmse": round(rmse, 3), "mae": round(mae, 3), "ms_per_row": round(ms_row, 4)}
        print(f"  {mname:26s} | RMSE={rmse:7.2f} | MAE={mae:6.2f} | {ms_row:.3f} ms/row")
    return res


def _save_checkpoint(results: dict[str, Any]) -> None:
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Phase 2 Streaming SOTA Benchmark for ResidualMemoryAdapter")
    parser.add_argument(
        "--suites",
        type=str,
        default="A,B,C,D,E",
        help="Comma-separated subset of suites to run (A,B,C,D,E).",
    )
    args = parser.parse_args()
    selected = {s.strip().upper() for s in args.suites.split(",") if s.strip()}

    t_start = time.perf_counter()
    results: dict[str, Any] = {}
    if OUT_PATH.exists():
        try:
            results = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    stream_names = [
        "electricity",
        "airlines",
        "bank_marketing",
        "insects_abrupt",
        "insects_gradual",
        "covertype",
        "churn_burst",
        "house_16H_stationary",
        "nomao_stationary",
    ]
    datasets_dict = {}
    if selected & {"A", "B", "C", "D"}:
        needed = stream_names if "A" in selected else [
            "electricity", "bank_marketing", "insects_abrupt", "churn_burst", "house_16H_stationary"
        ]
        print(f"Loading {len(needed)} real binary streams...")
        datasets_dict = {name: load_binary_stream(name) for name in needed}

    if "A" in selected:
        results.setdefault("suite_a_main_streams", {})
        for name in stream_names:
            X, y, cats, meta = datasets_dict[name]
            results["suite_a_main_streams"][name] = run_suite_a_stream(name, X, y, cats, meta)
            _save_checkpoint(results)

    if "B" in selected:
        results["suite_b_model_agnostic"] = run_suite_b(datasets_dict)
        _save_checkpoint(results)

    if "C" in selected:
        results["suite_c_delayed_feedback"] = run_suite_c(datasets_dict)
        _save_checkpoint(results)

    if "D" in selected:
        results["suite_d_ablation"] = run_suite_d(datasets_dict)
        _save_checkpoint(results)

    if "E" in selected:
        results["suite_e_regression_drift"] = run_suite_e()
        _save_checkpoint(results)

    results["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
    _save_checkpoint(results)
    print(f"\n[DONE] Saved Phase 2 benchmark results to {OUT_PATH} in {results['total_wall_seconds']}s")


if __name__ == "__main__":
    main()
