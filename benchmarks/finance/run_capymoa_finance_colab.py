"""CapyMOA Streaming GBDT (SGBT / SGBR / SOKNL) vs. OnlineMNMK on REAL Financial Markets.

Designed for Google Colab (pre-installed OpenJDK 11+) or any machine with Java + `capymoa`.
Fetches real 2010-2026 Yahoo Finance market data directly (zero API keys) and evaluates
STRICTLY prequentially with exact physical 5-trading-day settlement delay (ZERO look-ahead!):

  1. US Equities 5-Day Realized Volatility (16 tickers, 2016->2026, 5d lag):
       CapyMOA SGBR vs. CapyMOA SOKNL vs. OnlineMNMK-Reg (100% Frozen LGBM)
  2. Macro Credit, Treasuries & Commodities 5-Day Vol (HYG/LQD/JNK/TLT/IEF/GLD/USO/UUP, 2010->2026, 5d lag):
       CapyMOA SGBR vs. CapyMOA SOKNL vs. OnlineMNMK-Reg (100% Frozen LGBM)
  3. US Equities 5-Day Tail-Risk Alert (Drawdown <= -3.5% or Vol >= 30%, 2016->2026, 5d lag):
       CapyMOA SGBT vs. OnlineMNMK (100% Frozen LGBM)
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

if "JAVA_HOME" not in os.environ:
    for _cand in ("/usr/lib/jvm/java-21-openjdk-amd64", "/usr/lib/jvm/java-17-openjdk-amd64", "/usr/lib/jvm/default-java"):
        if Path(_cand).exists():
            os.environ["JAVA_HOME"] = _cand
            break

import lightgbm as lgb
import numpy as np
from sklearn.metrics import brier_score_loss, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error

from capymoa.classifier import StreamingGradientBoostedTrees
from capymoa.regressor import SOKNL, StreamingGradientBoostedRegression
from capymoa.stream import NumpyStream

from mnmk import OnlineMNMK, binary_logloss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_market_data import load_real_finance_dataset  # noqa: E402


def eval_capymoa_delayed_reg(
    X: np.ndarray,
    y: np.ndarray,
    n_init: int,
    lag: int,
    bs: int,
    cls_ctor,
) -> dict[str, Any]:
    n_train_end = max(200, n_init - lag)
    stream = NumpyStream(X=X.astype(np.float64), y=y.astype(np.float64), target_type="numeric")
    instances = list(stream)
    learner = cls_ctor(stream.get_schema())

    ws_start = max(0, n_train_end - 3000)
    for i in range(ws_start, n_train_end):
        learner.train(instances[i])

    pending: deque[tuple[int, list[Any]]] = deque()
    preds = []
    t_eval = 0.0
    fallback = float(np.mean(y[:n_train_end]))
    n = len(y)

    for s in range(n_init, n, bs):
        e = min(s + bs, n)
        while pending and pending[0][0] <= s:
            _, batch_insts = pending.popleft()
            t0 = time.perf_counter()
            for inst in batch_insts:
                learner.train(inst)
            t_eval += time.perf_counter() - t0

        batch_insts = instances[s:e]
        t0 = time.perf_counter()
        for inst in batch_insts:
            pr = learner.predict(inst)
            val = float(pr) if (pr is not None and np.isfinite(pr)) else fallback
            preds.append(val)
        t_eval += time.perf_counter() - t0
        pending.append((e + lag, batch_insts))

    ye = y[n_init:]
    pe = np.asarray(preds, dtype=np.float64)
    return {
        "rmse": round(float(root_mean_squared_error(ye, pe)), 5),
        "mae": round(float(mean_absolute_error(ye, pe)), 5),
        "r2": round(float(r2_score(ye, pe)), 4),
        "ms_per_row": round(1000.0 * t_eval / len(ye), 4),
    }


def eval_capymoa_delayed_clf(
    X: np.ndarray,
    y: np.ndarray,
    n_init: int,
    lag: int,
    bs: int,
) -> dict[str, Any]:
    n_train_end = max(200, n_init - lag)
    stream = NumpyStream(X=X.astype(np.float64), y=y.astype(np.int64), target_type="categorical")
    instances = list(stream)
    sgbt = StreamingGradientBoostedTrees(
        schema=stream.get_schema(),
        random_seed=42,
        boosting_iterations=50,
    )

    ws_start = max(0, n_train_end - 3000)
    for i in range(ws_start, n_train_end):
        sgbt.train(instances[i])

    pending: deque[tuple[int, list[Any]]] = deque()
    preds = []
    t_eval = 0.0
    n = len(y)

    for s in range(n_init, n, bs):
        e = min(s + bs, n)
        while pending and pending[0][0] <= s:
            _, batch_insts = pending.popleft()
            t0 = time.perf_counter()
            for inst in batch_insts:
                sgbt.train(inst)
            t_eval += time.perf_counter() - t0

        batch_insts = instances[s:e]
        t0 = time.perf_counter()
        for inst in batch_insts:
            pr = sgbt.predict_proba(inst)
            p1 = float(pr[1]) if (pr is not None and len(pr) >= 2 and np.isfinite(pr[1])) else 0.5
            preds.append(np.clip(p1, 1e-6, 1.0 - 1e-6))
        t_eval += time.perf_counter() - t0
        pending.append((e + lag, batch_insts))

    ye = y[n_init:].astype(np.float64)
    pe = np.asarray(preds, dtype=np.float64)
    return {
        "ll": round(float(binary_logloss(ye, pe)), 5),
        "brier": round(float(brier_score_loss(ye, pe)), 5),
        "auc": round(float(roc_auc_score(ye, pe)), 5),
        "ms_per_row": round(1000.0 * t_eval / len(ye), 4),
    }


def eval_online_mnmk_delayed(
    X: np.ndarray,
    y: np.ndarray,
    cats: list[int],
    task: str,
    n_init: int,
    lag: int,
    bs: int,
) -> dict[str, Any]:
    n_train_end = max(200, n_init - lag)
    X_init, y_init = X[:n_train_end], y[:n_train_end]
    es = int(0.85 * n_train_end)
    cf = cats if cats else "auto"
    params = {
        "objective": "regression" if task == "regression" else "binary",
        "metric": "rmse" if task == "regression" else "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 25,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": 42,
        "num_threads": 4,
    }
    dtr = lgb.Dataset(X_init[:es], label=y_init[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X_init[es:], label=y_init[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    model = lgb.train(params, dtr, num_boost_round=600, valid_sets=[des], callbacks=[lgb.early_stopping(35, verbose=False)])

    om = OnlineMNMK(model, X_init, task=task, cat_features=cats, window_size=5000, seed=42)
    om.update(X_init[es:], y_init[es:], t=np.arange(es, n_train_end, dtype=np.float64), update_meta=False)

    pending: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()
    preds = []
    t_eval = 0.0
    n = len(y)
    for s in range(n_init, n, bs):
        e = min(s + bs, n)
        while pending and pending[0][0] <= s:
            _, pX, py, pt, pexp = pending.popleft()
            t0 = time.perf_counter()
            om.update(pX, py, t=pt, expert_preds=pexp)
            t_eval += time.perf_counter() - t0

        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)
        t0 = time.perf_counter()
        p, d = om.predict_with_diagnostics(Xb, t=tb)
        t_eval += time.perf_counter() - t0
        preds.append(p)
        pending.append((e + lag, Xb, yb, tb, d["expert_preds"]))

    ye = y[n_init:]
    pe = np.concatenate(preds)
    if task == "regression":
        return {
            "rmse": round(float(root_mean_squared_error(ye, pe)), 5),
            "mae": round(float(mean_absolute_error(ye, pe)), 5),
            "r2": round(float(r2_score(ye, pe)), 4),
            "ms_per_row": round(1000.0 * t_eval / len(ye), 4),
        }
    pe = np.clip(pe, 1e-6, 1.0 - 1e-6)
    return {
        "ll": round(float(binary_logloss(ye, pe)), 5),
        "brier": round(float(brier_score_loss(ye, pe)), 5),
        "auc": round(float(roc_auc_score(ye, pe)), 5),
        "ms_per_row": round(1000.0 * t_eval / len(ye), 4),
    }


def main():
    out: dict[str, Any] = {"regression_markets": {}, "binary_markets": {}}

    print("=== CAPYMOA SGBR/SOKNL vs OnlineMNMK — REAL FINANCIAL REGRESSION (5d LAG) ===")
    for name in ["us_equities_vol_panel", "macro_credit_bonds_vol"]:
        X, y, cats, meta = load_real_finance_dataset(name)
        meta.pop("dates", None)
        n_init = int(len(y) * 0.25)
        lag = int(meta["settlement_lag_rows"])
        bs = int(meta["batch_size"])
        res_sgbr = eval_capymoa_delayed_reg(X, y, n_init, lag, bs, lambda sc: StreamingGradientBoostedRegression(schema=sc, random_seed=42))
        res_soknl = eval_capymoa_delayed_reg(X, y, n_init, lag, bs, lambda sc: SOKNL(schema=sc, random_seed=42, ensemble_size=30))
        res_om = eval_online_mnmk_delayed(X, y, cats, "regression", n_init, lag, bs)
        out["regression_markets"][name] = {
            "date_span": meta["date_span"],
            "CapyMOA SGBR": res_sgbr,
            "CapyMOA SOKNL": res_soknl,
            "OnlineMNMK-Reg (Frozen)": res_om,
        }
        print(
            f"  {name:26s} | SGBR={res_sgbr['rmse']:.4f} ({res_sgbr['ms_per_row']:.2f}ms) | "
            f"SOKNL={res_soknl['rmse']:.4f} ({res_soknl['ms_per_row']:.2f}ms) | "
            f"OnlineMNMK={res_om['rmse']:.4f} ({res_om['ms_per_row']:.2f}ms)"
        )

    print("\n=== CAPYMOA SGBT vs OnlineMNMK — REAL FINANCIAL TAIL-RISK CLASSIFICATION (5d LAG) ===")
    for name in ["equity_tail_risk_alert", "equity_cross_sectional_alpha"]:
        X, y, cats, meta = load_real_finance_dataset(name)
        meta.pop("dates", None)
        n_init = int(len(y) * 0.25)
        lag = int(meta["settlement_lag_rows"])
        bs = int(meta["batch_size"])
        res_sgbt = eval_capymoa_delayed_clf(X, y, n_init, lag, bs)
        res_om = eval_online_mnmk_delayed(X, y, cats, "binary", n_init, lag, bs)
        out["binary_markets"][name] = {
            "date_span": meta["date_span"],
            "CapyMOA SGBT": res_sgbt,
            "OnlineMNMK (Frozen)": res_om,
        }
        print(
            f"  {name:28s} | SGBT={res_sgbt['ll']:.4f}/{res_sgbt['auc']:.4f} ({res_sgbt['ms_per_row']:.2f}ms) | "
            f"OnlineMNMK={res_om['ll']:.4f}/{res_om['auc']:.4f} ({res_om['ms_per_row']:.2f}ms)"
        )

    Path("results_capymoa_finance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nFINANCE_JSON_START")
    print(json.dumps(out, indent=2))
    print("FINANCE_JSON_END")


if __name__ == "__main__":
    main()
