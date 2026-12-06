"""Full 8-Dataset Kill-Test for Program 4 (Worker 3 — Frozen TabPFN-v2 + U-RMA).

Evaluates ONE single zero-tuning RepresentationAdapter config across 8 REAL datasets
(4 Binary Classification + 4 Regression, spanning Real Financial Markets with strict
physical settlement lag, Classic Drifting Streams, and Zero-Drift Stationary Controls):

Binary Classification (4):
  1. electricity              (OpenML 151, NSW power market 30-min drift, 45.3k rows)
  2. bank_marketing           (OpenML 1461, 2008-2010 macro crisis drift, 45.2k rows)
  3. equity_tail_risk_alert   (Suite F Finance, 16 US equities 5d tail-risk, 40k rows, 5d lag=80)
  4. house_16H_stationary     (OpenML 821 shuffled IID — Zero-Drift Binary Control, 22.8k rows)

Regression (4):
  5. bike_sharing_demand      (OpenML 42712, 2011->2012 hourly urban demand drift, 17.4k rows)
  6. us_equities_vol_panel    (Suite F Finance, 16 US equities 5d log-vol, 40k rows, 5d lag=80)
  7. crypto_hourly_vol        (Suite F Finance, BTC/ETH/SOL/BNB 24h log-vol, 36k rows, 24h lag=96)
  8. elevators_stationary     (OpenML 216 shuffled IID — Zero-Drift Regression Control, 16.6k rows)

Competitors (all strictly causal / prequential + fairly tuned):
  - Frozen TabPFN-v2 (n_ctx=2000, fit_mode='fit_with_cache')
  - TabPFN-v2 + U-RMA (Embed/Cos)    [phi = mean TabPFN-v2 embeddings, cosine]
  - TabPFN-v2 + U-RMA (Raw/Euclid)   [phi = raw tabular X, euclidean — ZERO extra GPU pass]
  - TabPFN-v2 + U-RMA (Hybrid/Cos)   [phi = [L2(emb), L2(robust_std(X))], cosine]
  - Sliding TabPFN-v2 (W=500)        [refit every settled batch]
  - Sliding TabPFN-v2 (W=1000)       [refit every settled batch]
  - Sliding TabPFN-v2 (W=2000)       [refit every settled batch]
  - Anchored-SW TabPFN-v2 (1k+1k)    [1000 initial anchor + 1000 recent settled rows, refit every batch]
  - Online Linear Residual Head      [Adam on TabPFN-v2 embeddings, LR swept over {1e-3, 1e-2, 5e-2, 1e-1}]
  - Frozen LGBM (Full) & LGBM (Full) + Leaf-RMA (v0.4)
  - Frozen LGBM (2k)   & LGBM (2k) + Leaf-RMA (v0.4)  [exact same 2,000-row budget as TabPFN-v2!]

Measures 4 axes:
  (a) Prequential Stream Performance (LogLoss/Acc/AUC or RMSE/MAE/R2/QLIKE)
  (b) Original-Domain Retention (Catastrophic Forgetting on untouched initial-domain holdout)
  (c) Hardware-synchronized Wall-Clock Latency Breakdown (base_fwd vs emb_fwd vs predict vs update)
  (d) Dedicated 3-Mode Exact Unlearning Benchmark (Immediate, Interleaved, Full-Buffer Capacity)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

from residual_memory_adapter import (
    RepresentationAdapter,
    ResidualMemoryAdapter,
    UniversalExpertSpec,
    binary_logloss,
    sigmoid,
)

# Import repo finance loader cleanly without modifying files outside benchmarks/foundation/tfm/
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "tabular" / "finance"))
from real_market_data import load_real_finance_dataset  # noqa: E402

from tfm_models import (  # noqa: E402
    OnlineLinearResidualHead,
    RobustRawNormalizer,
    SupervisedWeightedRawScaler,
    UniversalSafetyHedge,
    compute_representation_geometry,
    fit_lgb_binary,
    fit_lgb_regression,
    l2_norm,
    proba_to_margin,
    qlike_from_log_vol,
)

GLOBAL_ONLY_EXPERTS = (
    UniversalExpertSpec("frozen_base", "frozen", global_hl=0.0),
    UniversalExpertSpec("global_fast", "global", global_hl=200.0),
    UniversalExpertSpec("global_med", "global", global_hl=800.0),
)

OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "results_tfm_killtest.json"

LRS = [1e-3, 1e-2, 5e-2, 1e-1]
SW_WINDOWS = [500, 1000, 2000]
N_CTX_FROZEN = 2000
WINDOW_SIZE = 5000


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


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


def load_dataset(name: str) -> tuple[np.ndarray, np.ndarray, list[int], dict[str, Any]]:
    if name in ("equity_tail_risk_alert", "us_equities_vol_panel", "crypto_hourly_vol"):
        X, y, cats, meta = load_real_finance_dataset(name)
        meta["init_frac"] = 0.25
        # Use 1-month (320 = 20 trading days * 16 stocks) for equities (lag=80=5d)
        # and 4-day (384 = 96h * 4 coins) for crypto (lag=96=24h) while STRICTLY
        # enforcing exact physical settlement lag via FIFO queue across 100% of rows!
        if name == "equity_tail_risk_alert":
            meta["batch_size"] = 320
        elif name == "us_equities_vol_panel":
            meta["batch_size"] = 400
        elif name == "crypto_hourly_vol":
            meta["batch_size"] = 480
        meta["is_finance"] = True
        return X, y, cats, meta

    meta: dict[str, Any] = {"name": name, "settlement_lag_rows": 0, "is_finance": False, "dates": None}
    if name == "electricity":
        d = fetch_openml(data_id=151, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str).str.upper() == "UP").astype(np.float64).to_numpy()
        meta.update({"task": "binary", "init_frac": 0.20, "batch_size": 400, "regime": "NSW power market 30-min temporal + seasonal drift"})
    elif name == "bank_marketing":
        d = fetch_openml(data_id=1461, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "2").astype(np.float64).to_numpy()
        meta.update({"task": "binary", "init_frac": 0.20, "batch_size": 400, "regime": "2008-2010 macroeconomic crisis drift"})
    elif name == "house_16H_stationary":
        d = fetch_openml(data_id=821, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = (d.target.astype(str) == "P").astype(np.float64).to_numpy()
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
        meta.update({"task": "binary", "init_frac": 0.20, "batch_size": 250, "regime": "Zero-drift stationary binary control"})
    elif name == "bike_sharing_demand":
        d = fetch_openml(data_id=42712, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        meta.update({"task": "regression", "init_frac": 0.20, "batch_size": 200, "regime": "2011->2012 hourly urban demand growth + seasonal drift", "unit": "bikes/hr"})
    elif name == "elevators_stationary":
        d = fetch_openml(data_id=216, as_frame=True, parser="liac-arff")
        X, cats = _df_to_numpy(d.data)
        y = pd.to_numeric(d.target, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64, copy=True) * 1000.0
        perm = np.random.default_rng(42).permutation(len(y))
        X, y = X[perm], y[perm]
        meta.update({"task": "regression", "init_frac": 0.20, "batch_size": 200, "regime": "Zero-drift stationary regression control", "unit": "goal*1e3"})
    else:
        raise ValueError(f"Unknown dataset: {name}")

    meta["n_total"] = int(len(y))
    meta["n_features"] = int(X.shape[1])
    if meta["task"] == "binary":
        meta["pos_rate"] = round(float(np.mean(y)), 4)
    else:
        meta["y_std"] = round(float(np.std(y)), 4)
    return X, y, cats, meta


def _make_tabpfn(task: str, fit_mode: str, seed: int = 42):
    cls = TabPFNClassifier if task == "binary" else TabPFNRegressor
    return cls.create_default_for_version(
        ModelVersion.V2, device="cuda", fit_mode=fit_mode, random_state=seed
    )


def _tabpfn_predict_margin(model, X: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (raw_prediction_or_prob, margin_m0)."""
    if task == "binary":
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        return p, proba_to_margin(p)
    pred = np.asarray(model.predict(X), dtype=np.float64).ravel()
    return pred, pred


def _eval_metric(y_true: np.ndarray, y_pred: np.ndarray, task: str, is_log_vol: bool = False) -> dict[str, float]:
    if task == "binary":
        ll = float(binary_logloss(y_true, y_pred))
        acc = float(np.mean((y_pred >= 0.5) == y_true))
        try:
            auc = float(roc_auc_score(y_true, y_pred))
        except Exception:
            auc = float("nan")
        return {"logloss": round(ll, 5), "accuracy": round(acc, 5), "auc": round(auc, 5)}
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    out = {"rmse": round(rmse, 5), "mae": round(mae, 5), "r2": round(r2, 5)}
    if is_log_vol:
        out["qlike"] = round(qlike_from_log_vol(y_true, y_pred), 5)
    return out


def run_single_dataset(name: str) -> dict[str, Any]:
    print(f"\n{'='*78}\nDATASET: {name}\n{'='*78}", flush=True)
    X, y, cats, meta = load_dataset(name)
    dates = meta.pop("dates", None)
    task = meta["task"]
    lag = int(meta["settlement_lag_rows"])
    bs = int(meta["batch_size"])
    n = len(y)
    n_init = int(n * float(meta["init_frac"]))
    n_train_end = max(500, n_init - lag)
    is_log_vol = name in ("us_equities_vol_panel", "crypto_hourly_vol")

    # Split 0..n_train_end into: train pool (first 85%) + val_seed (last 15%).
    # Carve out 500 untouched Original-Domain Retention rows from train pool!
    es = int(0.85 * n_train_end)
    rng = np.random.default_rng(42)
    n_ret = min(500, max(200, int(0.12 * es)))
    ret_idx = np.sort(rng.choice(es, size=n_ret, replace=False))
    tr_mask = np.ones(es, dtype=bool)
    tr_mask[ret_idx] = False
    tr_idx = np.flatnonzero(tr_mask)

    X_tr_full, y_tr_full = X[tr_idx], y[tr_idx]
    X_ret, y_ret = X[ret_idx], y[ret_idx]
    val_X, val_y = X[es:n_train_end], y[es:n_train_end]
    val_t = np.arange(es, n_train_end, dtype=np.float64)

    n_ctx = min(N_CTX_FROZEN, len(X_tr_full))
    X_tr_2k, y_tr_2k = X_tr_full[-n_ctx:], y_tr_full[-n_ctx:]
    y_fit_2k = y_tr_2k.astype(int) if task == "binary" else y_tr_2k

    print(
        f"  task={task} | n={n} d={X.shape[1]} | n_init={n_init} lag={lag} bs={bs} | "
        f"n_tr_full={len(X_tr_full)} n_ctx={n_ctx} n_ret={len(X_ret)} n_val={len(val_X)} n_stream={n - n_init}",
        flush=True,
    )

    # 1. Fit Frozen TabPFN-v2 ONCE with GPU KV-cache
    _sync()
    t0 = time.perf_counter()
    frozen_tab = _make_tabpfn(task, fit_mode="fit_with_cache", seed=42)
    frozen_tab.fit(X_tr_2k, y_fit_2k)
    _sync()
    t_frozen_fit = time.perf_counter() - t0
    print(f"  Frozen TabPFN-v2 fit+KV-cache ({n_ctx} rows): {t_frozen_fit:.2f}s", flush=True)

    # 2. Fit Frozen LightGBM (Full & equal-2k)
    if task == "binary":
        lgb_full = fit_lgb_binary(X_tr_full, y_tr_full, val_X, val_y, cats, seed=42)
        lgb_2k = fit_lgb_binary(X_tr_2k, y_tr_2k, val_X, val_y, cats, seed=42)
    else:
        lgb_full = fit_lgb_regression(X_tr_full, y_tr_full, val_X, val_y, cats, seed=42)
        lgb_2k = fit_lgb_regression(X_tr_2k, y_tr_2k, val_X, val_y, cats, seed=42)

    om_lgb_full = ResidualMemoryAdapter(lgb_full, X_tr_full, task=task, cat_features=cats, window_size=WINDOW_SIZE, seed=42)
    om_lgb_full.update(val_X, val_y, t=val_t, update_meta=False)
    om_lgb_2k = ResidualMemoryAdapter(lgb_2k, X_tr_2k, task=task, cat_features=cats, window_size=WINDOW_SIZE, seed=42)
    om_lgb_2k.update(val_X, val_y, t=val_t, update_meta=False)

    # 3. Warm-seed U-RMA variants on val_X (zero leakage!) + log unified geometry invariants
    _, val_m0 = _tabpfn_predict_margin(frozen_tab, val_X, task)
    val_emb_all = frozen_tab.get_embeddings(val_X).astype(np.float32)  # (8, n_val, 192)
    val_emb = val_emb_all.mean(axis=0).astype(np.float32)
    raw_norm = RobustRawNormalizer(X_tr_full)
    rel_scaler = SupervisedWeightedRawScaler(X_tr_full, y_tr_full)
    val_rel = rel_scaler.transform(val_X)
    val_hyb = np.hstack([l2_norm(val_emb), raw_norm.transform_unit(val_X)]).astype(np.float32)

    geom_stats = {
        "emb_mean_192": compute_representation_geometry(val_emb, val_m0),
        "emb_single0_192": compute_representation_geometry(val_emb_all[0], val_m0),
        "raw_X": compute_representation_geometry(val_X, val_m0),
    }
    print(
        f"  Geometry | emb_mean: eff_rank={geom_stats['emb_mean_192']['eff_rank']}, R2(m0)={geom_stats['emb_mean_192']['r2_explained_by_m0']:.3f} | "
        f"emb_single0: eff_rank={geom_stats['emb_single0_192']['eff_rank']}, R2(m0)={geom_stats['emb_single0_192']['r2_explained_by_m0']:.3f} | "
        f"raw_X: R2(m0)={geom_stats['raw_X']['r2_explained_by_m0']:.3f}",
        flush=True,
    )

    rma_global = RepresentationAdapter(task=task, metric="euclidean", window_size=WINDOW_SIZE, experts=GLOBAL_ONLY_EXPERTS)
    rma_global.update(val_X, val_m0, val_y, t=val_t, update_meta=False)

    rma_emb = RepresentationAdapter(task=task, metric="cosine", window_size=WINDOW_SIZE)
    rma_emb.update(val_emb, val_m0, val_y, t=val_t, update_meta=False)

    rma_raw = RepresentationAdapter(task=task, metric="euclidean", window_size=WINDOW_SIZE)
    rma_raw.update(val_X, val_m0, val_y, t=val_t, update_meta=False)

    rma_rel = RepresentationAdapter(task=task, metric="euclidean", window_size=WINDOW_SIZE)
    rma_rel.update(val_rel, val_m0, val_y, t=val_t, update_meta=False)

    rma_hyb = RepresentationAdapter(task=task, metric="cosine", window_size=WINDOW_SIZE)
    rma_hyb.update(val_hyb, val_m0, val_y, t=val_t, update_meta=False)

    safety_hedge = UniversalSafetyHedge(task=task, eta=0.05, fixed_share_rate=1e-4, init_w=0.5)

    # 4. Online Linear Residual Head (4-LR sweep)
    y_scale = float(np.std(y_tr_full)) if task == "regression" else 1.0
    lin_heads = {
        lr: OnlineLinearResidualHead(val_emb.shape[1], task=task, lr=lr, y_scale=y_scale)
        for lr in LRS
    }

    # 5. Sliding-Window TabPFN-v2 (W=500, 1000, 2000) + Anchored-SW TabPFN-v2 (1000 init + 1000 recent)
    sw_models = {w: _make_tabpfn(task, fit_mode="fit_preprocessors", seed=42) for w in SW_WINDOWS}
    anch_model = _make_tabpfn(task, fit_mode="fit_preprocessors", seed=42)

    # Initial sliding window buffer = newest rows from X[:n_train_end] (excluding retention holdout!)
    init_settled_X = np.vstack([X_tr_full, val_X])
    init_settled_y = np.concatenate([y_tr_full, val_y])
    anchor_n = min(1000, len(X_tr_full))
    anch_idx = np.linspace(0, len(X_tr_full) - 1, anchor_n, dtype=int)
    X_anchor = X_tr_full[anch_idx].copy()
    y_anchor = (y_tr_full[anch_idx].astype(int) if task == "binary" else y_tr_full[anch_idx]).copy()

    hist_X = init_settled_X[-max(SW_WINDOWS) :].copy()
    hist_y = (init_settled_y[-max(SW_WINDOWS) :].astype(int) if task == "binary" else init_settled_y[-max(SW_WINDOWS) :]).copy()

    for w in SW_WINDOWS:
        sw_models[w].fit(hist_X[-w:], hist_y[-w:])
    anch_X0 = np.vstack([X_anchor, hist_X[-min(1000, len(hist_X)) :]])
    anch_y0 = np.concatenate([y_anchor, hist_y[-min(1000, len(hist_y)) :]])
    anch_model.fit(anch_X0, anch_y0)

    methods = [
        "Frozen TabPFN-v2",
        "TabPFN-v2 + Global-Recal-Only",
        "TabPFN-v2 + U-RMA (Embed/Cos)",
        "TabPFN-v2 + U-RMA (Raw/Euclid)",
        "TabPFN-v2 + U-RMA (RelWt-Raw/Euc)",
        "TabPFN-v2 + U-RMA (Raw+SafetyEnv)",
        "TabPFN-v2 + U-RMA (Hybrid/Cos)",
        *[f"Sliding TabPFN-v2 (W={w})" for w in SW_WINDOWS],
        "Anchored-SW TabPFN-v2 (1k+1k)",
        *[f"Online Linear Head (lr={lr})" for lr in LRS],
        "Frozen LGBM (Full)",
        "LGBM (Full) + Leaf-RMA (v0.4)",
        "Frozen LGBM (2k)",
        "LGBM (2k) + Leaf-RMA (v0.4)",
    ]
    preds: dict[str, list[np.ndarray]] = {m: [] for m in methods}
    times_pred: dict[str, float] = {m: 0.0 for m in methods}
    times_upd: dict[str, float] = {m: 0.0 for m in methods}
    t_base_fwd_total = 0.0
    t_emb_fwd_total = 0.0
    ys_eval: list[np.ndarray] = []
    dates_eval: list[np.ndarray] = []

    # Strictly causal FIFO physical settlement queue!
    # Queue entries: (settle_row_idx, Xb, yb, tb, m0_tab, emb_b, emb_b_norm, hyb_b, d_emb, d_raw, d_hyb, d_lgbf, d_lgb2)
    pending: deque[tuple[Any, ...]] = deque()

    n_batches = (n - n_init + bs - 1) // bs
    for bi, s in enumerate(range(n_init, n, bs)):
        e = min(s + bs, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)

        # --- 1. REVEAL ONLY PHYSICALLY SETTLED LABELS (settle_idx <= s) ---
        settled_any = False
        while pending and pending[0][0] <= s:
            (
                _, pX, pX_rel, py, pt, pm0, p_frz_s, p_raw_s,
                pemb, pemb_n, phyb, dg, de, dr, drel, dh, dlf, dl2,
            ) = pending.popleft()
            settled_any = True

            t0 = time.perf_counter()
            rma_global.update(pX, pm0, py, t=pt, expert_preds=dg)
            times_upd["TabPFN-v2 + Global-Recal-Only"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            rma_emb.update(pemb, pm0, py, t=pt, expert_preds=de)
            times_upd["TabPFN-v2 + U-RMA (Embed/Cos)"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            rma_raw.update(pX, pm0, py, t=pt, expert_preds=dr)
            t_raw_u = time.perf_counter() - t0
            times_upd["TabPFN-v2 + U-RMA (Raw/Euclid)"] += t_raw_u

            t0 = time.perf_counter()
            safety_hedge.observe(p_frz_s, p_raw_s, py)
            times_upd["TabPFN-v2 + U-RMA (Raw+SafetyEnv)"] += t_raw_u + (time.perf_counter() - t0)

            t0 = time.perf_counter()
            rma_rel.update(pX_rel, pm0, py, t=pt, expert_preds=drel)
            times_upd["TabPFN-v2 + U-RMA (RelWt-Raw/Euc)"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            rma_hyb.update(phyb, pm0, py, t=pt, expert_preds=dh)
            times_upd["TabPFN-v2 + U-RMA (Hybrid/Cos)"] += time.perf_counter() - t0

            for lr in LRS:
                key = f"Online Linear Head (lr={lr})"
                t0 = time.perf_counter()
                lin_heads[lr].update(pemb_n, pm0, py)
                times_upd[key] += time.perf_counter() - t0

            t0 = time.perf_counter()
            om_lgb_full.update(pX, py, t=pt, expert_preds=dlf)
            times_upd["LGBM (Full) + Leaf-RMA (v0.4)"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            om_lgb_2k.update(pX, py, t=pt, expert_preds=dl2)
            times_upd["LGBM (2k) + Leaf-RMA (v0.4)"] += time.perf_counter() - t0

            py_sw = py.astype(int) if task == "binary" else py
            hist_X = np.vstack([hist_X, pX])[-max(SW_WINDOWS) :]
            hist_y = np.concatenate([hist_y, py_sw])[-max(SW_WINDOWS) :]

        if settled_any:
            for w in SW_WINDOWS:
                key = f"Sliding TabPFN-v2 (W={w})"
                _sync()
                t0 = time.perf_counter()
                sw_models[w].fit(hist_X[-w:], hist_y[-w:])
                _sync()
                times_upd[key] += time.perf_counter() - t0

            _sync()
            t0 = time.perf_counter()
            anch_model.fit(
                np.vstack([X_anchor, hist_X[-min(1000, len(hist_X)) :]]),
                np.concatenate([y_anchor, hist_y[-min(1000, len(hist_y)) :]]),
            )
            _sync()
            times_upd["Anchored-SW TabPFN-v2 (1k+1k)"] += time.perf_counter() - t0

        # --- 2. STRICTLY PREQUENTIAL PREDICTIONS (BEFORE SEEING yb!) ---
        _sync()
        t0 = time.perf_counter()
        p_tab, m0_tab = _tabpfn_predict_margin(frozen_tab, Xb, task)
        _sync()
        t_base_fwd = time.perf_counter() - t0
        t_base_fwd_total += t_base_fwd

        _sync()
        t0 = time.perf_counter()
        emb_b = frozen_tab.get_embeddings(Xb).mean(axis=0).astype(np.float32)
        _sync()
        t_emb_fwd = time.perf_counter() - t0
        t_emb_fwd_total += t_emb_fwd

        emb_b_norm = l2_norm(emb_b)
        Xb_rel = rel_scaler.transform(Xb)
        hyb_b = np.hstack([emb_b_norm, raw_norm.transform_unit(Xb)]).astype(np.float32)

        times_pred["Frozen TabPFN-v2"] += t_base_fwd
        preds["Frozen TabPFN-v2"].append(p_tab)

        t0 = time.perf_counter()
        p_glob, d_glob = rma_global.predict_with_diagnostics(Xb, m0_tab, t=tb)
        times_pred["TabPFN-v2 + Global-Recal-Only"] += time.perf_counter() - t0
        preds["TabPFN-v2 + Global-Recal-Only"].append(p_glob)

        t0 = time.perf_counter()
        p_emb, d_emb = rma_emb.predict_with_diagnostics(emb_b, m0_tab, t=tb)
        times_pred["TabPFN-v2 + U-RMA (Embed/Cos)"] += time.perf_counter() - t0
        preds["TabPFN-v2 + U-RMA (Embed/Cos)"].append(p_emb)

        t0 = time.perf_counter()
        p_raw, d_raw = rma_raw.predict_with_diagnostics(Xb, m0_tab, t=tb)
        t_raw_p = time.perf_counter() - t0
        times_pred["TabPFN-v2 + U-RMA (Raw/Euclid)"] += t_raw_p
        preds["TabPFN-v2 + U-RMA (Raw/Euclid)"].append(p_raw)

        t0 = time.perf_counter()
        p_safe = safety_hedge.mix(p_tab, p_raw)
        times_pred["TabPFN-v2 + U-RMA (Raw+SafetyEnv)"] += t_raw_p + (time.perf_counter() - t0)
        preds["TabPFN-v2 + U-RMA (Raw+SafetyEnv)"].append(p_safe)

        t0 = time.perf_counter()
        p_rel, d_rel = rma_rel.predict_with_diagnostics(Xb_rel, m0_tab, t=tb)
        times_pred["TabPFN-v2 + U-RMA (RelWt-Raw/Euc)"] += time.perf_counter() - t0
        preds["TabPFN-v2 + U-RMA (RelWt-Raw/Euc)"].append(p_rel)

        t0 = time.perf_counter()
        p_hyb, d_hyb = rma_hyb.predict_with_diagnostics(hyb_b, m0_tab, t=tb)
        times_pred["TabPFN-v2 + U-RMA (Hybrid/Cos)"] += time.perf_counter() - t0
        preds["TabPFN-v2 + U-RMA (Hybrid/Cos)"].append(p_hyb)

        for w in SW_WINDOWS:
            key = f"Sliding TabPFN-v2 (W={w})"
            _sync()
            t0 = time.perf_counter()
            p_sw, _ = _tabpfn_predict_margin(sw_models[w], Xb, task)
            _sync()
            times_pred[key] += time.perf_counter() - t0
            preds[key].append(p_sw)

        _sync()
        t0 = time.perf_counter()
        p_anch, _ = _tabpfn_predict_margin(anch_model, Xb, task)
        _sync()
        times_pred["Anchored-SW TabPFN-v2 (1k+1k)"] += time.perf_counter() - t0
        preds["Anchored-SW TabPFN-v2 (1k+1k)"].append(p_anch)

        for lr in LRS:
            key = f"Online Linear Head (lr={lr})"
            t0 = time.perf_counter()
            p_lh = lin_heads[lr].predict(emb_b_norm, m0_tab)
            times_pred[key] += time.perf_counter() - t0
            preds[key].append(p_lh)

        # LightGBM baselines
        t0 = time.perf_counter()
        if task == "binary":
            p_lf = sigmoid(lgb_full.predict(Xb, raw_score=True))
        else:
            p_lf = lgb_full.predict(Xb)
        times_pred["Frozen LGBM (Full)"] += time.perf_counter() - t0
        preds["Frozen LGBM (Full)"].append(p_lf)

        t0 = time.perf_counter()
        p_lfr, d_lfr = om_lgb_full.predict_with_diagnostics(Xb, t=tb)
        times_pred["LGBM (Full) + Leaf-RMA (v0.4)"] += time.perf_counter() - t0
        preds["LGBM (Full) + Leaf-RMA (v0.4)"].append(p_lfr)

        t0 = time.perf_counter()
        if task == "binary":
            p_l2 = sigmoid(lgb_2k.predict(Xb, raw_score=True))
        else:
            p_l2 = lgb_2k.predict(Xb)
        times_pred["Frozen LGBM (2k)"] += time.perf_counter() - t0
        preds["Frozen LGBM (2k)"].append(p_l2)

        t0 = time.perf_counter()
        p_l2r, d_l2r = om_lgb_2k.predict_with_diagnostics(Xb, t=tb)
        times_pred["LGBM (2k) + Leaf-RMA (v0.4)"] += time.perf_counter() - t0
        preds["LGBM (2k) + Leaf-RMA (v0.4)"].append(p_l2r)

        ys_eval.append(yb)
        if dates is not None:
            dates_eval.append(dates[s:e])

        # --- 3. ENQUEUE FOR PHYSICAL SETTLEMENT AT e + lag ---
        settle_idx = e + lag
        use_cached_exp = lag == 0
        pending.append((
            settle_idx,
            Xb,
            Xb_rel,
            yb,
            tb,
            m0_tab,
            p_tab,
            p_raw,
            emb_b,
            emb_b_norm,
            hyb_b,
            d_glob.get("expert_preds") if use_cached_exp else None,
            d_emb.get("expert_preds") if use_cached_exp else None,
            d_raw.get("expert_preds") if use_cached_exp else None,
            d_rel.get("expert_preds") if use_cached_exp else None,
            d_hyb.get("expert_preds") if use_cached_exp else None,
            d_lfr.get("expert_preds") if use_cached_exp else None,
            d_l2r.get("expert_preds") if use_cached_exp else None,
        ))

        if (bi + 1) % max(1, n_batches // 4) == 0 or bi == n_batches - 1:
            yt = np.concatenate(ys_eval)
            m_key = "logloss" if task == "binary" else "rmse"
            v_frz = _eval_metric(yt, np.concatenate(preds["Frozen TabPFN-v2"]), task)[m_key]
            v_glo = _eval_metric(yt, np.concatenate(preds["TabPFN-v2 + Global-Recal-Only"]), task)[m_key]
            v_raw = _eval_metric(yt, np.concatenate(preds["TabPFN-v2 + U-RMA (Raw/Euclid)"]), task)[m_key]
            v_rel = _eval_metric(yt, np.concatenate(preds["TabPFN-v2 + U-RMA (RelWt-Raw/Euc)"]), task)[m_key]
            v_sw2 = _eval_metric(yt, np.concatenate(preds["Sliding TabPFN-v2 (W=2000)"]), task)[m_key]
            print(
                f"  Batch {bi+1:3d}/{n_batches} | Frozen={v_frz:.4f} | Glob={v_glo:.4f} | "
                f"RawRMA={v_raw:.4f} | RelWt={v_rel:.4f} | SW2k={v_sw2:.4f}",
                flush=True,
            )

    y_all = np.concatenate(ys_eval)

    # --- 4. ORIGINAL-DOMAIN RETENTION (FORGETTING!) EVALUATION AT END OF STREAM ---
    p_ret_tab, m0_ret_tab = _tabpfn_predict_margin(frozen_tab, X_ret, task)
    emb_ret = frozen_tab.get_embeddings(X_ret).mean(axis=0).astype(np.float32)
    emb_ret_norm = l2_norm(emb_ret)
    X_ret_rel = rel_scaler.transform(X_ret)
    hyb_ret = np.hstack([emb_ret_norm, raw_norm.transform_unit(X_ret)]).astype(np.float32)
    t_ret_now = np.full(len(y_ret), float(n), dtype=np.float64)

    p_ret_raw = rma_raw.predict_with_diagnostics(X_ret, m0_ret_tab, t=t_ret_now)[0]
    ret_preds: dict[str, np.ndarray] = {
        "Frozen TabPFN-v2": p_ret_tab,
        "TabPFN-v2 + Global-Recal-Only": rma_global.predict_with_diagnostics(X_ret, m0_ret_tab, t=t_ret_now)[0],
        "TabPFN-v2 + U-RMA (Embed/Cos)": rma_emb.predict_with_diagnostics(emb_ret, m0_ret_tab, t=t_ret_now)[0],
        "TabPFN-v2 + U-RMA (Raw/Euclid)": p_ret_raw,
        "TabPFN-v2 + U-RMA (RelWt-Raw/Euc)": rma_rel.predict_with_diagnostics(X_ret_rel, m0_ret_tab, t=t_ret_now)[0],
        "TabPFN-v2 + U-RMA (Raw+SafetyEnv)": safety_hedge.mix(p_ret_tab, p_ret_raw),
        "TabPFN-v2 + U-RMA (Hybrid/Cos)": rma_hyb.predict_with_diagnostics(hyb_ret, m0_ret_tab, t=t_ret_now)[0],
        "Anchored-SW TabPFN-v2 (1k+1k)": _tabpfn_predict_margin(anch_model, X_ret, task)[0],
        "Frozen LGBM (Full)": sigmoid(lgb_full.predict(X_ret, raw_score=True)) if task == "binary" else lgb_full.predict(X_ret),
        "LGBM (Full) + Leaf-RMA (v0.4)": om_lgb_full.predict_with_diagnostics(X_ret, t=t_ret_now)[0],
        "Frozen LGBM (2k)": sigmoid(lgb_2k.predict(X_ret, raw_score=True)) if task == "binary" else lgb_2k.predict(X_ret),
        "LGBM (2k) + Leaf-RMA (v0.4)": om_lgb_2k.predict_with_diagnostics(X_ret, t=t_ret_now)[0],
    }
    for w in SW_WINDOWS:
        ret_preds[f"Sliding TabPFN-v2 (W={w})"] = _tabpfn_predict_margin(sw_models[w], X_ret, task)[0]
    for lr in LRS:
        ret_preds[f"Online Linear Head (lr={lr})"] = lin_heads[lr].predict(emb_ret_norm, m0_ret_tab)

    # Verify instant disable() rollback = bit-exact 0.0 forgetting!
    rma_raw.disable()
    p_ret_disabled = rma_raw.predict_with_diagnostics(X_ret, m0_ret_tab, t=t_ret_now)[0]
    rma_raw.enable()
    disable_max_diff = float(np.max(np.abs(p_ret_disabled - p_ret_tab)))

    # Assemble metrics + end-to-end wall-clock latency breakdown
    method_results: dict[str, Any] = {}
    for m in methods:
        p_all = np.concatenate(preds[m])
        stream_m = _eval_metric(y_all, p_all, task, is_log_vol=is_log_vol)
        ret_m = _eval_metric(y_ret, ret_preds[m], task, is_log_vol=is_log_vol)

        # End-to-end wall time including required Frozen TabPFN forward passes
        if m in (
            "TabPFN-v2 + Global-Recal-Only",
            "TabPFN-v2 + U-RMA (Raw/Euclid)",
            "TabPFN-v2 + U-RMA (RelWt-Raw/Euc)",
            "TabPFN-v2 + U-RMA (Raw+SafetyEnv)",
        ):
            e2e_pred = t_base_fwd_total + times_pred[m]
        elif m in ("TabPFN-v2 + U-RMA (Embed/Cos)", "TabPFN-v2 + U-RMA (Hybrid/Cos)") or m.startswith("Online Linear Head"):
            e2e_pred = t_base_fwd_total + t_emb_fwd_total + times_pred[m]
        else:
            e2e_pred = times_pred[m]
        e2e_total = e2e_pred + times_upd[m]

        method_results[m] = {
            "stream": stream_m,
            "retention_active": ret_m,
            "latency": {
                "e2e_total_s": round(e2e_total, 2),
                "e2e_ms_per_batch": round(1000.0 * e2e_total / max(n_batches, 1), 2),
                "adapter_or_pred_ms_per_batch": round(1000.0 * times_pred[m] / max(n_batches, 1), 2),
                "update_ms_per_batch": round(1000.0 * times_upd[m] / max(n_batches, 1), 2),
            },
        }

    # Yearly breakdown for US equity finance datasets
    yearly_breakdown = []
    if dates_eval and name in ("us_equities_vol_panel", "equity_tail_risk_alert"):
        d_all = np.concatenate(dates_eval)
        years = np.array([str(x)[:4] for x in d_all])
        m_key = "logloss" if task == "binary" else "rmse"
        for yr in sorted(set(years.tolist())):
            mk = years == yr
            if int(np.sum(mk)) < 100:
                continue
            row = {"year": yr, "n": int(np.sum(mk))}
            for label, key_m in [
                ("frozen_tabpfn", "Frozen TabPFN-v2"),
                ("raw_urma", "TabPFN-v2 + U-RMA (Raw/Euclid)"),
                ("hyb_urma", "TabPFN-v2 + U-RMA (Hybrid/Cos)"),
                ("sw2000", "Sliding TabPFN-v2 (W=2000)"),
                ("anch_1k1k", "Anchored-SW TabPFN-v2 (1k+1k)"),
                ("lgb_rma", "LGBM (Full) + Leaf-RMA (v0.4)"),
            ]:
                p_yr = np.concatenate(preds[key_m])[mk]
                row[label] = _eval_metric(y_all[mk], p_yr, task)[m_key]
            yearly_breakdown.append(row)

    # Print concise summary table for this dataset
    m_key = "logloss" if task == "binary" else "rmse"
    print(f"\n  --- Summary: {name} ({task}, {len(y_all)} stream rows) ---", flush=True)
    print(f"  {'Method':34s} | {'Stream '+m_key:12s} | {'Ret '+m_key:11s} | {'E2E(s)':7s} | {'ms/b':7s}", flush=True)
    for m in methods:
        st_v = method_results[m]["stream"][m_key]
        rt_v = method_results[m]["retention_active"][m_key]
        tt = method_results[m]["latency"]["e2e_total_s"]
        msb = method_results[m]["latency"]["e2e_ms_per_batch"]
        print(f"  {m:34s} | {st_v:12.5f} | {rt_v:11.5f} | {tt:7.2f} | {msb:7.1f}", flush=True)

    return {
        "meta": {
            **meta,
            "n_init": n_init,
            "n_train_full": int(len(X_tr_full)),
            "n_ctx_frozen": int(n_ctx),
            "n_val_seed": int(len(val_X)),
            "n_retention": int(len(X_ret)),
            "n_stream_eval": int(len(y_all)),
            "n_batches": int(n_batches),
            "frozen_tabpfn_fit_s": round(t_frozen_fit, 3),
            "base_fwd_ms_per_batch": round(1000.0 * t_base_fwd_total / max(n_batches, 1), 2),
            "emb_fwd_ms_per_batch": round(1000.0 * t_emb_fwd_total / max(n_batches, 1), 2),
            "disable_rollback_max_diff": disable_max_diff,
        },
        "representation_geometry": geom_stats,
        "methods": method_results,
        "safety_hedge_final_w_adaptive": round(safety_hedge.adaptive_weight, 4),
        "expert_weights_final": {
            "embed_cos": rma_emb.report_weights(),
            "raw_euclid": rma_raw.report_weights(),
            "relwt_raw_euclid": rma_rel.report_weights(),
            "hybrid_cos": rma_hyb.report_weights(),
        },
        "yearly_breakdown": yearly_breakdown,
    }


def run_unlearning_suite() -> dict[str, Any]:
    """Dedicated 3-Mode Exact Unlearning Benchmark across Binary + Regression datasets."""
    print(f"\n{'='*78}\nDEDICATED 3-MODE EXACT UNLEARNING BENCHMARK\n{'='*78}", flush=True)
    unlearn_datasets = ["electricity", "equity_tail_risk_alert", "bike_sharing_demand", "us_equities_vol_panel"]
    out: dict[str, Any] = {}

    for name in unlearn_datasets:
        X, y, cats, meta = load_dataset(name)
        task = meta["task"]
        n_init = int(len(y) * float(meta["init_frac"]))
        n_ctx = min(N_CTX_FROZEN, int(0.8 * n_init))
        X_tr, y_tr = X[n_init - n_ctx : n_init], y[n_init - n_ctx : n_init]
        y_fit = y_tr.astype(int) if task == "binary" else y_tr

        tab = _make_tabpfn(task, fit_mode="fit_with_cache", seed=42)
        tab.fit(X_tr, y_fit)

        # Slice stream: clean1(1000), poison(500), clean2(1000), probe(300)
        base = n_init
        X_all = X[base : base + 2800]
        y_all = y[base : base + 2800]
        m0_list, emb_list = [], []
        for s in range(0, len(X_all), 400):
            _, m0_s = _tabpfn_predict_margin(tab, X_all[s : s + 400], task)
            m0_list.append(m0_s)
            emb_list.append(tab.get_embeddings(X_all[s : s + 400]).mean(axis=0).astype(np.float32))
        m0_all = np.concatenate(m0_list)
        emb_all = l2_norm(np.vstack(emb_list))
        t_all = np.arange(base, base + len(X_all), dtype=np.float64)

        X_c1, m_c1, e_c1, y_c1, t_c1 = X_all[0:1000], m0_all[0:1000], emb_all[0:1000], y_all[0:1000], t_all[0:1000]
        X_po, m_po, e_po, y_po_clean, t_po = X_all[1000:1500], m0_all[1000:1500], emb_all[1000:1500], y_all[1000:1500], t_all[1000:1500]
        if task == "binary":
            y_po = 1.0 - y_po_clean  # 100% label flip poison
        else:
            y_po = y_po_clean + 3.0 * float(np.std(y_tr))  # +3 sigma target corruption
        X_c2, m_c2, e_c2, y_c2, t_c2 = X_all[1500:2500], m0_all[1500:2500], emb_all[1500:2500], y_all[1500:2500], t_all[1500:2500]
        X_pr, m_pr, e_pr, y_pr, t_pr = X_all[2500:2800], m0_all[2500:2800], emb_all[2500:2800], y_all[2500:2800], t_all[2500:2800]

        m_key = "logloss" if task == "binary" else "rmse"
        y_scale = float(np.std(y_tr)) if task == "regression" else 1.0

        # Mode A: Immediate within-capacity eviction (clean1 -> poison -> evict) vs Clean Oracle + Online Linear Head + SW TabPFN
        oracle_a = RepresentationAdapter(task=task, metric="euclidean", window_size=WINDOW_SIZE)
        test_a = RepresentationAdapter(task=task, metric="euclidean", window_size=WINDOW_SIZE)
        lin_a_clean = OnlineLinearResidualHead(e_c1.shape[1], task=task, lr=1e-2, y_scale=y_scale)
        lin_a_pois = OnlineLinearResidualHead(e_c1.shape[1], task=task, lr=1e-2, y_scale=y_scale)
        for b in range(0, 1000, 250):
            oracle_a.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
            test_a.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
            lin_a_clean.update(e_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250])
            lin_a_pois.update(e_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250])

        p_ora_a = oracle_a.predict_with_diagnostics(X_pr, m_pr, t=t_pr)[0]
        pids_a = test_a.update(X_po, m_po, y_po, t=t_po)
        p_poi_a = test_a.predict_with_diagnostics(X_pr, m_pr, t=t_pr)[0]
        t0 = time.perf_counter()
        test_a.evict(pids_a)
        evict_ms_a = (time.perf_counter() - t0) * 1000.0
        p_ev_a = test_a.predict_with_diagnostics(X_pr, m_pr, t=t_pr)[0]

        # Online Linear Head poisoned (cannot selectively evict without full retrain!)
        lin_a_pois.update(e_po, m_po, y_po)
        p_lin_clean = lin_a_clean.predict(e_pr, m_pr)
        p_lin_pois = lin_a_pois.predict(e_pr, m_pr)

        # Sliding-Window TabPFN-v2 (W=1000) context refit latency for unlearning
        sw_u = _make_tabpfn(task, fit_mode="fit_preprocessors", seed=42)
        y_c1_sw = y_c1.astype(int) if task == "binary" else y_c1
        _sync()
        t0 = time.perf_counter()
        sw_u.fit(X_c1, y_c1_sw)
        _sync()
        sw_refit_ms = (time.perf_counter() - t0) * 1000.0

        # Mode B: Interleaved within-capacity eviction (clean1 -> poison -> clean2 -> evict) vs Clean Oracle
        oracle_b = RepresentationAdapter(task=task, metric="euclidean", window_size=WINDOW_SIZE)
        test_b = RepresentationAdapter(task=task, metric="euclidean", window_size=WINDOW_SIZE)
        for b in range(0, 1000, 250):
            oracle_b.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
            test_b.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
        pids_b = test_b.update(X_po, m_po, y_po, t=t_po)
        for b in range(0, 1000, 250):
            oracle_b.update(X_c2[b:b+250], m_c2[b:b+250], y_c2[b:b+250], t=t_c2[b:b+250])
            test_b.update(X_c2[b:b+250], m_c2[b:b+250], y_c2[b:b+250], t=t_c2[b:b+250])
        p_ora_b, d_ora_b = oracle_b.predict_with_diagnostics(X_pr, m_pr, t=t_pr)
        p_poi_b = test_b.predict_with_diagnostics(X_pr, m_pr, t=t_pr)[0]
        t0 = time.perf_counter()
        test_b.evict(pids_b)
        evict_ms_b = (time.perf_counter() - t0) * 1000.0
        p_ev_b, d_ev_b = test_b.predict_with_diagnostics(X_pr, m_pr, t=t_pr)

        # Mode C: Full-Buffer Capacity Eviction (window_size=1000 full -> +500 poison -> evict vs 500-row clean-surviving oracle)
        test_c = RepresentationAdapter(task=task, metric="euclidean", window_size=1000)
        surv_oracle_c = RepresentationAdapter(task=task, metric="euclidean", window_size=1000)
        for b in range(0, 1000, 250):
            test_c.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
        # Surviving rows after 500 poison rows displace oldest 500 clean rows = X_c1[500:1000]
        for b in range(500, 1000, 250):
            surv_oracle_c.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
        p_pre_c = test_c.predict_with_diagnostics(X_pr, m_pr, t=t_pr)[0]
        pids_c = test_c.update(X_po, m_po, y_po, t=t_po)
        test_c.evict(pids_c)
        p_ev_c, d_ev_c = test_c.predict_with_diagnostics(X_pr, m_pr, t=t_pr)
        p_surv_c, d_surv_c = surv_oracle_c.predict_with_diagnostics(X_pr, m_pr, t=t_pr)

        res = {
            "task": task,
            "metric": m_key,
            "mode_a_immediate_within_cap": {
                "urma_oracle": _eval_metric(y_pr, p_ora_a, task)[m_key],
                "urma_poisoned": _eval_metric(y_pr, p_poi_a, task)[m_key],
                "urma_post_evict": _eval_metric(y_pr, p_ev_a, task)[m_key],
                "urma_max_abs_diff": float(np.max(np.abs(p_ev_a - p_ora_a))),
                "urma_evict_ms": round(evict_ms_a, 3),
                "online_lin_clean": _eval_metric(y_pr, p_lin_clean, task)[m_key],
                "online_lin_poisoned_permanent": _eval_metric(y_pr, p_lin_pois, task)[m_key],
                "online_lin_max_abs_shift": float(np.max(np.abs(p_lin_pois - p_lin_clean))),
                "sw_tabpfn_refit_ms": round(sw_refit_ms, 2),
            },
            "mode_b_interleaved_within_cap": {
                "urma_oracle": _eval_metric(y_pr, p_ora_b, task)[m_key],
                "urma_poisoned": _eval_metric(y_pr, p_poi_b, task)[m_key],
                "urma_post_evict": _eval_metric(y_pr, p_ev_b, task)[m_key],
                "expert_preds_max_diff": float(np.max(np.abs(d_ev_b["expert_preds"] - d_ora_b["expert_preds"]))),
                "meta_weights_max_diff": float(np.max(np.abs(test_b.expert_weights_ - oracle_b.expert_weights_))),
                "pred_max_abs_diff": float(np.max(np.abs(p_ev_b - p_ora_b))),
                "urma_evict_ms": round(evict_ms_b, 3),
            },
            "mode_c_capacity_overflow": {
                "expert_preds_vs_surviving_oracle_max_diff": float(np.max(np.abs(d_ev_c["expert_preds"] - d_surv_c["expert_preds"]))),
                "pred_vs_pre_poison_max_diff": float(np.max(np.abs(p_ev_c - p_pre_c))),
                "pred_vs_surviving_oracle_max_diff": float(np.max(np.abs(p_ev_c - p_surv_c))),
            },
        }
        out[name] = res
        ma = res["mode_a_immediate_within_cap"]
        mb = res["mode_b_interleaved_within_cap"]
        mc = res["mode_c_capacity_overflow"]
        print(
            f"  {name:24s} | ModeA diff={ma['urma_max_abs_diff']:.2e} ({ma['urma_evict_ms']:.1f}ms vs SW {ma['sw_tabpfn_refit_ms']:.0f}ms; "
            f"LinHead perm {ma['online_lin_clean']:.4f}->{ma['online_lin_poisoned_permanent']:.4f}) | "
            f"ModeB exp_diff={mb['expert_preds_max_diff']:.2e} pred_diff={mb['pred_max_abs_diff']:.2e} | "
            f"ModeC vs_surv_exp={mc['expert_preds_vs_surviving_oracle_max_diff']:.2e}",
            flush=True,
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None, help="Subset of datasets to run")
    parser.add_argument("--unlearning", action="store_true", help="Run dedicated 3-mode unlearning suite")
    parser.add_argument("--all", action="store_true", help="Run all 8 datasets + unlearning")
    args = parser.parse_args()

    default_datasets = [
        "electricity",
        "bank_marketing",
        "equity_tail_risk_alert",
        "house_16H_stationary",
        "bike_sharing_demand",
        "us_equities_vol_panel",
        "crypto_hourly_vol",
        "elevators_stationary",
    ]

    if RESULTS_PATH.exists():
        all_results: dict[str, Any] = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        all_results = {
            "config": {
                "model": "TabPFN-v2 (tabpfn==10.3.0, ModelVersion.V2, cuda)",
                "n_ctx_frozen": N_CTX_FROZEN,
                "window_size": WINDOW_SIZE,
                "sw_windows": SW_WINDOWS,
                "online_lin_lrs": LRS,
                "adapter": "RepresentationAdapter (100% zero-tuning default config)",
            },
            "datasets": {},
            "unlearning_suite": {},
        }

    run_ds = default_datasets if (args.all or (args.datasets is None and not args.unlearning)) else (args.datasets or [])
    run_unlearn = args.all or args.unlearning or (args.datasets is None and not args.unlearning)

    t_start = time.perf_counter()
    for ds_name in run_ds:
        all_results["datasets"][ds_name] = run_single_dataset(ds_name)
        RESULTS_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"  [Checkpoint saved to {RESULTS_PATH}]", flush=True)

    if run_unlearn:
        all_results["unlearning_suite"] = run_unlearning_suite()
        RESULTS_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t_start, 2)
    all_results["last_run_elapsed_s"] = elapsed
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nRUN COMPLETE in {elapsed}s! Datasets saved: {list(all_results['datasets'].keys())}", flush=True)


if __name__ == "__main__":
    main()
