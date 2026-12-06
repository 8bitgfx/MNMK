"""Fast Smoke Test for Program 4 (Worker 3 — Frozen TabPFN-v2 + U-RMA).

Tests on real drifting `electricity` stream (OpenML 151, NSW power market 30-min):
  - Frozen TabPFN-v2 (fit once on initial split, fit_with_cache)
  - Frozen TabPFN-v2 + RepresentationAdapter (phi = TabPFN embeddings, cosine)
  - Frozen TabPFN-v2 + RepresentationAdapter (phi = raw features, euclidean)
  - Frozen TabPFN-v2 + RepresentationAdapter (phi = hybrid [emb, raw], cosine)
  - Sliding-Window TabPFN-v2 (W_ctx in {500, 1000, 2000}, refit every batch)
  - Online Linear Residual Head on TabPFN-v2 Embeddings (SGD/Adam LR sweep)
  - Frozen LightGBM & Frozen LightGBM + ResidualMemoryAdapter (v0.4.0 baseline)
  - Exact Unlearning verification via `evict(poison_ids)`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.special import logit as sp_logit
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from residual_memory_adapter import (
    RepresentationAdapter,
    ResidualMemoryAdapter,
    binary_logloss,
    sigmoid,
)
from residual_memory_adapter.multiscale import default_lgb_params

OUT_DIR = Path(__file__).resolve().parent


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


def proba_to_margin(p1: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(np.asarray(p1, dtype=np.float64), 1e-6, 1.0 - 1e-6))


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


class RobustNormalizer:
    def __init__(self, X: np.ndarray):
        Xf = np.asarray(X, dtype=np.float64)
        med = np.nanmedian(Xf, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        mad = np.nanmedian(np.abs(Xf - med[None, :]), axis=0) * 1.4826
        std = np.nanstd(Xf, axis=0)
        sc = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
        self.med = med
        self.sc = sc

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float64)
        Xi = np.where(np.isfinite(Xf), Xf, self.med[None, :])
        Z = 3.0 * np.arcsinh(((Xi - self.med[None, :]) / self.sc[None, :]) / 3.0)
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        return (Z / np.maximum(norms, 1e-8)).astype(np.float32)


def l2_norm(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float32)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), np.float32(1e-8))


class OnlineLinearResidualHead:
    """Online Adam residual logistic head on frozen TabPFN embeddings: logit = m0 + w^T phi + b."""

    def __init__(self, dim: int, lr: float = 1e-2, l2: float = 1e-3, steps: int = 5):
        self.w = np.zeros(dim, dtype=np.float64)
        self.b = 0.0
        self.lr = lr
        self.l2 = l2
        self.steps = steps
        self.mw = np.zeros(dim, dtype=np.float64)
        self.vw = np.zeros(dim, dtype=np.float64)
        self.mb = 0.0
        self.vb = 0.0
        self.t = 0

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        z = m0 + phi @ self.w + self.b
        return sigmoid(z)

    def update(self, phi: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        phi64 = np.asarray(phi, dtype=np.float64)
        m064 = np.asarray(m0, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        n = len(y64)
        for _ in range(self.steps):
            self.t += 1
            p = sigmoid(m064 + phi64 @ self.w + self.b)
            err = (p - y64) / max(n, 1)
            gw = phi64.T @ err + self.l2 * self.w
            gb = float(np.sum(err))
            self.mw = beta1 * self.mw + (1.0 - beta1) * gw
            self.vw = beta2 * self.vw + (1.0 - beta2) * (gw * gw)
            self.mb = beta1 * self.mb + (1.0 - beta1) * gb
            self.vb = beta2 * self.vb + (1.0 - beta2) * (gb * gb)
            mwh = self.mw / (1.0 - beta1 ** self.t)
            vwh = self.vw / (1.0 - beta2 ** self.t)
            mbh = self.mb / (1.0 - beta1 ** self.t)
            vbh = self.vb / (1.0 - beta2 ** self.t)
            self.w -= self.lr * mwh / (np.sqrt(vwh) + eps)
            self.b -= self.lr * mbh / (math.sqrt(vbh) + eps)


import math


def main() -> None:
    print("Loading OpenML electricity (id=151)...", flush=True)
    d = fetch_openml(data_id=151, as_frame=True, parser="liac-arff")
    X, cats = _df_to_numpy(d.data)
    y = (d.target.astype(str).str.upper() == "UP").astype(np.float64).to_numpy()
    print(f"Loaded electricity: n={len(y)}, d={X.shape[1]}, pos_rate={y.mean():.4f}", flush=True)

    # Identical initial split protocol as Suite A; smoke test first 10,000 stream rows (40 batches of 250)
    n_init = int(len(y) * 0.20)  # 9062
    es = int(0.85 * n_init)      # 7702
    batch_size = 250
    n_stream = 10000
    n_end = min(len(y), n_init + n_stream)
    window_size = 5000

    X_init, y_init = X[:n_init], y[:n_init]
    val_X, val_y = X_init[es:], y_init[es:]
    val_t = np.arange(es, n_init, dtype=np.float64)

    # 1. Fit Frozen LightGBM baseline
    print("Fitting Frozen LightGBM...", flush=True)
    frozen_lgb, _ = fit_lgb_binary(X_init, y_init, cats, seed=42)
    om_lgb = ResidualMemoryAdapter(frozen_lgb, X_init, task="binary", cat_features=cats, window_size=window_size, seed=42)
    om_lgb.update(val_X, val_y, t=val_t, update_meta=False)

    # 2. Fit Frozen TabPFN-v2 ONCE on most recent 2000 rows of X_init[:es] with KV-cache
    n_ctx_frozen = 2000
    print(f"Fitting Frozen TabPFN-v2 (n_ctx={n_ctx_frozen}, fit_with_cache) on cuda...", flush=True)
    t0 = time.perf_counter()
    frozen_tabpfn = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device="cuda", fit_mode="fit_with_cache", random_state=42
    )
    frozen_tabpfn.fit(X_init[es - n_ctx_frozen : es], y_init[es - n_ctx_frozen : es].astype(int))
    t_frozen_fit = time.perf_counter() - t0
    print(f"Frozen TabPFN-v2 fit+KV-cache took {t_frozen_fit:.2f}s", flush=True)

    # Extract val predictions + embeddings to warm-seed RepresentationAdapters (zero leakage!)
    val_p = frozen_tabpfn.predict_proba(val_X)[:, 1]
    val_m0 = proba_to_margin(val_p)
    val_emb = frozen_tabpfn.get_embeddings(val_X).mean(axis=0).astype(np.float32)

    raw_norm = RobustNormalizer(X_init[:es])
    val_hyb = np.hstack([l2_norm(val_emb), raw_norm.transform(val_X)]).astype(np.float32)

    rma_emb = RepresentationAdapter(task="binary", metric="cosine", window_size=window_size)
    rma_emb.update(val_emb, val_m0, val_y, t=val_t, update_meta=False)

    rma_raw = RepresentationAdapter(task="binary", metric="euclidean", window_size=window_size)
    rma_raw.update(val_X, val_m0, val_y, t=val_t, update_meta=False)

    rma_hyb = RepresentationAdapter(task="binary", metric="cosine", window_size=window_size)
    rma_hyb.update(val_hyb, val_m0, val_y, t=val_t, update_meta=False)

    # Online Linear Residual Head sweep over LRs
    lrs = [1e-3, 1e-2, 5e-2, 1e-1]
    lin_heads = {lr: OnlineLinearResidualHead(val_emb.shape[1], lr=lr) for lr in lrs}
    val_emb_norm = l2_norm(val_emb)

    # Sliding-Window TabPFN-v2 baselines (W_ctx in {500, 1000, 2000})
    sw_windows = [500, 1000, 2000]
    sw_models = {
        w: TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, device="cuda", fit_mode="fit_preprocessors", random_state=42
        )
        for w in sw_windows
    }
    # Initialize sliding window history from the tail of X_init
    hist_X = X_init[-max(sw_windows) :].copy()
    hist_y = y_init[-max(sw_windows) :].astype(int).copy()
    for w in sw_windows:
        sw_models[w].fit(hist_X[-w:], hist_y[-w:])

    methods = [
        "Frozen TabPFN-v2",
        "TabPFN-v2 + U-RMA (Embed/Cos)",
        "TabPFN-v2 + U-RMA (Raw/Euclid)",
        "TabPFN-v2 + U-RMA (Hybrid/Cos)",
        *[f"Sliding TabPFN-v2 (W={w})" for w in sw_windows],
        *[f"Online Linear Head (lr={lr})" for lr in lrs],
        "Frozen LGBM",
        "Frozen LGBM + RMA (v0.4)",
    ]
    preds = {m: [] for m in methods}
    times = {m: 0.0 for m in methods}
    ys_eval = []

    n_batches = (n_end - n_init + batch_size - 1) // batch_size
    print(f"Running strictly prequential stream: {n_end - n_init} rows ({n_batches} batches of {batch_size})...", flush=True)

    for bi, s in enumerate(range(n_init, n_end, batch_size)):
        e = min(s + batch_size, n_end)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)

        # --- Frozen TabPFN-v2 forward ---
        t0 = time.perf_counter()
        p_tab = frozen_tabpfn.predict_proba(Xb)[:, 1]
        t_tab_pred = time.perf_counter() - t0
        m0_tab = proba_to_margin(p_tab)

        t0 = time.perf_counter()
        emb_b = frozen_tabpfn.get_embeddings(Xb).mean(axis=0).astype(np.float32)
        t_tab_emb = time.perf_counter() - t0
        emb_b_norm = l2_norm(emb_b)
        hyb_b = np.hstack([emb_b_norm, raw_norm.transform(Xb)]).astype(np.float32)

        times["Frozen TabPFN-v2"] += t_tab_pred
        preds["Frozen TabPFN-v2"].append(np.clip(p_tab, 1e-6, 1.0 - 1e-6))

        # --- U-RMA predictions (strictly before update!) ---
        t0 = time.perf_counter()
        p_emb, d_emb = rma_emb.predict_with_diagnostics(emb_b, m0_tab, t=tb)
        times["TabPFN-v2 + U-RMA (Embed/Cos)"] += t_tab_pred + t_tab_emb + (time.perf_counter() - t0)
        preds["TabPFN-v2 + U-RMA (Embed/Cos)"].append(p_emb)

        t0 = time.perf_counter()
        p_raw, d_raw = rma_raw.predict_with_diagnostics(Xb, m0_tab, t=tb)
        times["TabPFN-v2 + U-RMA (Raw/Euclid)"] += t_tab_pred + (time.perf_counter() - t0)
        preds["TabPFN-v2 + U-RMA (Raw/Euclid)"].append(p_raw)

        t0 = time.perf_counter()
        p_hyb, d_hyb = rma_hyb.predict_with_diagnostics(hyb_b, m0_tab, t=tb)
        times["TabPFN-v2 + U-RMA (Hybrid/Cos)"] += t_tab_pred + t_tab_emb + (time.perf_counter() - t0)
        preds["TabPFN-v2 + U-RMA (Hybrid/Cos)"].append(p_hyb)

        # --- Sliding-Window TabPFN-v2 predictions ---
        for w in sw_windows:
            key = f"Sliding TabPFN-v2 (W={w})"
            t0 = time.perf_counter()
            p_sw = sw_models[w].predict_proba(Xb)[:, 1]
            times[key] += time.perf_counter() - t0
            preds[key].append(np.clip(p_sw, 1e-6, 1.0 - 1e-6))

        # --- Online Linear Residual Head predictions ---
        for lr in lrs:
            key = f"Online Linear Head (lr={lr})"
            t0 = time.perf_counter()
            p_lh = lin_heads[lr].predict_proba(emb_b_norm, m0_tab)
            times[key] += t_tab_pred + t_tab_emb + (time.perf_counter() - t0)
            preds[key].append(np.clip(p_lh, 1e-6, 1.0 - 1e-6))

        # --- Frozen LightGBM & LGBM + RMA ---
        t0 = time.perf_counter()
        m0_lgb = frozen_lgb.predict(Xb, raw_score=True)
        times["Frozen LGBM"] += time.perf_counter() - t0
        preds["Frozen LGBM"].append(sigmoid(m0_lgb))

        t0 = time.perf_counter()
        p_lgb_rma, d_lgb = om_lgb.predict_with_diagnostics(Xb, t=tb)
        times["Frozen LGBM + RMA (v0.4)"] += time.perf_counter() - t0
        preds["Frozen LGBM + RMA (v0.4)"].append(p_lgb_rma)

        ys_eval.append(yb)

        # --- UPDATE PHASE (after revealing yb) ---
        t0 = time.perf_counter()
        rma_emb.update(emb_b, m0_tab, yb, t=tb, expert_preds=d_emb["expert_preds"])
        times["TabPFN-v2 + U-RMA (Embed/Cos)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        rma_raw.update(Xb, m0_tab, yb, t=tb, expert_preds=d_raw["expert_preds"])
        times["TabPFN-v2 + U-RMA (Raw/Euclid)"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        rma_hyb.update(hyb_b, m0_tab, yb, t=tb, expert_preds=d_hyb["expert_preds"])
        times["TabPFN-v2 + U-RMA (Hybrid/Cos)"] += time.perf_counter() - t0

        hist_X = np.vstack([hist_X, Xb])[-max(sw_windows) :]
        hist_y = np.concatenate([hist_y, yb.astype(int)])[-max(sw_windows) :]
        for w in sw_windows:
            key = f"Sliding TabPFN-v2 (W={w})"
            t0 = time.perf_counter()
            sw_models[w].fit(hist_X[-w:], hist_y[-w:])
            times[key] += time.perf_counter() - t0

        for lr in lrs:
            key = f"Online Linear Head (lr={lr})"
            t0 = time.perf_counter()
            lin_heads[lr].update(emb_b_norm, m0_tab, yb)
            times[key] += time.perf_counter() - t0

        t0 = time.perf_counter()
        om_lgb.update(Xb, yb, t=tb, expert_preds=d_lgb["expert_preds"])
        times["Frozen LGBM + RMA (v0.4)"] += time.perf_counter() - t0

        if (bi + 1) % 10 == 0 or bi == n_batches - 1:
            yt = np.concatenate(ys_eval)
            ll_frz = binary_logloss(yt, np.concatenate(preds["Frozen TabPFN-v2"]))
            ll_emb = binary_logloss(yt, np.concatenate(preds["TabPFN-v2 + U-RMA (Embed/Cos)"]))
            ll_raw = binary_logloss(yt, np.concatenate(preds["TabPFN-v2 + U-RMA (Raw/Euclid)"]))
            ll_hyb = binary_logloss(yt, np.concatenate(preds["TabPFN-v2 + U-RMA (Hybrid/Cos)"]))
            ll_sw1 = binary_logloss(yt, np.concatenate(preds["Sliding TabPFN-v2 (W=1000)"]))
            print(
                f"  Batch {bi+1:2d}/{n_batches} | FrozenTabPFN={ll_frz:.4f} | EmbRMA={ll_emb:.4f} | "
                f"RawRMA={ll_raw:.4f} | HybRMA={ll_hyb:.4f} | SW1000={ll_sw1:.4f}",
                flush=True,
            )

    y_all = np.concatenate(ys_eval)
    results = {}
    print("\n=== SMOKE TEST RESULTS (electricity, 10,000 stream rows) ===")
    print(f"{'Method':34s} | {'LogLoss':8s} | {'Acc':7s} | {'AUC':7s} | {'Time(s)':8s}")
    print("-" * 78)
    for m in methods:
        p = np.concatenate(preds[m])
        ll = float(binary_logloss(y_all, p))
        acc = float(np.mean((p >= 0.5) == y_all))
        auc = float(roc_auc_score(y_all, p))
        results[m] = {
            "logloss": round(ll, 5),
            "accuracy": round(acc, 5),
            "auc": round(auc, 5),
            "wall_time_s": round(times[m], 2),
        }
        print(f"{m:34s} | {ll:8.4f} | {acc:7.4f} | {auc:7.4f} | {times[m]:8.2f}")

    # --- EXACT UNLEARNING SMOKE CHECK ---
    print("\n=== EXACT UNLEARNING CHECK (evict(poison_ids)) ===")
    X_probe = X[n_end : n_end + 250]
    y_probe = y[n_end : n_end + 250]
    p_tab_probe = frozen_tabpfn.predict_proba(X_probe)[:, 1]
    m0_probe = proba_to_margin(p_tab_probe)
    emb_probe = frozen_tabpfn.get_embeddings(X_probe).mean(axis=0).astype(np.float32)

    # Pre-poison probe predictions (use explicit timestamp t_probe for exact dt invariance)
    t_probe = np.arange(n_end, n_end + len(y_probe), dtype=np.float64)
    p_pre = rma_raw.predict_proba(X_probe, m0_probe, t=t_probe)[:, 1]
    ll_pre = float(binary_logloss(y_probe, p_pre))

    # Inject 500 poisoned (label-flipped!) rows
    X_pois = X[n_end + 250 : n_end + 750]
    y_pois_flipped = 1.0 - y[n_end + 250 : n_end + 750]
    m0_pois = proba_to_margin(frozen_tabpfn.predict_proba(X_pois)[:, 1])
    t_pois = np.arange(n_end + 250, n_end + 750, dtype=np.float64)
    poison_ids = rma_raw.update(X_pois, m0_pois, y_pois_flipped, t=t_pois)
    p_poisoned = rma_raw.predict_proba(X_probe, m0_probe, t=t_probe)[:, 1]
    ll_poisoned = float(binary_logloss(y_probe, p_poisoned))

    # Exact evict!
    t0 = time.perf_counter()
    n_evicted = rma_raw.evict(poison_ids)
    t_evict_ms = (time.perf_counter() - t0) * 1000.0
    p_post = rma_raw.predict_proba(X_probe, m0_probe, t=t_probe)[:, 1]
    ll_post = float(binary_logloss(y_probe, p_post))
    max_diff = float(np.max(np.abs(p_post - p_pre)))
    print(
        f"Pre-poison LL={ll_pre:.4f} -> Poisoned LL={ll_poisoned:.4f} -> "
        f"Post-evict LL={ll_post:.4f} | evicted={n_evicted} | max|p_post-p_pre|={max_diff:.2e} | evict_time={t_evict_ms:.2f}ms"
    )

    out = {
        "dataset": "electricity_smoke_10k",
        "n_init": n_init,
        "n_ctx_frozen": n_ctx_frozen,
        "n_stream": n_end - n_init,
        "batch_size": batch_size,
        "frozen_tabpfn_fit_s": round(t_frozen_fit, 3),
        "metrics": results,
        "expert_weights": {
            "embed_cos": rma_emb.report_weights(),
            "raw_euclid": rma_raw.report_weights(),
            "hybrid_cos": rma_hyb.report_weights(),
        },
        "unlearning_check": {
            "ll_pre": round(ll_pre, 5),
            "ll_poisoned": round(ll_poisoned, 5),
            "ll_post_evict": round(ll_post, 5),
            "max_abs_diff": max_diff,
            "n_evicted": n_evicted,
            "evict_time_ms": round(t_evict_ms, 3),
        },
    }
    out_file = OUT_DIR / "smoke_test_results.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved smoke test results to {out_file}")


if __name__ == "__main__":
    main()
