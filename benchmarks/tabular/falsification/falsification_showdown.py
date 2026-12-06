"""Rigorous 3-Way Falsification Showdown for RMA Research Directions.

Tests three candidate breakthrough directions on REAL public OpenML datasets:
  - Test A (Option 1): Online Localized Drift-Repair Memory for Frozen GBDTs
      Strictly causal prequential evaluation on real temporal streams
      (electricity, airlines) + controlled localized-slice drift on churn.
      Compares: Frozen LGBM, Online Global Recal (bias+temp), LGBM refit,
      Online RMA (TreeOnly + Hybrid + RF-GAP leaf-size weighting), and
      Periodic Full Retrain. Also tests delayed labels.
  - Test B (Option 3): 1st-Order Local-Linear Tree-Kernel Newton + RF-GAP
      Tests whether 1st-order local-linear Newton unlocks the 5 dormant sloped
      datasets (elevators, house_16H, ailerons, cpu_act, mozilla4) + sylvine + kin8nm,
      AND whether gains survive hyperparameter-tuned LightGBM & linear_tree=True.
  - Test C (Option 2): Model-Agnostic Local Multicalibration & Reliability Repair
      Tests whether Tree-Kernel Local Newton repairs conditional/worst-slice ECE
      and LogLoss AFTER global Platt scaling on BOTH GBDT and neural (PLR-MLP)
      base models (using an auxiliary geometry forest for non-tree base models).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import fetch_openml
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from residual_memory_adapter.core import (
    StaticResidualAdapter,
    _apply_aniso_scaler,
    _exact_topk_candidates,
    _fit_aniso_scaler,
    _jl_leaf_embed,
    _local_newton_step,
    binary_logloss,
    block_dm_pval,
    extract_feature_gain,
    extract_leaves,
    sigmoid,
)
from residual_memory_adapter.multiscale import default_lgb_params


OUT_DIR = Path(__file__).parent


def load_openml_clean(data_id: int, max_rows: int | None = None, keep_order: bool = False):
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")
    X_df = ds.data.copy()
    y_raw = ds.target
    if max_rows is not None and len(X_df) > max_rows:
        X_df = X_df.iloc[:max_rows].copy()
        y_raw = y_raw.iloc[:max_rows].copy()
    cat_cols = []
    for i, col in enumerate(X_df.columns):
        if not pd.api.types.is_numeric_dtype(X_df[col]):
            cat_cols.append(i)
            X_df[col] = pd.Categorical(X_df[col]).codes.astype(np.int32)
    X = X_df.to_numpy(dtype=np.float32)
    vals = pd.Series(y_raw).value_counts()
    minority = vals.index[-1]
    y = (y_raw.astype(str) == str(minority)).astype(np.float64).to_numpy()
    return ds.details.get("name", str(data_id)), X, y, cat_cols


# =============================================================================
# TEST A: ONLINE LOCALIZED DRIFT-REPAIR MEMORY FOR FROZEN GBDTs
# =============================================================================

class CachedLeafEmbedder:
    """Fast cached JL projection for streaming leaf retrieval (fixes v0.1 re-embedding bug)."""

    def __init__(self, lf_init: np.ndarray, n_proj: int = 96, seed: int = 42, use_inv_leaf_size: bool = False):
        rng = np.random.default_rng(seed)
        n, T = lf_init.shape
        self.T = T
        self.n_proj = n_proj
        self.use_inv_leaf_size = use_inv_leaf_size
        # Reserve generous leaf ID headroom per tree
        max_per_t = [max(int(lf_init[:, t].max()) + 4, 64) for t in range(T)]
        self.max_per_t = np.array(max_per_t, dtype=np.int32)
        self.offs = np.cumsum([0] + max_per_t[:-1]).astype(np.int32)
        self.total_leaves = int(sum(max_per_t))

        R = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self.total_leaves, n_proj))
        R *= np.float32(1.0 / math.sqrt(max(n_proj * T, 1)))
        self.R = R

        # Compute inverse leaf-size weights from initial training distribution (RF-GAP / TREX style)
        if use_inv_leaf_size:
            flat_ids = (np.minimum(lf_init, self.max_per_t[None, :] - 1) + self.offs[None, :]).ravel()
            counts = np.bincount(flat_ids, minlength=self.total_leaves).astype(np.float32)
            # Smooth inverse sqrt leaf size normalized so mean weight ~ 1
            w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
            w = w / (float(np.mean(w[counts > 0])) + 1e-8)
            self.leaf_w = w
        else:
            self.leaf_w = None

    def embed(self, lf: np.ndarray) -> np.ndarray:
        n = lf.shape[0]
        lf_clipped = np.minimum(np.maximum(lf, 0), self.max_per_t[None, :] - 1)
        cols = (lf_clipped + self.offs[None, :]).ravel()
        rows = np.repeat(np.arange(n, dtype=np.int32), self.T)
        vals = self.leaf_w[cols] if self.leaf_w is not None else np.ones(len(rows), dtype=np.float32)
        L_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, self.total_leaves))
        return (L_csr @ self.R).astype(np.float32)


class ResidualMemoryAdapterMemory:
    """Zero-retraining bounded sliding-window tree-kernel Newton memory for frozen GBDTs."""

    def __init__(
        self,
        model: Any,
        X_init: np.ndarray,
        cat_features: list[int],
        window_size: int = 4000,
        half_life: float = 1000.0,
        kappa: float = 15.0,
        isig: float = 0.0,
        lam: float = 4.0,
        k_tree: int = 96,
        k_cont: int = 64,
        n_proj: int = 96,
        use_inv_leaf_size: bool = False,
        adaptive_gate: bool = True,
        seed: int = 42,
    ):
        self.model = model
        self.cat_features = cat_features
        self.num_cols = [j for j in range(X_init.shape[1]) if j not in cat_features]
        self.window_size = window_size
        self.decay_rate = math.log(2.0) / max(half_life, 1.0)
        self.kappa = kappa
        self.isig = isig
        self.lam = lam
        self.k_tree = k_tree
        self.k_cont = k_cont
        self.adaptive_gate = adaptive_gate

        gain = extract_feature_gain(model, X_init.shape[1])
        self.scaler = _fit_aniso_scaler(X_init, self.num_cols, gain)
        lf_init = extract_leaves(model, X_init, cat_features)
        self.embedder = CachedLeafEmbedder(lf_init, n_proj=n_proj, seed=seed, use_inv_leaf_size=use_inv_leaf_size)

        # Sliding ring buffers
        self.buf_lf: list[np.ndarray] = []
        self.buf_P: list[np.ndarray] = []
        self.buf_Za: list[np.ndarray] = []
        self.buf_g: list[np.ndarray] = []
        self.buf_h: list[np.ndarray] = []
        self.buf_t: list[np.ndarray] = []
        self.n_stored = 0
        self.t_now = 0

        # Online prequential EWMA tracker for safe gating (base vs patched loss)
        self.ewma_diff = 0.0
        self.ewma_diff2 = 0.0
        self.ewma_n = 0.0
        self.ewma_alpha = 0.015  # ~65-batch horizon (~1-2k samples)

    def _get_arrays(self):
        if not self.buf_lf:
            return None
        lf = np.vstack(self.buf_lf)
        P = np.vstack(self.buf_P)
        Za = np.vstack(self.buf_Za)
        g = np.concatenate(self.buf_g)
        h = np.concatenate(self.buf_h)
        t = np.concatenate(self.buf_t)
        if len(g) > self.window_size:
            s = len(g) - self.window_size
            lf, P, Za, g, h, t = lf[s:], P[s:], Za[s:], g[s:], h[s:], t[s:]
            self.buf_lf, self.buf_P, self.buf_Za = [lf], [P], [Za]
            self.buf_g, self.buf_h, self.buf_t = [g], [h], [t]
        return lf, P, Za, g, h, t

    def predict_residual(self, X: np.ndarray, t_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (raw_residual, gated_residual)."""
        arrs = self._get_arrays()
        nq = len(X)
        if arrs is None or len(arrs[3]) < 50:
            z = np.zeros(nq, dtype=np.float64)
            return z, z

        lf_ref, P_ref, Za_ref, g_ref, h_ref, t_ref = arrs
        lf_q = extract_leaves(self.model, X, self.cat_features)
        P_q = self.embedder.embed(lf_q)
        Za_q = _apply_aniso_scaler(X, self.scaler)

        k_cont = self.k_cont if self.isig > 0 else 0
        idx, d2, kt = _exact_topk_candidates(
            Za_q, Za_ref, P_q, P_ref, lf_q, lf_ref,
            k_tree=self.k_tree, k_cont=k_cont, bs=512,
        )

        # Time decay log-weight: -decay_rate * (t_query - t_ref)
        dt = np.maximum(t_query[:, None] - t_ref[idx], 0.0).astype(np.float32)
        valid = (d2 < 1e5) & (kt > -1e5)
        S = -np.float32(self.isig) * d2 + np.float32(self.kappa) * kt - np.float32(self.decay_rate) * dt
        S_valid = np.where(valid, S, np.float32(-1e9))
        row_max = np.max(S_valid, axis=1, keepdims=True)
        W = np.where(valid, np.exp(np.clip(S_valid - row_max, -30.0, 0.0)), np.float32(0.0))

        num = np.sum(W * g_ref[idx], axis=1, dtype=np.float64)
        den = np.sum(W * h_ref[idx], axis=1, dtype=np.float64)
        r_raw = np.clip(num / (den + self.lam), -3.5, 3.5)

        if self.adaptive_gate and self.ewma_n > 200:
            # Gate on recent prequential EWMA improvement (z > 1.0 or mean > 0)
            var = max(self.ewma_diff2 - self.ewma_diff ** 2, 1e-8)
            z_stat = self.ewma_diff / math.sqrt(var / min(self.ewma_n, 1.0 / self.ewma_alpha))
            r_gated = r_raw if (self.ewma_diff > 0.0 and z_stat > 0.5) else np.zeros_like(r_raw)
        else:
            r_gated = r_raw
        return r_raw, r_gated

    def update(self, X: np.ndarray, y: np.ndarray, m0: np.ndarray, r_raw_pred: np.ndarray, t_obs: np.ndarray):
        # Update prequential gate tracker using out-of-sample predictions made BEFORE seeing y
        p0 = np.clip(sigmoid(m0), 1e-12, 1.0 - 1e-12)
        p1 = np.clip(sigmoid(m0 + r_raw_pred), 1e-12, 1.0 - 1e-12)
        l0 = -(y * np.log(p0) + (1.0 - y) * np.log(1.0 - p0))
        l1 = -(y * np.log(p1) + (1.0 - y) * np.log(1.0 - p1))
        diff = l0 - l1
        a = self.ewma_alpha
        for d in diff:
            self.ewma_diff = (1.0 - a) * self.ewma_diff + a * float(d)
            self.ewma_diff2 = (1.0 - a) * self.ewma_diff2 + a * float(d * d)
            self.ewma_n += 1.0

        # Append residuals to bounded memory
        lf = extract_leaves(self.model, X, self.cat_features)
        P = self.embedder.embed(lf)
        Za = _apply_aniso_scaler(X, self.scaler)
        g = (y - p0).astype(np.float32)
        h = np.maximum(p0 * (1.0 - p0), 1e-4).astype(np.float32)

        self.buf_lf.append(lf)
        self.buf_P.append(P)
        self.buf_Za.append(Za)
        self.buf_g.append(g)
        self.buf_h.append(h)
        self.buf_t.append(t_obs.astype(np.float32))
        self.n_stored += len(y)


def run_stream_experiment(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    cat_features: list[int],
    init_frac: float = 0.20,
    batch_size: int = 250,
    delay_batches: int = 0,
    window_size: int = 4000,
    retrain_every: int = 10,
    half_life: float = 800.0,
):
    n = len(y)
    n_init = int(n * init_frac)
    X_init, y_init = X[:n_init], y[:n_init]

    # Train initial FROZEN LightGBM on prefix
    es = int(0.85 * n_init)
    cf = cat_features if cat_features else "auto"
    dtr = lgb.Dataset(X_init[:es], label=y_init[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X_init[es:], label=y_init[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    frozen_lgb = lgb.train(
        default_lgb_params(seed=42, n_jobs=8),
        dtr, num_boost_round=800, valid_sets=[des],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    # Set up online baselines & RMA variants
    mem_tree = ResidualMemoryAdapterMemory(
        frozen_lgb, X_init, cat_features, window_size=window_size,
        half_life=half_life, kappa=18.0, isig=0.0, lam=4.0, adaptive_gate=True,
    )
    mem_hyb = ResidualMemoryAdapterMemory(
        frozen_lgb, X_init, cat_features, window_size=window_size,
        half_life=half_life, kappa=15.0, isig=6.0, lam=4.0, adaptive_gate=True,
    )
    mem_rfgap = ResidualMemoryAdapterMemory(
        frozen_lgb, X_init, cat_features, window_size=window_size,
        half_life=half_life, kappa=18.0, isig=0.0, lam=4.0, use_inv_leaf_size=True, adaptive_gate=True,
    )

    # Seed memory with last min(1000, n_init - es) validation rows (OOS for frozen_lgb!)
    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_lgb.predict(val_X, raw_score=True)
    val_t = np.arange(es, n_init, dtype=np.float32)
    z0 = np.zeros(len(val_y))
    for mem in (mem_tree, mem_hyb, mem_rfgap):
        mem.update(val_X, val_y, val_m0, z0, val_t)

    # Rolling buffers for Global Online Recal, LGBM refit, and Periodic Full Retrain
    hist_X = [val_X]
    hist_y = [val_y]
    hist_m0 = [val_m0]
    hist_t = [val_t]

    recal_ab = np.array([1.0, 0.0], dtype=np.float64)
    refit_model = frozen_lgb
    retrain_model = frozen_lgb

    # Delayed feedback queue: stores (release_batch_idx, Xb, yb, m0b, r_tree_raw, r_hyb_raw, r_rfgap_raw, tb)
    pending: list[tuple] = []

    preds = {k: [] for k in [
        "Frozen LGBM",
        "Online Global Recal",
        "LGBM refit (leaf refresh)",
        "Online RMA (Tree)",
        "Online RMA (Hybrid)",
        "Online RMA (InvLeaf)",
        "Periodic Full Retrain",
    ]}
    ys_all = []
    timings = {k: 0.0 for k in preds}

    batch_idx = 0
    for s in range(n_init, n, batch_size):
        e = min(s + batch_size, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float32)

        # 1) Release any matured delayed-feedback batches BEFORE predicting current batch
        while pending and pending[0][0] <= batch_idx:
            _, pX, py, pm0, pr_t, pr_h, pr_r, pt = pending.pop(0)
            t0 = time.perf_counter()
            mem_tree.update(pX, py, pm0, pr_t, pt)
            timings["Online RMA (Tree)"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            mem_hyb.update(pX, py, pm0, pr_h, pt)
            timings["Online RMA (Hybrid)"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            mem_rfgap.update(pX, py, pm0, pr_r, pt)
            timings["Online RMA (InvLeaf)"] += time.perf_counter() - t0

            hist_X.append(pX)
            hist_y.append(py)
            hist_m0.append(pm0)
            hist_t.append(pt)

            # Trim rolling history to window_size
            all_y = np.concatenate(hist_y)
            if len(all_y) > window_size:
                all_X = np.vstack(hist_X)[-window_size:]
                all_y = all_y[-window_size:]
                all_m0 = np.concatenate(hist_m0)[-window_size:]
                all_t = np.concatenate(hist_t)[-window_size:]
                hist_X, hist_y, hist_m0, hist_t = [all_X], [all_y], [all_m0], [all_t]
            else:
                all_X = np.vstack(hist_X)
                all_m0 = np.concatenate(hist_m0)
                all_t = np.concatenate(hist_t)

            # Online Global Recal (time-weighted 2D Platt: a*m0 + b)
            t0 = time.perf_counter()
            w_rec = np.exp(-(math.log(2.0) / half_life) * np.maximum(all_t[-1] - all_t, 0.0))
            w_rec /= w_rec.sum()
            def obj_rec(ab):
                z = np.clip(ab[0] * all_m0 + ab[1], -30, 30)
                p = sigmoid(z)
                pc = np.clip(p, 1e-12, 1 - 1e-12)
                loss = -np.sum(w_rec * (all_y * np.log(pc) + (1 - all_y) * np.log(1 - pc))) + 1e-3 * ((ab[0] - 1.0)**2 + ab[1]**2)
                return float(loss)
            res = minimize(obj_rec, recal_ab, method="Nelder-Mead", options={"maxiter": 60})
            recal_ab = res.x
            timings["Online Global Recal"] += time.perf_counter() - t0

            # Periodic LGBM refit (leaf refresh) and Full Retrain every `retrain_every` batches
            if batch_idx % retrain_every == 0 and len(all_y) >= 500:
                t0 = time.perf_counter()
                try:
                    refit_model = frozen_lgb.refit(all_X, all_y, decay_rate=0.5)
                except Exception:
                    refit_model = frozen_lgb
                timings["LGBM refit (leaf refresh)"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                cut = int(0.85 * len(all_y))
                dtr_r = lgb.Dataset(all_X[:cut], label=all_y[:cut], categorical_feature=cf, free_raw_data=False)
                des_r = lgb.Dataset(all_X[cut:], label=all_y[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
                retrain_model = lgb.train(
                    default_lgb_params(seed=42 + batch_idx, n_jobs=8),
                    dtr_r, num_boost_round=500, valid_sets=[des_r],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                timings["Periodic Full Retrain"] += time.perf_counter() - t0

        # 2) Predict strictly BEFORE seeing labels yb
        t0 = time.perf_counter()
        m0_b = frozen_lgb.predict(Xb, raw_score=True)
        timings["Frozen LGBM"] += time.perf_counter() - t0

        preds["Frozen LGBM"].append(sigmoid(m0_b))
        preds["Online Global Recal"].append(sigmoid(recal_ab[0] * m0_b + recal_ab[1]))
        preds["LGBM refit (leaf refresh)"].append(sigmoid(refit_model.predict(Xb, raw_score=True)))
        preds["Periodic Full Retrain"].append(sigmoid(retrain_model.predict(Xb, raw_score=True)))

        t0 = time.perf_counter()
        rt_raw, rt_g = mem_tree.predict_residual(Xb, tb)
        timings["Online RMA (Tree)"] += time.perf_counter() - t0
        preds["Online RMA (Tree)"].append(sigmoid(m0_b + rt_g))

        t0 = time.perf_counter()
        rh_raw, rh_g = mem_hyb.predict_residual(Xb, tb)
        timings["Online RMA (Hybrid)"] += time.perf_counter() - t0
        preds["Online RMA (Hybrid)"].append(sigmoid(m0_b + rh_g))

        t0 = time.perf_counter()
        rr_raw, rr_g = mem_rfgap.predict_residual(Xb, tb)
        timings["Online RMA (InvLeaf)"] += time.perf_counter() - t0
        preds["Online RMA (InvLeaf)"].append(sigmoid(m0_b + rr_g))

        ys_all.append(yb)
        pending.append((batch_idx + 1 + delay_batches, Xb, yb, m0_b, rt_raw, rh_raw, rr_raw, tb))
        batch_idx += 1

    y_eval = np.concatenate(ys_all)
    res_dict = {}
    print(f"\n=== [TEST A] {name} (n_stream={len(y_eval)}, delay={delay_batches} batches, hl={half_life}) ===")
    for k, plist in preds.items():
        p = np.concatenate(plist)
        ll = binary_logloss(y_eval, p)
        auc = float(roc_auc_score(y_eval, p))
        res_dict[k] = {"ll": round(ll, 5), "auc": round(auc, 5), "time_s": round(timings[k], 2)}
        print(f"  {k:28s} | LL={ll:.4f} | AUC={auc:.4f} | time={timings[k]:.2f}s")
    return res_dict


def run_test_A():
    out = {}
    # 1. Real temporal stream: Electricity (OpenML 151)
    _, X_el, y_el, cats_el = load_openml_clean(151)
    out["electricity_delay0"] = run_stream_experiment(
        "electricity (OpenML 151, real 30-min market stream)",
        X_el, y_el, cats_el, init_frac=0.20, batch_size=250, delay_batches=0, window_size=4000, half_life=500.0,
    )
    out["electricity_delay4"] = run_stream_experiment(
        "electricity (OpenML 151, delayed feedback = 1000 rows)",
        X_el, y_el, cats_el, init_frac=0.20, batch_size=250, delay_batches=4, window_size=4000, half_life=800.0,
    )

    # 2. Real temporal stream: Airlines (OpenML 1169, first 40k chronological flights)
    _, X_air, y_air, cats_air = load_openml_clean(1169, max_rows=40000)
    out["airlines_40k"] = run_stream_experiment(
        "airlines (OpenML 1169, 40k chronological flights)",
        X_air, y_air, cats_air, init_frac=0.20, batch_size=300, delay_batches=0, window_size=5000, half_life=1000.0,
    )

    # 3. Realistic Localized-Slice Drift on real dataset (churn, OpenML 40701)
    # Shuffle into a stream; after 40% of stream, ONE specific feature slice flips/drifts sharply
    # (simulating a sudden regional/segment fraud ring or pricing break while 80% of traffic is unchanged!)
    _, X_ch, y_ch, cats_ch = load_openml_clean(40701)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(y_ch))
    X_ch, y_ch = X_ch[perm], y_ch[perm].copy()
    # Pick a high-variance numeric column to define a ~20% localized slice after t >= 40%
    num_cols = [j for j in range(X_ch.shape[1]) if j not in cats_ch]
    col0, col1 = num_cols[0], num_cols[1]
    q0 = np.quantile(X_ch[:, col0], 0.55)
    q1 = np.quantile(X_ch[:, col1], 0.55)
    t_drift = int(0.40 * len(y_ch))
    slice_mask = (np.arange(len(y_ch)) >= t_drift) & (X_ch[:, col0] > q0) & (X_ch[:, col1] > q1)
    # Flip 70% of negatives in that localized slice to positive (sudden localized fraud/churn burst)
    neg_in_slice = np.where(slice_mask & (y_ch == 0))[0]
    flip_idx = rng.choice(neg_in_slice, size=int(0.70 * len(neg_in_slice)), replace=False)
    y_ch[flip_idx] = 1.0
    out["churn_localized_drift"] = run_stream_experiment(
        f"churn (localized 20%-slice drift burst, {len(flip_idx)} affected rows)",
        X_ch, y_ch, cats_ch, init_frac=0.25, batch_size=150, delay_batches=0, window_size=2500, half_life=400.0,
    )
    return out


# =============================================================================
# TEST B: 1st-ORDER LOCAL-LINEAR TREE-KERNEL NEWTON + TUNED GBDT STRESS TEST
# =============================================================================

def _local_linear_newton_step(
    d2: np.ndarray,
    kt: np.ndarray,
    Z_q: np.ndarray,       # (nq, d_lin)
    Z_nb: np.ndarray,      # (nq, M, d_lin)
    g_nb: np.ndarray,      # (nq, M)
    h_nb: np.ndarray,      # (nq, M)
    isig: float,
    kap: float,
    lam0: float,
    lam_lin: float,
    extra_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form 1st-order Ridge Local-Linear Newton step in top-d gain coordinates.

    For each query x, solves:
        (X_loc^T diag(w * h) X_loc + diag([lam0, lam_lin, ..., lam_lin])) theta = X_loc^T (w * g)
    where X_loc = [1, Z_nb - Z_q], and returns the intercept r(x) = theta_0 (evaluated at delta=0!).
    """
    valid = (d2 < 1e5) & (kt > -1e5)
    if extra_valid is not None:
        valid = valid & extra_valid
    S = -np.float32(isig) * d2 + np.float32(kap) * kt
    S_valid = np.where(valid, S, np.float32(-1e9))
    row_max = np.max(S_valid, axis=1, keepdims=True)
    W = np.where(valid, np.exp(np.clip(S_valid - row_max, -30.0, 0.0)), np.float32(0.0)).astype(np.float64)

    nq, M = d2.shape
    d_lin = Z_q.shape[1]
    if d_lin == 0 or lam_lin >= 1e8:
        num = np.sum(W * g_nb, axis=1)
        den = np.sum(W * h_nb, axis=1)
        return np.clip(num / (den + lam0), -3.5, 3.5)

    # Design matrix D: (nq, M, d_lin + 1) with col 0 = 1, cols 1..d = Z_nb - Z_q
    delta = (Z_nb - Z_q[:, None, :]).astype(np.float64)
    ones = np.ones((nq, M, 1), dtype=np.float64)
    D = np.concatenate([ones, delta], axis=2)  # (nq, M, p1)
    p1 = d_lin + 1

    wh = W * h_nb.astype(np.float64)  # (nq, M)
    wg = W * g_nb.astype(np.float64)  # (nq, M)

    # H: (nq, p1, p1), rhs: (nq, p1)
    H = np.einsum("nmi,nm,nmj->nij", D, wh, D, optimize=True)
    rhs = np.einsum("nmi,nm->ni", D, wg, optimize=True)

    # Add ridge diagonal: lam0 on intercept, lam_lin on slopes
    H[:, 0, 0] += lam0
    idx_diag = np.arange(1, p1)
    H[:, idx_diag, idx_diag] += lam_lin

    # Batched solve (nq, p1)
    theta = np.linalg.solve(H, rhs[..., None])[..., 0]
    r = np.clip(theta[:, 0], -3.5, 3.5)
    if isig > 0.0:
        d2_min = np.min(np.where(valid, d2, np.float32(1e9)), axis=1).astype(np.float64)
        r = r * np.exp(-np.maximum(d2_min - 4.0, 0.0))
    return r


class LocalLinearTKN:
    """1st-order Local-Linear Tree-Kernel Newton (with nested fold-masked CV + DM gate)."""

    def __init__(self, d_lin: int = 6, k_tree: int = 96, k_cont: int = 96, n_proj: int = 96, seed: int = 42):
        self.d_lin = d_lin
        self.k_tree = k_tree
        self.k_cont = k_cont
        self.n_proj = n_proj
        self.seed = seed

    def fit(self, X, y, base_models, folds, oof_m0, cat_features=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        oof_m0 = np.asarray(oof_m0, dtype=np.float64)
        n, p = X.shape
        K = len(folds)
        self.cat_features_ = sorted(set(cat_features)) if cat_features else []
        self.num_cols_ = [j for j in range(p) if j not in self.cat_features_]

        p0 = sigmoid(oof_m0)
        g_all = (y - p0).astype(np.float32)
        h_all = np.maximum(p0 * (1.0 - p0), 1e-4).astype(np.float32)
        gains = [extract_feature_gain(m, p) for m in base_models]
        gain_tot = np.sum(gains, axis=0)

        # Top-d_lin continuous columns by total gain (for local linear slopes)
        num_gains = np.array([gain_tot[j] for j in self.num_cols_], dtype=np.float64)
        self.top_local_idx_ = np.argsort(-num_gains)[: min(self.d_lin, len(self.num_cols_))]

        fold_of = np.empty(n, dtype=np.int32)
        for k, va in enumerate(folds):
            fold_of[va] = k

        oof_idx_list, oof_d2_list, oof_kt_list, oof_Zq_list, oof_Znb_list = [], [], [], [], []
        for j in range(K):
            itr = np.concatenate([folds[m] for m in range(K) if m != j])
            va = folds[j]
            sc_j = _fit_aniso_scaler(X[itr], self.num_cols_, gains[j])
            Za_itr = _apply_aniso_scaler(X[itr], sc_j)
            Za_va = _apply_aniso_scaler(X[va], sc_j)

            lf_itr = extract_leaves(base_models[j], X[itr], self.cat_features_)
            lf_va = extract_leaves(base_models[j], X[va], self.cat_features_)
            P_itr, P_va = _jl_leaf_embed([lf_itr, lf_va], n_proj=self.n_proj, seed=self.seed + j)

            idx_j, d2_j, kt_j = _exact_topk_candidates(
                Za_va, Za_itr, P_va, P_itr, lf_va, lf_itr,
                k_tree=self.k_tree, k_cont=self.k_cont,
            )
            oof_idx_list.append(itr[idx_j])
            oof_d2_list.append(d2_j)
            oof_kt_list.append(kt_j)
            Zl_itr = Za_itr[:, self.top_local_idx_] if len(self.top_local_idx_) else np.zeros((len(itr), 0), np.float32)
            Zl_va = Za_va[:, self.top_local_idx_] if len(self.top_local_idx_) else np.zeros((len(va), 0), np.float32)
            oof_Zq_list.append(Zl_va)
            oof_Znb_list.append(Zl_itr[idx_j])

        # Grid includes both 0th-order (lam_lin=1e9) and 1st-order local-linear (lam_lin in [2, 15, 80])
        ik_pairs = [
            (isig, kap)
            for isig in [0.0, 2.0, 8.0, 25.0]
            for kap in [0.0, 8.0, 20.0]
            if not (isig == 0.0 and kap == 0.0)
        ]
        lam_pairs = [(lam0, lam_lin) for lam0 in [1.0, 5.0, 20.0] for lam_lin in [2.0, 15.0, 80.0, 1e9]]
        configs = [(isig, kap, lam0, lam_lin) for isig, kap in ik_pairs for lam0, lam_lin in lam_pairs]
        n_cfg = len(configs)
        fold_weights = np.array([len(folds[k]) for k in range(K)], dtype=np.float64)
        base_ll_per_fold = np.array([binary_logloss(y[folds[k]], p0[folds[k]]) for k in range(K)], dtype=np.float64)

        r_unmasked = [np.empty((n_cfg, len(folds[j])), dtype=np.float64) for j in range(K)]
        ll_unmasked = np.zeros((n_cfg, K), dtype=np.float64)
        ll_excl = np.zeros((K, K, n_cfg), dtype=np.float64)

        def _eval_batch(d2_j, kt_j, Zq_j, Znb_j, g_nb, h_nb, extra_valid=None):
            nq_j, M_j = d2_j.shape
            d_lin = Zq_j.shape[1]
            p1 = d_lin + 1
            valid = (d2_j < 1e5) & (kt_j > -1e5)
            if extra_valid is not None:
                valid = valid & extra_valid
            if d_lin > 0:
                D = np.concatenate([np.ones((nq_j, M_j, 1), dtype=np.float64), (Znb_j - Zq_j[:, None, :]).astype(np.float64)], axis=2)
                idx_d = np.arange(1, p1)
            else:
                D, idx_d = None, None
            d2_min = np.min(np.where(valid, d2_j, np.float32(1e9)), axis=1).astype(np.float64)
            ood_env = np.exp(-np.maximum(d2_min - 4.0, 0.0))

            out_r = np.empty((n_cfg, nq_j), dtype=np.float64)
            ci = 0
            for isig, kap in ik_pairs:
                S = -np.float32(isig) * d2_j + np.float32(kap) * kt_j
                S_v = np.where(valid, S, np.float32(-1e9))
                W = np.where(valid, np.exp(np.clip(S_v - np.max(S_v, axis=1, keepdims=True), -30.0, 0.0)), np.float32(0.0)).astype(np.float64)
                wh = W * h_nb.astype(np.float64)
                wg = W * g_nb.astype(np.float64)
                num0 = np.sum(wg, axis=1)
                den0 = np.sum(wh, axis=1)
                if d_lin > 0:
                    H_base = np.einsum("nmi,nm,nmj->nij", D, wh, D, optimize=True)
                    rhs_base = np.einsum("nmi,nm->ni", D, wg, optimize=True)
                for lam0, lam_lin in lam_pairs:
                    if d_lin == 0 or lam_lin >= 1e8:
                        r = np.clip(num0 / (den0 + lam0), -3.5, 3.5)
                    else:
                        H = H_base.copy()
                        H[:, 0, 0] += lam0
                        H[:, idx_d, idx_d] += lam_lin
                        r = np.clip(np.linalg.solve(H, rhs_base[..., None])[:, 0, 0], -3.5, 3.5)
                    if isig > 0.0:
                        r = r * ood_env
                    out_r[ci] = r
                    ci += 1
            return out_r

        for j in range(K):
            va = folds[j]
            nb_idx = oof_idx_list[j]
            nb_fold = fold_of[nb_idx]
            g_nb, h_nb = g_all[nb_idx], h_all[nb_idx]
            d2_j, kt_j = oof_d2_list[j], oof_kt_list[j]
            Zq_j, Znb_j = oof_Zq_list[j], oof_Znb_list[j]

            r_mat = _eval_batch(d2_j, kt_j, Zq_j, Znb_j, g_nb, h_nb)
            r_unmasked[j] = r_mat
            for ci in range(n_cfg):
                ll_unmasked[ci, j] = binary_logloss(y[va], sigmoid(oof_m0[va] + r_mat[ci]))

            for k_excl in range(K):
                if k_excl == j:
                    continue
                r_mat_k = _eval_batch(d2_j, kt_j, Zq_j, Znb_j, g_nb, h_nb, extra_valid=(nb_fold != k_excl))
                for ci in range(n_cfg):
                    ll_excl[k_excl, j, ci] = binary_logloss(y[va], sigmoid(oof_m0[va] + r_mat_k[ci]))

        self.oof_r_ = np.zeros(n, dtype=np.float64)
        for k in range(K):
            other = [j for j in range(K) if j != k]
            w_o = fold_weights[other] / fold_weights[other].sum()
            base_other = float(np.dot(base_ll_per_fold[other], w_o))
            cand_other = (ll_excl[k, other, :].T) @ w_o
            best_ci = int(np.argmin(cand_other))
            if cand_other[best_ci] < base_other - 1e-5:
                self.oof_r_[folds[k]] = r_unmasked[k][best_ci]

        w_all = fold_weights / fold_weights.sum()
        self.best_cfg_ = configs[int(np.argmin(ll_unmasked @ w_all))]

        p0_c = np.clip(p0, 1e-12, 1 - 1e-12)
        p1_c = np.clip(sigmoid(oof_m0 + self.oof_r_), 1e-12, 1 - 1e-12)
        l0 = -(y * np.log(p0_c) + (1 - y) * np.log(1 - p0_c))
        l1 = -(y * np.log(p1_c) + (1 - y) * np.log(1 - p1_c))
        pval = block_dm_pval(l0 - l1, is_timeseries=False)
        self.active_ = bool(binary_logloss(y, p1_c) < binary_logloss(y, p0_c) - 1e-5 and pval < 0.05)

        self.base_models_ = base_models
        self.g_ref_, self.h_ref_ = g_all, h_all
        self.full_scaler_ = _fit_aniso_scaler(X, self.num_cols_, gain_tot)
        self.Za_ref_ = _apply_aniso_scaler(X, self.full_scaler_)
        self.lf_ref_all_ = np.hstack([extract_leaves(m, X, self.cat_features_) for m in base_models]) if self.active_ else None
        return self

    def predict_residual(self, X):
        X = np.asarray(X, dtype=np.float32)
        if not self.active_:
            return np.zeros(X.shape[0], dtype=np.float64)
        Za_te = _apply_aniso_scaler(X, self.full_scaler_)
        lf_te = np.hstack([extract_leaves(m, X, self.cat_features_) for m in self.base_models_])
        P_ref, P_te = _jl_leaf_embed([self.lf_ref_all_, lf_te], n_proj=self.n_proj, seed=self.seed + 99)
        idx_te, d2_te, kt_te = _exact_topk_candidates(
            Za_te, self.Za_ref_, P_te, P_ref, lf_te, self.lf_ref_all_,
            k_tree=self.k_tree, k_cont=self.k_cont,
        )
        isig, kap, lam0, lam_lin = self.best_cfg_
        scale = len(self.base_models_) / max(len(self.base_models_) - 1.0, 1.0)
        Zl_te = Za_te[:, self.top_local_idx_] if len(self.top_local_idx_) else np.zeros((len(X), 0), np.float32)
        Zl_ref = self.Za_ref_[:, self.top_local_idx_] if len(self.top_local_idx_) else np.zeros((len(self.Za_ref_), 0), np.float32)
        return _local_linear_newton_step(
            d2_te, kt_te, Zl_te, Zl_ref[idx_te], self.g_ref_[idx_te], self.h_ref_[idx_te],
            isig, kap, lam0 * scale, lam_lin * scale,
        )


def _fit_4fold_lgb_custom(X_tr, y_tr, cat_features, params_override: dict | None = None, seed: int = 42):
    n = len(y_tr)
    K = 4
    rng = np.random.default_rng(seed)
    idx0, idx1 = rng.permutation(np.where(y_tr == 0)[0]), rng.permutation(np.where(y_tr == 1)[0])
    c0, c1 = np.array_split(idx0, K), np.array_split(idx1, K)
    folds = [np.sort(np.concatenate([c0[k], c1[k]])) for k in range(K)]
    cf = cat_features if cat_features else "auto"
    oof_m0 = np.zeros(n, dtype=np.float64)
    models = []
    for k in range(K):
        itr = np.concatenate([folds[j] for j in range(K) if j != k])
        va = folds[k]
        es = int(0.88 * len(itr))
        pt = np.random.default_rng(seed + 10 + k).permutation(itr)
        p = default_lgb_params(seed + k, n_jobs=8)
        if params_override:
            p.update(params_override)
        dtr = lgb.Dataset(X_tr[pt[:es]], label=y_tr[pt[:es]], categorical_feature=cf, free_raw_data=False)
        des = lgb.Dataset(X_tr[pt[es:]], label=y_tr[pt[es:]], reference=dtr, categorical_feature=cf, free_raw_data=False)
        gm = lgb.train(p, dtr, num_boost_round=1500, valid_sets=[des], callbacks=[lgb.early_stopping(50, verbose=False)])
        oof_m0[va] = gm.predict(X_tr[va], raw_score=True)
        models.append(gm)
    return models, folds, oof_m0


def run_test_B():
    # Test 3 dormant sloped datasets + 2 active datasets (3-fold CV for speed, still strict OOS)
    suite = [
        ("elevators", 846),   # dormant sloped
        ("cpu_act", 761),     # dormant sloped
        ("house_16H", 821),   # dormant sloped
        ("sylvine", 41146),   # active noisy-subspace
        ("kin8nm", 807),      # active smooth manifold
    ]
    out = {}
    # Small hyperparameter grid for tuned LGBM (tests if RMA survives tuning!)
    tune_grid = [
        {"num_leaves": 31, "min_child_samples": 35, "learning_rate": 0.045, "lambda_l2": 2.0},
        {"num_leaves": 63, "min_child_samples": 15, "learning_rate": 0.03, "lambda_l2": 1.0},
        {"num_leaves": 127, "min_child_samples": 10, "learning_rate": 0.025, "lambda_l2": 0.5},
        {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.03, "lambda_l2": 5.0},
    ]

    for lbl, did in suite:
        _, X, y, cats = load_openml_clean(did)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        names = [
            "Def LGBM",
            "Def LGBM + TKN-0th",
            "Def LGBM + LL-TKN-1st",
            "LGBM linear_tree=True",
            "Tuned LGBM",
            "Tuned LGBM + TKN-0th",
            "Tuned LGBM + LL-TKN-1st",
        ]
        lls = {m: [] for m in names}
        act = {m: 0 for m in ["Def0", "Def1", "Tun0", "Tun1"]}
        best_cfgs_1st = []

        for fi, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
            seed = 42 + fi * 100

            # 1) Default LGBM + TKN-0th + LL-TKN-1st
            m_def, folds, oof_def = _fit_4fold_lgb_custom(X_tr, y_tr, cats, None, seed=seed)
            m0_te = np.mean([m.predict(X_te, raw_score=True) for m in m_def], axis=0)
            lls["Def LGBM"].append(binary_logloss(y_te, sigmoid(m0_te)))

            tkn0 = StaticResidualAdapter(seed=seed).fit(X_tr, y_tr, m_def, folds, oof_def, cats)
            act["Def0"] += int(tkn0.active_)
            lls["Def LGBM + TKN-0th"].append(binary_logloss(y_te, sigmoid(m0_te + tkn0.predict_residual(X_te))))

            tkn1 = LocalLinearTKN(d_lin=6, seed=seed).fit(X_tr, y_tr, m_def, folds, oof_def, cats)
            act["Def1"] += int(tkn1.active_)
            best_cfgs_1st.append(tkn1.best_cfg_)
            lls["Def LGBM + LL-TKN-1st"].append(binary_logloss(y_te, sigmoid(m0_te + tkn1.predict_residual(X_te))))

            # 2) LightGBM linear_tree=True (built-in piecewise linear trees)
            m_lin, _, _ = _fit_4fold_lgb_custom(
                X_tr, y_tr, cats,
                {"linear_tree": True, "linear_lambda": 1.0, "num_leaves": 15, "min_child_samples": 40, "learning_rate": 0.03},
                seed=seed,
            )
            m0_lin_te = np.mean([m.predict(X_te, raw_score=True) for m in m_lin], axis=0)
            lls["LGBM linear_tree=True"].append(binary_logloss(y_te, sigmoid(m0_lin_te)))

            # 3) Tuned LGBM (pick best OOF config from tune_grid) + TKN-0th + LL-TKN-1st
            best_ll, best_pack = 1e9, None
            for cfg in tune_grid:
                ms, fds, oof_c = _fit_4fold_lgb_custom(X_tr, y_tr, cats, cfg, seed=seed)
                ll_c = binary_logloss(y_tr, sigmoid(oof_c))
                if ll_c < best_ll:
                    best_ll, best_pack = ll_c, (ms, fds, oof_c)
            m_tun, f_tun, oof_tun = best_pack
            m0_tun_te = np.mean([m.predict(X_te, raw_score=True) for m in m_tun], axis=0)
            lls["Tuned LGBM"].append(binary_logloss(y_te, sigmoid(m0_tun_te)))

            tkn0_t = StaticResidualAdapter(seed=seed).fit(X_tr, y_tr, m_tun, f_tun, oof_tun, cats)
            act["Tun0"] += int(tkn0_t.active_)
            lls["Tuned LGBM + TKN-0th"].append(binary_logloss(y_te, sigmoid(m0_tun_te + tkn0_t.predict_residual(X_te))))

            tkn1_t = LocalLinearTKN(d_lin=6, seed=seed).fit(X_tr, y_tr, m_tun, f_tun, oof_tun, cats)
            act["Tun1"] += int(tkn1_t.active_)
            lls["Tuned LGBM + LL-TKN-1st"].append(binary_logloss(y_te, sigmoid(m0_tun_te + tkn1_t.predict_residual(X_te))))

        print(f"\n=== [TEST B] {lbl} (3-fold CV) | active: {act} ===")
        out[lbl] = {"active": act, "best_cfgs_1st": [list(c) for c in best_cfgs_1st]}
        for m in names:
            mu = float(np.mean(lls[m]))
            out[lbl][m] = round(mu, 5)
            print(f"  {m:26s} | LL={mu:.4f}")
    return out


# =============================================================================
# TEST C: MODEL-AGNOSTIC LOCAL MULTICALIBRATION (GBDT + NEURAL MLP AFTER PLATT)
# =============================================================================

def local_calibration_metrics(X_te: np.ndarray, y_te: np.ndarray, p: np.ndarray, cluster_ids: np.ndarray):
    """Computes Global ECE, Cluster-Weighted Local Calibration Error (LCE), and Worst-Slice Bias."""
    # Global ECE (10 quantile bins)
    qs = np.quantile(p, np.linspace(0, 1, 11))
    qs[0], qs[-1] = -1.0, 2.0
    ece = 0.0
    for i in range(10):
        m = (p > qs[i]) & (p <= qs[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_te)) * abs(float(y_te[m].mean() - p[m].mean()))

    # Feature-space local calibration error across held-out k-means clusters
    lce = 0.0
    worst_bias = 0.0
    for c in np.unique(cluster_ids):
        m = cluster_ids == c
        if m.sum() >= 20:
            bias = abs(float(y_te[m].mean() - p[m].mean()))
            lce += (m.sum() / len(y_te)) * bias
            worst_bias = max(worst_bias, bias)
    return {
        "ll": round(binary_logloss(y_te, p), 5),
        "brier": round(float(brier_score_loss(y_te, p)), 5),
        "auc": round(float(roc_auc_score(y_te, p)), 5),
        "global_ece": round(ece, 5),
        "local_ce": round(lce, 5),
        "worst_slice_bias": round(worst_bias, 5),
    }


def fit_platt(oof_m0, y_tr):
    res = minimize(lambda ab: binary_logloss(y_tr, sigmoid(ab[0] * oof_m0 + ab[1])), [1.0, 0.0], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


def run_test_C():
    suite = [
        ("sylvine", 41146),
        ("kin8nm", 807),
        ("churn", 40701),
        ("elevators", 846),
    ]
    out = {}
    for lbl, did in suite:
        _, X, y, cats = load_openml_clean(did)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        agg = {k: [] for k in [
            "LGBM + Global Platt",
            "LGBM + Platt + RMA-Repair",
            "MLP + Global Platt",
            "MLP + Platt + AuxTree-RMA",
        ]}

        for fi, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
            seed = 42 + fi * 100

            # Unbiased feature-space slices (fit k-means on standardized X_tr)
            sc_c = StandardScaler().fit(np.nan_to_num(X_tr, nan=0.0))
            km = MiniBatchKMeans(n_clusters=16, random_state=seed, n_init=5).fit(sc_c.transform(np.nan_to_num(X_tr, nan=0.0)))
            c_te = km.predict(sc_c.transform(np.nan_to_num(X_te, nan=0.0)))

            # --- 1) Base Model = LightGBM + Global Platt ---
            m_lgb, folds, oof_lgb = _fit_4fold_lgb_custom(X_tr, y_tr, cats, None, seed=seed)
            a_l, b_l = fit_platt(oof_lgb, y_tr)
            oof_lgb_cal = a_l * oof_lgb + b_l
            te_lgb_cal = a_l * np.mean([m.predict(X_te, raw_score=True) for m in m_lgb], axis=0) + b_l

            tkn_lgb = StaticResidualAdapter(seed=seed).fit(X_tr, y_tr, m_lgb, folds, oof_lgb_cal, cats)
            te_lgb_rep = te_lgb_cal + tkn_lgb.predict_residual(X_te)

            agg["LGBM + Global Platt"].append(local_calibration_metrics(X_te, y_te, sigmoid(te_lgb_cal), c_te))
            agg["LGBM + Platt + RMA-Repair"].append(local_calibration_metrics(X_te, y_te, sigmoid(te_lgb_rep), c_te))

            # --- 2) Base Model = Neural MLP + Global Platt + Auxiliary Residual-Geometry Forest RMA ---
            oof_mlp = np.zeros(len(y_tr), dtype=np.float64)
            te_mlp_list = []
            aux_forests = []
            for k in range(4):
                itr = np.concatenate([folds[j] for j in range(4) if j != k])
                va = folds[k]
                sc_m = StandardScaler().fit(np.nan_to_num(X_tr[itr], nan=0.0))
                mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=80, early_stopping=True, random_state=seed + k)
                mlp.fit(sc_m.transform(np.nan_to_num(X_tr[itr], nan=0.0)), y_tr[itr])
                p_va = np.clip(mlp.predict_proba(sc_m.transform(np.nan_to_num(X_tr[va], nan=0.0)))[:, 1], 1e-6, 1 - 1e-6)
                p_te = np.clip(mlp.predict_proba(sc_m.transform(np.nan_to_num(X_te, nan=0.0)))[:, 1], 1e-6, 1 - 1e-6)
                oof_mlp[va] = np.log(p_va / (1 - p_va))
                te_mlp_list.append(np.log(p_te / (1 - p_te)))

                # Auxiliary lightweight forest strictly on itr to provide supervised partition geometry for ANY base model!
                rf = ExtraTreesClassifier(n_estimators=150, max_depth=12, min_samples_leaf=10, n_jobs=8, random_state=seed + k)
                rf.fit(np.nan_to_num(X_tr[itr], nan=0.0), y_tr[itr])
                aux_forests.append(rf)

            a_m, b_m = fit_platt(oof_mlp, y_tr)
            oof_mlp_cal = a_m * oof_mlp + b_m
            te_mlp_cal = a_m * np.mean(te_mlp_list, axis=0) + b_m

            # Plug RMA onto the *non-tree* MLP using auxiliary forest geometry!
            tkn_mlp = StaticResidualAdapter(seed=seed).fit(
                np.nan_to_num(X_tr, nan=0.0), y_tr, aux_forests, folds, oof_mlp_cal, cats
            )
            te_mlp_rep = te_mlp_cal + tkn_mlp.predict_residual(np.nan_to_num(X_te, nan=0.0))

            agg["MLP + Global Platt"].append(local_calibration_metrics(X_te, y_te, sigmoid(te_mlp_cal), c_te))
            agg["MLP + Platt + AuxTree-RMA"].append(local_calibration_metrics(X_te, y_te, sigmoid(te_mlp_rep), c_te))

        print(f"\n=== [TEST C] {lbl} (3-fold CV, Local Calibration after Global Platt) ===")
        out[lbl] = {}
        for k, mlist in agg.items():
            avg = {mk: round(float(np.mean([d[mk] for d in mlist])), 5) for mk in mlist[0]}
            out[lbl][k] = avg
            print(
                f"  {k:28s} | LL={avg['ll']:.4f} | AUC={avg['auc']:.4f} | "
                f"GlobalECE={avg['global_ece']:.4f} | LocalCE={avg['local_ce']:.4f} | WorstSlice={avg['worst_slice_bias']:.4f}"
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=["A", "B", "C", "all"], default="all")
    args = ap.parse_args()

    res = {}
    if args.test in ("A", "all"):
        res["test_A_online_drift"] = run_test_A()
    if args.test in ("B", "all"):
        res["test_B_local_linear_and_tuned"] = run_test_B()
    if args.test in ("C", "all"):
        res["test_C_local_multicalibration"] = run_test_C()

    out_path = OUT_DIR / f"falsification_results_{args.test}.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
