"""Test A2: Diagnosing & Fixing Online Localized Drift-Repair Memory.

Tests the exact mathematical hypothesis exposed by Test A:
  Why did naive Online MNMK lose to Online Global Recal in Test A?
  1. It operated on raw frozen m0 (so global drift / overconfidence wasn't stripped first).
  2. Single-step Newton r = sum(w*g) / (sum(w*h) + lam) collapses when the frozen GBDT
     is confident (p0 ~ 0.005 => h0 ~ 0.005 << lam=4.0) and a localized slice flips!
  3. Solution:
     (a) Base = Online Global Recal (a_t * m0(x) + b_t)  [handles global shift/overconfidence]
     (b) Local patch = Exact Damped Local-Likelihood Solver (3-step exact IRLS solving
         min_r sum_i w_i * BCE(y_i, m_cal(x_i) + r) + 0.5 * lam * r^2, with lam
         calibrated to normalized kernel weights, OR exact Empirical-Bayes local
         probability posterior!).
     (c) Also compare on pure local-drift, real electricity, real airlines, AND
         a multi-regime sudden shift stream!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from falsification_showdown import CachedLeafEmbedder, load_openml_clean
from tree_kernel_newton.core import (
    _apply_aniso_scaler,
    _exact_topk_candidates,
    _fit_aniso_scaler,
    binary_logloss,
    extract_feature_gain,
    extract_leaves,
    sigmoid,
)
from tree_kernel_newton.multiscale import default_lgb_params


def exact_local_irls_patch(
    W: np.ndarray,        # (nq, M) normalized or unnormalized non-negative weights
    y_nb: np.ndarray,     # (nq, M) in {0, 1}
    m_nb: np.ndarray,     # (nq, M) current calibrated base margin of neighbor i
    lam: float = 0.5,     # L2 prior on residual r (in effective-sample units!)
    n_iter: int = 4,
) -> np.ndarray:
    """Exact damped local log-likelihood step via vectorized 4-step Newton/IRLS:
        min_r  sum_i w_i * BCE(y_i, m_nb_i + r) + 0.5 * lam * r^2
    Crucial fix over 1-step MNMK:
      - Re-evaluates p(m_nb + r) and h = p(1-p) at each Newton iteration, so even if
        a frozen model was 99.8% confident (m0 = -6) and a slice flipped to y=1,
        IRLS moves cleanly out of the flat Hessian trap in 3-4 iterations!
      - Because W is normalized by row_max (max weight = 1), effective sample size is
        n_eff = sum(W), so lam ~ 0.5-2.0 acts cleanly as a prior of ~2-8 pseudo-samples
        regardless of base confidence!
    """
    r = np.zeros(W.shape[0], dtype=np.float64)
    for _ in range(n_iter):
        p = sigmoid(m_nb + r[:, None])
        g = np.sum(W * (y_nb - p), axis=1) - lam * r
        h = np.sum(W * np.maximum(p * (1.0 - p), 1e-4), axis=1) + lam
        step = np.clip(g / h, -2.5, 2.5)
        r = np.clip(r + step, -6.0, 6.0)
    return r


class OnlineGlobalLocalMNMK:
    """Hierarchical Online Global Recalibration + Localized Exact-IRLS Tree-Kernel Memory."""

    def __init__(
        self,
        model,
        X_init: np.ndarray,
        cat_features: list[int],
        window_size: int = 4000,
        half_life: float = 600.0,
        kappa: float = 16.0,
        isig: float = 4.0,
        lam: float = 1.0,
        k_tree: int = 96,
        k_cont: int = 64,
        n_proj: int = 96,
        use_irls: bool = True,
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
        self.use_irls = use_irls

        gain = extract_feature_gain(model, X_init.shape[1])
        self.scaler = _fit_aniso_scaler(X_init, self.num_cols, gain)
        lf_init = extract_leaves(model, X_init, cat_features)
        self.embedder = CachedLeafEmbedder(lf_init, n_proj=n_proj, seed=seed, use_inv_leaf_size=False)

        self.buf_lf, self.buf_P, self.buf_Za = [], [], []
        self.buf_y, self.buf_m0, self.buf_t = [], [], []

        # Online prequential shrinkage alpha in [0, 1] learned online via 1D exponential-weighted log-loss!
        # Automatically sets alpha=0 (exact no-op -> Global Recal) if local patch doesn't beat Global Recal!
        self.hist_cal_m = []
        self.hist_raw_r = []
        self.hist_y_gate = []
        self.hist_t_gate = []
        self.alpha_gate = 0.0

    def _arrays(self):
        if not self.buf_y:
            return None
        lf = np.vstack(self.buf_lf)
        P = np.vstack(self.buf_P)
        Za = np.vstack(self.buf_Za)
        y = np.concatenate(self.buf_y)
        m0 = np.concatenate(self.buf_m0)
        t = np.concatenate(self.buf_t)
        if len(y) > self.window_size:
            s = len(y) - self.window_size
            lf, P, Za, y, m0, t = lf[s:], P[s:], Za[s:], y[s:], m0[s:], t[s:]
            self.buf_lf, self.buf_P, self.buf_Za = [lf], [P], [Za]
            self.buf_y, self.buf_m0, self.buf_t = [y], [m0], [t]
        return lf, P, Za, y, m0, t

    def predict(self, X: np.ndarray, m0_q: np.ndarray, ab_global: np.ndarray, t_query: np.ndarray):
        m_cal_q = ab_global[0] * m0_q + ab_global[1]
        arrs = self._arrays()
        if arrs is None or len(arrs[3]) < 50:
            z = np.zeros(len(X), dtype=np.float64)
            return m_cal_q, z, m_cal_q

        lf_ref, P_ref, Za_ref, y_ref, m0_ref, t_ref = arrs
        m_cal_ref = ab_global[0] * m0_ref + ab_global[1]

        lf_q = extract_leaves(self.model, X, self.cat_features)
        P_q = self.embedder.embed(lf_q)
        Za_q = _apply_aniso_scaler(X, self.scaler)

        k_cont = self.k_cont if self.isig > 0 else 0
        idx, d2, kt = _exact_topk_candidates(
            Za_q, Za_ref, P_q, P_ref, lf_q, lf_ref,
            k_tree=self.k_tree, k_cont=k_cont, bs=512,
        )
        dt = np.maximum(t_query[:, None] - t_ref[idx], 0.0).astype(np.float32)
        valid = (d2 < 1e5) & (kt > -1e5)
        S = -np.float32(self.isig) * d2 + np.float32(self.kappa) * kt - np.float32(self.decay_rate) * dt
        S_v = np.where(valid, S, np.float32(-1e9))
        W = np.where(valid, np.exp(np.clip(S_v - np.max(S_v, axis=1, keepdims=True), -30.0, 0.0)), np.float32(0.0)).astype(np.float64)

        y_nb = y_ref[idx]
        m_nb = m_cal_ref[idx]
        if self.use_irls:
            r_raw = exact_local_irls_patch(W, y_nb, m_nb, lam=self.lam, n_iter=4)
        else:
            p_nb = sigmoid(m_nb)
            r_raw = np.clip(np.sum(W * (y_nb - p_nb), axis=1) / (np.sum(W * np.maximum(p_nb * (1 - p_nb), 1e-4), axis=1) + self.lam), -4.0, 4.0)

        m_final = m_cal_q + self.alpha_gate * r_raw
        return m_cal_q, r_raw, m_final

    def update(self, X: np.ndarray, y: np.ndarray, m0: np.ndarray, m_cal_pred: np.ndarray, r_raw_pred: np.ndarray, t_obs: np.ndarray):
        # Update online optimal shrinkage alpha in [0, 1.2] on recent prequential OOS window!
        self.hist_cal_m.append(m_cal_pred)
        self.hist_raw_r.append(r_raw_pred)
        self.hist_y_gate.append(y)
        self.hist_t_gate.append(t_obs)
        all_yg = np.concatenate(self.hist_y_gate)
        if len(all_yg) > 2000:
            s = len(all_yg) - 2000
            self.hist_cal_m = [np.concatenate(self.hist_cal_m)[s:]]
            self.hist_raw_r = [np.concatenate(self.hist_raw_r)[s:]]
            self.hist_y_gate = [all_yg[s:]]
            self.hist_t_gate = [np.concatenate(self.hist_t_gate)[s:]]
        mc = np.concatenate(self.hist_cal_m)
        rr = np.concatenate(self.hist_raw_r)
        yg = np.concatenate(self.hist_y_gate)
        tg = np.concatenate(self.hist_t_gate)

        if len(yg) >= 150 and np.std(rr) > 1e-5:
            w = np.exp(-self.decay_rate * np.maximum(tg[-1] - tg, 0.0))
            w /= w.sum()
            grid = np.linspace(0.0, 1.2, 25)
            losses = []
            for a in grid:
                p = np.clip(sigmoid(mc + a * rr), 1e-12, 1 - 1e-12)
                losses.append(float(-np.sum(w * (yg * np.log(p) + (1 - yg) * np.log(1 - p)))))
            best_i = int(np.argmin(losses))
            # Safe gate: only activate if meaningfully better than alpha=0
            self.alpha_gate = float(grid[best_i]) if losses[best_i] < losses[0] - 5e-4 else 0.0

        lf = extract_leaves(self.model, X, self.cat_features)
        P = self.embedder.embed(lf)
        Za = _apply_aniso_scaler(X, self.scaler)
        self.buf_lf.append(lf)
        self.buf_P.append(P)
        self.buf_Za.append(Za)
        self.buf_y.append(y.astype(np.float64))
        self.buf_m0.append(m0.astype(np.float64))
        self.buf_t.append(t_obs.astype(np.float32))


def run_stream_A2(name, X, y, cats, init_frac=0.20, batch_size=250, delay_batches=0, window_size=4000, half_life=500.0):
    n = len(y)
    n_init = int(n * init_frac)
    X_init, y_init = X[:n_init], y[:n_init]
    es = int(0.85 * n_init)
    cf = cats if cats else "auto"
    dtr = lgb.Dataset(X_init[:es], label=y_init[:es], categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X_init[es:], label=y_init[es:], reference=dtr, categorical_feature=cf, free_raw_data=False)
    frozen_lgb = lgb.train(
        default_lgb_params(seed=42, n_jobs=8),
        dtr, num_boost_round=800, valid_sets=[des],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    m_irls_hyb = OnlineGlobalLocalMNMK(
        frozen_lgb, X_init, cats, window_size=window_size, half_life=half_life,
        kappa=18.0, isig=6.0, lam=1.0, use_irls=True,
    )
    m_irls_tree = OnlineGlobalLocalMNMK(
        frozen_lgb, X_init, cats, window_size=window_size, half_life=half_life,
        kappa=20.0, isig=0.0, lam=1.0, use_irls=True,
    )
    m_1step = OnlineGlobalLocalMNMK(
        frozen_lgb, X_init, cats, window_size=window_size, half_life=half_life,
        kappa=18.0, isig=6.0, lam=1.0, use_irls=False,
    )

    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_lgb.predict(val_X, raw_score=True)
    val_t = np.arange(es, n_init, dtype=np.float32)
    for m in (m_irls_hyb, m_irls_tree, m_1step):
        m.update(val_X, val_y, val_m0, val_m0, np.zeros(len(val_y)), val_t)

    hist_X, hist_y, hist_m0, hist_t = [val_X], [val_y], [val_m0], [val_t]
    ab_global = np.array([1.0, 0.0], dtype=np.float64)
    refit_model = frozen_lgb
    retrain_model = frozen_lgb
    pending = []

    preds = {k: [] for k in [
        "Frozen LGBM",
        "Online Global Recal",
        "LGBM refit (leaf refresh)",
        "Global + 1-Step MNMK",
        "Global + Exact-IRLS MNMK (Tree)",
        "Global + Exact-IRLS MNMK (Hyb)",
        "Periodic Full Retrain",
    ]}
    ys_all = []
    batch_idx = 0

    for s in range(n_init, n, batch_size):
        e = min(s + batch_size, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float32)

        while pending and pending[0][0] <= batch_idx:
            _, pX, py, pm0, pmc, pr1, prt, prh, pt = pending.pop(0)
            m_1step.update(pX, py, pm0, pmc, pr1, pt)
            m_irls_tree.update(pX, py, pm0, pmc, prt, pt)
            m_irls_hyb.update(pX, py, pm0, pmc, prh, pt)

            hist_X.append(pX); hist_y.append(py); hist_m0.append(pm0); hist_t.append(pt)
            all_y = np.concatenate(hist_y)
            if len(all_y) > window_size:
                all_X = np.vstack(hist_X)[-window_size:]
                all_y = all_y[-window_size:]
                all_m0 = np.concatenate(hist_m0)[-window_size:]
                all_t = np.concatenate(hist_t)[-window_size:]
                hist_X, hist_y, hist_m0, hist_t = [all_X], [all_y], [all_m0], [all_t]
            else:
                all_X, all_m0, all_t = np.vstack(hist_X), np.concatenate(hist_m0), np.concatenate(hist_t)

            w_rec = np.exp(-(math.log(2.0) / half_life) * np.maximum(all_t[-1] - all_t, 0.0))
            w_rec /= w_rec.sum()
            def obj_rec(ab):
                p = np.clip(sigmoid(ab[0] * all_m0 + ab[1]), 1e-12, 1 - 1e-12)
                return float(-np.sum(w_rec * (all_y * np.log(p) + (1 - all_y) * np.log(1 - p))) + 1e-3 * ((ab[0] - 1.0)**2 + ab[1]**2))
            ab_global = minimize(obj_rec, ab_global, method="Nelder-Mead", options={"maxiter": 60}).x

            if batch_idx % 10 == 0 and len(all_y) >= 500:
                try:
                    refit_model = frozen_lgb.refit(all_X, all_y, decay_rate=0.5)
                except Exception:
                    refit_model = frozen_lgb
                cut = int(0.85 * len(all_y))
                dtr_r = lgb.Dataset(all_X[:cut], label=all_y[:cut], categorical_feature=cf, free_raw_data=False)
                des_r = lgb.Dataset(all_X[cut:], label=all_y[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
                retrain_model = lgb.train(
                    default_lgb_params(seed=42 + batch_idx, n_jobs=8),
                    dtr_r, num_boost_round=500, valid_sets=[des_r],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )

        m0_b = frozen_lgb.predict(Xb, raw_score=True)
        mc_b, r1_raw, m1_fin = m_1step.predict(Xb, m0_b, ab_global, tb)
        _, rt_raw, mt_fin = m_irls_tree.predict(Xb, m0_b, ab_global, tb)
        _, rh_raw, mh_fin = m_irls_hyb.predict(Xb, m0_b, ab_global, tb)

        preds["Frozen LGBM"].append(sigmoid(m0_b))
        preds["Online Global Recal"].append(sigmoid(mc_b))
        preds["LGBM refit (leaf refresh)"].append(sigmoid(refit_model.predict(Xb, raw_score=True)))
        preds["Global + 1-Step MNMK"].append(sigmoid(m1_fin))
        preds["Global + Exact-IRLS MNMK (Tree)"].append(sigmoid(mt_fin))
        preds["Global + Exact-IRLS MNMK (Hyb)"].append(sigmoid(mh_fin))
        preds["Periodic Full Retrain"].append(sigmoid(retrain_model.predict(Xb, raw_score=True)))
        ys_all.append(yb)
        pending.append((batch_idx + 1 + delay_batches, Xb, yb, m0_b, mc_b, r1_raw, rt_raw, rh_raw, tb))
        batch_idx += 1

    y_eval = np.concatenate(ys_all)
    print(f"\n=== [TEST A2] {name} ===")
    for k, plist in preds.items():
        p = np.concatenate(plist)
        print(f"  {k:32s} | LL={binary_logloss(y_eval, p):.4f} | AUC={roc_auc_score(y_eval, p):.4f}")


if __name__ == "__main__":
    _, X_el, y_el, cats_el = load_openml_clean(151)
    run_stream_A2("electricity (delay=0)", X_el, y_el, cats_el, half_life=400.0)
    run_stream_A2("electricity (delay=4 = 1000 rows)", X_el, y_el, cats_el, delay_batches=4, half_life=700.0)

    _, X_air, y_air, cats_air = load_openml_clean(1169, max_rows=40000)
    run_stream_A2("airlines (40k chronological)", X_air, y_air, cats_air, batch_size=300, window_size=5000, half_life=800.0)

    _, X_ch, y_ch, cats_ch = load_openml_clean(40701)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(y_ch))
    X_ch, y_ch = X_ch[perm], y_ch[perm].copy()
    num_cols = [j for j in range(X_ch.shape[1]) if j not in cats_ch]
    q0, q1 = np.quantile(X_ch[:, num_cols[0]], 0.55), np.quantile(X_ch[:, num_cols[1]], 0.55)
    slice_mask = (np.arange(len(y_ch)) >= int(0.40 * len(y_ch))) & (X_ch[:, num_cols[0]] > q0) & (X_ch[:, num_cols[1]] > q1)
    neg_in_slice = np.where(slice_mask & (y_ch == 0))[0]
    y_ch[rng.choice(neg_in_slice, size=int(0.70 * len(neg_in_slice)), replace=False)] = 1.0
    run_stream_A2("churn (localized 20%-slice drift burst)", X_ch, y_ch, cats_ch, init_frac=0.25, batch_size=150, window_size=2500, half_life=300.0)
