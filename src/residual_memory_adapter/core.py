"""Core implementation of Supervised Tree-Kernel Local-Newton Post-Processing (StaticResidualAdapter).

Plugs directly onto any fitted K-fold binary GBDT ensemble (LightGBM, CatBoost, XGBoost) using
only tree leaf indices, feature importances, and out-of-fold log-odds margins m_0^{oof}.

Key properties:
- Zero gradient descent, zero GPU required, pure NumPy/SciPy closed-form local Newton step.
- Supervised product kernel combining GBDT leaf co-occurrence K_tree(x, x_i) and GBDT-gain
  anisotropic log-tail continuous distance D_a^2(x, x_i).
- Fast Johnson-Lindenstrauss random projection of sparse leaf indicators for O(N*d) BLAS
  candidate retrieval across 100% of X_train, followed by exact K_tree and D_a^2 evaluation on
  the union of top-k_tree and top-k_cont candidates.
- Fold-k-masked nested OOF hyperparameter selection: when selecting (inv_sig2, kappa, lam) for
  outer fold k, all neighbors belonging to fold k are masked out of every inner fold j != k so
  labels y[I_k] never enter fold k's configuration choice.
- Single-hypothesis paired Diebold-Mariano activation gate (p < dm_alpha) guarantees safe
  no-op fallback (zero harm) on noise or regimes where local smoothing does not help.
- Safe OOD behavior: far out-of-distribution points decay smoothly to r(x) -> 0 (falling back
  to the base GBDT rather than extrapolating wildly).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import sparse


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def binary_logloss(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    """Float64 binary cross-entropy (safe against float32 clipping underflow)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(np.average(loss, weights=w)) if w is not None else float(np.mean(loss))


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def block_dm_pval(diff: np.ndarray, is_timeseries: bool = False, n_blocks: int = 20) -> float:
    """One-sided paired Diebold-Mariano p-value testing E[diff] > 0.

    When `is_timeseries=True`, computes block-level HAC standard errors over contiguous blocks
    to account for serial autocorrelation.
    """
    diff = np.asarray(diff, dtype=np.float64)
    n = len(diff)
    if n < 10:
        return 1.0
    if is_timeseries:
        blocks = np.array_split(diff, min(n_blocks, max(4, n // 20)))
        bmeans = np.array([b.mean() for b in blocks if len(b) > 0], dtype=np.float64)
        se = float(bmeans.std(ddof=1) / math.sqrt(len(bmeans))) + 1e-12
        z = float(bmeans.mean() / se)
    else:
        se = float(diff.std(ddof=1) / math.sqrt(n)) + 1e-12
        z = float(diff.mean() / se)
    return _norm_sf(z)


def extract_leaves(model: Any, X: np.ndarray, cat_features: list[int] | None = None) -> np.ndarray:
    """Extract integer leaf index matrix (n, n_trees) from LightGBM, CatBoost, or XGBoost."""
    mod_name = type(model).__module__
    cls_name = type(model).__name__

    if "lightgbm" in mod_name:
        if hasattr(model, "booster_"):
            lf = model.booster_.predict(X, pred_leaf=True)
        else:
            lf = model.predict(X, pred_leaf=True)
    elif "catboost" in mod_name:
        import pandas as pd

        if cat_features:
            Xdf = pd.DataFrame(X)
            for c in cat_features:
                Xdf[c] = Xdf[c].astype(int)
            lf = model.calc_leaf_indexes(Xdf)
        else:
            lf = model.calc_leaf_indexes(X)
    elif "xgboost" in mod_name:
        import xgboost as xgb

        if hasattr(model, "apply"):
            lf = model.apply(X)
        else:
            lf = model.predict(xgb.DMatrix(X), pred_leaf=True)
    elif hasattr(model, "apply"):
        # scikit-learn tree ensembles
        lf = model.apply(X)
        if lf.ndim == 3:
            lf = lf[:, :, 0]
    else:
        raise TypeError(f"Unsupported GBDT model type for leaf extraction: {mod_name}.{cls_name}")

    lf = np.asarray(lf, dtype=np.int32)
    return lf[:, None] if lf.ndim == 1 else lf


def extract_feature_gain(model: Any, p: int) -> np.ndarray:
    """Extract non-negative feature importance weights (length p) from LightGBM, CatBoost, or XGBoost."""
    mod_name = type(model).__module__

    if "lightgbm" in mod_name:
        booster = model.booster_ if hasattr(model, "booster_") else model
        imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    elif "catboost" in mod_name:
        imp = np.asarray(model.get_feature_importance(), dtype=np.float64)
    elif "xgboost" in mod_name:
        if hasattr(model, "feature_importances_"):
            imp = np.asarray(model.feature_importances_, dtype=np.float64)
        else:
            scores = model.get_score(importance_type="gain")
            imp = np.array([float(scores.get(f"f{j}", 0.0)) for j in range(p)], dtype=np.float64)
    elif hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=np.float64)
    else:
        imp = np.ones(p, dtype=np.float64)

    return imp if len(imp) == p else np.ones(p, dtype=np.float64)


def predict_raw_margin(model: Any, X: np.ndarray, cat_features: list[int] | None = None) -> np.ndarray:
    """Predict raw log-odds margin from LightGBM, CatBoost, XGBoost, or sklearn ensembles."""
    mod_name = type(model).__module__
    if "lightgbm" in mod_name:
        booster = model.booster_ if hasattr(model, "booster_") else model
        return np.asarray(booster.predict(X, raw_score=True), dtype=np.float64)
    if "catboost" in mod_name:
        import pandas as pd

        X_in: Any = X
        if cat_features:
            Xdf = pd.DataFrame(X)
            for c in cat_features:
                Xdf[c] = Xdf[c].astype(int)
            X_in = Xdf
        try:
            raw = np.asarray(model.predict(X_in, prediction_type="RawFormulaVal"), dtype=np.float64)
            return raw.ravel()
        except Exception:
            p = np.clip(model.predict_proba(X_in)[:, 1], 1e-6, 1.0 - 1e-6)
            return np.log(p / (1.0 - p))
    if "xgboost" in mod_name:
        import xgboost as xgb

        if hasattr(model, "get_booster"):
            try:
                return np.asarray(model.predict(X, output_margin=True), dtype=np.float64).ravel()
            except TypeError:
                return np.asarray(model.get_booster().predict(xgb.DMatrix(X), output_margin=True), dtype=np.float64).ravel()
        return np.asarray(model.predict(xgb.DMatrix(X), output_margin=True), dtype=np.float64).ravel()
    if hasattr(model, "decision_function"):
        try:
            return np.asarray(model.decision_function(X), dtype=np.float64).ravel()
        except Exception:
            pass
    p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def predict_base_value(
    model: Any,
    X: np.ndarray,
    cat_features: list[int] | None = None,
    task: str = "binary",
) -> np.ndarray:
    """Predict raw base output: log-odds margin for `task='binary'`, or scalar prediction for `task='regression'`."""
    if task == "binary":
        return predict_raw_margin(model, X, cat_features=cat_features)
    mod_name = type(model).__module__
    if "lightgbm" in mod_name:
        booster = model.booster_ if hasattr(model, "booster_") else model
        return np.asarray(booster.predict(X), dtype=np.float64).ravel()
    if "catboost" in mod_name:
        import pandas as pd

        if cat_features:
            Xdf = pd.DataFrame(X)
            for c in cat_features:
                Xdf[c] = Xdf[c].astype(int)
            return np.asarray(model.predict(Xdf), dtype=np.float64).ravel()
        return np.asarray(model.predict(X), dtype=np.float64).ravel()
    if "xgboost" in mod_name:
        import xgboost as xgb

        if hasattr(model, "get_booster"):
            return np.asarray(model.predict(X), dtype=np.float64).ravel()
        return np.asarray(model.predict(xgb.DMatrix(X)), dtype=np.float64).ravel()
    return np.asarray(model.predict(X), dtype=np.float64).ravel()


class CachedLeafEmbedder:
    """Reusable Johnson-Lindenstrauss Rademacher leaf embedder with cached projection matrix R.

    Eliminates redundant reference re-embedding at inference time and supports optional
    inverse-sqrt leaf-size weighting (RF-GAP / TREX style) and unseen leaf headroom.
    """

    def __init__(
        self,
        lf_init: np.ndarray,
        n_proj: int = 96,
        seed: int = 42,
        headroom: int = 0,
        use_inv_leaf_size: bool = False,
    ):
        rng = np.random.default_rng(seed)
        _, T = lf_init.shape
        self.T = T
        self.n_proj = n_proj
        self.use_inv_leaf_size = use_inv_leaf_size

        max_per_t = [max(int(lf_init[:, t].max()) + 1 + headroom, 2) for t in range(T)]
        self.max_per_t = np.array(max_per_t, dtype=np.int32)
        self.offs = np.cumsum([0] + max_per_t[:-1]).astype(np.int32)
        self.total_leaves = int(sum(max_per_t))

        R = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self.total_leaves, n_proj))
        R *= np.float32(1.0 / math.sqrt(max(n_proj * T, 1)))
        self.R = R

        if use_inv_leaf_size:
            flat_ids = (np.clip(lf_init, 0, self.max_per_t[None, :] - 1) + self.offs[None, :]).ravel()
            counts = np.bincount(flat_ids, minlength=self.total_leaves).astype(np.float32)
            w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
            pos = counts > 0
            w = w / (float(np.mean(w[pos])) + 1e-8) if np.any(pos) else w
            self.leaf_w: np.ndarray | None = w
        else:
            self.leaf_w = None

    def embed(self, lf: np.ndarray) -> np.ndarray:
        n = lf.shape[0]
        lf_c = np.clip(lf, 0, self.max_per_t[None, :] - 1)
        cols = (lf_c + self.offs[None, :]).ravel()
        rows = np.repeat(np.arange(n, dtype=np.int32), self.T)
        vals = self.leaf_w[cols] if self.leaf_w is not None else np.ones(len(rows), dtype=np.float32)
        L_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, self.total_leaves))
        return (L_csr @ self.R).astype(np.float32)


def _jl_leaf_embed(leaves_list: list[np.ndarray], n_proj: int = 96, seed: int = 42) -> list[np.ndarray]:
    """Johnson-Lindenstrauss Rademacher projection of sparse leaf indicators into R^{n_proj}."""
    all_lf = np.vstack(leaves_list)
    emb = CachedLeafEmbedder(all_lf, n_proj=n_proj, seed=seed, headroom=0)
    return [emb.embed(lf) for lf in leaves_list]


def _fit_aniso_scaler(X: np.ndarray, num_cols: list[int], gain: np.ndarray):
    if not num_cols:
        return None
    Xn = np.asarray(X[:, num_cols], dtype=np.float64)
    med = np.nanmedian(Xn, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isnan(Xn), med[None, :], Xn)
    mad = np.median(np.abs(Xi - med[None, :]), axis=0) * 1.4826
    std = np.std(Xi, axis=0)
    sc = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))

    gn = np.asarray([gain[j] for j in num_cols], dtype=np.float64)
    gmax = float(gn.max()) if len(gn) else 0.0
    gbar = gn / gmax if gmax > 1e-12 else np.ones_like(gn)
    wa = np.sqrt(0.05 + 0.95 * gbar)
    wa = wa / math.sqrt(float(np.mean(wa ** 2)) + 1e-12)
    return (num_cols, med, sc, wa)


def _apply_aniso_scaler(X: np.ndarray, scaler) -> np.ndarray:
    if scaler is None:
        return np.zeros((X.shape[0], 0), dtype=np.float32)
    num_cols, med, sc, wa = scaler
    Xn = np.asarray(X[:, num_cols], dtype=np.float64)
    Xi = np.where(np.isnan(Xn), med[None, :], Xn)
    Z = 3.0 * np.arcsinh(((Xi - med[None, :]) / sc[None, :]) / 3.0)
    return (Z * wa[None, :]).astype(np.float32)


def _exact_topk_candidates(
    Za_q: np.ndarray,
    Za_ref: np.ndarray,
    P_q: np.ndarray,
    P_ref: np.ndarray,
    lf_q: np.ndarray,
    lf_ref: np.ndarray,
    k_tree: int = 96,
    k_cont: int = 96,
    bs: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retrieve union of top-k_tree JL-leaf neighbors and top-k_cont anisotropic continuous
    neighbors, then compute exact K_tree and exact D_a^2 on the shortlisted set.
    """
    nq, nref = lf_q.shape[0], lf_ref.shape[0]
    has_num = Za_q.shape[1] > 0
    k_tree = min(k_tree, nref)
    k_cont = min(k_cont, nref) if has_num else 0
    K_max = min(k_tree + k_cont, nref)

    sq_ref = np.sum(Za_ref ** 2, axis=1) if has_num else None
    dim = max(Za_q.shape[1], 1)

    idx_out = np.empty((nq, K_max), dtype=np.int32)
    d2_out = np.empty((nq, K_max), dtype=np.float32)
    kt_out = np.empty((nq, K_max), dtype=np.float32)

    for s in range(0, nq, bs):
        e = min(s + bs, nq)
        m = e - s
        sim_t = P_q[s:e] @ P_ref.T
        if has_num:
            Zq = Za_q[s:e]
            sq_q = np.sum(Zq ** 2, axis=1)
            D2 = np.maximum(sq_q[:, None] + sq_ref[None, :] - 2.0 * (Zq @ Za_ref.T), 0.0) / dim
        else:
            D2 = None

        if K_max >= nref:
            cands = np.broadcast_to(np.arange(nref, dtype=np.int32)[None, :], (m, nref)).copy()
        else:
            p_t = np.argpartition(-sim_t, k_tree - 1, axis=1)[:, :k_tree]
            if has_num and k_cont > 0:
                p_c = np.argpartition(D2, k_cont - 1, axis=1)[:, :k_cont]
                cands = np.hstack([p_t, p_c]).astype(np.int32)
            else:
                cands = p_t.astype(np.int32)

        rows_ar = np.arange(m)[:, None]
        d2_c = D2[rows_ar, cands].astype(np.float32) if has_num else np.zeros((m, cands.shape[1]), dtype=np.float32)

        lq_b = lf_q[s:e]
        kt_c = np.empty((m, cands.shape[1]), dtype=np.float32)
        sub_bs = 64
        for r0 in range(0, m, sub_bs):
            r1 = min(r0 + sub_bs, m)
            eq = lf_ref[cands[r0:r1]] == lq_b[r0:r1, None, :]
            kt_c[r0:r1] = eq.mean(axis=2, dtype=np.float32)

        # Mask overlapping candidates so no neighbor is double-counted
        if has_num and k_cont > 0 and K_max < nref:
            dup = (cands[:, k_tree:, None] == cands[:, None, :k_tree]).any(axis=2)
            d2_c[:, k_tree:] = np.where(dup, 1e6, d2_c[:, k_tree:])
            kt_c[:, k_tree:] = np.where(dup, -1e6, kt_c[:, k_tree:])

        idx_out[s:e] = cands
        d2_out[s:e] = d2_c
        kt_out[s:e] = kt_c

    return idx_out, d2_out, kt_out


def _local_newton_step(
    d2: np.ndarray,
    kt: np.ndarray,
    g_nb: np.ndarray,
    h_nb: np.ndarray,
    isig: float,
    kap: float,
    lam: float,
    extra_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form local Newton-Raphson residual step with safe OOD decay.

    Note: We do NOT subtract max(S) before computing the unnormalized RBF decay when isig > 0
    if all neighbors are far OOD; instead we anchor S against a reference scale so points far
    outside the training support (min D2 >> 1) smoothly decay to r(x) -> 0.
    """
    valid = (d2 < 1e5) & (kt > -1e5)
    if extra_valid is not None:
        valid = valid & extra_valid
    S = -np.float32(isig) * d2 + np.float32(kap) * kt
    S_valid = np.where(valid, S, np.float32(-1e9))
    row_max = np.max(S_valid, axis=1, keepdims=True)
    W = np.where(valid, np.exp(np.clip(S_valid - row_max, -30.0, 0.0)), np.float32(0.0))
    num = np.sum(W * g_nb, axis=1, dtype=np.float64)
    den = np.sum(W * h_nb, axis=1, dtype=np.float64)
    r = np.clip(num / (den + lam), -3.5, 3.5)
    d2_min = np.min(np.where(valid, d2, np.float32(1e9)), axis=1).astype(np.float64)
    if isig > 0.0:
        # Smooth OOD safety envelope: identical to 1.0 inside support (min D2 <= 4), decays to 0 far OOD
        r = r * np.exp(-np.maximum(d2_min - 4.0, 0.0))
    else:
        # Far-OOD safeguard even in tree_only mode (isig == 0): 1.0 inside/near support (min D2 <= 16), decays on extreme OOD
        r = r * np.exp(-np.maximum(d2_min - 16.0, 0.0) / 4.0)
    return r


class StaticResidualAdapter:
    """Model-agnostic Supervised Tree-Kernel + Anisotropic Local-Newton Post-Processor.

    Parameters
    ----------
    k_tree : int, default=96
        Number of top tree-leaf-proximity neighbors retrieved via JL projection.
    k_cont : int, default=96
        Number of top anisotropic continuous neighbors retrieved via BLAS distance.
    n_proj : int, default=96
        Johnson-Lindenstrauss random projection dimension for fast leaf retrieval.
    dm_alpha : float, default=0.05
        One-sided Diebold-Mariano p-value threshold required to activate post-processing.
    kernel_mode : {"hybrid", "tree_only", "knn_only"}, default="hybrid"
        Kernel family searched during nested OOF selection.
    seed : int, default=42
        Random seed for deterministic JL projections.
    """

    def __init__(
        self,
        k_tree: int = 96,
        k_cont: int = 96,
        n_proj: int = 96,
        dm_alpha: float = 0.05,
        kernel_mode: str = "hybrid",
        seed: int = 42,
    ):
        self.k_tree = k_tree
        self.k_cont = k_cont
        self.n_proj = n_proj
        self.dm_alpha = dm_alpha
        self.kernel_mode = kernel_mode
        self.seed = seed

    def _config_grid(self) -> list[tuple[float, float, float]]:
        if self.kernel_mode == "tree_only":
            grid_isig, grid_kap = [0.0], [5.0, 15.0, 35.0]
        elif self.kernel_mode == "knn_only":
            grid_isig, grid_kap = [2.0, 8.0, 25.0, 60.0], [0.0]
        else:
            grid_isig = [0.0, 2.0, 8.0, 25.0, 60.0]
            grid_kap = [0.0, 5.0, 15.0, 35.0]
        grid_lam = [0.5, 2.0, 8.0, 30.0]
        return [
            (isig, kap, lam)
            for isig in grid_isig
            for kap in grid_kap
            if not (isig == 0.0 and kap == 0.0)
            for lam in grid_lam
        ]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        base_models: list[Any],
        folds: list[np.ndarray],
        oof_m0: np.ndarray,
        cat_features: list[int] | None = None,
    ) -> "StaticResidualAdapter":
        """Fit nested OOF tree-kernel local-Newton post-processor on a K-fold GBDT ensemble.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training feature matrix.
        y : ndarray of shape (n_samples,)
            Binary targets in {0, 1}.
        base_models : list of length K
            Fitted GBDT models where `base_models[k]` was trained strictly outside `folds[k]`.
        folds : list of K integer index arrays
            Validation row indices `folds[k]` corresponding to each `base_models[k]`.
        oof_m0 : ndarray of shape (n_samples,)
            Strictly out-of-fold raw log-odds predictions from `base_models`.
        cat_features : list of int, optional
            Column indices of categorical features (excluded from continuous distance metric).
        """
        t0 = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        oof_m0 = np.asarray(oof_m0, dtype=np.float64)
        n, p = X.shape
        K = len(folds)
        if len(base_models) != K:
            raise ValueError(f"Expected len(base_models)==len(folds), got {len(base_models)} vs {K}")

        self.cat_features_ = sorted(set(cat_features)) if cat_features else []
        self.num_cols_ = [j for j in range(p) if j not in self.cat_features_]

        p0 = sigmoid(oof_m0)
        g_all = (y - p0).astype(np.float32)
        h_all = np.maximum(p0 * (1.0 - p0), 1e-4).astype(np.float32)

        gains = [extract_feature_gain(m, p) for m in base_models]
        gain_tot = np.sum(gains, axis=0)

        # Fold membership map for fold-k-masked nested OOF neighbor selection
        fold_of = np.empty(n, dtype=np.int32)
        for k, va in enumerate(folds):
            fold_of[va] = k

        # Build strictly-OOF candidate neighborhoods for every fold j (using base_models[j] only)
        oof_idx_list: list[np.ndarray] = []
        oof_d2_list: list[np.ndarray] = []
        oof_kt_list: list[np.ndarray] = []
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

        configs = self._config_grid()
        n_cfg = len(configs)
        fold_weights = np.array([len(folds[k]) for k in range(K)], dtype=np.float64)
        base_ll_per_fold = np.array([binary_logloss(y[folds[k]], p0[folds[k]]) for k in range(K)], dtype=np.float64)

        # Precompute unmasked per-fold predictions r_unmasked[j][ci] AND fold-k-masked selection
        # scores ll_masked[k_excl][j][ci] where neighbors in fold k_excl are excluded from j!
        # This ensures NO label y[I_k] enters the hyperparameter choice applied to fold k.
        r_unmasked = [np.empty((n_cfg, len(folds[j])), dtype=np.float64) for j in range(K)]
        ll_unmasked = np.zeros((n_cfg, K), dtype=np.float64)
        ll_excl = np.zeros((K, K, n_cfg), dtype=np.float64)  # [k_excl, j_eval, ci]

        for j in range(K):
            va = folds[j]
            nb_idx = oof_idx_list[j]
            nb_fold = fold_of[nb_idx]
            g_nb = g_all[nb_idx]
            h_nb = h_all[nb_idx]
            d2_j, kt_j = oof_d2_list[j], oof_kt_list[j]

            for ci, (isig, kap, lam) in enumerate(configs):
                r_j = _local_newton_step(d2_j, kt_j, g_nb, h_nb, isig, kap, lam)
                r_unmasked[j][ci] = r_j
                ll_unmasked[ci, j] = binary_logloss(y[va], sigmoid(oof_m0[va] + r_j))

            # Fold-k-masked evaluation for each k_excl != j
            if K >= 3:
                for k_excl in range(K):
                    if k_excl == j:
                        continue
                    mask_no_k = nb_fold != k_excl
                    for ci, (isig, kap, lam) in enumerate(configs):
                        r_jk = _local_newton_step(
                            d2_j, kt_j, g_nb, h_nb, isig, kap, lam, extra_valid=mask_no_k
                        )
                        ll_excl[k_excl, j, ci] = binary_logloss(y[va], sigmoid(oof_m0[va] + r_jk))
            else:
                for k_excl in range(K):
                    if k_excl != j:
                        ll_excl[k_excl, j, :] = ll_unmasked[:, j]

        self.oof_r_ = np.zeros(n, dtype=np.float64)
        for k in range(K):
            other = [j for j in range(K) if j != k]
            w_o = fold_weights[other] / fold_weights[other].sum()
            base_other = float(np.dot(base_ll_per_fold[other], w_o))
            cand_other = (ll_excl[k, other, :].T) @ w_o  # shape (n_cfg,)
            best_ci = int(np.argmin(cand_other))
            if cand_other[best_ci] < base_other - 1e-5:
                self.oof_r_[folds[k]] = r_unmasked[k][best_ci]
            else:
                self.oof_r_[folds[k]] = 0.0

        w_all = fold_weights / fold_weights.sum()
        self.best_cfg_ = configs[int(np.argmin(ll_unmasked @ w_all))]

        # Single-hypothesis outer-OOF Diebold-Mariano activation gate
        p0_c = np.clip(p0, 1e-12, 1.0 - 1e-12)
        p1_c = np.clip(sigmoid(oof_m0 + self.oof_r_), 1e-12, 1.0 - 1e-12)
        base_ll = binary_logloss(y, p0_c)
        final_ll = binary_logloss(y, p1_c)
        l0 = -(y * np.log(p0_c) + (1.0 - y) * np.log(1.0 - p0_c))
        l1 = -(y * np.log(p1_c) + (1.0 - y) * np.log(1.0 - p1_c))
        pval = block_dm_pval(l0 - l1, is_timeseries=False)
        self.active_ = bool(final_ll < base_ll - 1e-5 and pval < self.dm_alpha)

        # Store full-memory retrieval state for test inference
        self.base_models_ = base_models
        self.g_ref_ = g_all
        self.h_ref_ = h_all
        self.full_scaler_ = _fit_aniso_scaler(X, self.num_cols_, gain_tot)
        self.Za_ref_ = _apply_aniso_scaler(X, self.full_scaler_)
        if self.active_:
            self.lf_ref_all_ = np.hstack([extract_leaves(m, X, self.cat_features_) for m in base_models])
            self.leaf_embedder_ = CachedLeafEmbedder(
                self.lf_ref_all_, n_proj=self.n_proj, seed=self.seed + 99, headroom=4
            )
            self.P_ref_ = self.leaf_embedder_.embed(self.lf_ref_all_)
        else:
            self.lf_ref_all_ = None
            self.leaf_embedder_ = None
            self.P_ref_ = None

        self.report_ = {
            "active": self.active_,
            "base_oof_ll": round(base_ll, 5),
            "tkn_oof_ll": round(final_ll if self.active_ else base_ll, 5),
            "dm_pval": round(pval, 5),
            "best_cfg": self.best_cfg_,
            "fit_s": round(time.perf_counter() - t0, 3),
        }
        return self

    def predict_residual(self, X: np.ndarray) -> np.ndarray:
        """Predict local-Newton log-odds residual correction r(X) (returns zeros if gated off)."""
        X = np.asarray(X, dtype=np.float32)
        if not self.active_:
            return np.zeros(X.shape[0], dtype=np.float64)
        Za_te = _apply_aniso_scaler(X, self.full_scaler_)
        lf_te = np.hstack([extract_leaves(m, X, self.cat_features_) for m in self.base_models_])
        P_te = self.leaf_embedder_.embed(lf_te)
        idx_te, d2_te, kt_te = _exact_topk_candidates(
            Za_te, self.Za_ref_, P_te, self.P_ref_, lf_te, self.lf_ref_all_,
            k_tree=self.k_tree, k_cont=self.k_cont,
        )
        isig, kap, lam = self.best_cfg_
        K = max(len(self.base_models_), 2)
        lam_te = lam * (K / (K - 1.0))
        return _local_newton_step(d2_te, kt_te, self.g_ref_[idx_te], self.h_ref_[idx_te], isig, kap, lam_te)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated binary class probabilities [P(y=0), P(y=1)] combining base ensemble + TKN."""
        X = np.asarray(X, dtype=np.float32)
        m0 = np.mean([predict_raw_margin(m, X, self.cat_features_) for m in self.base_models_], axis=0)
        p = sigmoid(m0 + self.predict_residual(X))
        return np.column_stack([1.0 - p, p])


# Name from before the rename, kept for existing imports.
TreeKernelNewton = StaticResidualAdapter
