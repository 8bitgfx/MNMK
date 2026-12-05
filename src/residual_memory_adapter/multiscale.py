"""Multi-Scale Tree-Kernel Newton + Periodic-SwiGLU Residual Classifier (TKRClassifier).

Combines two orthogonal representations with a K-fold LightGBM base ensemble:
1. Local Supervised Tree-Kernel Newton (`StaticResidualAdapter`) for local leaf-manifold staircase error.
2. Global Periodic-Embedding SwiGLU (`PLR-SwiGLU`, pure NumPy) on a GBDT-gain-aligned, modality-separated
   feature pipeline for smooth oblique and periodic global manifolds.
Combined via strictly nested cross-fitted affine log-odds fusion gated by a paired Diebold-Mariano test.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import skew

from .core import StaticResidualAdapter, binary_logloss, block_dm_pval, sigmoid


def default_lgb_params(seed: int = 42, n_jobs: int = -1) -> dict:
    """Canonical LightGBM binary classification parameters."""
    return {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.045,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 35,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 2.0,
        "max_bin": 255,
        "num_threads": n_jobs,
        "verbose": -1,
        "seed": seed,
    }


def _spectral_stein_dirs(Z: np.ndarray, r_tilde: np.ndarray, n_dirs: int = 8) -> np.ndarray:
    if Z.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n = Z.shape[0]
    w = np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    Zf = Z.astype(np.float64)
    rt = r_tilde.astype(np.float64)
    g = Zf.T @ (w * rt)
    M_cov = (Zf.T * (w * rt)) @ Zf
    r2_bar = float(np.sum(w * rt * rt))
    M_en = (Zf.T * (w * (rt * rt - r2_bar))) @ Zf

    def _norm(A):
        nrm = float(np.linalg.norm(A, "fro"))
        return A / nrm if nrm > 1e-9 else A

    S = _norm(np.outer(g, g)) + _norm(M_cov @ M_cov) + _norm(M_en @ M_en)
    S = 0.5 * (S + S.T)
    _, eigvecs = np.linalg.eigh(S)
    k = min(n_dirs, Z.shape[1])
    return eigvecs[:, -k:][:, ::-1].astype(np.float32)


class _MetricAlignedPipeline:
    """Modality-separated GBDT-gain-aligned feature pipeline (continuous ZCA + inner-OOF cat encoding)."""

    def __init__(self, cat_features: list[int], max_num_dims: int = 48, n_spec_dirs: int = 8, seed: int = 42):
        self.cat_features = sorted(set(cat_features))
        self.max_num_dims = max_num_dims
        self.n_spec_dirs = n_spec_dirs
        self.seed = seed

    def fit_transform(self, X: np.ndarray, y: np.ndarray, m0: np.ndarray, gain_imp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        self.num_cols_ = [j for j in range(p) if j not in self.cat_features]
        self.cat_cols_ = list(self.cat_features)

        p0 = sigmoid(m0)
        r_raw = y - p0
        h_raw = p0 * (1.0 - p0)
        r_tilde = r_raw / np.sqrt(h_raw + 1e-4)

        self.miss_cols_ = []
        if self.num_cols_:
            Xn = X[:, self.num_cols_].copy()
            miss_mask = np.isnan(Xn)
            self.miss_cols_ = [i for i, mr in enumerate(miss_mask.mean(axis=0)) if mr > 0.005]
            miss_feats = miss_mask[:, self.miss_cols_].astype(np.float32) if self.miss_cols_ else np.zeros((n, 0), np.float32)

            self.med_ = np.nanmedian(Xn, axis=0)
            self.med_ = np.where(np.isfinite(self.med_), self.med_, 0.0)
            Xn = np.where(miss_mask, self.med_[None, :], Xn)

            self.skew_mask_ = np.zeros(Xn.shape[1], dtype=bool)
            self.skew_scale_ = np.ones(Xn.shape[1], dtype=np.float64)
            for j in range(Xn.shape[1]):
                col = Xn[:, j]
                if np.min(col) >= 0.0 and np.std(col) > 1e-8:
                    sk = float(skew(col))
                    if np.isfinite(sk) and sk > 2.0:
                        pos = col[col > 0.0]
                        s_pos = float(np.std(pos)) if len(pos) > 5 and np.std(pos) > 1e-8 else float(np.std(col))
                        self.skew_mask_[j] = True
                        self.skew_scale_[j] = max(s_pos, 1e-6)
                        Xn[:, j] = np.log1p(col / self.skew_scale_[j])

            self.med2_ = np.median(Xn, axis=0)
            mad = np.median(np.abs(Xn - self.med2_[None, :]), axis=0) * 1.4826
            std = np.std(Xn, axis=0)
            self.scale_ = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
            Z = (Xn - self.med2_[None, :]) / self.scale_[None, :]
            Zt = 3.0 * np.arcsinh(Z / 3.0)

            Zw = np.clip(Zt, -6.0, 6.0)
            self.z_mean_ = Zw.mean(axis=0, keepdims=True)
            Zw = Zw - self.z_mean_
            cov = (Zw.T @ Zw) / max(n - 1, 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + 1e-2)
            self.W_zca_ = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
            Z_w = ((Zt - self.z_mean_) @ self.W_zca_).astype(np.float32)

            g_num = np.asarray([gain_imp[j] for j in self.num_cols_], dtype=np.float64)
            g_max = float(np.max(g_num)) if len(g_num) else 0.0
            g_bar = g_num / g_max if g_max > 1e-12 else np.ones_like(g_num)
            self.aniso_a_ = np.sqrt(0.05 + 0.95 * g_bar).astype(np.float32)
            self.keep_idx_ = np.argsort(-self.aniso_a_)[: min(self.max_num_dims, len(g_num))]
            self.V_spec_ = _spectral_stein_dirs(Z_w, r_tilde, self.n_spec_dirs)

            Z_main = Z_w[:, self.keep_idx_] * self.aniso_a_[self.keep_idx_][None, :]
            Z_align = (
                np.hstack([Z_main, np.arcsinh(Z_w @ self.V_spec_)]).astype(np.float32)
                if self.V_spec_.shape[1] > 0
                else Z_main.astype(np.float32)
            )
        else:
            miss_feats = np.zeros((n, 0), dtype=np.float32)
            Z_align = np.zeros((n, 0), dtype=np.float32)

        self.cat_maps_ = []
        if self.cat_cols_:
            cat_oof = np.zeros((n, len(self.cat_cols_)), dtype=np.float32)
            folds4 = np.array_split(np.random.default_rng(self.seed + 31).permutation(n), 4)
            for ci, col_idx in enumerate(self.cat_cols_):
                vals = np.rint(np.nan_to_num(X[:, col_idx], nan=-999999.0)).astype(np.int64)
                for q in range(4):
                    va = folds4[q]
                    tr = np.concatenate([folds4[j] for j in range(4) if j != q])
                    uniq, inv = np.unique(vals[tr], return_inverse=True)
                    num_s = np.bincount(inv, weights=r_raw[tr])
                    den_s = np.bincount(inv, weights=h_raw[tr]) + 20.0
                    mp = dict(zip(uniq.tolist(), (num_s / den_s).tolist()))
                    cat_oof[va, ci] = np.array([mp.get(int(v), 0.0) for v in vals[va]], dtype=np.float32)
                uniq, inv = np.unique(vals, return_inverse=True)
                self.cat_maps_.append(
                    dict(zip(uniq.tolist(), (np.bincount(inv, weights=r_raw) / (np.bincount(inv, weights=h_raw) + 20.0)).tolist()))
                )
        else:
            cat_oof = np.zeros((n, 0), dtype=np.float32)

        return Z_align, np.hstack([Z_align, miss_feats, cat_oof]).astype(np.float32)

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if self.num_cols_:
            Xn = X[:, self.num_cols_].copy()
            miss_mask = np.isnan(Xn)
            miss_feats = miss_mask[:, self.miss_cols_].astype(np.float32) if self.miss_cols_ else np.zeros((n, 0), np.float32)
            Xn = np.where(miss_mask, self.med_[None, :], Xn)
            for j in np.where(self.skew_mask_)[0]:
                Xn[:, j] = np.log1p(np.maximum(Xn[:, j], 0.0) / self.skew_scale_[j])
            Z = (Xn - self.med2_[None, :]) / self.scale_[None, :]
            Z_w = ((3.0 * np.arcsinh(Z / 3.0) - self.z_mean_) @ self.W_zca_).astype(np.float32)
            Z_main = Z_w[:, self.keep_idx_] * self.aniso_a_[self.keep_idx_][None, :]
            Z_align = (
                np.hstack([Z_main, np.arcsinh(Z_w @ self.V_spec_)]).astype(np.float32)
                if self.V_spec_.shape[1] > 0
                else Z_main.astype(np.float32)
            )
        else:
            miss_feats = np.zeros((n, 0), dtype=np.float32)
            Z_align = np.zeros((n, 0), dtype=np.float32)

        if self.cat_cols_:
            cat_out = np.zeros((n, len(self.cat_cols_)), dtype=np.float32)
            for ci, (col_idx, mp) in enumerate(zip(self.cat_cols_, self.cat_maps_)):
                vals = np.rint(np.nan_to_num(X[:, col_idx], nan=-999999.0)).astype(np.int64)
                cat_out[:, ci] = np.array([mp.get(int(v), 0.0) for v in vals], dtype=np.float32)
        else:
            cat_out = np.zeros((n, 0), dtype=np.float32)

        return Z_align, np.hstack([Z_align, miss_feats, cat_out]).astype(np.float32)


class _PLRSwiGLUExpert:
    """Pure-NumPy Periodic-Embedding (PLR) + Linear Skip + 2-Layer SwiGLU MLP."""

    def __init__(self, n_freq: int = 32, width: int = 64, lr: float = 0.012, wd: float = 3e-3, epochs: int = 38, batch_size: int = 256, seed: int = 42):
        self.n_freq = n_freq
        self.width = width
        self.lr = lr
        self.wd = wd
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def _silu(self, x: np.ndarray):
        s = sigmoid(x).astype(np.float32)
        return x * s, s * (1.0 + x * (1.0 - s))

    def _forward(self, Z: np.ndarray, U: np.ndarray, params):
        Wf, bf, W1a, b1a, W1b, b1b, W2, b2, wo, bo, w_skip = params
        if Z.shape[1] > 0:
            arg = Z @ Wf + bf
            s_f, c_f = np.sin(arg).astype(np.float32), np.cos(arg).astype(np.float32)
            h0 = np.hstack([U, s_f, c_f])
        else:
            s_f = c_f = None
            h0 = U
        au, dau = self._silu(h0 @ W1a + b1a)
        av, dav = self._silu(h0 @ W1b + b1b)
        g = 1.0 + av
        h1 = au * g
        h2, dh2 = self._silu(h1 @ W2 + b2)
        out = h2 @ wo + bo + U @ w_skip
        return out, (h0, s_f, c_f, au, dau, dav, g, h1, h2, dh2)

    def fit(self, Z_tr, U_tr, y_tr, m_tr, Z_es, U_es, y_es, m_es) -> "_PLRSwiGLUExpert":
        rng = np.random.default_rng(self.seed)
        n, dz = Z_tr.shape
        du = U_tr.shape[1]
        kf = self.n_freq if dz > 0 else 0
        din = du + 2 * kf
        H1, H2 = self.width, max(24, self.width // 2)

        if dz > 0:
            bands = [0.35, 0.9, 2.2, 5.0]
            per_b = kf // len(bands)
            cols = [
                rng.normal(0.0, sig / math.sqrt(max(dz, 1)), (dz, per_b if bi < len(bands) - 1 else kf - per_b * (len(bands) - 1)))
                for bi, sig in enumerate(bands)
            ]
            Wf = np.hstack(cols).astype(np.float32)
            bf = rng.uniform(0.0, 2.0 * math.pi, (kf,)).astype(np.float32)
        else:
            Wf, bf = np.zeros((0, 0), np.float32), np.zeros((0,), np.float32)

        flat = [
            Wf, bf,
            rng.normal(0.0, math.sqrt(2.0 / max(din, 1)), (din, H1)).astype(np.float32), np.zeros(H1, np.float32),
            rng.normal(0.0, math.sqrt(1.0 / max(din, 1)), (din, H1)).astype(np.float32), np.zeros(H1, np.float32),
            rng.normal(0.0, math.sqrt(2.0 / H1), (H1, H2)).astype(np.float32), np.zeros(H2, np.float32),
            rng.normal(0.0, 0.1 / math.sqrt(H2), (H2,)).astype(np.float32), np.array([0.0], np.float32),
            np.zeros(du, np.float32),
        ]
        ms = [np.zeros_like(a) for a in flat]
        vs = [np.zeros_like(a) for a in flat]
        decay_mask = [False, False, True, False, True, False, True, False, True, False, True]
        m_f, y_f = m_tr.astype(np.float32), y_tr.astype(np.float32)
        best_loss = binary_logloss(y_es, sigmoid(m_es))
        best_flat = [a.copy() for a in flat]
        wait, step = 0, 0

        for ep in range(self.epochs):
            perm = rng.permutation(n)
            lr_t = self.lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(self.epochs, 1)))
            for s0 in range(0, n, self.batch_size):
                idx = perm[s0 : s0 + self.batch_size]
                Zb, Ub, yb, mb = Z_tr[idx], U_tr[idx], y_f[idx], m_f[idx]
                p_cur = (*flat[:9], flat[9][0], flat[10])
                out, (h0, s_f, c_f, au, dau, dav, g, h1, h2, dh2) = self._forward(Zb, Ub, p_cur)
                dout = ((sigmoid(mb + out) - yb) / max(len(idx), 1)).astype(np.float32)
                dwo, dbo, dw_skip = h2.T @ dout, np.array([dout.sum()], np.float32), Ub.T @ dout
                dz2 = (dout[:, None] * flat[8][None, :]) * dh2
                dW2, db2 = h1.T @ dz2, dz2.sum(axis=0)
                dh1 = dz2 @ flat[6].T
                du_a, dv_b = (dh1 * g) * dau, (dh1 * au) * dav
                dW1a, db1a, dW1b, db1b = h0.T @ du_a, du_a.sum(axis=0), h0.T @ dv_b, dv_b.sum(axis=0)
                if dz > 0:
                    dh0 = du_a @ flat[2].T + dv_b @ flat[4].T
                    darg = dh0[:, du : du + kf] * c_f - dh0[:, du + kf :] * s_f
                    dWf, dbf = Zb.T @ darg, darg.sum(axis=0)
                else:
                    dWf, dbf = np.zeros_like(flat[0]), np.zeros_like(flat[1])
                grads = [dWf, dbf, dW1a, db1a, dW1b, db1b, dW2, db2, dwo, dbo, dw_skip]
                step += 1
                b1t, b2t = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
                for k in range(len(flat)):
                    if flat[k].size == 0:
                        continue
                    gk = np.clip(grads[k], -5.0, 5.0)
                    ms[k] = 0.9 * ms[k] + 0.1 * gk
                    vs[k] = 0.999 * vs[k] + 0.001 * (gk * gk)
                    if decay_mask[k]:
                        flat[k] -= lr_t * self.wd * flat[k]
                    flat[k] -= lr_t * (ms[k] / b1t) / (np.sqrt(vs[k] / b2t) + 1e-8)

            p_cur = (*flat[:9], flat[9][0], flat[10])
            pred_es, _ = self._forward(Z_es, U_es, p_cur)
            loss_es = binary_logloss(y_es, sigmoid(m_es + np.clip(pred_es, -5.0, 5.0)))
            if loss_es < best_loss - 1e-5:
                best_loss, best_flat, wait = loss_es, [a.copy() for a in flat], 0
            elif ep + 1 >= 10:
                wait += 1
                if wait >= 6:
                    break

        self.params_ = (*best_flat[:9], best_flat[9][0], best_flat[10])
        return self

    def predict(self, Z: np.ndarray, U: np.ndarray) -> np.ndarray:
        out, _ = self._forward(Z, U, self.params_)
        return (4.0 * np.tanh(out / 4.0)).astype(np.float32)


def fit_convex_fusion(m0: np.ndarray, R: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Convex affine log-odds fusion: alpha*m0 + R@beta + b with alpha >= 0, beta >= 0."""
    M = R.shape[1]
    X_meta = np.column_stack([m0, R, np.ones(len(y))])

    def obj(th):
        z = np.clip(X_meta @ th, -30.0, 30.0)
        p = sigmoid(z)
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        loss = -np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
        loss += 0.5 * l2 * (float(np.sum(th[1 : 1 + M] ** 2)) + float((th[0] - 1.0) ** 2))
        grad = (X_meta.T @ (p - y)) / len(y)
        grad[0] += l2 * (th[0] - 1.0)
        grad[1 : 1 + M] += l2 * th[1 : 1 + M]
        return float(loss), grad

    bounds = [(0.0, 2.0)] * (1 + M) + [(-3.0, 3.0)]
    res = minimize(obj, np.array([1.0] + [0.0] * M + [0.0]), jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x.astype(np.float64)


class TKRClassifier:
    """Multi-Scale LightGBM + StaticResidualAdapter + Periodic-SwiGLU Binary Classifier."""

    def __init__(
        self,
        n_folds: int = 4,
        use_tkn: bool = True,
        use_global_plr: bool = True,
        n_jobs: int = -1,
        random_state: int = 42,
    ):
        self.n_folds = n_folds
        self.use_tkn = use_tkn
        self.use_global_plr = use_global_plr
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray, cat_features: list[int] | None = None) -> "TKRClassifier":
        import lightgbm as lgb

        t0 = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        n = len(y)
        K = self.n_folds
        self.cat_features_ = sorted(set(cat_features)) if cat_features else []

        rng = np.random.default_rng(self.random_state)
        idx0, idx1 = rng.permutation(np.where(y == 0)[0]), rng.permutation(np.where(y == 1)[0])
        c0, c1 = np.array_split(idx0, K), np.array_split(idx1, K)
        folds = [np.sort(np.concatenate([c0[k], c1[k]])) for k in range(K)]

        cf = self.cat_features_ if self.cat_features_ else "auto"
        oof_m0 = np.zeros(n, dtype=np.float64)
        base_models, gains = [], []
        for k in range(K):
            itr = np.concatenate([folds[j] for j in range(K) if j != k])
            va = folds[k]
            es = int(0.88 * len(itr))
            pt = np.random.default_rng(self.random_state + 10 + k).permutation(itr)
            dtr = lgb.Dataset(X[pt[:es]], label=y[pt[:es]], categorical_feature=cf, free_raw_data=False)
            des = lgb.Dataset(X[pt[es:]], label=y[pt[es:]], reference=dtr, categorical_feature=cf, free_raw_data=False)
            gm = lgb.train(
                default_lgb_params(self.random_state + k, n_jobs=self.n_jobs),
                dtr, num_boost_round=1200, valid_sets=[des],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            oof_m0[va] = gm.predict(X[va], raw_score=True)
            base_models.append(gm)
            gains.append(gm.feature_importance(importance_type="gain"))

        self.base_models_ = base_models
        self.folds_ = folds
        self.oof_m0_ = oof_m0

        oof_cols = []
        self.tkn_ = None
        if self.use_tkn:
            self.tkn_ = StaticResidualAdapter(seed=self.random_state).fit(X, y, base_models, folds, oof_m0, self.cat_features_)
            oof_cols.append(self.tkn_.oof_r_ if self.tkn_.active_ else np.zeros(n, dtype=np.float64))

        self.plr_bundles_ = []
        if self.use_global_plr:
            oof_plr = np.zeros(n, dtype=np.float64)
            p_bar = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
            b0 = math.log(p_bar / (1.0 - p_bar))
            for k in range(K):
                itr = np.concatenate([folds[j] for j in range(K) if j != k])
                va = folds[k]
                m_prior = np.full(len(itr), b0, dtype=np.float64)
                pipe = _MetricAlignedPipeline(cat_features=self.cat_features_, seed=self.random_state + 20 + k)
                Z_tr, U_tr = pipe.fit_transform(X[itr], y[itr], m_prior, gains[k])
                Z_va, U_va = pipe.transform(X[va])
                perm = np.random.default_rng(self.random_state + 60 + k).permutation(len(itr))
                cut = int(0.88 * len(itr))
                ti, ei = perm[:cut], perm[cut:]
                m1 = _PLRSwiGLUExpert(seed=self.random_state + 100 + k).fit(
                    Z_tr[ti], U_tr[ti], y[itr[ti]], m_prior[ti], Z_tr[ei], U_tr[ei], y[itr[ei]], m_prior[ei]
                )
                oof_plr[va] = b0 + m1.predict(Z_va, U_va)
                self.plr_bundles_.append((pipe, m1, b0))
            oof_cols.append(oof_plr)

        R_oof = np.column_stack(oof_cols) if oof_cols else np.zeros((n, 0))
        oof_final = np.zeros(n, dtype=np.float64)
        for k in range(K):
            itr = np.concatenate([folds[j] for j in range(K) if j != k])
            va = folds[k]
            th_k = fit_convex_fusion(oof_m0[itr], R_oof[itr], y[itr], l2=1e-3)
            oof_final[va] = th_k[0] * oof_m0[va] + R_oof[va] @ th_k[1 : 1 + R_oof.shape[1]] + th_k[-1]

        self.theta_ = fit_convex_fusion(oof_m0, R_oof, y, l2=1e-3)

        p0_c = np.clip(sigmoid(oof_m0), 1e-12, 1.0 - 1e-12)
        p1_c = np.clip(sigmoid(oof_final), 1e-12, 1.0 - 1e-12)
        base_ll = binary_logloss(y, p0_c)
        final_ll = binary_logloss(y, p1_c)
        l0 = -(y * np.log(p0_c) + (1.0 - y) * np.log(1.0 - p0_c))
        l1 = -(y * np.log(p1_c) + (1.0 - y) * np.log(1.0 - p1_c))
        pval = block_dm_pval(l0 - l1, is_timeseries=False)
        self.active_ = bool(final_ll < base_ll - 1e-5 and pval < 0.05)

        self.report_ = {
            "active": self.active_,
            "tkn_active": self.tkn_.active_ if self.tkn_ else False,
            "base_oof_ll": round(base_ll, 5),
            "final_oof_ll": round(final_ll if self.active_ else base_ll, 5),
            "dm_pval": round(pval, 5),
            "theta": [round(float(x), 3) for x in self.theta_],
            "fit_s": round(time.perf_counter() - t0, 3),
        }
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        m0 = np.mean([m.predict(X, raw_score=True) for m in self.base_models_], axis=0)
        if not self.active_:
            p = sigmoid(m0)
            return np.column_stack([1.0 - p, p])
        cols = []
        if self.use_tkn:
            cols.append(self.tkn_.predict_residual(X))
        if self.use_global_plr:
            plr_preds = [b0 + m1.predict(*pipe.transform(X)) for pipe, m1, b0 in self.plr_bundles_]
            cols.append(np.mean(plr_preds, axis=0))
        R_te = np.column_stack(cols)
        margin = self.theta_[0] * m0 + R_te @ self.theta_[1 : 1 + R_te.shape[1]] + self.theta_[-1]
        p = sigmoid(margin)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)
