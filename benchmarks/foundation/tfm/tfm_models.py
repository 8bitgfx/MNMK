"""Shared model wrappers, normalizers, and online baselines for the U-RMA TFM Kill-Test."""

from __future__ import annotations

import math
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.special import logit as sp_logit

from residual_memory_adapter import sigmoid
from residual_memory_adapter.multiscale import default_lgb_params


def proba_to_margin(p1: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(np.asarray(p1, dtype=np.float64), 1e-6, 1.0 - 1e-6))


def l2_norm(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float32)
    if A.ndim == 1:
        A = A[:, None]
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.maximum(norms, np.float32(1e-8))


def qlike_from_log_vol(y_log_vol: np.ndarray, pred_log_vol: np.ndarray) -> float:
    """Patton (2011) QLIKE volatility loss on variance = exp(2 * log_vol)."""
    diff = np.clip(2.0 * (y_log_vol - pred_log_vol), -8.0, 8.0)
    return float(np.mean(np.exp(diff) - diff - 1.0))


class RobustRawNormalizer:
    """Causal robust median/MAD + arcsinh standardization fitted ONLY on initial train split."""

    def __init__(self, X_train: np.ndarray):
        Xf = np.asarray(X_train, dtype=np.float64)
        med = np.nanmedian(Xf, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        mad = np.nanmedian(np.abs(Xf - med[None, :]), axis=0) * 1.4826
        std = np.nanstd(Xf, axis=0)
        sc = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
        self.med = med
        self.sc = sc

    def transform_unit(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float64)
        Xi = np.where(np.isfinite(Xf), Xf, self.med[None, :])
        Z = 3.0 * np.arcsinh(((Xi - self.med[None, :]) / self.sc[None, :]) / 3.0)
        return l2_norm(Z.astype(np.float32))


class OnlineLinearResidualHead:
    """Online Adam residual linear head on frozen TabPFN-v2 embeddings.

    Binary:     p = sigmoid(m0 + w^T phi + b)
    Regression: y_hat = m0 + y_scale * (w^T phi + b)
    """

    def __init__(
        self,
        dim: int,
        task: str = "binary",
        lr: float = 1e-2,
        l2: float = 1e-3,
        steps: int = 5,
        y_scale: float = 1.0,
    ):
        self.dim = int(dim)
        self.task = task
        self.lr = float(lr)
        self.l2 = float(l2)
        self.steps = int(steps)
        self.y_scale = max(float(y_scale), 1e-6)
        self.w = np.zeros(self.dim, dtype=np.float64)
        self.b = 0.0
        self.mw = np.zeros(self.dim, dtype=np.float64)
        self.vw = np.zeros(self.dim, dtype=np.float64)
        self.mb = 0.0
        self.vb = 0.0
        self.t = 0

    def predict(self, phi_unit: np.ndarray, m0: np.ndarray) -> np.ndarray:
        phi64 = np.asarray(phi_unit, dtype=np.float64)
        m064 = np.asarray(m0, dtype=np.float64).ravel()
        delta = phi64 @ self.w + self.b
        if self.task == "binary":
            return np.clip(sigmoid(m064 + delta), 1e-6, 1.0 - 1e-6)
        return m064 + self.y_scale * delta

    def update(self, phi_unit: np.ndarray, m0: np.ndarray, y: np.ndarray) -> None:
        phi64 = np.asarray(phi_unit, dtype=np.float64)
        m064 = np.asarray(m0, dtype=np.float64).ravel()
        y64 = np.asarray(y, dtype=np.float64).ravel()
        n = len(y64)
        if n == 0:
            return
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for _ in range(self.steps):
            self.t += 1
            delta = phi64 @ self.w + self.b
            if self.task == "binary":
                p = sigmoid(m064 + delta)
                err = (p - y64) / n
            else:
                res_norm = (m064 + self.y_scale * delta - y64) / self.y_scale
                # Huber-clipped gradient for regression stability
                err = np.clip(res_norm, -5.0, 5.0) / n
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


def fit_lgb_binary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cats: list[int],
    seed: int = 42,
) -> lgb.Booster:
    cf: Any = cats if cats else "auto"
    dtr = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X_val, label=y_val, reference=dtr, categorical_feature=cf, free_raw_data=False)
    return lgb.train(
        default_lgb_params(seed=seed, n_jobs=8),
        dtr,
        num_boost_round=800,
        valid_sets=[des],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )


def fit_lgb_regression(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cats: list[int],
    seed: int = 42,
) -> lgb.Booster:
    cf: Any = cats if cats else "auto"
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
    dtr = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cf, free_raw_data=False)
    des = lgb.Dataset(X_val, label=y_val, reference=dtr, categorical_feature=cf, free_raw_data=False)
    return lgb.train(
        params,
        dtr,
        num_boost_round=800,
        valid_sets=[des],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )


def compute_representation_geometry(phi: np.ndarray, m0: np.ndarray, max_n: int = 1000) -> dict[str, float]:
    """Compute unified cross-modality geometric invariants: effective rank & R^2(phi -> m0)."""
    En = l2_norm(phi[:max_n])
    sub = En[: min(len(En), 500)]
    S = sub @ sub.T
    iu = np.triu_indices(len(sub), k=1)
    Ec = En - En.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Ec, compute_uv=False)
    p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))

    m0_sub = np.asarray(m0[: len(En)], dtype=np.float64)
    if m0_sub.ndim == 1:
        m0_sub = m0_sub[:, None]
    m0c = m0_sub - m0_sub.mean(axis=0, keepdims=True)
    # Least-squares R^2 of centered unit embeddings explained linearly by m0
    coef, *_ = np.linalg.lstsq(m0c, Ec.astype(np.float64), rcond=None)
    pred = m0c @ coef
    r2_m0 = float(np.sum(pred * pred) / max(float(np.sum(Ec.astype(np.float64) ** 2)), 1e-12))
    return {
        "dim": int(phi.shape[1]),
        "mean_pair_cos": round(float(np.mean(S[iu])), 4),
        "eff_rank": round(eff_rank, 2),
        "r2_explained_by_m0": round(r2_m0, 4),
    }


class SupervisedWeightedRawScaler:
    """Strictly causal supervised relevance weighting for raw tabular features (zero GPU cost).

    Computes normalized feature relevance weights on (X_tr, y_tr) via Spearman/Pearson |corr|
    plus LightGBM split-gain relevance (if provided) or |corr| with a floor so orthogonal
    context features are never completely zeroed out.
    """

    def __init__(self, X_tr: np.ndarray, y_tr: np.ndarray):
        Xf = np.asarray(X_tr, dtype=np.float64)
        yf = np.asarray(y_tr, dtype=np.float64).ravel()
        med = np.nanmedian(Xf, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        mad = np.nanmedian(np.abs(Xf - med[None, :]), axis=0) * 1.4826
        std = np.nanstd(Xf, axis=0)
        sc = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
        self.med = med
        self.sc = sc

        Z = 3.0 * np.arcsinh(((np.where(np.isfinite(Xf), Xf, med[None, :]) - med[None, :]) / sc[None, :]) / 3.0)
        yc = yf - yf.mean()
        yn = max(float(np.linalg.norm(yc)), 1e-12)
        corrs = np.zeros(Z.shape[1], dtype=np.float64)
        for j in range(Z.shape[1]):
            zj = Z[:, j] - Z[:, j].mean()
            zn = float(np.linalg.norm(zj))
            corrs[j] = abs(float(np.dot(zj, yc)) / (zn * yn)) if zn > 1e-12 else 0.0
        # Smooth floor at 0.15 of max so non-linear/regime features stay reachable, scaled to unit RMS
        w = np.sqrt(np.maximum(corrs, 0.15 * max(float(np.max(corrs)), 1e-6)))
        w /= max(float(np.sqrt(np.mean(w * w))), 1e-8)
        self.weights = w

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float64)
        Xi = np.where(np.isfinite(Xf), Xf, self.med[None, :])
        Z = 3.0 * np.arcsinh(((Xi - self.med[None, :]) / self.sc[None, :]) / 3.0)
        return (Z * self.weights[None, :]).astype(np.float32)


class UniversalSafetyHedge:
    """Exact mirror of DelayedSafetyEnvelope operating on (frozen_pred, adaptive_pred) streams."""

    def __init__(self, task: str, eta: float = 0.05, fixed_share_rate: float = 1e-4, init_w: float = 0.5):
        self.task = task
        self.eta = float(eta)
        self.fixed_share_rate = float(fixed_share_rate)
        self._log_odds = math.log(init_w / (1.0 - init_w))
        self._reg_var_ema: float | None = None

    @property
    def adaptive_weight(self) -> float:
        return float(sigmoid(np.array([self._log_odds]))[0])

    def mix(self, frozen: np.ndarray, adaptive: np.ndarray) -> np.ndarray:
        f = np.asarray(frozen, dtype=np.float64)
        a = np.asarray(adaptive, dtype=np.float64)
        if self.task == "binary":
            f = np.clip(f, 1e-12, 1.0 - 1e-12)
            a = np.clip(a, 1e-12, 1.0 - 1e-12)
        wa = self.adaptive_weight
        return wa * a + (1.0 - wa) * f

    def observe(self, frozen: np.ndarray, adaptive: np.ndarray, y: np.ndarray) -> None:
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        m = len(y_arr)
        if m == 0:
            return
        f = np.asarray(frozen, dtype=np.float64).ravel()
        a = np.asarray(adaptive, dtype=np.float64).ravel()
        if self.task == "binary":
            f = np.clip(f, 1e-12, 1.0 - 1e-12)
            a = np.clip(a, 1e-12, 1.0 - 1e-12)
            ll_f = y_arr * np.log(f) + (1.0 - y_arr) * np.log1p(-f)
            ll_a = y_arr * np.log(a) + (1.0 - y_arr) * np.log1p(-a)
            delta = float(np.sum(ll_a - ll_f))
        else:
            se_f = (f - y_arr) ** 2
            se_a = (a - y_arr) ** 2
            batch_mse = max(float(np.mean(se_f)), 1e-6)
            if self._reg_var_ema is None:
                self._reg_var_ema = batch_mse
            else:
                self._reg_var_ema = 0.95 * self._reg_var_ema + 0.05 * batch_mse
            delta = float(np.sum(se_f - se_a)) / (2.0 * self._reg_var_ema)

        self._log_odds = float(np.clip(self._log_odds + self.eta * delta, -35.0, 35.0))
        if self.fixed_share_rate > 0.0:
            wa_new = self.adaptive_weight
            eps = 1.0 - (1.0 - self.fixed_share_rate) ** m
            wa_mix = float(np.clip((1.0 - eps) * wa_new + 0.5 * eps, 1e-12, 1.0 - 1e-12))
            self._log_odds = math.log(wa_mix / (1.0 - wa_mix))

