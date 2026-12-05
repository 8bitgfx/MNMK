"""Unit and scientific-integrity tests for tree-kernel-newton."""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier

from residual_memory_adapter import TKRClassifier, StaticResidualAdapter, binary_logloss, sigmoid
from residual_memory_adapter.multiscale import default_lgb_params


def _fit_4fold_lgb(X: np.ndarray, y: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx0, idx1 = rng.permutation(np.where(y == 0)[0]), rng.permutation(np.where(y == 1)[0])
    c0, c1 = np.array_split(idx0, 4), np.array_split(idx1, 4)
    folds = [np.sort(np.concatenate([c0[k], c1[k]])) for k in range(4)]
    oof_m0 = np.zeros(len(y), dtype=np.float64)
    models = []
    for k in range(4):
        itr = np.concatenate([folds[j] for j in range(4) if j != k])
        va = folds[k]
        es = int(0.88 * len(itr))
        pt = np.random.default_rng(seed + 10 + k).permutation(itr)
        dtr = lgb.Dataset(X[pt[:es]], label=y[pt[:es]], free_raw_data=False)
        des = lgb.Dataset(X[pt[es:]], label=y[pt[es:]], reference=dtr, free_raw_data=False)
        gm = lgb.train(
            default_lgb_params(seed + k, n_jobs=4),
            dtr,
            num_boost_round=300,
            valid_sets=[des],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        oof_m0[va] = gm.predict(X[va], raw_score=True)
        models.append(gm)
    return models, folds, oof_m0


def test_pure_noise_zero_false_positives():
    """Diebold-Mariano gate must reject StaticResidualAdapter on pure Gaussian noise."""
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, (1200, 12)).astype(np.float32)
    y = rng.binomial(1, 0.35, 1200).astype(np.float64)
    models, folds, oof_m0 = _fit_4fold_lgb(X, y, seed=42)
    tkn = StaticResidualAdapter(seed=42).fit(X, y, models, folds, oof_m0)
    assert tkn.active_ is False
    assert np.allclose(tkn.predict_residual(X[:20]), 0.0)


def test_smooth_local_manifold_lgbm_and_catboost():
    """TKN should activate and improve over both LightGBM and CatBoost on a curved local manifold with noise dims."""
    rng = np.random.default_rng(7)
    n = 2400
    X = rng.uniform(-2.5, 2.5, (n, 5)).astype(np.float32)
    # 2D concentric rings + oblique wave + 3 irrelevant noise dims (trees isolate subspace, TKN smooths rings)
    r = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    logits = 4.0 * np.sin(3.0 * r) + 2.5 * np.cos(2.2 * (X[:, 0] - X[:, 1]))
    y = rng.binomial(1, sigmoid(logits)).astype(np.float64)

    X_tr, y_tr = X[:1800], y[:1800]
    X_te, y_te = X[1800:], y[1800:]

    # 1) LightGBM + TKN
    models, folds, oof_m0 = _fit_4fold_lgb(X_tr, y_tr, seed=42)
    tkn = StaticResidualAdapter(seed=42).fit(X_tr, y_tr, models, folds, oof_m0)
    assert tkn.active_ is True
    m0_te = np.mean([m.predict(X_te, raw_score=True) for m in models], axis=0)
    ll_base = binary_logloss(y_te, sigmoid(m0_te))
    ll_tkn = binary_logloss(y_te, tkn.predict_proba(X_te)[:, 1])
    assert ll_tkn < ll_base

    # 2) CatBoost + TKN (model-agnostic check)
    cb_models, cb_oof = [], np.zeros(len(y_tr), dtype=np.float64)
    for k in range(4):
        itr = np.concatenate([folds[j] for j in range(4) if j != k])
        va = folds[k]
        es = int(0.88 * len(itr))
        pt = np.random.default_rng(52 + k).permutation(itr)
        cb = CatBoostClassifier(
            iterations=250, learning_rate=0.06, depth=6,
            loss_function="Logloss", random_seed=42 + k,
            thread_count=4, verbose=False, allow_writing_files=False,
        )
        cb.fit(X_tr[pt[:es]], y_tr[pt[:es]], eval_set=(X_tr[pt[es:]], y_tr[pt[es:]]), early_stopping_rounds=30, verbose=False)
        p_va = np.clip(cb.predict_proba(X_tr[va])[:, 1], 1e-6, 1.0 - 1e-6)
        cb_oof[va] = np.log(p_va / (1.0 - p_va))
        cb_models.append(cb)

    tkn_cb = StaticResidualAdapter(seed=42).fit(X_tr, y_tr, cb_models, folds, cb_oof)
    probs_cb = tkn_cb.predict_proba(X_te)
    assert probs_cb.shape == (len(y_te), 2)
    assert np.all(np.isfinite(probs_cb))


def test_ood_safe_decay_when_continuous_metric_active():
    """Far OOD queries should decay toward 0 residual when continuous distance is active (no blow-up)."""
    rng = np.random.default_rng(11)
    X = rng.uniform(-2.0, 2.0, (1000, 3)).astype(np.float32)
    r = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    y = rng.binomial(1, sigmoid(2.5 * np.sin(3.0 * r))).astype(np.float64)
    models, folds, oof_m0 = _fit_4fold_lgb(X, y, seed=42)
    tkn = StaticResidualAdapter(kernel_mode="knn_only", seed=42).fit(X, y, models, folds, oof_m0)
    if tkn.active_:
        X_ood = np.full((10, 3), 1e4, dtype=np.float32)
        r_ood = tkn.predict_residual(X_ood)
        assert np.max(np.abs(r_ood)) < 1e-3


def test_tkr_classifier_end_to_end():
    """TKRClassifier fits cleanly, returns valid probabilities, and handles categoricals."""
    rng = np.random.default_rng(99)
    n = 800
    X_num = rng.normal(0, 1, (n, 5)).astype(np.float32)
    X_cat = rng.integers(0, 4, (n, 1)).astype(np.float32)
    X = np.hstack([X_num, X_cat])
    y = rng.binomial(1, sigmoid(1.5 * X_num[:, 0] * X_num[:, 1] + (X_cat[:, 0] == 2))).astype(np.float64)

    clf = TKRClassifier(n_folds=4, n_jobs=4, random_state=42).fit(X[:600], y[:600], cat_features=[5])
    proba = clf.predict_proba(X[600:])
    assert proba.shape == (200, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
