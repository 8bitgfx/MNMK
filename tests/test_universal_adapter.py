"""Tests for RepresentationAdapter, including 3-scale LinearResidual + Local IRLS and exact unlearning."""

from __future__ import annotations

import numpy as np
import pytest

from residual_memory_adapter.core import binary_logloss, sigmoid
from residual_memory_adapter.universal import (
    UNIVERSAL_3SCALE_EXPERTS,
    RepresentationAdapter,
)


def _make_drift_stream(seed: int = 0, n: int = 400, dim: int = 32):
    rng = np.random.default_rng(seed)
    # 4 semantic topic centers on the unit sphere (mirrors encoder embedding clusters)
    centers = rng.normal(size=(4, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    cid = rng.integers(0, 4, size=n)
    phi = centers[cid] + 0.35 * rng.normal(size=(n, dim)).astype(np.float32)
    phi /= np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)

    w_base = rng.normal(size=dim)
    w_base /= np.linalg.norm(w_base)
    m0 = (3.0 * (phi @ w_base)).astype(np.float64)

    # Combined linear semantic drift + sharp localized cluster-0 failure
    w_drift = rng.normal(size=dim)
    w_drift /= np.linalg.norm(w_drift)
    true_logit = m0 + 6.0 * (phi @ w_drift) - 4.5 * (cid == 0).astype(np.float64)
    p_true = sigmoid(true_logit)
    y = (rng.random(n) < p_true).astype(np.float64)
    return phi, m0, y


def test_3scale_beats_frozen_and_supports_rollback():
    phi, m0, y = _make_drift_stream(seed=7, n=480, dim=32)
    ad = RepresentationAdapter(
        task="binary",
        window_size=500,
        k_neighbors=32,
        include_linear_residual=True,
    )
    assert ad.experts == UNIVERSAL_3SCALE_EXPERTS

    preds = np.empty(len(y), dtype=np.float64)
    bs = 24
    for s in range(0, len(y), bs):
        e = min(s + bs, len(y))
        p, diag = ad.predict_with_diagnostics(phi[s:e], m0[s:e])
        preds[s:e] = p
        ad.update(phi[s:e], m0[s:e], y[s:e], expert_preds=diag.get("expert_preds"))

    ll_frozen = binary_logloss(y, sigmoid(m0))
    ll_rma3 = binary_logloss(y, preds)
    assert ll_rma3 < ll_frozen - 0.08, f"Expected strong drift repair: rma3={ll_rma3:.4f}, frozen={ll_frozen:.4f}"

    # Instant disable() / enable() rollback
    p_enabled = ad.predict_proba(phi[:10], m0[:10])[:, 1]
    ad.disable()
    p_disabled = ad.predict_proba(phi[:10], m0[:10])[:, 1]
    np.testing.assert_allclose(p_disabled, sigmoid(m0[:10]), atol=1e-12)
    ad.enable()
    p_reenabled = ad.predict_proba(phi[:10], m0[:10])[:, 1]
    np.testing.assert_allclose(p_reenabled, p_enabled, atol=1e-12)


def test_3scale_exact_unlearning_evict():
    phi, m0, y = _make_drift_stream(seed=11, n=220, dim=24)
    t_all = np.arange(len(y), dtype=np.float64)

    # Poison middle slice [80:130] with inverted labels
    y_poisoned = y.copy()
    y_poisoned[80:130] = 1.0 - y_poisoned[80:130]

    ad_evict = RepresentationAdapter(
        task="binary",
        window_size=400,
        k_neighbors=24,
        include_linear_residual=True,
    )
    ad_clean = RepresentationAdapter(
        task="binary",
        window_size=400,
        k_neighbors=24,
        include_linear_residual=True,
    )

    # Ingest batch A (0:80), poisoned B (80:130), clean C (130:200)
    ad_evict.update(phi[:80], m0[:80], y_poisoned[:80], t=t_all[:80], sample_ids=np.arange(0, 80))
    ad_evict.update(phi[80:130], m0[80:130], y_poisoned[80:130], t=t_all[80:130], sample_ids=np.arange(80, 130))
    ad_evict.update(phi[130:200], m0[130:200], y_poisoned[130:200], t=t_all[130:200], sample_ids=np.arange(130, 200))

    # Clean adapter ingests ONLY A and C (at the same timestamps), then refits from scratch
    ad_clean.update(phi[:80], m0[:80], y[:80], t=t_all[:80], sample_ids=np.arange(0, 80))
    ad_clean.update(phi[130:200], m0[130:200], y[130:200], t=t_all[130:200], sample_ids=np.arange(130, 200))
    # Force identical scratch linear refit on clean adapter to compare pure convex optima
    ad_clean._refit_linear_residuals(reset_init=True)
    ad_clean._refit_global_recals(reset_init=True)

    n_removed = ad_evict.evict(list(range(80, 130)), replay_meta=False)
    assert n_removed == 50
    assert ad_evict.n_stored == 150

    # Linear residual parameters & global recalibrators must match clean refit to tight numerical precision
    for key in ad_evict._linear_keys:
        w_e, a_e, b_e = ad_evict.linear_params_[key]
        w_c, a_c, b_c = ad_clean.linear_params_[key]
        np.testing.assert_allclose(w_e, w_c, atol=2e-3)
        assert abs(a_e - a_c) < 2e-3
        assert abs(b_e - b_c) < 2e-3

    # Match meta-weights to test pure memory + linear + local state equivalence
    ad_evict.expert_weights_ = ad_clean.expert_weights_.copy()
    p_evict = ad_evict.predict_proba(phi[200:], m0[200:], t=t_all[200:])[:, 1]
    p_clean = ad_clean.predict_proba(phi[200:], m0[200:], t=t_all[200:])[:, 1]
    np.testing.assert_allclose(p_evict, p_clean, atol=2e-3)


def test_3scale_stationary_zero_drift_no_harm():
    rng = np.random.default_rng(19)
    n, dim = 400, 24
    phi = rng.normal(size=(n, dim)).astype(np.float32)
    phi /= np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)
    w = rng.normal(size=dim)
    m0 = (1.5 * (phi @ w / np.linalg.norm(w))).astype(np.float64)
    y = (rng.random(n) < sigmoid(m0)).astype(np.float64)

    ad = RepresentationAdapter(task="binary", window_size=400, k_neighbors=24, include_linear_residual=True)
    preds = np.empty(n, dtype=np.float64)
    for s in range(0, n, 20):
        e = min(s + 20, n)
        p, d = ad.predict_with_diagnostics(phi[s:e], m0[s:e])
        preds[s:e] = p
        ad.update(phi[s:e], m0[s:e], y[s:e], expert_preds=d.get("expert_preds"))

    ll_f = binary_logloss(y, sigmoid(m0))
    ll_r = binary_logloss(y, preds)
    assert ll_r <= ll_f + 0.015, f"Stationary harm too large: rma={ll_r:.4f} vs frozen={ll_f:.4f}"


def test_3scale_validation_errors():
    with pytest.raises(ValueError, match="task='binary'"):
        RepresentationAdapter(task="multiclass", n_classes=3, include_linear_residual=True)
    with pytest.raises(ValueError, match="task='binary'"):
        RepresentationAdapter(task="regression", include_linear_residual=True)
