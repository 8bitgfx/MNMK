"""Unified unit tests for Universal Residual Memory Adapter (RepresentationAdapter v0.6).

Covers all invariants from PR #21 (Cross-Modality U-RMA) + PR #20 (3-Scale Decision RMA)
+ Phase U1 unified extensions:
  - Exact multiclass Pseudo-Huber IRLS flipping confident wrong margins
  - Multiclass localized shift repair & intact-class retention + zero-harm stationary control
  - Binary & regression (cosine/euclidean) + instant disable()/enable() rollback
  - Large-C batching (C=100), high-C temperature-only global recal, MacKay lag tempering
  - 3-scale (LinearResidual + Local IRLS) across binary, multiclass, AND regression tasks
  - Bit-exact interleaved selective unlearning (evict(..., exact_interleaved=True), <1e-10)
    in BOTH 2-scale and 3-scale modes (binary, multiclass, regression)
  - Decision-Axis Collapse Law diagnostic (diagnose_representation)
"""

from __future__ import annotations

import numpy as np
import pytest

from residual_memory_adapter import (
    UNIVERSAL_3SCALE_EXPERTS,
    RepresentationAdapter,
    auto_select_layer,
    diagnose_representation,
    exact_multiclass_irls_step,
)
from residual_memory_adapter.core import binary_logloss, sigmoid


def _make_clustered_embeddings(rng: np.random.Generator, n_per_cluster: int, n_classes: int, dim: int = 32):
    centers = rng.normal(size=(n_classes, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    phis, ys = [], []
    for c in range(n_classes):
        noise = rng.normal(scale=0.15, size=(n_per_cluster, dim)).astype(np.float32)
        p = centers[c][None, :] + noise
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        phis.append(p)
        ys.append(np.full(n_per_cluster, c, dtype=np.int64))
    return np.vstack(phis), np.concatenate(ys), centers


def _make_binary_drift_stream(seed: int = 0, n: int = 400, dim: int = 32):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    cid = rng.integers(0, 4, size=n)
    phi = centers[cid] + 0.35 * rng.normal(size=(n, dim)).astype(np.float32)
    phi /= np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)

    w_base = rng.normal(size=dim)
    w_base /= np.linalg.norm(w_base)
    m0 = (3.0 * (phi @ w_base)).astype(np.float64)

    w_drift = rng.normal(size=dim)
    w_drift /= np.linalg.norm(w_drift)
    true_logit = m0 + 6.0 * (phi @ w_drift) - 4.5 * (cid == 0).astype(np.float64)
    p_true = sigmoid(true_logit)
    y = (rng.random(n) < p_true).astype(np.float64)
    return phi, m0, y


# =====================================================================
# Track A: Core 2-Scale Cross-Modality Invariants (PR #21)
# =====================================================================


def test_exact_multiclass_irls_fixes_confident_wrong_logits():
    """Pseudo-Huber multiclass IRLS must flip confident wrong margins m0=[-6,+6,0,0]."""
    C = 5
    nq, k = 4, 20
    W = np.ones((nq, k), dtype=np.float64)
    m_nb = np.zeros((nq, k, C), dtype=np.float64)
    m_nb[:, :, 0] = -6.0
    m_nb[:, :, 1] = +6.0
    y_nb = np.zeros((nq, k), dtype=np.int64)

    r = exact_multiclass_irls_step(W, y_nb, m_nb, n_classes=C, lam=0.8, n_iter=6)
    assert r.shape == (nq, C)
    assert np.allclose(r.mean(axis=-1), 0.0, atol=1e-10)
    adapted_logits = m_nb[:, 0, :] + r
    assert np.all(np.argmax(adapted_logits, axis=-1) == 0)
    assert np.all(adapted_logits[:, 0] - adapted_logits[:, 1] > 2.0)


def test_multiclass_localized_shift_and_clean_retention():
    """Flipping labels on class 0->1 locally repairs class 0 without harming intact classes."""
    rng = np.random.default_rng(123)
    C, D = 6, 48
    phi_all, y_orig, centers = _make_clustered_embeddings(rng, n_per_cluster=120, n_classes=C, dim=D)
    m0_all = (phi_all @ centers.T).astype(np.float64) * 8.0

    y_drift = y_orig.copy()
    y_drift[y_orig == 0] = 1

    perm = rng.permutation(len(y_drift))
    phi_s, m0_s, y_s, orig_s = phi_all[perm], m0_all[perm], y_drift[perm], y_orig[perm]

    adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine", window_size=1000)
    bs = 40
    for i in range(0, 480, bs):
        adapter.update(phi_s[i : i + bs], m0_s[i : i + bs], y_s[i : i + bs])

    phi_te, m0_te, y_te, orig_te = phi_s[480:], m0_s[480:], y_s[480:], orig_s[480:]
    base_acc_shifted = float(np.mean(np.argmax(m0_te[orig_te == 0], axis=1) == y_te[orig_te == 0]))
    rma_pred = adapter.predict(phi_te, m0_te)
    rma_acc_shifted = float(np.mean(rma_pred[orig_te == 0] == y_te[orig_te == 0]))
    rma_acc_intact = float(np.mean(rma_pred[orig_te != 0] == y_te[orig_te != 0]))

    assert base_acc_shifted < 0.05
    assert rma_acc_shifted > 0.90, f"Expected shifted cluster accuracy > 0.90, got {rma_acc_shifted:.3f}"
    assert rma_acc_intact > 0.95, f"Expected intact retention > 0.95, got {rma_acc_intact:.3f}"


def test_multiclass_stationary_zero_harm():
    """On a stationary stream where frozen base is optimal, adapter matches base closely."""
    rng = np.random.default_rng(7)
    C, D = 5, 32
    phi, y, centers = _make_clustered_embeddings(rng, n_per_cluster=100, n_classes=C, dim=D)
    m0 = (phi @ centers.T).astype(np.float64) * 6.0
    perm = rng.permutation(len(y))
    phi, m0, y = phi[perm], m0[perm], y[perm]

    adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")
    base_nll, rma_nll = [], []
    bs = 25
    for i in range(0, len(y), bs):
        pb = adapter.predict_proba(phi[i : i + bs], m0[i : i + bs])
        z = m0[i : i + bs] - m0[i : i + bs].max(axis=1, keepdims=True)
        p0 = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        yi = y[i : i + bs]
        base_nll.append(-np.mean(np.log(np.clip(p0[np.arange(len(yi)), yi], 1e-12, 1.0))))
        rma_nll.append(-np.mean(np.log(np.clip(pb[np.arange(len(yi)), yi], 1e-12, 1.0))))
        adapter.update(phi[i : i + bs], m0[i : i + bs], yi)

    assert float(np.mean(rma_nll)) <= float(np.mean(base_nll)) + 0.03


def test_exact_unlearning_evict_matches_clean_run():
    """Ingesting a poisoned batch and calling evict(poison_ids) restores bit-exact clean state."""
    rng = np.random.default_rng(99)
    C, D = 4, 24
    phi, y, centers = _make_clustered_embeddings(rng, n_per_cluster=60, n_classes=C, dim=D)
    m0 = (phi @ centers.T).astype(np.float64) * 5.0
    perm = rng.permutation(len(y))
    phi, m0, y = phi[perm], m0[perm], y[perm]

    phi_c, m0_c, y_c = phi[:120], m0[:120], y[:120]
    phi_p, m0_p, y_p = phi[120:180], m0[120:180], (y[120:180] + 1) % C
    phi_q, m0_q = phi[180:], m0[180:]

    clean_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")
    poison_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")

    for i in range(0, 120, 30):
        clean_adapter.update(phi_c[i : i + 30], m0_c[i : i + 30], y_c[i : i + 30])
        poison_adapter.update(phi_c[i : i + 30], m0_c[i : i + 30], y_c[i : i + 30])

    poison_ids = poison_adapter.update(phi_p, m0_p, y_p)
    probs_poisoned = poison_adapter.predict_proba(phi_q, m0_q)
    probs_clean = clean_adapter.predict_proba(phi_q, m0_q)
    assert np.max(np.abs(probs_poisoned - probs_clean)) > 0.05

    n_evicted = poison_adapter.evict(poison_ids)
    assert n_evicted == len(poison_ids)
    assert poison_adapter.n_stored == clean_adapter.n_stored

    probs_after_evict = poison_adapter.predict_proba(phi_q, m0_q, t=200.0)
    probs_clean_t = clean_adapter.predict_proba(phi_q, m0_q, t=200.0)

    assert np.allclose(poison_adapter.expert_weights_, clean_adapter.expert_weights_, atol=1e-12)
    assert np.allclose(probs_after_evict, probs_clean_t, atol=1e-10)


def test_binary_and_regression_euclidean_and_disable():
    """Verify binary (cosine), regression (euclidean), and instant disable() rollback."""
    rng = np.random.default_rng(42)
    phi, y_orig, _ = _make_clustered_embeddings(rng, n_per_cluster=120, n_classes=2, dim=16)
    perm = rng.permutation(len(y_orig))
    phi, y_orig = phi[perm], y_orig[perm]
    m0 = np.where(y_orig == 1, +4.0, -4.0).astype(np.float64)
    y = (1 - y_orig).astype(np.float64)

    bin_adapter = RepresentationAdapter(task="binary", metric="cosine")
    for i in range(0, 180, 30):
        bin_adapter.update(phi[i : i + 30], m0[i : i + 30], y[i : i + 30])
    acc_rma = float(np.mean(bin_adapter.predict(phi[180:], m0[180:]) == y[180:]))
    assert acc_rma > 0.90

    bin_adapter.disable()
    p_dis, diag = bin_adapter.predict_with_diagnostics(phi[180:], m0[180:])
    assert diag["enabled"] is False
    expected = 1.0 / (1.0 + np.exp(-m0[180:]))
    assert np.allclose(p_dis, expected, atol=1e-12)
    bin_adapter.enable()

    X_tab = rng.normal(size=(260, 8)).astype(np.float32)
    m0_reg = X_tab[:, 0].astype(np.float64)
    y_reg = m0_reg + np.where(X_tab[:, 1] > 0.5, 4.0, 0.0)
    reg_adapter = RepresentationAdapter(task="regression", metric="euclidean")
    for i in range(0, 200, 25):
        reg_adapter.update(X_tab[i : i + 25], m0_reg[i : i + 25], y_reg[i : i + 25])
    pred_reg = reg_adapter.predict(X_tab[200:], m0_reg[200:])
    mse_base = float(np.mean((m0_reg[200:] - y_reg[200:]) ** 2))
    mse_rma = float(np.mean((pred_reg - y_reg[200:]) ** 2))
    assert mse_rma < 0.4 * mse_base, f"Expected strong MSE reduction: {mse_rma:.3f} vs {mse_base:.3f}"


def test_multiclass_large_c_batching():
    """Verify batched exact_multiclass_irls_step runs cleanly for C=100."""
    rng = np.random.default_rng(1)
    nq, k, C = 64, 32, 100
    W = rng.uniform(0.1, 1.0, size=(nq, k))
    y_nb = rng.integers(0, C, size=(nq, k))
    m_nb = rng.normal(size=(nq, k, C))
    r = exact_multiclass_irls_step(W, y_nb, m_nb, n_classes=C, n_iter=3)
    assert r.shape == (nq, C)
    assert np.all(np.isfinite(r))


def test_exact_interleaved_unlearning_matches_clean_oracle():
    """Interleaved clean1 -> poison -> clean2 -> evict(poison) matches clean1 -> clean2 bit-exactly."""
    rng = np.random.default_rng(2026)
    C, D = 4, 24
    phi, y, centers = _make_clustered_embeddings(rng, n_per_cluster=90, n_classes=C, dim=D)
    m0 = (phi @ centers.T).astype(np.float64) * 5.0
    perm = rng.permutation(len(y))
    phi, m0, y = phi[perm], m0[perm], y[perm]

    t_all = np.arange(len(y), dtype=np.float64)
    clean_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")
    poison_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")

    for s in range(0, 120, 30):
        clean_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])
        poison_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])

    y_poison = (y[120:180] + 1) % C
    poison_ids = poison_adapter.update(phi[120:180], m0[120:180], y_poison, t=t_all[120:180])

    for s in range(180, 300, 30):
        clean_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])
        poison_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])

    p_before = poison_adapter.predict_proba(phi[300:], m0[300:], t=400.0)
    p_oracle = clean_adapter.predict_proba(phi[300:], m0[300:], t=400.0)
    assert np.max(np.abs(p_before - p_oracle)) > 1e-2

    n_evicted = poison_adapter.evict(poison_ids, replay_meta=True, exact_interleaved=True)
    assert n_evicted == 60
    p_after = poison_adapter.predict_proba(phi[300:], m0[300:], t=400.0)
    assert np.allclose(poison_adapter.expert_weights_, clean_adapter.expert_weights_, atol=1e-10)
    assert np.allclose(p_after, p_oracle, atol=1e-10)


def test_high_c_temperature_only_and_lag_tempering_invariants():
    """High-C (>20) uses temperature-only global recal (b==0) and lag tempering is no-op at dt_stale==0."""
    rng = np.random.default_rng(11)
    C, D = 65, 32
    phi = rng.normal(size=(256, D)).astype(np.float32)
    m0 = rng.normal(size=(256, C)).astype(np.float64)
    y = rng.integers(0, C, size=256)

    adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine", max_global_bias_classes=20)
    for s in range(0, 192, 64):
        adapter.update(phi[s : s + 64], m0[s : s + 64], y[s : s + 64])

    for hl in adapter._global_hls:
        _, b = adapter.global_params_[hl]
        assert np.allclose(b, 0.0, atol=1e-12), "Expected b==0 (temperature-only) when C > max_global_bias_classes"

    _, diag_fresh = adapter.predict_with_diagnostics(phi[192:], m0[192:])
    assert diag_fresh["dt_stale"] == 0.0
    assert diag_fresh["lag_temper_scale"] == 1.0

    adapter._drift_var_ema = 0.5
    _, diag_stale = adapter.predict_with_diagnostics(phi[192:], m0[192:], t=2000.0)
    assert diag_stale["dt_stale"] > 0.0
    assert 0.0 < diag_stale["lag_temper_scale"] < 1.0


# =====================================================================
# Track B: 3-Scale LinearResidual + Local IRLS (PR #20 + Phase U1)
# =====================================================================


def test_3scale_binary_beats_frozen_and_supports_rollback():
    phi, m0, y = _make_binary_drift_stream(seed=7, n=480, dim=32)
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

    p_enabled = ad.predict_proba(phi[:10], m0[:10])[:, 1]
    ad.disable()
    p_disabled = ad.predict_proba(phi[:10], m0[:10])[:, 1]
    np.testing.assert_allclose(p_disabled, sigmoid(m0[:10]), atol=1e-12)
    ad.enable()
    p_reenabled = ad.predict_proba(phi[:10], m0[:10])[:, 1]
    np.testing.assert_allclose(p_reenabled, p_enabled, atol=1e-12)


def test_3scale_binary_stationary_zero_drift_no_harm():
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


def test_3scale_multiclass_global_plus_local_drift_and_zero_drift():
    """Phase U1: 3-scale multiclass Newton-CG + Pseudo-Huber IRLS repairs hybrid global+local shift."""
    rng = np.random.default_rng(314)
    C, D, N = 6, 32, 600
    phi, y_orig, centers = _make_clustered_embeddings(rng, n_per_cluster=N // C, n_classes=C, dim=D)
    perm = rng.permutation(len(y_orig))
    phi, y_orig = phi[perm], y_orig[perm]

    # Frozen base uses rotated/mismatched linear directions + localized cluster-0 flip
    W_base = rng.normal(scale=0.6, size=(D, C))
    m0 = (phi @ W_base).astype(np.float64) * 2.5

    # True logits combine a global semantic linear shift W_drift + sharp local shift on cluster 0
    W_drift = (centers.T * 6.5).astype(np.float64)
    logits_true = 0.4 * m0 + phi @ W_drift
    logits_true[y_orig == 0, 1] += 6.0
    logits_true[y_orig == 0, 0] -= 6.0
    z = logits_true - logits_true.max(axis=1, keepdims=True)
    probs_true = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(C, p=p) for p in probs_true], dtype=np.int64)

    ad3 = RepresentationAdapter(task="multiclass", n_classes=C, window_size=600, k_neighbors=32, include_linear_residual=True)
    assert ad3.experts == UNIVERSAL_3SCALE_EXPERTS

    bs = 30
    nll_frozen, nll_rma3 = [], []
    for s in range(0, len(y), bs):
        e = min(s + bs, len(y))
        p3, d3 = ad3.predict_with_diagnostics(phi[s:e], m0[s:e])
        zf = m0[s:e] - m0[s:e].max(axis=1, keepdims=True)
        pf = np.exp(zf) / np.exp(zf).sum(axis=1, keepdims=True)
        yi = y[s:e]
        nll_frozen.append(-np.mean(np.log(np.clip(pf[np.arange(len(yi)), yi], 1e-12, 1.0))))
        nll_rma3.append(-np.mean(np.log(np.clip(p3[np.arange(len(yi)), yi], 1e-12, 1.0))))
        ad3.update(phi[s:e], m0[s:e], yi, expert_preds=d3.get("expert_preds"))

    assert float(np.mean(nll_rma3)) < float(np.mean(nll_frozen)) - 0.50
    # Verify linear & local_on_linear experts received meaningful SafeBayes mass
    w_dict = ad3.report_weights()
    scale23_mass = sum(w_dict[k] for k in ("lin_sharp", "lin_fast", "lin_med", "local_on_lin_sharp", "local_on_lin_med"))
    assert scale23_mass > 0.40, f"Expected Scale 2/3 experts to carry >40% weight, got {scale23_mass:.3f}"


def test_3scale_regression_linear_plus_local_drift():
    """Phase U1: 3-scale regression CG linear residual + local shrinkage repairs hybrid target shift."""
    rng = np.random.default_rng(77)
    n, d = 420, 16
    X = rng.normal(size=(n, d)).astype(np.float32)
    m0 = (1.2 * X[:, 0] - 0.8 * X[:, 1]).astype(np.float64)
    w_shift = rng.normal(scale=0.8, size=d)
    # True target = frozen + global linear shift + sharp local step
    y = m0 + X @ w_shift + np.where(X[:, 2] > 0.6, 3.5, 0.0) + rng.normal(scale=0.2, size=n)

    ad3 = RepresentationAdapter(task="regression", metric="euclidean", window_size=420, k_neighbors=32, include_linear_residual=True)
    preds = np.empty(n, dtype=np.float64)
    for s in range(0, n, 20):
        e = min(s + 20, n)
        p, d_info = ad3.predict_with_diagnostics(X[s:e], m0[s:e])
        preds[s:e] = p
        ad3.update(X[s:e], m0[s:e], y[s:e], expert_preds=d_info.get("expert_preds"))

    # Compare on second half (post-warmup)
    mse_frozen = float(np.mean((m0[120:] - y[120:]) ** 2))
    mse_rma3 = float(np.mean((preds[120:] - y[120:]) ** 2))
    assert mse_rma3 < 0.25 * mse_frozen, f"Expected >75% MSE reduction: rma3={mse_rma3:.3f} vs frozen={mse_frozen:.3f}"


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_3scale_exact_interleaved_unlearning_all_tasks(task: str):
    """Phase U1: Interleaved clean1 -> poison -> clean2 -> evict(poison) matches clean oracle < 1e-10 in 3-scale mode."""
    rng = np.random.default_rng(2027)
    C, D = 4, 16
    t_all = np.arange(280, dtype=np.float64)

    if task == "binary":
        phi, m0, y = _make_binary_drift_stream(seed=23, n=280, dim=D)
        y_poison = 1.0 - y[90:150]
        kw = dict(task="binary", metric="cosine")
    elif task == "multiclass":
        phi, y, centers = _make_clustered_embeddings(rng, n_per_cluster=70, n_classes=C, dim=D)
        m0 = (phi @ centers.T).astype(np.float64) * 4.0
        perm = rng.permutation(len(y))
        phi, m0, y = phi[perm], m0[perm], y[perm]
        y_poison = (y[90:150] + 1) % C
        kw = dict(task="multiclass", n_classes=C, metric="cosine")
    else:
        phi = rng.normal(size=(280, D)).astype(np.float32)
        m0 = phi[:, 0].astype(np.float64)
        y = m0 + 2.0 * phi[:, 1] + rng.normal(scale=0.1, size=280)
        y_poison = y[90:150] + 25.0
        kw = dict(task="regression", metric="euclidean")

    clean_ad = RepresentationAdapter(window_size=400, k_neighbors=24, include_linear_residual=True, **kw)
    poison_ad = RepresentationAdapter(window_size=400, k_neighbors=24, include_linear_residual=True, **kw)

    # 1) Clean prefix [0:90]
    for s in range(0, 90, 30):
        clean_ad.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])
        poison_ad.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])

    # 2) Interleaved poison [90:150]
    poison_ids = poison_ad.update(phi[90:150], m0[90:150], y_poison, t=t_all[90:150])

    # 3) Clean post-poison batches [150:240]
    for s in range(150, 240, 30):
        clean_ad.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])
        poison_ad.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])

    # Verify poison visibly shifted predictions before eviction
    pred_fn = (lambda ad: ad.predict(phi[240:], m0[240:], t=300.0)) if task == "regression" else (
        lambda ad: ad.predict_proba(phi[240:], m0[240:], t=300.0)
    )
    p_before = pred_fn(poison_ad)
    p_oracle = pred_fn(clean_ad)
    assert np.max(np.abs(p_before - p_oracle)) > 1e-2

    # 4) Bit-exact interleaved eviction across all 3 scales + meta-weights
    n_evicted = poison_ad.evict(poison_ids, replay_meta=True, exact_interleaved=True)
    assert n_evicted == 60
    assert poison_ad.n_stored == clean_ad.n_stored

    p_after = pred_fn(poison_ad)
    assert np.allclose(poison_ad.expert_weights_, clean_ad.expert_weights_, atol=1e-10)
    assert np.allclose(p_after, p_oracle, atol=1e-10)


# =====================================================================
# Track C: Cross-Modality Decision-Axis Collapse Law (Phase U1)
# =====================================================================


def test_diagnose_representation_collapse_law():
    """Verify diagnose_representation separates collapsed, prompt-dominated, and uncollapsed geometries."""
    rng = np.random.default_rng(55)
    n, d = 300, 32

    # 1) Collapsed representation: phi lies almost entirely along 1D decision axis m0
    m0 = rng.normal(size=n)
    v = rng.normal(size=d)
    v /= np.linalg.norm(v)
    phi_collapsed = (m0[:, None] * v[None, :] + 0.05 * rng.normal(size=(n, d))).astype(np.float32)
    diag_col = diagnose_representation(phi_collapsed, m0, metric="euclidean")
    assert diag_col["regime"] == "collapsed"
    assert diag_col["r2_phi_from_m0"] > 0.85
    assert diag_col["participation_ratio"] < 2.0

    # 2) Prompt-dominated cosine cone (mirrors mean-pooled decoder prompts)
    anchor = np.zeros(d, dtype=np.float32)
    anchor[0] = 1.0
    phi_cone = anchor[None, :] + 0.05 * rng.normal(size=(n, d)).astype(np.float32)
    diag_cone = diagnose_representation(phi_cone, m0, metric="cosine")
    assert diag_cone["regime"] == "prompt_dominated"
    assert diag_cone["mean_pairwise_cosine"] > 0.90
    assert diag_cone["std_pairwise_cosine"] < 0.05

    # 3) Uncollapsed isotropic representation with orthogonal coordinates beyond m0
    phi_rich = rng.normal(size=(n, d)).astype(np.float32)
    m0_rich = (phi_rich[:, 0] + 0.5 * phi_rich[:, 1]).astype(np.float64)
    diag_rich = diagnose_representation(phi_rich, m0_rich, metric="cosine")
    assert diag_rich["regime"] == "uncollapsed"
    assert diag_rich["participation_ratio"] > 10.0
    assert diag_rich["orthogonal_pr"] > 10.0
    assert diag_rich["adj_orthogonal_var_frac"] > 0.80
    assert diag_rich["r2_phi_from_m0"] < 0.20


def test_diagnose_representation_eliminates_high_c_confound():
    """High-C (C=80, CLIP-like) uncollapsed embeddings stay uncollapsed while true high-C bottlenecks fail."""
    rng = np.random.default_rng(2028)
    n, d, C = 320, 128, 80

    # Uncollapsed CLIP-like visual embeddings: C=80 random class heads + rich orthogonal intra-class structure
    phi_clip = rng.normal(size=(n, d)).astype(np.float32)
    phi_clip /= np.linalg.norm(phi_clip, axis=1, keepdims=True)
    W_clip = rng.normal(size=(d, C))
    m0_clip = (phi_clip @ W_clip).astype(np.float64) + 0.25 * rng.normal(size=(n, C))
    diag_clip = diagnose_representation(phi_clip, m0_clip, metric="cosine")
    # Raw R^2(m0->phi) is mechanically inflated (>0.50) by C=80, yet orthogonal subspace is rich!
    assert diag_clip["r2_phi_from_m0"] > 0.50
    assert diag_clip["orthogonal_pr"] > 20.0
    assert diag_clip["adj_orthogonal_var_frac"] > 0.35
    assert diag_clip["regime"] == "uncollapsed"

    # True high-C bottleneck: phi lives almost entirely inside span(m0) + tiny 2% noise
    W_proj = rng.normal(size=(C, d))
    phi_bottleneck = (m0_clip @ W_proj + 0.02 * rng.normal(size=(n, d))).astype(np.float32)
    diag_bn = diagnose_representation(phi_bottleneck, m0_clip, metric="euclidean")
    assert diag_bn["adj_orthogonal_var_frac"] < 0.15
    assert diag_bn["regime"] == "collapsed"


def test_auto_select_layer_picks_semantically_aligned_uncollapsed_layer():
    """auto_select_layer prefers an uncollapsed pre-pooler layer over collapsed, cone, and pure-noise layers."""
    rng = np.random.default_rng(777)
    n, d = 300, 48
    z_sem = rng.normal(size=(n, d)).astype(np.float64)
    w_head = rng.normal(size=d)
    w_head /= np.linalg.norm(w_head)
    m0 = 3.0 * (z_sem @ w_head)

    # Candidate 1: Collapsed pooler (aligned with m0, tiny orthogonal variance)
    v_col = rng.normal(size=d)
    v_col /= np.linalg.norm(v_col)
    phi_pooler = (m0[:, None] * v_col[None, :] + 0.04 * rng.normal(size=(n, d))).astype(np.float32)

    # Candidate 2: Prompt-dominated cosine cone
    anchor = np.zeros(d, dtype=np.float32)
    anchor[0] = 1.0
    phi_mean_pool = (anchor[None, :] + 0.04 * rng.normal(size=(n, d))).astype(np.float32)

    # Candidate 3: Pure random early-layer noise (uncollapsed, but zero alignment with m0)
    phi_noise = rng.normal(size=(n, d)).astype(np.float32)

    # Candidate 4: Goldilocks pre-pooler layer (encodes m0 strongly AND preserves orthogonal semantics)
    phi_pre_pooler = z_sem.astype(np.float32)

    sel = auto_select_layer(
        {
            "pooler": phi_pooler,
            "mean_pool_cone": phi_mean_pool,
            "layer_0_noise": phi_noise,
            "layer_-4_pre_pooler": phi_pre_pooler,
        },
        m0,
        metric="cosine",
    )
    assert sel["best_layer"] == "layer_-4_pre_pooler"
    assert sel["best_regime"] == "uncollapsed"
    assert sel["diagnostics"]["pooler"]["regime"] == "collapsed"
    assert sel["diagnostics"]["mean_pool_cone"]["regime"] == "prompt_dominated"
    assert sel["diagnostics"]["layer_-4_pre_pooler"]["layer_score"] > sel["diagnostics"]["layer_0_noise"]["layer_score"]


def test_adapter_validation_errors():
    with pytest.raises(ValueError, match="Unsupported task"):
        RepresentationAdapter(task="ranking")
    with pytest.raises(ValueError, match="Unsupported metric"):
        RepresentationAdapter(metric="manhattan")
    with pytest.raises(ValueError, match="n_classes must be >= 2"):
        RepresentationAdapter(task="multiclass", n_classes=1)
    with pytest.raises(ValueError, match="non-empty dict"):
        auto_select_layer({}, np.zeros(10))

