"""Unit tests for Universal Residual Memory Adapter (RepresentationAdapter)."""

import numpy as np
import pytest

from residual_memory_adapter import (
    RepresentationAdapter,
    exact_multiclass_irls_step,
)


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


def test_exact_multiclass_irls_fixes_confident_wrong_logits():
    """Pseudo-Huber multiclass IRLS must flip confident wrong margins m0=[-6,+6,0,0]."""
    C = 5
    nq, k = 4, 20
    W = np.ones((nq, k), dtype=np.float64)
    # Base model is confidently wrong: predicts class 1 (+6) while true label is class 0 (-6)
    m_nb = np.zeros((nq, k, C), dtype=np.float64)
    m_nb[:, :, 0] = -6.0
    m_nb[:, :, 1] = +6.0
    y_nb = np.zeros((nq, k), dtype=np.int64)

    r = exact_multiclass_irls_step(W, y_nb, m_nb, n_classes=C, lam=0.8, n_iter=6)
    assert r.shape == (nq, C)
    # Zero-sum centered
    assert np.allclose(r.mean(axis=-1), 0.0, atol=1e-10)
    # Adapted logits must flip decisively to class 0
    adapted_logits = m_nb[:, 0, :] + r
    assert np.all(np.argmax(adapted_logits, axis=-1) == 0)
    assert np.all(adapted_logits[:, 0] - adapted_logits[:, 1] > 2.0)


def test_multiclass_localized_shift_and_clean_retention():
    """Flipping labels on class 0->1 locally repairs class 0 without harming intact classes."""
    rng = np.random.default_rng(123)
    C, D = 6, 48
    phi_all, y_orig, centers = _make_clustered_embeddings(rng, n_per_cluster=120, n_classes=C, dim=D)

    # Frozen base logits: accurate & confident on original mapping
    m0_all = (phi_all @ centers.T).astype(np.float64) * 8.0

    # Localized concept drift: cluster 0 now maps to class 1 (confident base error!)
    y_drift = y_orig.copy()
    y_drift[y_orig == 0] = 1

    # Shuffle into a stream
    perm = rng.permutation(len(y_drift))
    phi_s, m0_s, y_s, orig_s = phi_all[perm], m0_all[perm], y_drift[perm], y_orig[perm]

    adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine", window_size=1000)
    bs = 40
    for i in range(0, 480, bs):
        adapter.update(phi_s[i : i + bs], m0_s[i : i + bs], y_s[i : i + bs])

    # Evaluate on held-out tail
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
        # Frozen softmax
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

    # Split: clean prefix (120), poisoned batch (60), test query (60)
    phi_c, m0_c, y_c = phi[:120], m0[:120], y[:120]
    phi_p, m0_p, y_p = phi[120:180], m0[120:180], (y[120:180] + 1) % C  # label-flipped poison!
    phi_q, m0_q = phi[180:], m0[180:]

    clean_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")
    poison_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")

    # Both ingest clean prefix identically
    for i in range(0, 120, 30):
        clean_adapter.update(phi_c[i : i + 30], m0_c[i : i + 30], y_c[i : i + 30])
        poison_adapter.update(phi_c[i : i + 30], m0_c[i : i + 30], y_c[i : i + 30])

    # Poisoned adapter ingests corrupted batch
    poison_ids = poison_adapter.update(phi_p, m0_p, y_p)
    probs_poisoned = poison_adapter.predict_proba(phi_q, m0_q)
    probs_clean = clean_adapter.predict_proba(phi_q, m0_q)
    # Poison definitely degraded / shifted predictions before eviction
    assert np.max(np.abs(probs_poisoned - probs_clean)) > 0.05

    # Exact eviction
    n_evicted = poison_adapter.evict(poison_ids)
    assert n_evicted == len(poison_ids)
    assert poison_adapter.n_stored == clean_adapter.n_stored

    # Re-evaluate at the exact same query timestamp t to compare bit-for-bit
    probs_after_evict = poison_adapter.predict_proba(phi_q, m0_q, t=200.0)
    probs_clean_t = clean_adapter.predict_proba(phi_q, m0_q, t=200.0)

    assert np.allclose(poison_adapter.expert_weights_, clean_adapter.expert_weights_, atol=1e-12)
    assert np.allclose(probs_after_evict, probs_clean_t, atol=1e-10)


def test_binary_and_regression_euclidean_and_disable():
    """Verify binary (cosine), regression (euclidean), and instant disable() rollback."""
    rng = np.random.default_rng(42)
    # Binary task with flipped cluster concept (structured representations)
    phi, y_orig, centers = _make_clustered_embeddings(rng, n_per_cluster=120, n_classes=2, dim=16)
    perm = rng.permutation(len(y_orig))
    phi, y_orig = phi[perm], y_orig[perm]
    m0 = np.where(y_orig == 1, +4.0, -4.0).astype(np.float64)
    y = (1 - y_orig).astype(np.float64)  # inverted confident base!

    bin_adapter = RepresentationAdapter(task="binary", metric="cosine")
    for i in range(0, 180, 30):
        bin_adapter.update(phi[i : i + 30], m0[i : i + 30], y[i : i + 30])
    acc_rma = float(np.mean(bin_adapter.predict(phi[180:], m0[180:]) == y[180:]))
    assert acc_rma > 0.90

    # Instant disable rollback matches exact sigmoid(m0)
    bin_adapter.disable()
    p_dis, diag = bin_adapter.predict_with_diagnostics(phi[180:], m0[180:])
    assert diag["enabled"] is False
    expected = 1.0 / (1.0 + np.exp(-m0[180:]))
    assert np.allclose(p_dis, expected, atol=1e-12)
    bin_adapter.enable()

    # Regression task with euclidean metric and localized additive offset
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

    # Timestamps explicitly passed so clean1 & clean2 share identical t across both runs
    t_all = np.arange(len(y), dtype=np.float64)
    # clean1: [0:120], poison: [120:180], clean2: [180:300], query: [300:360]
    clean_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")
    poison_adapter = RepresentationAdapter(task="multiclass", n_classes=C, metric="cosine")

    # 1) Identical clean1 prefix
    for s in range(0, 120, 30):
        clean_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])
        poison_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])

    # 2) Poison batch ingested ONLY into poison_adapter
    y_poison = (y[120:180] + 1) % C
    poison_ids = poison_adapter.update(phi[120:180], m0[120:180], y_poison, t=t_all[120:180])

    # 3) Interleaved clean2 batches arrive AFTER poison (delayed discovery!)
    for s in range(180, 300, 30):
        clean_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])
        poison_adapter.update(phi[s : s + 30], m0[s : s + 30], y[s : s + 30], t=t_all[s : s + 30])

    # Verify poison contaminated predictions even after clean2 arrived
    p_before = poison_adapter.predict_proba(phi[300:], m0[300:], t=400.0)
    p_oracle = clean_adapter.predict_proba(phi[300:], m0[300:], t=400.0)
    assert np.max(np.abs(p_before - p_oracle)) > 1e-2

    # 4) Delayed interleaved eviction -> MUST match clean oracle bit-exactly!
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

    # Lag tempering must be exact no-op when dt_stale == 0
    _, diag_fresh = adapter.predict_with_diagnostics(phi[192:], m0[192:])
    assert diag_fresh["dt_stale"] == 0.0
    assert diag_fresh["lag_temper_scale"] == 1.0

    # Under large lag with non-zero drift variance, lag_temper_scale < 1.0
    adapter._drift_var_ema = 0.5
    _, diag_stale = adapter.predict_with_diagnostics(phi[192:], m0[192:], t=2000.0)
    assert diag_stale["dt_stale"] > 0.0
    assert 0.0 < diag_stale["lag_temper_scale"] < 1.0

