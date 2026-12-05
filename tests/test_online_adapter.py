"""Unit and scientific-integrity tests for ResidualMemoryAdapter and core.py upgrades."""

from __future__ import annotations

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from residual_memory_adapter import ResidualMemoryAdapter, StaticResidualAdapter, binary_logloss, exact_local_irls_step, sigmoid
from residual_memory_adapter.core import predict_base_value


def _make_synthetic_binary(n: int = 3000, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, (n, 8)).astype(np.float32)
    logits = 2.2 * X[:, 0] - 1.8 * X[:, 1] + 1.5 * X[:, 2] * X[:, 3]
    y = rng.binomial(1, sigmoid(logits)).astype(np.float64)
    return X, y, logits


def _fit_lgb_binary(X: np.ndarray, y: np.ndarray, seed: int = 42) -> lgb.Booster:
    dtr = lgb.Dataset(X, label=y, free_raw_data=False)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "verbose": -1,
        "seed": seed,
        "num_threads": 4,
    }
    return lgb.train(params, dtr, num_boost_round=120)


def _fit_lgb_reg(X: np.ndarray, y: np.ndarray, seed: int = 42) -> lgb.Booster:
    dtr = lgb.Dataset(X, label=y, free_raw_data=False)
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "verbose": -1,
        "seed": seed,
        "num_threads": 4,
    }
    return lgb.train(params, dtr, num_boost_round=120)


def test_exact_local_irls_beats_one_step_on_confident_flip():
    """Exact 4-step IRLS must overcome confident-margin Hessian collapse where 1-step stalls."""
    # 20 neighbors all originally predicted with confident margin m = -5.0 (p ~ 0.0067)
    # After abrupt localized flip, true label is y = 1.0 for all neighbors.
    W = np.ones((1, 20), dtype=np.float64)
    y_nb = np.ones((1, 20), dtype=np.float64)
    m_nb = np.full((1, 20), -5.0, dtype=np.float64)

    r_1step = exact_local_irls_step(W, y_nb, m_nb, lam=1.0, n_iter=1)[0]
    r_4step = exact_local_irls_step(W, y_nb, m_nb, lam=1.0, n_iter=4)[0]

    p_1step = float(sigmoid(np.array([-5.0 + r_1step]))[0])
    p_4step = float(sigmoid(np.array([-5.0 + r_4step]))[0])
    assert p_4step > 0.70, f"Exact IRLS failed to flip confident wrong margin: p={p_4step:.4f}"
    assert p_4step > p_1step + 0.30, f"Expected 4-step ({p_4step:.4f}) >> 1-step ({p_1step:.4f})"


def test_stationary_zero_drift_safety():
    """On stationary IID stream, ResidualMemoryAdapter must not meaningfully degrade frozen base model."""
    X_all, y_all, _ = _make_synthetic_binary(n=3500, seed=101)
    X_tr, y_tr = X_all[:1500], y_all[:1500]
    X_st, y_st = X_all[1500:], y_all[1500:]

    model = _fit_lgb_binary(X_tr, y_tr, seed=101)
    online = ResidualMemoryAdapter(model, X_tr, task="binary", window_size=2000, seed=42)

    preds_on, preds_base = [], []
    bs = 200
    for s in range(0, len(X_st), bs):
        xb, yb = X_st[s : s + bs], y_st[s : s + bs]
        p_on, diag = online.predict_with_diagnostics(xb)
        preds_on.append(p_on)
        preds_base.append(diag["base_pred"])
        online.update(xb, yb, expert_preds=diag["expert_preds"])

    p_on_all = np.concatenate(preds_on)
    p_base_all = np.concatenate(preds_base)
    ll_base = binary_logloss(y_st, p_base_all)
    ll_on = binary_logloss(y_st, p_on_all)
    assert ll_on <= ll_base + 0.015, f"Stationary harm detected: online={ll_on:.4f} vs base={ll_base:.4f}"


def test_abrupt_localized_slice_drift_recovery():
    """ResidualMemoryAdapter must surgically repair a drifted 20% slice without harming the intact 80%."""
    rng = np.random.default_rng(7)
    X_tr, y_tr, _ = _make_synthetic_binary(n=2000, seed=7)
    model = _fit_lgb_binary(X_tr, y_tr, seed=7)

    # Case A: Localized additive shift on 20% slice (base model intact on 80%)
    online = ResidualMemoryAdapter(model, X_tr, task="binary", window_size=3000, seed=42)
    X_st, _, logits_st = _make_synthetic_binary(n=2400, seed=77)
    slice_mask = (X_st[:, 0] > 0.6) & (X_st[:, 1] < 0.5)
    drifted_logits = np.where(slice_mask, logits_st - 4.5, logits_st)
    y_st = rng.binomial(1, sigmoid(drifted_logits)).astype(np.float64)

    preds_on, preds_base, preds_glob = [], [], []
    bs = 150
    for s in range(0, len(X_st), bs):
        xb, yb = X_st[s : s + bs], y_st[s : s + bs]
        p_on, diag = online.predict_with_diagnostics(xb)
        preds_on.append(p_on)
        preds_base.append(diag["base_pred"])
        preds_glob.append(diag["expert_preds"][1])  # global_fast
        online.update(xb, yb, expert_preds=diag["expert_preds"])

    p_on = np.concatenate(preds_on)
    p_base = np.concatenate(preds_base)
    p_glob = np.concatenate(preds_glob)

    sl = slice(600, len(y_st))
    ll_base = binary_logloss(y_st[sl], p_base[sl])
    ll_glob = binary_logloss(y_st[sl], p_glob[sl])
    ll_on = binary_logloss(y_st[sl], p_on[sl])
    assert ll_on < ll_base - 0.10, f"Failed to repair localized drift: online={ll_on:.4f} vs base={ll_base:.4f}"
    assert ll_on < ll_glob - 0.03, f"Failed to beat global recal on localized drift: online={ll_on:.4f} vs glob={ll_glob:.4f}"

    # Verify non-drifted 80% slice wasn't harmed (raw-anchored Pseudo-Huber protects intact region)
    intact = (~slice_mask)[sl]
    ll_base_intact = binary_logloss(y_st[sl][intact], p_base[sl][intact])
    ll_on_intact = binary_logloss(y_st[sl][intact], p_on[sl][intact])
    ll_glob_intact = binary_logloss(y_st[sl][intact], p_glob[sl][intact])
    assert ll_on_intact <= ll_base_intact + 0.03, (
        f"Intact 80% harmed: online={ll_on_intact:.4f} vs base={ll_base_intact:.4f} (global={ll_glob_intact:.4f})"
    )
    assert ll_on_intact < ll_glob_intact

    # Verify multi-horizon SafeBayes BMA shifted mass onto local experts
    w = online.report_weights()
    local_mass = sum(val for name, val in w.items() if name.startswith("local_"))
    assert local_mass > 0.60, f"Expected local experts to dominate under localized drift, got {w}"


def test_delayed_feedback_eviction_and_rollback():
    """Verify delayed labels, selective unlearning via evict(), and instant disable()/enable() rollback."""
    rng = np.random.default_rng(19)
    X_tr, y_tr, _ = _make_synthetic_binary(n=1200, seed=19)
    model = _fit_lgb_binary(X_tr, y_tr, seed=19)
    online = ResidualMemoryAdapter(model, X_tr, task="binary", window_size=1000, seed=42)

    X_st, _, logits_st = _make_synthetic_binary(n=900, seed=29)
    y_st = rng.binomial(1, sigmoid(-logits_st)).astype(np.float64)  # full inversion

    # Delayed feedback by 1 batch + out-of-order timestamps
    pending = []
    bs = 150
    all_ids = []
    for bi, s in enumerate(range(0, len(X_st), bs)):
        xb, yb = X_st[s : s + bs], y_st[s : s + bs]
        t_q = np.arange(s, s + len(xb), dtype=np.float64)
        p_on, diag = online.predict_with_diagnostics(xb, t=t_q)
        assert np.all(np.isfinite(p_on))
        pending.append((xb, yb, t_q, diag["expert_preds"]))
        if len(pending) > 1:
            px, py, pt, pep = pending.pop(0)
            ids = online.update(px, py, t=pt, expert_preds=pep)
            all_ids.append(ids)

    assert online.n_stored == sum(len(a) for a in all_ids)
    # Instant rollback must match frozen model to machine precision
    X_probe = X_st[:50]
    p_active = online.predict_proba(X_probe)[:, 1]
    online.disable()
    p_disabled = online.predict_proba(X_probe)[:, 1]
    p_frozen = sigmoid(predict_base_value(model, X_probe, task="binary"))
    assert np.allclose(p_disabled, p_frozen, atol=1e-12)
    assert not np.allclose(p_active, p_frozen, atol=1e-2)
    online.enable()

    # Selective unlearning: evict all stored IDs -> predictions revert to frozen base
    flat_ids = np.concatenate(all_ids)
    n_removed = online.evict(flat_ids)
    assert n_removed == len(flat_ids)
    assert online.n_stored == 0
    p_after_evict = online.predict_proba(X_probe)[:, 1]
    assert np.allclose(p_after_evict, p_frozen, atol=1e-6)


def test_catboost_and_xgboost_model_agnostic():
    """ResidualMemoryAdapter must natively support frozen CatBoost and XGBoost models."""
    X_tr, y_tr, _ = _make_synthetic_binary(n=1000, seed=55)
    X_st, y_st, _ = _make_synthetic_binary(n=400, seed=56)

    cb = CatBoostClassifier(
        iterations=80, depth=5, learning_rate=0.08, random_seed=55,
        verbose=False, allow_writing_files=False, thread_count=4,
    )
    cb.fit(X_tr, y_tr)

    xm = xgb.XGBClassifier(
        n_estimators=80, max_depth=5, learning_rate=0.08, random_state=55,
        n_jobs=4, eval_metric="logloss",
    )
    xm.fit(X_tr, y_tr)

    for base in (cb, xm):
        om = ResidualMemoryAdapter(base, X_tr, task="binary", window_size=500, seed=42)
        p1, d1 = om.predict_with_diagnostics(X_st[:200])
        assert p1.shape == (200,) and np.all(np.isfinite(p1))
        om.update(X_st[:200], 1.0 - y_st[:200], expert_preds=d1["expert_preds"])
        p2 = om.predict_proba(X_st[200:])
        assert p2.shape == (200, 2) and np.allclose(p2.sum(axis=1), 1.0)
        assert np.all(np.isfinite(p2))


def test_regression_localized_drift_recovery():
    """ResidualMemoryAdapter with task='regression' must recover localized target drift."""
    rng = np.random.default_rng(33)
    X_tr = rng.normal(0.0, 1.0, (1500, 6)).astype(np.float32)
    y_tr = 3.0 * X_tr[:, 0] - 2.0 * X_tr[:, 1] + 1.5 * np.sin(X_tr[:, 2]) + rng.normal(0, 0.3, 1500)
    model = _fit_lgb_reg(X_tr, y_tr, seed=33)
    online = ResidualMemoryAdapter(model, X_tr, task="regression", window_size=2000, seed=42)

    X_st = rng.normal(0.0, 1.0, (1600, 6)).astype(np.float32)
    y_base_true = 3.0 * X_st[:, 0] - 2.0 * X_st[:, 1] + 1.5 * np.sin(X_st[:, 2])
    # Localized +5.0 shift on slice X[:, 0] > 0.5
    drift = np.where(X_st[:, 0] > 0.5, 5.0, 0.0)
    y_st = y_base_true + drift + rng.normal(0, 0.3, 1600)

    preds_on, preds_base = [], []
    bs = 100
    for s in range(0, len(X_st), bs):
        xb, yb = X_st[s : s + bs], y_st[s : s + bs]
        p_on, diag = online.predict_with_diagnostics(xb)
        preds_on.append(p_on)
        preds_base.append(diag["base_pred"])
        online.update(xb, yb, expert_preds=diag["expert_preds"])

    p_on = np.concatenate(preds_on)[400:]
    p_base = np.concatenate(preds_base)[400:]
    y_eval = y_st[400:]
    mse_base = float(np.mean((y_eval - p_base) ** 2))
    mse_on = float(np.mean((y_eval - p_on) ** 2))
    assert mse_on < mse_base * 0.55, f"Regression drift recovery weak: online MSE={mse_on:.3f} vs base={mse_base:.3f}"


def test_core_tree_only_ood_decay():
    """Fixed OOD decay in core.py must also damp residuals in tree_only mode on far OOD points."""
    rng = np.random.default_rng(11)
    X = rng.uniform(-2.0, 2.0, (1200, 3)).astype(np.float32)
    r = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    y = rng.binomial(1, sigmoid(3.5 * np.sin(3.0 * r))).astype(np.float64)

    # Fit 4-fold LGB
    idx0, idx1 = rng.permutation(np.where(y == 0)[0]), rng.permutation(np.where(y == 1)[0])
    c0, c1 = np.array_split(idx0, 4), np.array_split(idx1, 4)
    folds = [np.sort(np.concatenate([c0[k], c1[k]])) for k in range(4)]
    oof_m0 = np.zeros(len(y), dtype=np.float64)
    models = []
    for k in range(4):
        itr = np.concatenate([folds[j] for j in range(4) if j != k])
        va = folds[k]
        gm = _fit_lgb_binary(X[itr], y[itr], seed=42 + k)
        oof_m0[va] = gm.predict(X[va], raw_score=True)
        models.append(gm)

    tkn = StaticResidualAdapter(kernel_mode="tree_only", seed=42).fit(X, y, models, folds, oof_m0)
    if tkn.active_:
        X_ood = np.full((10, 3), 1e4, dtype=np.float32)
        r_ood = tkn.predict_residual(X_ood)
        assert np.max(np.abs(r_ood)) < 1e-3


def test_boundary_rotation_escape_hatch():
    """When concept drift rotates the decision boundary onto previously low-gain features,
    unanchored isotropic escape-hatch experts must recover accuracy without unfreezing the GBDT.
    """
    from residual_memory_adapter.online import DEFAULT_EXPERTS

    rng = np.random.default_rng(123)
    # At train time, ONLY features 0 & 1 carry signal; features 2 & 3 are irrelevant noise
    X_tr = rng.normal(0.0, 1.0, (1500, 6)).astype(np.float32)
    y_tr = rng.binomial(1, sigmoid(2.8 * X_tr[:, 0] - 2.4 * X_tr[:, 1])).astype(np.float64)
    model = _fit_lgb_binary(X_tr, y_tr, seed=123)

    # At stream time, boundary rotates 90 degrees onto previously irrelevant features 2 & 3!
    X_st = rng.normal(0.0, 1.0, (2400, 6)).astype(np.float32)
    y_st = rng.binomial(1, sigmoid(2.8 * X_st[:, 2] - 2.4 * X_st[:, 3])).astype(np.float64)

    om_v3 = ResidualMemoryAdapter(model, X_tr, task="binary", window_size=2500, seed=42)
    no_escape = tuple(e for e in DEFAULT_EXPERTS if e.kind != "escape")
    om_v2 = ResidualMemoryAdapter(model, X_tr, task="binary", window_size=2500, experts=no_escape, seed=42)

    p3, p2, pf = [], [], []
    bs = 150
    for s in range(0, len(X_st), bs):
        xb, yb = X_st[s : s + bs], y_st[s : s + bs]
        o3, d3 = om_v3.predict_with_diagnostics(xb)
        o2, d2 = om_v2.predict_with_diagnostics(xb)
        p3.append(o3); p2.append(o2); pf.append(d3["base_pred"])
        om_v3.update(xb, yb, expert_preds=d3["expert_preds"])
        om_v2.update(xb, yb, expert_preds=d2["expert_preds"])

    sl = slice(600, len(y_st))
    ll_frz = binary_logloss(y_st[sl], np.concatenate(pf)[sl])
    ll_v2 = binary_logloss(y_st[sl], np.concatenate(p2)[sl])
    ll_v3 = binary_logloss(y_st[sl], np.concatenate(p3)[sl])
    assert ll_v3 < ll_v2 - 0.08, f"Escape hatch did not beat anchored-only on 90-deg rotation: v3={ll_v3:.4f}, v2={ll_v2:.4f}"
    assert ll_v3 < ll_frz - 0.30, f"Escape hatch failed to recover from frozen collapse: v3={ll_v3:.4f}, frz={ll_frz:.4f}"
    w = om_v3.report_weights()
    esc_mass = w.get("escape_iso_fast", 0.0) + w.get("escape_iso_med", 0.0)
    assert esc_mass > 0.60, f"Expected escape experts to dominate under 90-deg rotation, got {w}"


def test_mackay_lag_tempering_invariants():
    """MacKay lag tempering must be an exact no-op at 0 lag and stationary streams,
    and activate cleanly when drift velocity & feedback lag are both large.
    """
    rng = np.random.default_rng(88)
    X_tr, y_tr, _ = _make_synthetic_binary(n=1000, seed=88)
    model = _fit_lgb_binary(X_tr, y_tr, seed=88)
    om = ResidualMemoryAdapter(model, X_tr, task="binary", window_size=2000, seed=42)

    # 1) Feed drifting batches with t=0..1000 so fast & med global recal diverge
    X_dr, _, logits_dr = _make_synthetic_binary(n=1000, seed=89)
    y_dr = np.concatenate([
        rng.binomial(1, sigmoid(logits_dr[:600])).astype(np.float64),
        rng.binomial(1, sigmoid(logits_dr[600:] + 3.0)).astype(np.float64),
    ])
    for s in range(0, 1000, 100):
        tb = np.arange(s, s + 100, dtype=np.float64)
        _, d = om.predict_with_diagnostics(X_dr[s : s + 100], t=tb)
        if s > 0:
            assert d["lag_temper_scale"] == 1.0, "Lag tempering must be exact 1.0 at zero lag"
        om.update(X_dr[s : s + 100], y_dr[s : s + 100], t=tb, expert_preds=d["expert_preds"])

    # 2) Query 2000 rows ahead of newest observation -> MacKay tempering must activate
    X_q = X_dr[:50]
    t_stale = np.arange(3000, 3050, dtype=np.float64)
    _, d_stale = om.predict_with_diagnostics(X_q, t=t_stale)
    assert d_stale["dt_stale"] > 1500.0
    assert 0.2 < d_stale["lag_temper_scale"] < 0.99, f"Expected active lag tempering, got {d_stale['lag_temper_scale']}"

    # Only the incremental correction should be tempered with a frozen anchor.
    anchored = ResidualMemoryAdapter(model, X_tr, lag_anchor="frozen", window_size=2000)
    for s in range(0,1000,100):
        tb = np.arange(s,s+100)
        _, diag = anchored.predict_with_diagnostics(X_dr[s:s+100],t=tb)
        anchored.update(X_dr[s:s+100],y_dr[s:s+100],t=tb,expert_preds=diag["expert_preds"])
    p, diag = anchored.predict_with_diagnostics(X_q,t=t_stale)
    scale = diag["lag_temper_scale"]
    assert 0 < scale < 1
    mix = np.clip(anchored.expert_weights_ @ diag["expert_preds"],1e-6,1-1e-6)
    expected = sigmoid((1-scale)*diag["m0"] + scale*(np.log(mix)-np.log1p(-mix)))
    np.testing.assert_allclose(p,expected)



def test_gram_learns_complementary_errors_and_discounts_by_row():
    from residual_memory_adapter.online import DEFAULT_EXPERTS

    X = np.arange(80, dtype=np.float32).reshape(-1, 1)
    model = _fit_lgb_reg(X, X[:, 0], seed=14)
    opts = dict(task="regression", regression_mixture="gram", window_size=64,
                experts=DEFAULT_EXPERTS[:2])
    full = ResidualMemoryAdapter(model, X, **opts)
    split = ResidualMemoryAdapter(model, X, **opts)
    y = X[:12, 0].astype(float)
    issued = np.vstack([y + 2, y - 1])
    # Saved issued forecasts can be supplied later, after the labels arrive.
    full.update(X[:12], y, expert_preds=issued)
    split.update(X[:4], y[:4], expert_preds=issued[:, :4])
    split.update(X[4:12], y[4:], expert_preds=issued[:, 4:])
    np.testing.assert_allclose(full._error_gram, split._error_gram)
    np.testing.assert_allclose(full.expert_weights_, [1/3, 2/3], atol=1e-6)
    np.testing.assert_allclose(split.expert_weights_, full.expert_weights_, atol=1e-6)
    pred, diag = full.predict_with_diagnostics(X[12:16])
    np.testing.assert_allclose(pred, full.expert_weights_ @ diag["expert_preds"])


def test_gram_keeps_prior_when_all_experts_agree():
    from residual_memory_adapter.online import _fit_gram_weights

    prior = np.array([0.25, 0.75])
    np.testing.assert_array_equal(_fit_gram_weights(np.ones((2, 2)), prior), prior)


def test_rebase_keeps_expert_weights_and_pairs_with_new_base():
    """rebase() swaps in a retrained model, refills memory, and keeps the learned weights."""
    X_tr, y_tr, _ = _make_synthetic_binary(n=1200, seed=81)
    X_st, y_st, _ = _make_synthetic_binary(n=900, seed=82)
    old = lgb.LGBMClassifier(n_estimators=60, num_leaves=15, verbose=-1, random_state=0).fit(X_tr, y_tr)
    rma = ResidualMemoryAdapter(old, X_tr, task="binary", window_size=600, seed=42)
    for s in range(0, 600, 100):
        p, d = rma.predict_with_diagnostics(X_st[s:s + 100])
        rma.update(X_st[s:s + 100], y_st[s:s + 100], expert_preds=d["expert_preds"])
    learned = rma.expert_weights_.copy()
    assert not np.allclose(learned, ResidualMemoryAdapter(old, X_tr, window_size=600).expert_weights_)

    new = lgb.LGBMClassifier(n_estimators=60, num_leaves=15, verbose=-1, random_state=1)
    new.fit(np.vstack([X_tr, X_st[:500]]), np.concatenate([y_tr, y_st[:500]]))
    # Memory comes from rows the new model did not train on.
    rma.rebase(new, X_tr, X_mem=X_st[500:600], y_mem=y_st[500:600])
    assert rma.base_model is new
    assert np.allclose(rma.expert_weights_, learned)
    assert rma.n_stored == 100

    rma.disable()
    assert np.allclose(rma.predict_proba(X_st[600:])[:, 1], new.predict_proba(X_st[600:])[:, 1], atol=1e-9)
    rma.enable()
    p = rma.predict_proba(X_st[600:])
    assert p.shape == (300, 2) and np.all(np.isfinite(p))

    reset = ResidualMemoryAdapter(old, X_tr, window_size=600).rebase(new, X_tr, keep_weights=False)
    assert np.allclose(reset.expert_weights_, ResidualMemoryAdapter(new, X_tr, window_size=600).expert_weights_)
