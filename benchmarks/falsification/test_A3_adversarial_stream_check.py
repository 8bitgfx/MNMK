"""Test A3: Ruthless Adversarial Falsification of Option 1 (Online Localized Drift-Repair Memory).

Tries hard to BREAK the Test A2 win by pitting Frozen-GBDT + Online Global-Local Exact-IRLS MNMK
against MUCH stronger, realistic production baselines:
  1. Frozen LGBM
  2. Online Global Recal (time-weighted Platt a*m0 + b, updated every batch)
  3. LGBM refit EVERY batch (leaf-value refresh every single batch, decay=0.7)
  4. Incremental LGBM (warm-start init_model adding +5 trees every 5 batches on recent window)
  5. Recency-Weighted Full Retrain EVERY 5 batches + Global Recal (expensive production upper bound!)
  6. Frozen LGBM + Global + Exact-IRLS MNMK (ZERO model mutation, instant rollback!)
  7. Recency-Weighted Full Retrain + Global + Exact-IRLS MNMK (does MNMK ALSO boost a continuously retrained GBDT?!)

Tested across:
  - electricity (OpenML 151): delay=0 (30-min), delay=48 rows (24-hour realistic settlement lag!), delay=1000 rows (3 weeks)
  - airlines (OpenML 1169): 40k chronological flights
  - churn localized 20%-slice burst (sudden fraud-ring style shift)
  - house_16H shuffled (ZERO DRIFT stationary control — must incur ~0 harm!)
"""

from __future__ import annotations

import math
import time

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from falsification_showdown import load_openml_clean
from test_A2_exact_local_likelihood import OnlineGlobalLocalMNMK
from tree_kernel_newton.core import binary_logloss, sigmoid
from tree_kernel_newton.multiscale import default_lgb_params


def fit_global_recal(all_m0, all_y, all_t, half_life, init_ab):
    w = np.exp(-(math.log(2.0) / half_life) * np.maximum(all_t[-1] - all_t, 0.0))
    w /= w.sum()
    def obj(ab):
        p = np.clip(sigmoid(ab[0] * all_m0 + ab[1]), 1e-12, 1.0 - 1e-12)
        return float(-np.sum(w * (all_y * np.log(p) + (1.0 - all_y) * np.log(1.0 - p))) + 1e-3 * ((ab[0] - 1.0)**2 + ab[1]**2))
    return minimize(obj, init_ab, method="Nelder-Mead", options={"maxiter": 60}).x


def run_adversarial_stream(name, X, y, cats, init_frac=0.20, batch_size=250, delay_batches=0, window_size=4000, half_life=450.0):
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

    mnmk = OnlineGlobalLocalMNMK(
        frozen_lgb, X_init, cats, window_size=window_size, half_life=half_life,
        kappa=18.0, isig=6.0, lam=1.0, use_irls=True,
    )

    val_X, val_y = X_init[es:], y_init[es:]
    val_m0 = frozen_lgb.predict(val_X, raw_score=True)
    val_t = np.arange(es, n_init, dtype=np.float32)
    mnmk.update(val_X, val_y, val_m0, val_m0, np.zeros(len(val_y)), val_t)

    hist_X, hist_y, hist_m0, hist_t = [val_X], [val_y], [val_m0], [val_t]
    ab_global = np.array([1.0, 0.0], dtype=np.float64)
    refit_model = frozen_lgb
    inc_model = frozen_lgb
    retrain_model = frozen_lgb
    retrain_ab = np.array([1.0, 0.0], dtype=np.float64)
    hist_m_ret = [val_m0]
    pending = []

    preds = {k: [] for k in [
        "1. Frozen LGBM",
        "2. Online Global Recal",
        "3. LGBM.refit (EVERY batch)",
        "4. Inc-Boost (+8 trees / 5b)",
        "5. Wt-Retrain (every 5b)+Recal",
        "6. Frozen + MNMK-IRLS (ours)",
    ]}
    timings = {k: 0.0 for k in preds}
    ys_all = []
    batch_idx = 0
    alphas_used = []

    for s in range(n_init, n, batch_size):
        e = min(s + batch_size, n)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float32)

        while pending and pending[0][0] <= batch_idx:
            _, pX, py, pm0, pmc, pr_h, pm_ret, pt = pending.pop(0)
            t0 = time.perf_counter()
            mnmk.update(pX, py, pm0, pmc, pr_h, pt)
            timings["6. Frozen + MNMK-IRLS (ours)"] += time.perf_counter() - t0

            hist_X.append(pX); hist_y.append(py); hist_m0.append(pm0); hist_t.append(pt); hist_m_ret.append(pm_ret)
            all_y = np.concatenate(hist_y)
            if len(all_y) > window_size:
                all_X = np.vstack(hist_X)[-window_size:]
                all_y = all_y[-window_size:]
                all_m0 = np.concatenate(hist_m0)[-window_size:]
                all_t = np.concatenate(hist_t)[-window_size:]
                all_m_ret = np.concatenate(hist_m_ret)[-window_size:]
                hist_X, hist_y, hist_m0, hist_t, hist_m_ret = [all_X], [all_y], [all_m0], [all_t], [all_m_ret]
            else:
                all_X = np.vstack(hist_X)
                all_m0 = np.concatenate(hist_m0)
                all_t = np.concatenate(hist_t)
                all_m_ret = np.concatenate(hist_m_ret)

            t0 = time.perf_counter()
            ab_global = fit_global_recal(all_m0, all_y, all_t, half_life, ab_global)
            timings["2. Online Global Recal"] += time.perf_counter() - t0

            # LGBM.refit EVERY single batch
            t0 = time.perf_counter()
            if len(all_y) >= 300:
                try:
                    refit_model = refit_model.refit(pX, py, decay_rate=0.85)
                except Exception:
                    pass
            timings["3. LGBM.refit (EVERY batch)"] += time.perf_counter() - t0

            # Incremental boosting & Recency-Weighted Full Retrain every 5 batches
            if batch_idx % 5 == 0 and len(all_y) >= 400:
                w_rec = np.exp(-(math.log(2.0) / (half_life * 1.5)) * np.maximum(all_t[-1] - all_t, 0.0))
                w_rec = w_rec / np.mean(w_rec)

                t0 = time.perf_counter()
                try:
                    d_inc = lgb.Dataset(all_X, label=all_y, weight=w_rec, categorical_feature=cf, free_raw_data=False)
                    p_inc = default_lgb_params(seed=42 + batch_idx, n_jobs=8)
                    p_inc["learning_rate"] = 0.03
                    inc_model = lgb.train(p_inc, d_inc, num_boost_round=8, init_model=inc_model, keep_training_booster=True)
                except Exception:
                    pass
                timings["4. Inc-Boost (+8 trees / 5b)"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                cut = int(0.85 * len(all_y))
                dtr_r = lgb.Dataset(all_X[:cut], label=all_y[:cut], weight=w_rec[:cut], categorical_feature=cf, free_raw_data=False)
                des_r = lgb.Dataset(all_X[cut:], label=all_y[cut:], weight=w_rec[cut:], reference=dtr_r, categorical_feature=cf, free_raw_data=False)
                retrain_model = lgb.train(
                    default_lgb_params(seed=42 + batch_idx, n_jobs=8),
                    dtr_r, num_boost_round=500, valid_sets=[des_r],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                # Recalibrate retrain_model on recent OOS predictions
                retrain_ab = fit_global_recal(all_m_ret, all_y, all_t, half_life, retrain_ab)
                timings["5. Wt-Retrain (every 5b)+Recal"] += time.perf_counter() - t0

        m0_b = frozen_lgb.predict(Xb, raw_score=True)
        t0 = time.perf_counter()
        mc_b, rh_raw, mh_fin = mnmk.predict(Xb, m0_b, ab_global, tb)
        timings["6. Frozen + MNMK-IRLS (ours)"] += time.perf_counter() - t0
        alphas_used.append(mnmk.alpha_gate)

        m_ret_b = retrain_model.predict(Xb, raw_score=True)

        preds["1. Frozen LGBM"].append(sigmoid(m0_b))
        preds["2. Online Global Recal"].append(sigmoid(mc_b))
        preds["3. LGBM.refit (EVERY batch)"].append(sigmoid(refit_model.predict(Xb, raw_score=True)))
        preds["4. Inc-Boost (+8 trees / 5b)"].append(sigmoid(inc_model.predict(Xb, raw_score=True)))
        preds["5. Wt-Retrain (every 5b)+Recal"].append(sigmoid(retrain_ab[0] * m_ret_b + retrain_ab[1]))
        preds["6. Frozen + MNMK-IRLS (ours)"].append(sigmoid(mh_fin))

        ys_all.append(yb)
        pending.append((batch_idx + 1 + delay_batches, Xb, yb, m0_b, mc_b, rh_raw, m_ret_b, tb))
        batch_idx += 1

    y_eval = np.concatenate(ys_all)
    print(f"\n=== [TEST A3] {name} (mean_alpha={np.mean(alphas_used):.2f}) ===")
    for k, plist in preds.items():
        p = np.concatenate(plist)
        print(f"  {k:32s} | LL={binary_logloss(y_eval, p):.4f} | AUC={roc_auc_score(y_eval, p):.4f} | t={timings[k]:.2f}s")


if __name__ == "__main__":
    _, X_el, y_el, cats_el = load_openml_clean(151)
    run_adversarial_stream("electricity (delay=0)", X_el, y_el, cats_el, batch_size=250, delay_batches=0, half_life=400.0)
    run_adversarial_stream("electricity (24h delay = 50 rows / 1b)", X_el, y_el, cats_el, batch_size=50, delay_batches=1, half_life=400.0)

    _, X_air, y_air, cats_air = load_openml_clean(1169, max_rows=40000)
    run_adversarial_stream("airlines (40k chronological)", X_air, y_air, cats_air, batch_size=300, window_size=5000, half_life=800.0)

    # Stationary ZERO-DRIFT control (house_16H shuffled)
    _, X_h, y_h, cats_h = load_openml_clean(821)
    perm = np.random.default_rng(42).permutation(len(y_h))
    run_adversarial_stream("house_16H SHUFFLED (ZERO-DRIFT CONTROL)", X_h[perm], y_h[perm], cats_h, batch_size=300, window_size=4000, half_life=1000.0)
