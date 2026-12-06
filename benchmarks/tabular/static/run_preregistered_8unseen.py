"""Reproducible Pre-Registered 8-Unseen OpenML-CC18 / Grinsztajn Benchmark.

Evaluates `StaticResidualAdapter` (on LightGBM and CatBoost) and `TKRClassifier` against strictly
matched baselines (identical 5-fold stratified outer CV, identical K=4 inner folds, 100% X_tr access):
  - Dummy (Train Prior)
  - 4x LightGBM (matched base)
  - 4x LightGBM + TempCal (1D OOF Platt scaling)
  - 4x LightGBM + OptBlend(PLR) (1-weight constrained blend)
  - 4x LightGBM + LogStack(PLR) (unconstrained OOF affine logistic stack [m0, plr, 1])
  - 4x LightGBM + TKN (Hybrid, TreeOnly isig=0, kNNOnly kap=0)
  - TKR-GBDT (Multi-Scale LightGBM + TKN + PLR-SwiGLU)
  - 4x CatBoost (native cat) & 4x CatBoost + TKN

All wall-clock timings are measured end-to-end per model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.datasets import fetch_openml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier

from residual_memory_adapter import TKRClassifier, StaticResidualAdapter, binary_logloss, sigmoid
from residual_memory_adapter.multiscale import fit_convex_fusion


UNSEEN_SUITE = [
    ("house_16H", 821),
    ("elevators", 846),
    ("ailerons", 734),
    ("cpu_act", 761),
    ("kin8nm", 807),
    ("sylvine", 41146),
    ("mozilla4", 1046),
    ("churn", 40701),
]


def load_openml_clean(data_id: int):
    ds = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")
    X_df = ds.data.copy()
    y_raw = ds.target
    cat_cols = []
    for i, col in enumerate(X_df.columns):
        if not pd.api.types.is_numeric_dtype(X_df[col]):
            cat_cols.append(i)
            X_df[col] = pd.Categorical(X_df[col]).codes.astype(np.int32)
    X = X_df.to_numpy(dtype=np.float32)
    vals = pd.Series(y_raw).value_counts()
    minority = vals.index[-1]
    y = (y_raw.astype(str) == str(minority)).astype(np.float64).to_numpy()
    return ds.details.get("name", str(data_id)), X, y, cat_cols


def run_dataset(label: str, data_id: int, n_jobs: int = -1):
    name, X, y, cats = load_openml_clean(data_id)
    n, p = X.shape
    uniq = len(np.unique(np.nan_to_num(X, nan=-9999.0), axis=0))
    dup_pct = 100.0 * (n - uniq) / n

    models = [
        "Dummy",
        "4x LGBM (base)",
        "4x LGBM + TempCal",
        "4x LGBM + OptBlend(PLR)",
        "4x LGBM + LogStack(PLR)",
        "4x LGBM + TKN (ours)",
        "4x LGBM + TKN-TreeOnly",
        "4x LGBM + TKN-kNNOnly",
        "TKR-GBDT (ours)",
        "4x CatBoost",
        "4x CatBoost + TKN (ours)",
    ]
    lls = {m: [] for m in models}
    rocs = {m: [] for m in models}
    prs = {m: [] for m in models}
    walls = {m: [] for m in models}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fi, (tr, te) in enumerate(skf.split(X, y)):
        X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
        seed = 42 + fi * 100

        t0 = time.perf_counter()
        tkr = TKRClassifier(n_folds=4, use_tkn=True, use_global_plr=True, n_jobs=n_jobs, random_state=seed).fit(
            X_tr, y_tr, cat_features=cats
        )
        p_tkr = tkr.predict_proba(X_te)[:, 1]
        w_tkr = time.perf_counter() - t0

        m0_te = np.mean([bm.predict(X_te, raw_score=True) for bm in tkr.base_models_], axis=0)
        p_lgb = sigmoid(m0_te)

        # TempCal
        res_cal = minimize(lambda ab: binary_logloss(y_tr, sigmoid(ab[0] * tkr.oof_m0_ + ab[1])), [1.0, 0.0], method="Nelder-Mead")
        p_cal = sigmoid(res_cal.x[0] * m0_te + res_cal.x[1])

        # Matched OOF & test PLR for OptBlend and unconstrained LogStack [m0, plr, 1]
        oof_plr = np.zeros(len(y_tr), dtype=np.float64)
        te_plr_list = []
        for k, (pipe, m1, b0) in enumerate(tkr.plr_bundles_):
            va = tkr.folds_[k]
            oof_plr[va] = b0 + m1.predict(*pipe.transform(X_tr[va]))
            te_plr_list.append(b0 + m1.predict(*pipe.transform(X_te)))
        m_plr_te = np.mean(te_plr_list, axis=0)
        ws = np.linspace(0.0, 1.0, 41)
        bw = ws[int(np.argmin([binary_logloss(y_tr, sigmoid((1.0 - w) * tkr.oof_m0_ + w * oof_plr)) for w in ws]))]
        p_opt = sigmoid((1.0 - bw) * m0_te + bw * m_plr_te)

        th_ls = fit_convex_fusion(tkr.oof_m0_, oof_plr[:, None], y_tr, l2=1e-3)
        p_lstack = sigmoid(th_ls[0] * m0_te + th_ls[1] * m_plr_te + th_ls[2])

        # Pure TKN variants on LightGBM
        t0_tkn = time.perf_counter()
        p_tkn = sigmoid(m0_te + tkr.tkn_.predict_residual(X_te))
        w_tkn = tkr.tkn_.report_["fit_s"] + (time.perf_counter() - t0_tkn)

        tkn_tree = StaticResidualAdapter(kernel_mode="tree_only", seed=seed).fit(X_tr, y_tr, tkr.base_models_, tkr.folds_, tkr.oof_m0_, cats)
        p_tkn_tree = sigmoid(m0_te + tkn_tree.predict_residual(X_te))

        tkn_knn = StaticResidualAdapter(kernel_mode="knn_only", seed=seed).fit(X_tr, y_tr, tkr.base_models_, tkr.folds_, tkr.oof_m0_, cats)
        p_tkn_knn = sigmoid(m0_te + tkn_knn.predict_residual(X_te))

        # Matched 4x CatBoost + CatBoost+TKN
        t0_cb = time.perf_counter()
        X_tr_df, X_te_df = pd.DataFrame(X_tr), pd.DataFrame(X_te)
        for c in cats:
            X_tr_df[c] = X_tr_df[c].astype(int)
            X_te_df[c] = X_te_df[c].astype(int)
        cb_models, cb_oof, cb_te = [], np.zeros(len(y_tr), dtype=np.float64), []
        for k in range(4):
            itr = np.concatenate([tkr.folds_[j] for j in range(4) if j != k])
            va = tkr.folds_[k]
            es = int(0.88 * len(itr))
            pt = np.random.default_rng(seed + 10 + k).permutation(itr)
            cb = CatBoostClassifier(
                iterations=800, learning_rate=0.05, depth=6,
                loss_function="Logloss", random_seed=seed + k,
                thread_count=8 if n_jobs < 0 else n_jobs,
                verbose=False, allow_writing_files=False,
            )
            cb.fit(
                X_tr_df.iloc[pt[:es]], y_tr[pt[:es]], cat_features=cats,
                eval_set=(X_tr_df.iloc[pt[es:]], y_tr[pt[es:]]),
                early_stopping_rounds=40, verbose=False,
            )
            p_va = np.clip(cb.predict_proba(X_tr_df.iloc[va])[:, 1], 1e-6, 1.0 - 1e-6)
            p_t = np.clip(cb.predict_proba(X_te_df)[:, 1], 1e-6, 1.0 - 1e-6)
            cb_oof[va] = np.log(p_va / (1.0 - p_va))
            cb_te.append(np.log(p_t / (1.0 - p_t)))
            cb_models.append(cb)
        w_cb = time.perf_counter() - t0_cb
        m_cb_te = np.mean(cb_te, axis=0)
        p_cb = sigmoid(m_cb_te)

        t0_cbt = time.perf_counter()
        tkn_cb = StaticResidualAdapter(seed=seed).fit(X_tr, y_tr, cb_models, tkr.folds_, cb_oof, cats)
        p_cbtkn = sigmoid(m_cb_te + tkn_cb.predict_residual(X_te))
        w_cbtkn = w_cb + (time.perf_counter() - t0_cbt)

        rows = [
            ("Dummy", np.full(len(y_te), float(y_tr.mean())), 0.0),
            ("4x LGBM (base)", p_lgb, 0.0),
            ("4x LGBM + TempCal", p_cal, 0.0),
            ("4x LGBM + OptBlend(PLR)", p_opt, 0.0),
            ("4x LGBM + LogStack(PLR)", p_lstack, 0.0),
            ("4x LGBM + TKN (ours)", p_tkn, w_tkn),
            ("4x LGBM + TKN-TreeOnly", p_tkn_tree, tkn_tree.report_["fit_s"]),
            ("4x LGBM + TKN-kNNOnly", p_tkn_knn, tkn_knn.report_["fit_s"]),
            ("TKR-GBDT (ours)", p_tkr, w_tkr),
            ("4x CatBoost", p_cb, w_cb),
            ("4x CatBoost + TKN (ours)", p_cbtkn, w_cbtkn),
        ]
        for mn, pr, wt in rows:
            lls[mn].append(binary_logloss(y_te, pr))
            rocs[mn].append(float(roc_auc_score(y_te, pr)))
            prs[mn].append(float(average_precision_score(y_te, pr)))
            walls[mn].append(wt)

    print(f"\n=== {label} [{name}, id={data_id}] (n={n}, p={p}, cats={len(cats)}, exact_dups={dup_pct:.2f}%) ===")
    for m in models:
        print(f"  {m:26s} | LL={np.mean(lls[m]):.4f}±{np.std(lls[m]):.4f} | ROC={np.mean(rocs[m]):.4f} | PR={np.mean(prs[m]):.4f}")
    return {
        "label": label, "id": data_id, "n": n, "p": p, "cats": len(cats), "dup_pct": round(dup_pct, 2),
        "ll_mean": {m: float(np.mean(lls[m])) for m in models},
        "roc_mean": {m: float(np.mean(rocs[m])) for m in models},
        "pr_mean": {m: float(np.mean(prs[m])) for m in models},
    }


def main():
    results = [run_dataset(lbl, did) for lbl, did in UNSEEN_SUITE]
    out_path = Path(__file__).parent / "results_v0_1_reproduced.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved reproduced results to {out_path}")


if __name__ == "__main__":
    main()
