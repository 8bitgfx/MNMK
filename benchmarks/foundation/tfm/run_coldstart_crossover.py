"""Cold-Start Crossover Experiment: TabPFN-v2 + U-RMA vs LGBM + Leaf-RMA across n_init in {200, 500, 2000}.

Tests Socrates' Round 3 hypothesis:
  In realistic low-data cold-start deployments (n_init = 200..500 rows), LightGBM overfits
  or under-splits while TabPFN-v2's in-context tabular prior excels — does wrapping frozen
  TabPFN-v2 with U-RMA beat BOTH Frozen/Sliding TabPFN-v2 AND LGBM + Leaf-RMA outright?

Evaluates strictly prequentially on 4 diverse real datasets (2 binary, 2 regression):
  - electricity (binary, NSW power market drift)
  - bank_marketing (binary, macro crisis drift)
  - bike_sharing_demand (regression, hourly demand growth drift)
  - us_equities_vol_panel (regression, real 16-stock 5d volatility with strict 5d lag=80)
"""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

from residual_memory_adapter import (
    RepresentationAdapter,
    ResidualMemoryAdapter,
    binary_logloss,
    sigmoid,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "tabular" / "finance"))
from run_tfm_killtest import load_dataset  # noqa: E402
from tfm_models import (  # noqa: E402
    SupervisedWeightedRawScaler,
    fit_lgb_binary,
    fit_lgb_regression,
    proba_to_margin,
    qlike_from_log_vol,
)

OUT_DIR = Path(__file__).resolve().parent
OUT_PATH = OUT_DIR / "results_coldstart_crossover.json"


def _make_tabpfn(task: str, fit_mode: str, seed: int = 42):
    cls = TabPFNClassifier if task == "binary" else TabPFNRegressor
    return cls.create_default_for_version(
        ModelVersion.V2, device="cuda", fit_mode=fit_mode, random_state=seed
    )


def _pred_tab(model, X: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    if task == "binary":
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        return p, proba_to_margin(p)
    v = np.asarray(model.predict(X), dtype=np.float64).ravel()
    return v, v


def run_case(name: str, n_init: int, n_stream: int = 6000) -> dict[str, Any]:
    X, y, cats, meta = load_dataset(name)
    task = meta["task"]
    lag = int(meta["settlement_lag_rows"])
    bs = int(meta["batch_size"])
    is_log_vol = name == "us_equities_vol_panel"

    # Keep the stream evaluation slice IDENTICAL across n_init in {200, 500, 2000}!
    # Anchor stream start at s0 = 2500 + lag so EVERY n_init is evaluated on the EXACT same future stream!
    s0 = 2500 + lag
    s_end = min(len(y), s0 + n_stream)
    train_end = s0 - lag
    X_pool, y_pool = X[train_end - n_init : train_end], y[train_end - n_init : train_end]

    es = int(0.80 * len(y_pool))
    X_tr, y_tr = X_pool[:es], y_pool[:es]
    val_X, val_y = X_pool[es:], y_pool[es:]
    val_t = np.arange(train_end - len(val_y), train_end, dtype=np.float64)

    # Fit Frozen TabPFN-v2
    tab = _make_tabpfn(task, fit_mode="fit_with_cache", seed=42)
    tab.fit(X_tr, y_tr.astype(int) if task == "binary" else y_tr)

    # Fit Frozen LightGBM on exact same X_tr, val_X
    if task == "binary":
        lgbm = fit_lgb_binary(X_tr, y_tr, val_X, val_y, cats, seed=42)
    else:
        lgbm = fit_lgb_regression(X_tr, y_tr, val_X, val_y, cats, seed=42)

    om_lgb = ResidualMemoryAdapter(lgbm, X_tr, task=task, cat_features=cats, window_size=5000, seed=42)
    om_lgb.update(val_X, val_y, t=val_t, update_meta=False)

    _, val_m0 = _pred_tab(tab, val_X, task)
    rma_raw = RepresentationAdapter(task=task, metric="euclidean", window_size=5000)
    rma_raw.update(val_X, val_m0, val_y, t=val_t, update_meta=False)

    rel_sc = SupervisedWeightedRawScaler(X_tr, y_tr)
    rma_rel = RepresentationAdapter(task=task, metric="euclidean", window_size=5000)
    rma_rel.update(rel_sc.transform(val_X), val_m0, val_y, t=val_t, update_meta=False)

    # Sliding-Window TabPFN-v2 (W=1000) starting from X_pool
    sw = _make_tabpfn(task, fit_mode="fit_preprocessors", seed=42)
    hist_X = X_pool.copy()
    hist_y = (y_pool.astype(int) if task == "binary" else y_pool).copy()
    sw.fit(hist_X[-1000:], hist_y[-1000:])

    keys = [
        "Frozen TabPFN-v2",
        "TabPFN-v2 + U-RMA (Raw/Euclid)",
        "TabPFN-v2 + U-RMA (RelWt-Raw/Euc)",
        "Sliding TabPFN-v2 (W=1000)",
        "Frozen LGBM",
        "LGBM + Leaf-RMA (v0.4)",
    ]
    preds = {k: [] for k in keys}
    ys = []
    pending: deque[tuple[Any, ...]] = deque()

    for s in range(s0, s_end, bs):
        e = min(s + bs, s_end)
        Xb, yb = X[s:e], y[s:e]
        tb = np.arange(s, e, dtype=np.float64)

        settled = False
        while pending and pending[0][0] <= s:
            _, pX, pXr, py, pt, pm0, dr, drel, dl = pending.popleft()
            settled = True
            rma_raw.update(pX, pm0, py, t=pt, expert_preds=dr)
            rma_rel.update(pXr, pm0, py, t=pt, expert_preds=drel)
            om_lgb.update(pX, py, t=pt, expert_preds=dl)
            hist_X = np.vstack([hist_X, pX])[-1000:]
            hist_y = np.concatenate([hist_y, py.astype(int) if task == "binary" else py])[-1000:]
        if settled:
            sw.fit(hist_X, hist_y)

        p_tab, m0_tab = _pred_tab(tab, Xb, task)
        Xb_rel = rel_sc.transform(Xb)
        p_raw, d_raw = rma_raw.predict_with_diagnostics(Xb, m0_tab, t=tb)
        p_rel, d_rel = rma_rel.predict_with_diagnostics(Xb_rel, m0_tab, t=tb)
        p_sw, _ = _pred_tab(sw, Xb, task)
        p_lgb = sigmoid(lgbm.predict(Xb, raw_score=True)) if task == "binary" else lgbm.predict(Xb)
        p_lgb_rma, d_lgb = om_lgb.predict_with_diagnostics(Xb, t=tb)

        preds["Frozen TabPFN-v2"].append(p_tab)
        preds["TabPFN-v2 + U-RMA (Raw/Euclid)"].append(p_raw)
        preds["TabPFN-v2 + U-RMA (RelWt-Raw/Euc)"].append(p_rel)
        preds["Sliding TabPFN-v2 (W=1000)"].append(p_sw)
        preds["Frozen LGBM"].append(p_lgb)
        preds["LGBM + Leaf-RMA (v0.4)"].append(p_lgb_rma)
        ys.append(yb)

        use_c = lag == 0
        pending.append((
            e + lag, Xb, Xb_rel, yb, tb, m0_tab,
            d_raw.get("expert_preds") if use_c else None,
            d_rel.get("expert_preds") if use_c else None,
            d_lgb.get("expert_preds") if use_c else None,
        ))

    y_all = np.concatenate(ys)
    res: dict[str, Any] = {}
    for k in keys:
        p = np.concatenate(preds[k])
        if task == "binary":
            res[k] = {
                "logloss": round(float(binary_logloss(y_all, p)), 5),
                "acc": round(float(np.mean((p >= 0.5) == y_all)), 5),
                "auc": round(float(roc_auc_score(y_all, p)), 5),
            }
        else:
            d_m = {"rmse": round(float(root_mean_squared_error(y_all, p)), 5)}
            if is_log_vol:
                d_m["qlike"] = round(qlike_from_log_vol(y_all, p), 5)
            res[k] = d_m
    return {"task": task, "n_init": n_init, "n_stream": len(y_all), "methods": res}


def main() -> None:
    datasets = ["electricity", "bank_marketing", "bike_sharing_demand", "us_equities_vol_panel"]
    n_inits = [200, 500, 2000]
    out: dict[str, Any] = {}
    t0 = time.perf_counter()
    for name in datasets:
        out[name] = {}
        for ni in n_inits:
            r = run_case(name, ni, n_stream=6000)
            out[name][str(ni)] = r
            mk = "logloss" if r["task"] == "binary" else "rmse"
            m = r["methods"]
            print(
                f"{name:22s} n_init={ni:4d} | FrzTab={m['Frozen TabPFN-v2'][mk]:.4f} | "
                f"Tab+RawRMA={m['TabPFN-v2 + U-RMA (Raw/Euclid)'][mk]:.4f} | "
                f"Tab+RelRMA={m['TabPFN-v2 + U-RMA (RelWt-Raw/Euc)'][mk]:.4f} | "
                f"SW1k={m['Sliding TabPFN-v2 (W=1000)'][mk]:.4f} | "
                f"FrzLGB={m['Frozen LGBM'][mk]:.4f} | LGB+RMA={m['LGBM + Leaf-RMA (v0.4)'][mk]:.4f}",
                flush=True,
            )
            OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Cold-start crossover complete in {time.perf_counter()-t0:.1f}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
