"""Reviewer's check of the README's "with and without retraining" comparison.

The repo compares  LightGBM retrained every 10 batches  vs  the adapter on that same model.
The adapter arm also receives labels after every batch; the LightGBM arm uses none between
retrains. This adds the missing middle arm: the same retrained LightGBM plus a two-parameter
online Platt recalibration refreshed after every batch (the adapter's own `global_med`
expert, i.e. exactly the recalibration the adapter has access to).

Protocol copied from benchmarks/streaming/run_retrain_matrix.py (init 25%, batch 250,
window 5000, retrain on all labels every 10 batches, rebase with kept weights).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from baseline_check import fit_lgb_binary, load, logloss  # noqa: E402
from residual_memory_adapter import ResidualMemoryAdapter  # noqa: E402

RETRAIN_EVERY = 10


def make_rma(model, X, y, lo, es, start, cats, window):
    ref = X[max(lo, start - 10000):start]
    rma = ResidualMemoryAdapter(model, ref, task="binary", cat_features=cats, window_size=window, seed=42)
    a = max(es, start - window)
    rma.update(X[a:start], y[a:start], t=np.arange(a, start, dtype=float), update_meta=False)
    return rma


def run(name, init_frac=0.25, batch=250, window=5000):
    X, y, cats = load(name)
    n_init = int(len(y) * init_frac)
    base, es = fit_lgb_binary(X[:n_init], y[:n_init], cats)
    models = {"frozen": base, "all": base}
    rmas = {k: make_rma(base, X, y, 0, es, n_init, cats, window) for k in models}
    gi = [e.name for e in rmas["all"].experts].index("global_med")
    P = {f"{a}_{f}": [] for f in models for a in ("lgbm", "lgbm_recal", "rma")}
    for b, start in enumerate(range(n_init, len(y), batch)):
        end = min(start + batch, len(y))
        xb, yb, tb = X[start:end], y[start:end], np.arange(start, end, dtype=float)
        if b > 0 and b % RETRAIN_EVERY == 0:
            m, es_rel = fit_lgb_binary(X[:start], y[:start], cats)
            models["all"] = m
            a = max(es_rel, start - window)
            rmas["all"].rebase(m, X[max(0, start - 10000):start], X_mem=X[a:start], y_mem=y[a:start],
                               t_mem=np.arange(a, start, dtype=float), keep_weights=True)
        for f in models:
            p_rma, diag = rmas[f].predict_with_diagnostics(xb, t=tb)
            P[f"lgbm_{f}"].append(diag["base_pred"])
            P[f"lgbm_recal_{f}"].append(diag["expert_preds"][gi])
            P[f"rma_{f}"].append(p_rma)
            rmas[f].update(xb, yb, t=tb, expert_preds=diag["expert_preds"])
    ye = y[n_init:]
    return {"dataset": name, **{k: round(logloss(ye, np.concatenate(v)), 4) for k, v in P.items()}}


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    results = json.loads(out_path.read_text()) if out_path.exists() else []
    done = {r["dataset"] for r in results}
    for name in sys.argv[2:]:
        if name in done:
            continue
        t0 = time.time()
        try:
            r = run(name)
        except Exception as ex:
            print(f"FAILED {name}: {type(ex).__name__}: {ex}", flush=True)
            continue
        r["seconds"] = round(time.time() - t0, 1)
        results.append(r)
        out_path.write_text(json.dumps(results, indent=2))
        print(json.dumps(r), flush=True)
