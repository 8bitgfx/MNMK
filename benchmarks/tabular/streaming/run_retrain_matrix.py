"""Apples-to-apples: LightGBM and RMA, each with and without retraining.

Arms (per stream, prequential: predict a batch, then reveal its labels):
  lgbm_frozen      LightGBM trained once on the initial fraction
  rma_frozen       RMA on that frozen model (the published setup)
  lgbm_all         LightGBM retrained every RETRAIN_EVERY batches on all labels so far
  rma_all          RMA re-anchored on exactly that model after each retrain
  lgbm_recent      LightGBM retrained on the most recent `window` labels
  rma_recent       RMA re-anchored on exactly that model

Choices fixed before running:
  - every LightGBM uses the suite's own fit function (fit_lgb_reg / fit_lgb_binary)
  - retrain cadence 10 batches, the suite's setting
  - after a retrain, RMA is moved onto the new model with ResidualMemoryAdapter.rebase():
    memory is refilled only from the fit function's early-stopping tail, which the new
    model did not train on, and learned expert weights are kept (--reset-weights restores
    the suite's older restart-from-prior behaviour)
  - after each swap, disabling the RMA arm must reproduce its LightGBM arm exactly
Per-batch loss sums are stored so intervals and auto-pick policies can be computed offline.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent))
from residual_memory_adapter import ResidualMemoryAdapter  # noqa: E402

RETRAIN_EVERY = 10
ARMS = ("lgbm_frozen", "rma_frozen", "lgbm_all", "rma_all", "lgbm_recent", "rma_recent")


def setup(name, task, seed):
    if task == "regression":
        from run_regression_drift_suite import fit_lgb_reg, load_regression_dataset
        X, y, cats, meta = load_regression_dataset(name)
        fit = lambda Xf, yf: fit_lgb_reg(Xf, yf, cats, seed=seed, n_jobs=4)[:2]
        return X, y, cats, int(meta["batch_size"]), 4000, fit, (lambda m, Xq: m.predict(Xq)), (lambda yy, pp: (yy - pp) ** 2)
    from run_streaming_benchmark import fit_lgb_binary, load_binary_stream
    X, y, cats, meta = load_binary_stream(name)
    fit = lambda Xf, yf: fit_lgb_binary(Xf, yf, cats, seed=seed)
    pred = lambda m, Xq: 1 / (1 + np.exp(-m.predict(Xq, raw_score=True)))
    ll = lambda yy, pp: -(yy * np.log(np.clip(pp, 1e-7, 1 - 1e-7)) + (1 - yy) * np.log(np.clip(1 - pp, 1e-7, 1)))
    return X, y, cats, (150 if name == "churn_burst" else 250), 5000, fit, pred, ll


def make_rma(model, X, y, lo, es, start, task, cats, window, seed):
    """RMA on `model`, memory warmed on rows [es, start) that `model` did not train on."""
    ref = X[max(lo, start - 10000):start]
    rma = ResidualMemoryAdapter(model, ref, task=task, cat_features=cats, window_size=window, seed=seed)
    a = max(es, start - window)
    rma.update(X[a:start], y[a:start], t=np.arange(a, start, dtype=float), update_meta=False)
    return rma


def run(name, task, seed, init_frac, reset_weights=False):
    X, y, cats, batch, window, fit, pred, loss = setup(name, task, seed)
    n_init = int(len(y) * init_frac)
    base, es = fit(X[:n_init], y[:n_init])
    models = {"frozen": base, "all": base, "recent": base}
    rmas = {k: make_rma(base, X, y, 0, es, n_init, task, cats, window, seed) for k in models}
    sums = {a: [] for a in ARMS}
    checks = 0
    t0 = time.time()
    for b, start in enumerate(range(n_init, len(y), batch)):
        end = min(start + batch, len(y))
        xb, yb, tb = X[start:end], y[start:end], np.arange(start, end, dtype=float)
        if b > 0 and b % RETRAIN_EVERY == 0:
            for flavour, lo in (("all", 0), ("recent", max(0, start - window))):
                m, es_rel = fit(X[lo:start], y[lo:start])
                models[flavour] = m
                a = max(lo + es_rel, start - window)  # held-out tail: the new model did not train on it
                rmas[flavour].rebase(m, X[max(lo, start - 10000):start], X_mem=X[a:start], y_mem=y[a:start],
                                     t_mem=np.arange(a, start, dtype=float), keep_weights=not reset_weights)
                rmas[flavour].disable()
                r = rmas[flavour]
                off = r.predict_proba(xb, t=tb)[:, 1] if task == "binary" else r.predict(xb, t=tb)
                assert np.allclose(off, pred(m, xb), atol=1e-9), "RMA arm is not paired"
                rmas[flavour].enable()
                checks += 1
        for flavour in ("frozen", "all", "recent"):
            p_lgbm = pred(models[flavour], xb)
            p_rma, diag = rmas[flavour].predict_with_diagnostics(xb, t=tb)
            sums[f"lgbm_{flavour}"].append(float(loss(yb, p_lgbm).sum()))
            sums[f"rma_{flavour}"].append(float(loss(yb, p_rma).sum()))
            rmas[flavour].update(xb, yb, t=tb, expert_preds=diag["expert_preds"])
    n_eval = len(y) - n_init
    agg = (lambda s: float(np.sqrt(s / n_eval))) if task == "regression" else (lambda s: float(s / n_eval))
    return dict(dataset=name, task=task, seed=seed, init_frac=init_frac, reset_weights=reset_weights, n_eval=n_eval, batch=batch,
                metric="RMSE" if task == "regression" else "LogLoss", pairing_checks=checks,
                seconds=round(time.time() - t0, 1), **{a: agg(sum(v)) for a, v in sums.items()},
                per_batch={a: np.round(v, 6).tolist() for a, v in sums.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("streams", nargs="+")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-frac", type=float, default=0.25)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reset-weights", action="store_true", help="old behaviour: restart expert weights at each retrain")
    args = ap.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {r["dataset"] for r in results}
    with threadpool_limits(limits=1):
        for spec in args.streams:
            name, task = spec.split(":")
            if name in done:
                continue
            r = run(name, task, args.seed, args.init_frac, reset_weights=args.reset_weights)
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "per_batch"}), flush=True)
            args.out.write_text(json.dumps(results) + "\n")
