"""How far is RMA from what is achievable on each stream, and where is the gap?

For every stream, prequential over batches (predict the batch, then reveal labels):
  frozen          the frozen LightGBM
  rma             default ResidualMemoryAdapter
  best_expert     the single RMA expert with the lowest total loss (hindsight)
  batch_oracle    the best RMA expert chosen separately for each batch (hindsight)
  refit_all       LightGBM refit on every label seen so far, every 5 batches (causal)
  resid_boost     frozen model + trees boosted on the last `window` labels from the
                  frozen margin (init_score), refit every 5 batches (causal)
  ceiling         like resid_boost but also trained on labels from the *current* 2000-row
                  block, except the test chunk and one batch on each side. Not causal:
                  an upper reference for a model that knows the current regime.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from threadpoolctl import threadpool_limits

from residual_memory_adapter import ResidualMemoryAdapter

REFIT_EVERY = 5
BLOCK = 2000


def logloss_rows(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boost(X, y, init, task, cats, seed, rounds=300):
    params = dict(objective="binary" if task == "binary" else "regression", learning_rate=0.05,
                  num_leaves=15, min_data_in_leaf=20, feature_fraction=0.85, bagging_fraction=0.85,
                  bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=seed, num_threads=1)
    n = len(y)
    es = int(0.85 * n)
    cf = cats if cats else "auto"
    dtr = lgb.Dataset(X[:es], label=y[:es], init_score=None if init is None else init[:es], categorical_feature=cf)
    dva = lgb.Dataset(X[es:], label=y[es:], init_score=None if init is None else init[es:], reference=dtr, categorical_feature=cf)
    return lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(25, verbose=False)])


def run(name, task, seed=42, init_frac=None, window=None, k=None):
    sys.path.insert(0, str(Path(__file__).parent))
    if task == "regression":
        from run_regression_drift_suite import fit_lgb_reg, load_regression_dataset
        X, y, cats, meta = load_regression_dataset(name)
        n_init, batch, window = int(len(y) * (init_frac or 0.25)), int(meta["batch_size"]), window or 4000
        base, es, _ = fit_lgb_reg(X[:n_init], y[:n_init], cats, seed=seed, n_jobs=1)
        margin = lambda Xq: base.predict(Xq)
        out = lambda m: m
        loss = lambda yy, pp: (yy - pp) ** 2
    else:
        from run_streaming_benchmark import fit_lgb_binary, load_binary_stream
        X, y, cats, meta = load_binary_stream(name)
        n_init, batch, window = int(len(y) * (init_frac or 0.20)), 250, window or 5000
        base, es = fit_lgb_binary(X[:n_init], y[:n_init], cats, seed=seed)
        margin = lambda Xq: base.predict(Xq, raw_score=True)
        out = lambda m: 1 / (1 + np.exp(-m))
        loss = logloss_rows

    m0_all = margin(X)
    kw = dict(k_tree=k, k_cont=k, k_iso=k) if k else {}
    rma = ResidualMemoryAdapter(base, X[:n_init], task=task, cat_features=cats, window_size=window, seed=seed, **kw)
    rma.update(X[es:n_init], y[es:n_init], t=np.arange(es, n_init, dtype=float), update_meta=False)
    names = [e.name for e in rma.experts]

    rows = {k: [] for k in ("frozen", "rma", "refit_all", "resid_boost")}
    expert_rows, batch_ids = [], []
    refit_model = resid_model = None
    t0 = time.time()
    for b, start in enumerate(range(n_init, len(y), batch)):
        end = min(start + batch, len(y))
        xb, yb, tb = X[start:end], y[start:end], np.arange(start, end, dtype=float)
        if b % REFIT_EVERY == 0:
            refit_model = boost(X[:start], y[:start], None, task, cats, seed, rounds=600)
            lo = max(0, start - window)
            resid_model = boost(X[lo:start], y[lo:start], m0_all[lo:start], task, cats, seed)
        p, diag = rma.predict_with_diagnostics(xb, t=tb)
        rows["frozen"].append(loss(yb, out(m0_all[start:end])))
        rows["rma"].append(loss(yb, p))
        rows["refit_all"].append(loss(yb, out(refit_model.predict(xb, raw_score=True))))
        rows["resid_boost"].append(loss(yb, out(m0_all[start:end] + resid_model.predict(xb, raw_score=True))))
        expert_rows.append(np.stack([loss(yb, ep) for ep in diag["expert_preds"]]))
        batch_ids.append(np.full(end - start, b))
        rma.update(xb, yb, t=tb, expert_preds=diag["expert_preds"])

    # Non-causal ceiling: within each 2000-row block, 5 contiguous test chunks. Train on the
    # preceding window plus the rest of the block, minus a gap of one batch on each side of
    # the test chunk, boosted from the frozen margin. It knows the current regime but cannot
    # copy labels of the immediately adjacent rows, which the batch protocol never reveals.
    ceiling = np.empty(len(y) - n_init)
    rng = np.random.default_rng(seed)
    for bstart in range(n_init, len(y), BLOCK):
        bend = min(bstart + BLOCK, len(y))
        lo = max(0, bstart - window)
        edges = np.linspace(bstart, bend, 6).astype(int)
        for a, z in zip(edges[:-1], edges[1:]):
            te = np.arange(a, z)
            tr = np.concatenate([np.arange(lo, max(lo, a - batch)), np.arange(min(bend, z + batch), bend)])
            tr = tr[tr < bend]
            order = rng.permutation(len(tr))
            mdl = boost(X[tr][order], y[tr][order], m0_all[tr][order], task, cats, seed)
            ceiling[te - n_init] = loss(y[te], out(m0_all[te] + mdl.predict(X[te], raw_score=True)))

    L = {k: np.concatenate(v) for k, v in rows.items()}
    E = np.concatenate(expert_rows, axis=1)  # experts x rows
    bid = np.concatenate(batch_ids)
    per_batch = np.stack([np.bincount(bid, weights=e) for e in E])  # experts x batches
    L["best_expert"] = E[np.argmin(E.sum(axis=1))]
    L["ceiling"] = ceiling
    agg = (lambda v: float(np.sqrt(v.mean()))) if task == "regression" else (lambda v: float(v.mean()))
    res = {k: agg(v) for k, v in L.items()}
    n_eval = len(bid)
    batch_oracle_total = per_batch.min(axis=0).sum()
    res["batch_oracle"] = float(np.sqrt(batch_oracle_total / n_eval)) if task == "regression" else float(batch_oracle_total / n_eval)
    # Causal switching: for each batch, use the expert with the lowest loss over the previous k batches.
    nb = per_batch.shape[1]
    rma_batch = np.bincount(bid, weights=L["rma"])
    for k in (1, 3, 10):
        total = 0.0
        for b in range(nb):
            if b == 0:
                total += rma_batch[0]
            else:
                total += per_batch[np.argmin(per_batch[:, max(0, b - k):b].sum(axis=1)), b]
        res[f"follow_last_{k}"] = float(np.sqrt(total / n_eval)) if task == "regression" else float(total / n_eval)
    # Causal two-way choice between RMA and each challenger: per batch, take whichever had the
    # lower discounted loss on earlier batches (half-life 10 batches). Cost of a wrong pick
    # is paid in full, so this is a conservative estimate of adding the challenger as an expert.
    disc = 0.5 ** (1 / 10)
    for ch in ("refit_all", "resid_boost"):
        ch_batch = np.bincount(bid, weights=L[ch])
        score_r = score_c = 0.0
        total = 0.0
        for b in range(nb):
            total += rma_batch[b] if score_r <= score_c else ch_batch[b]
            score_r = disc * score_r + rma_batch[b]
            score_c = disc * score_c + ch_batch[b]
        res[f"rma_or_{ch}"] = float(np.sqrt(total / n_eval)) if task == "regression" else float(total / n_eval)
    res["per_batch_expert_loss"] = per_batch.round(6).tolist()
    res["per_batch_rma_loss"] = rma_batch.round(6).tolist()
    res["expert_names"] = names
    res["best_expert_name"] = names[int(np.argmin(E.sum(axis=1)))]
    res.update(dataset=name, task=task, seed=seed, init_frac=n_init / len(y), window=window, k=k, metric="RMSE" if task == "regression" else "LogLoss",
               n_eval=n_eval, seconds=round(time.time() - t0, 1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("streams", nargs="+", help="name:task, e.g. bike_sharing_demand:regression electricity:binary")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-frac", type=float)
    ap.add_argument("--window", type=int)
    ap.add_argument("--k", type=int, help="neighbors per retrieval (k_tree, k_cont, k_iso)")
    args = ap.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {r["dataset"] for r in results}
    with threadpool_limits(limits=1):
        for spec in args.streams:
            name, task = spec.split(":")
            if name in done:
                continue
            r = run(name, task, seed=args.seed, init_frac=args.init_frac, window=args.window, k=args.k)
            results.append(r)
            print(json.dumps(r), flush=True)
            args.out.write_text(json.dumps(results, indent=2) + "\n")
