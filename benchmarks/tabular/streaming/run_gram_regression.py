"""Paired prequential comparison of Gram and Hedge regression mixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from residual_memory_adapter import ResidualMemoryAdapter
from run_regression_drift_suite import fit_lgb_reg, load_regression_dataset


DEVELOPMENT = ("bike_sharing_demand", "uk_air_quality_pm10")
HOLDOUT = ("king_county_house_sales", "toulouse_bikes_live", "nyc_yellow_taxis",
           "online_news_popularity", "elevators_stationary")


def compare(name, seed):
    X, y, cats, meta = load_regression_dataset(name)
    n_init = len(y) // 4
    batch = meta["batch_size"]
    model, es, _ = fit_lgb_reg(X[:n_init], y[:n_init], cats, seed=seed, n_jobs=1)
    adapters = [
        ResidualMemoryAdapter(model, X[:n_init], task="regression", cat_features=cats,
                              window_size=4000, regression_mixture=mode, seed=seed)
        for mode in ("hedge", "gram")
    ]
    # Third arm isolates the effect of extending the memory of the existing selector.
    adapters.append(ResidualMemoryAdapter(model, X[:n_init], task="regression", cat_features=cats,
                                          window_size=4000, seed=seed, meta_forgetting=0.5**(1/1000)))
    for adapter in adapters:
        adapter.update(X[es:n_init], y[es:n_init], t=np.arange(es, n_init), update_meta=False)
    pairs = []
    for start in range(n_init, len(y), batch):
        end = min(start + batch, len(y))
        xb, yb, times = X[start:end], y[start:end], np.arange(start, end)
        forecasts = [a.predict_with_diagnostics(xb, t=times) for a in adapters]
        for _, diag in forecasts[1:]:
            np.testing.assert_array_equal(forecasts[0][1]["expert_preds"], diag["expert_preds"])
        pairs.append([((pred - yb)**2).sum() for pred, _ in forecasts])
        for adapter, (_, diagnostics) in zip(adapters, forecasts):
            adapter.update(xb, yb, t=times, expert_preds=diagnostics["expert_preds"])
    sse = np.array(pairs)
    baseline, gram, matched = np.sqrt(sse.sum(axis=0) / (len(y) - n_init))
    # Paired circular block bootstrap over adjacent forecast batches, fixed seed.
    rng = np.random.default_rng(42)
    block = 5
    starts = rng.integers(len(sse), size=(4000, (len(sse)+block-1)//block))
    ids = ((starts[:, :, None] + np.arange(block)) % len(sse)).reshape(4000, -1)[:, :len(sse)]
    draws = sse[ids].sum(axis=1)
    intervals = np.percentile(100*(1-np.sqrt(draws[:, 1]/draws[:, 0])), [2.5, 97.5])
    return dict(dataset=name, seed=seed, n_test=len(y)-n_init, batches=len(sse), batch_size=batch,
                hedge_rmse=baseline, gram_rmse=gram, matched_memory_hedge_rmse=matched, improvement_pct=100*(1-gram/baseline),
                interval_pct=intervals.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DEVELOPMENT+HOLDOUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = []
    with threadpool_limits(limits=1):
        for name in args.datasets:
            result = compare(name, args.seed)
            results.append(result)
            print(json.dumps(result), flush=True)
            if args.out:
                args.out.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
