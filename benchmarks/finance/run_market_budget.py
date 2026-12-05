"""Run market-budget-protocol.md using historical prices up to the fixed cutoff."""

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
from urllib.request import urlretrieve

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import real_market_data as data
from residual_memory_adapter import BinaryLossBudget, ResidualMemoryAdapter

UNIVERSE = {
    "crypto": ["BTCUSDT", "ETHUSDT"],
    "ETF": ["SPY", "TLT"],
    "stock": ["AAPL", "JPM"],
    "FX": ["DEXUSEU", "DEXJPUS"],
}
END = "2026-11-20"
HORIZON = 5


def prices(group, symbol, cache):
    if group == "FX":
        file = cache / "fx_spot_snapshot.csv"
        if not file.exists():
            urlretrieve(
                "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSEU,DEXJPUS",
                file,
            )
        frame = pd.read_csv(file, parse_dates=["observation_date"]).set_index(
            "observation_date"
        )
        return frame[symbol].dropna().loc["2007":END]
    if group == "crypto":
        start = "2025-07-24"
        cached = cache / f"binance_{symbol}_1h_12000.pkl"
        if cached.exists():
            series = pd.read_pickle(cached).set_index("timestamp").close.loc[start:END]
            if len(series) == len(pd.date_range(start, END, freq="D")) * 24:
                return series
        first = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        stop = int(
            (pd.Timestamp(END, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000
        )
        rows = []
        while first < stop:
            url = (
                f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}"
                f"&interval=1h&startTime={first}&endTime={stop-1}&limit=1000"
            )
            chunk = json.loads(data._http_get(url))
            if not chunk:
                raise ValueError("Incomplete hourly history")
            rows.extend(chunk)
            first = chunk[-1][0] + 3600000
        return pd.Series(
            [float(r[4]) for r in rows],
            index=pd.to_datetime([r[0] for r in rows], unit="ms"),
        )
    return data.fetch_yahoo_daily(symbol).set_index("date").adj_close.loc["2007":END]


def block_interval(d):
    n = len(d)
    rng = np.random.default_rng(42)
    block = 50
    q, r = divmod(n, block)
    pos = rng.integers(n, size=(4000, q + 1))
    prefix = np.r_[0, np.cumsum(np.tile(d, 2))]
    sums = (prefix[pos[:, :q] + block] - prefix[pos[:, :q]]).sum(axis=1)
    sums += prefix[pos[:, -1] + r] - prefix[pos[:, -1]]
    return np.percentile(sums / n, [2.5, 97.5]).tolist()


def evaluate(price):
    assert (
        price.index.is_unique
        and price.index.is_monotonic_increasing
        and (price > 0).all()
    )
    log_price = np.log(price)
    returns = log_price.diff()
    features = {f"return_{k}": log_price.diff(k) for k in (1, 2, 5, 10, 20)}
    features.update({f"vol_{k}": returns.rolling(k).std() for k in (5, 20, 60)})
    frame = (
        pd.DataFrame(features)
        .assign(forward=log_price.shift(-HORIZON) - log_price)
        .dropna()
    )
    forward = frame.pop("forward").to_numpy()
    x = frame.to_numpy()
    n = len(x)
    start = int(0.6 * n)
    train_end = start - HORIZON
    threshold = float(np.median(abs(forward[:train_end])))
    # Simple same-input challenger: scale the empirical training distribution
    # of absolute five-bar moves by today's trailing 20-bar volatility.
    vol = np.maximum(frame["vol_20"].to_numpy(), 1e-12)
    standardized = np.sort(abs(forward[:train_end]) / vol[:train_end])
    large_count = train_end - np.searchsorted(
        standardized, threshold / vol, side="right"
    )
    result = dict(
        n=n - start,
        first=str(frame.index[start]),
        last=str(frame.index[-1]),
        price_hash=hashlib.sha256(
            price.to_csv(float_format="%.12g").encode()
        ).hexdigest(),
        large_move_threshold=threshold,
    )
    for task, y in (
        ("direction", forward > 0),
        ("large_move", abs(forward) > threshold),
    ):
        y = y.astype(int)
        simple = (
            (large_count + 1) / (train_end + 2)
            if task == "large_move"
            else np.full(n, (y[:train_end].sum() + 1) / (train_end + 2))
        )
        base = (
            lgb.LGBMClassifier(
                n_estimators=60,
                num_leaves=7,
                learning_rate=0.04,
                random_state=42,
                n_jobs=1,
                verbosity=-1,
            )
            .fit(x[:train_end], y[:train_end])
            .booster_
        )
        adapter = ResidualMemoryAdapter(base, x[:train_end])
        budget = BinaryLossBudget.for_delayed_batches(2 * HORIZON, 1e-12)
        history = deque(y[:train_end][-100:], maxlen=100)
        pending = deque()
        losses = []

        def settle(batch):
            ids, experts, tickets = batch
            for ticket, label in zip(tickets, y[ids]):
                budget.settle(ticket, int(label))
            adapter.update(x[ids], y[ids], t=ids, expert_preds=experts)
            history.extend(y[ids])

        for begin in range(start, n, HORIZON):
            while pending and pending[0][0][-1] + HORIZON <= begin:
                settle(pending.popleft())
            ids = np.arange(begin, min(begin + HORIZON, n))
            raw, diag = adapter.predict_with_diagnostics(x[ids], t=ids)
            frozen = np.clip(diag["base_pred"], 1e-12, 1 - 1e-12)
            raw = np.clip(raw, 1e-12, 1 - 1e-12)
            tickets = [budget.issue(p, q) for p, q in zip(frozen, raw)]
            rate = (sum(history) + 1) / (len(history) + 2)
            forecasts = np.column_stack(
                [
                    frozen,
                    raw,
                    [t.probability for t in tickets],
                    np.full(len(ids), rate),
                    simple[ids],
                ]
            )
            losses.extend(
                np.where(y[ids, None], -np.log(forecasts), -np.log1p(-forecasts))
            )
            pending.append((ids, diag["expert_preds"], [t.ticket for t in tickets]))
        while pending:
            settle(pending.popleft())
        loss = np.array(losses)
        excess = float(np.max(np.cumsum(loss[:, 2] - loss[:, 0])))
        assert excess <= np.log(2) + 1e-8
        result[task] = dict(
            zip(("frozen", "raw", "budget", "rolling", "simple"), loss.mean(axis=0))
        )
        result[task].update(
            flat=float(np.log(2)),
            worst_prefix_excess=excess,
            improvement_over_rolling_ci=block_interval(loss[:, 3] - loss[:, 2]),
            improvement_over_frozen_ci=block_interval(loss[:, 0] - loss[:, 2]),
            improvement_over_simple_ci=block_interval(loss[:, 4] - loss[:, 2]),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=data.CACHE_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).with_name("market_budget_results.json"),
    )
    args = parser.parse_args()
    data.CACHE_DIR = args.cache
    args.cache.mkdir(exist_ok=True, parents=True)
    out = {}
    with threadpool_limits(limits=1):
        for group, symbols in UNIVERSE.items():
            out[group] = {}
            for symbol in symbols:
                series = prices(group, symbol, args.cache)
                out[group][symbol] = evaluate(series)
                print(group, symbol, out[group][symbol]["n"], flush=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
