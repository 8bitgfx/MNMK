"""Reproduce protocol.md from the original UCI and ETT hourly observations."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from residual_memory_adapter import ResidualMemoryAdapter

ETT = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/"
SOURCES = {
    "beijing.zip": (
        "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
        "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
    ),
    "ETTh1.csv": (
        ETT + "ETTh1.csv",
        "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    ),
    "ETTh2.csv": (
        ETT + "ETTh2.csv",
        "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    ),
}


def source(cache, name):
    path = cache / name
    url, digest = SOURCES[name]
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected data hash: {name}")
    return path


def network(name, cache):
    if name == "ETT":
        series = [
            pd.read_csv(source(cache, f"ETTh{i}.csv"), parse_dates=["date"])
            .set_index("date")
            .OT.rename(f"ETT{i}")
            for i in (1, 2)
        ]
    else:
        series = []
        with ZipFile(source(cache, "beijing.zip")) as archive:
            with ZipFile(
                io.BytesIO(archive.read("PRSA2017_Data_20130301-20170228.zip"))
            ) as data:
                for file in sorted(
                    n
                    for n in data.namelist()
                    if n.endswith(".csv") and "__MACOSX" not in n
                ):
                    df = pd.read_csv(data.open(file))
                    times = pd.to_datetime(df[["year", "month", "day", "hour"]])
                    series.append(
                        pd.Series(
                            df["PM2.5"].values, index=times, name=df.station.iloc[0]
                        )
                    )
    frame = pd.concat(series, axis=1).sort_index().asfreq("h")
    target = "ETT1" if name == "ETT" else "Aotizhongxin"
    return frame.pop(target), frame


def features(target, peers):
    t = np.arange(len(target))
    day = t // 24
    outage = day % 2 == 1
    release = np.where(outage, (day + 1) * 24, t + 1)
    y = target.to_numpy()
    last = np.full(len(t), -1, dtype=int)
    # Release times are monotone, including simultaneous outage settlements.
    valid = t[np.isfinite(y)]
    count = np.searchsorted(release[valid], t, side="right")
    last[count > 0] = valid[count[count > 0] - 1]

    def lag(k):
        idx = np.maximum(t - k, 0)
        ready = (t >= k) & (release[idx] <= t) & np.isfinite(y[idx])
        return np.where(ready, y[idx], 0), ready

    local = np.column_stack(
        [
            np.sin(2 * np.pi * t / 24),
            np.cos(2 * np.pi * t / 24),
            np.sin(2 * np.pi * target.index.day_of_week / 7),
            np.cos(2 * np.pi * target.index.day_of_week / 7),
            np.sin(2 * np.pi * target.index.day_of_year / 365.25),
            np.cos(2 * np.pi * target.index.day_of_year / 365.25),
            np.where(last >= 0, y[np.maximum(last, 0)], 0),
            t - last,
            *lag(24),
            *lag(168),
        ]
    )

    def augmented(feed):
        med = feed.median(axis=1)
        # All peers used at forecast t are from t-1 or earlier.
        at = (
            pd.Series(np.where(med.notna(), t, np.nan))
            .ffill()
            .shift()
            .fillna(-1)
            .to_numpy(int)
        )
        values = med.to_numpy()
        recent = np.where(at >= 0, values[np.maximum(at, 0)], 0)
        previous = np.maximum(last + 1, 0)
        known = (last >= 0) & (at[previous] >= 0) & (at >= 0)
        return np.column_stack(
            [
                local,
                recent,
                np.where(known, recent - recent[previous], 0),
                known,
                feed.count(axis=1).shift().fillna(0),
                t - at,
            ]
        )

    return (
        y,
        release,
        last,
        [
            a.astype(np.float32)
            for a in (local, augmented(peers), augmented(peers.shift(168)))
        ],
    )


def tree(x, y):
    return (
        lgb.LGBMRegressor(
            n_estimators=140,
            learning_rate=0.05,
            num_leaves=31,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )
        .fit(x, y)
        .booster_
    )


def evaluate(name, cache):
    target, peers = network(name, cache)
    y, release, last, X = features(target, peers)
    n = len(y)
    start, test = int(0.4 * n), int(0.6 * n)
    t = np.arange(n)
    valid = np.isfinite(y) & (last >= 0)
    train = valid & (release <= start) & (t < start)
    bases = [tree(x[train], y[train]) for x in X]
    models = [
        ResidualMemoryAdapter(b, x[train], task="regression", window_size=4000)
        for b, x in zip(bases, X)
    ]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1))
    pred = {
        k: np.full(n, np.nan)
        for k in (
            "persistence",
            "local_rma",
            "peer_rma",
            "stale_rma",
            "peer_ridge",
            "peer_frozen",
            "peer_retrain",
        )
    }
    saved = [np.zeros((len(m.experts), n)) for m in models]
    previous = start
    retrained = bases[1]
    refit = start
    for begin in [start, *range((start // 24 + 1) * 24, n, 24)]:
        stop = min(n, (begin // 24 + 1) * 24)
        settled = valid & (t >= start) & (release > previous) & (release <= begin)
        for m, x, history in zip(models, X, saved):
            if settled.any():
                m.update(
                    x[settled],
                    y[settled],
                    t=t[settled],
                    expert_preds=history[:, settled],
                )
        if begin >= refit:
            ids = np.flatnonzero(valid & (release <= begin))[-4000:]
            retrained = tree(X[1][ids], y[ids])
            ridge.fit(X[1][ids], y[ids])
            refit = begin + 30 * 24
        rows = slice(begin, stop)
        for key, m, x, history in zip(
            ("local_rma", "peer_rma", "stale_rma"), models, X, saved
        ):
            forecast, diag = m.predict_with_diagnostics(x[rows], t=t[rows])
            pred[key][rows] = forecast
            history[:, rows] = diag["expert_preds"]
        pred["persistence"][rows] = X[0][rows, 6]
        pred["peer_frozen"][rows] = bases[1].predict(X[1][rows])
        pred["peer_retrain"][rows] = retrained.predict(X[1][rows])
        pred["peer_ridge"][rows] = ridge.predict(X[1][rows])
        previous = begin
    mask = valid & (t >= test) & ((t // 24) % 2 == 1)
    group = (t // 24)[mask]
    rng = np.random.default_rng(42)
    nd = len(np.unique(group))
    indices = (
        (rng.integers(nd, size=(4000, (nd + 6) // 7, 1)) + np.arange(7)) % nd
    ).reshape(4000, -1)[:, :nd]

    def day_sums(e):
        return pd.Series(e**2).groupby(group).sum().to_numpy()

    candidate = day_sums((pred["peer_rma"] - y)[mask])[indices].sum(axis=1)
    output = {}
    for key, forecast in pred.items():
        e = (forecast - y)[mask]
        assert np.isfinite(e).all()
        draws = 100 * (1 - np.sqrt(candidate / day_sums(e)[indices].sum(axis=1)))

        def rmse(sub):
            return float(np.sqrt(np.mean(e[sub] ** 2)))

        early = t[mask] % 24 < 6
        output[key] = dict(
            rmse=rmse(slice(None)),
            mae=float(np.abs(e).mean()),
            early_rmse=rmse(early),
            late_rmse=rmse(~early),
            gain_interval_pct=np.percentile(draws, [2.5, 97.5]).tolist(),
        )
    return dict(
        target=target.name,
        peers=len(peers.columns),
        n_eval=int(mask.sum()),
        days=nd,
        test_from=str(target.index[test]),
        end=str(target.index[-1]),
        metrics=output,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    with threadpool_limits(limits=1):
        for name in ("ETT", "Beijing"):
            results[name] = evaluate(name, args.cache)
            print(name, json.dumps(results[name]), flush=True)
            args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
