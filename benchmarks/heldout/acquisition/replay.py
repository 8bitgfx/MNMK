"""Reproduce the locked UCI replay with python benchmarks/heldout/acquisition/replay.py DATASET CACHE."""

import argparse
from collections import defaultdict, deque
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from residual_memory_adapter import ResidualMemoryAdapter
from residual_memory_adapter.acquisition import verification_values

SOURCES = {
    "secom": (
        "179/secom",
        "eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e",
    ),
    "occupancy": (
        "357/occupancy+detection",
        "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a",
    ),
}


def load(name, cache):
    source, digest = SOURCES[name]
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / (name + ".zip")
    data = (
        path.read_bytes()
        if path.exists()
        else urlopen(
            f"https://archive.ics.uci.edu/static/public/{source}.zip", timeout=60
        ).read()
    )
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("UCI archive checksum mismatch")
    if not path.exists():
        path.write_bytes(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if name == "secom":
            x = np.loadtxt(z.open("secom.data"))
            labels = pd.read_csv(z.open("secom_labels.data"), sep=" ", header=None)
            times = pd.to_datetime(labels[1], format="%d/%m/%Y %H:%M:%S")
            y = labels[0].to_numpy() == 1
            period = "D"
        else:
            frame = pd.concat([pd.read_csv(z.open(f)) for f in sorted(z.namelist())])
            times = pd.to_datetime(frame.date)
            y = frame.Occupancy.to_numpy()
            x = frame[
                ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
            ].to_numpy()
            period = "30min"
    order = np.argsort(times.to_numpy(), kind="stable")
    times = times.iloc[order].dt.floor(period)
    bins = (
        (times - times.min()) / pd.Timedelta(1, unit="D" if name == "secom" else "min")
    ).to_numpy()
    bins = (bins / (1 if name == "secom" else 30)).astype(int)
    return x[order], y[order].astype(int), bins


def fit(name, cache):
    x, y, bins = load(name, cache)
    boundary = bins[int(0.4 * len(y))]
    train = bins < boundary
    test = bins >= boundary + 5
    med = pd.DataFrame(x[train]).median().fillna(0).to_numpy()
    x = np.where(np.isfinite(x), x, med).astype(np.float32)
    model = lgb.LGBMClassifier(
        n_estimators=64, num_leaves=7, random_state=42, verbosity=-1, n_jobs=1
    )
    model.fit(x[train], y[train])
    return model, x[train], x[test], y[test], bins[test]


def replay(model, reference, x, y, bins, policy, *, seed=11, forced=None):
    """Labels enter the predictor only at their scheduled release. Score decisions offline."""
    frozen = model.booster_.predict(x)
    group = model.booster_.predict(x, pred_leaf=True)[:, 0]
    rma = (
        None
        if policy in ("frozen", "global")
        else ResidualMemoryAdapter(
            model, reference, window_size=256, lag_anchor="frozen"
        )
    )
    rng = np.random.default_rng(seed)
    pending = defaultdict(list)
    observed = np.zeros(len(y), dtype=bool)
    history = deque()
    recent = deque(maxlen=256)
    blocks, selected = {}, {}
    issued = np.zeros(len(y))
    for b in range(int(bins.min()), int(bins.max()) + 5):
        for ids, experts in pending.pop(b, []):
            if observed[ids].any():
                raise AssertionError("Duplicate label release")
            observed[ids] = True
            if rma is not None:
                rma.update(x[ids], y[ids], t=bins[ids], expert_preds=experts)
            if policy == "global":
                recent.extend(ids)
        ids = np.flatnonzero(bins == b)
        if not len(ids):
            continue
        while history and history[0][0] < b - 3:
            history.popleft()
        experts = None
        if rma is not None:
            p, diag = rma.predict_with_diagnostics(x[ids], t=bins[ids])
            experts = diag["expert_preds"]
        else:
            p = frozen[ids]
            if policy == "global" and recent:
                old = np.asarray(recent)
                h = frozen[old]
                shift = np.sum(y[old] - h) / (5 + np.sum(h * (1 - h)))
                p = expit(logit(np.clip(p, 1e-12, 1 - 1e-12)) + shift)
        issued[ids] = p
        direct = np.minimum(5 * p, 1 - p)
        direct_pick = int(np.argmax(direct))
        if policy in ("value", "value_skip"):
            previous = (
                np.concatenate([rows for _, rows in history]) if history else ids[:0]
            )
            _, spill = verification_values(
                p, group[ids], issued[previous], group[previous]
            )
            scores = direct + spill
            pick = int(np.argmax(scores))
            if policy == "value_skip" and scores[pick] <= 0.25:
                pick = None
        elif policy in ("global", "blind"):
            pick = int(np.flatnonzero(ids == forced[b])[0])
        elif policy == "risk":
            pick = int(np.argmax(p))
        elif policy == "uncertainty":
            pick = int(np.argmin(np.abs(p - 0.5)))
        elif policy == "random":
            pick = int(rng.integers(len(ids)))
        elif policy == "none":
            pick = None
        elif policy == "direct_skip":
            pick = direct_pick if direct[direct_pick] > 0.25 else None
        elif policy in ("direct", "frozen"):
            pick = direct_pick
        else:
            raise ValueError(policy)
        early = np.zeros(len(ids), dtype=bool)
        if pick is not None:
            early[pick] = True
            selected[b] = int(ids[pick])
        fast_receipt = early if policy != "blind" else np.zeros_like(early)
        for mask, delay in ((fast_receipt, 1), (~fast_receipt, 4)):
            if mask.any():
                pending[b + delay].append(
                    (ids[mask], experts[:, mask] if experts is not None else None)
                )
        history.append((b, ids))
        # Outcomes below are for scoring already-issued, irrevocable actions.
        positive = p >= 1 / 6
        fn = int(np.sum(~early & ~positive & (y[ids] == 1)))
        fp = int(np.sum(~early & positive & (y[ids] == 0)))
        avoided = int(
            np.sum(early & positive & (y[ids] == 0))
            + 5 * np.sum(early & ~positive & (y[ids] == 1))
        )
        spend = 0.25 * int(early.sum())
        blocks[b] = dict(
            cost=5 * fn + fp + spend,
            fn=fn,
            fp=fp,
            verification=spend,
            direct_avoided=avoided,
            deviated=int(pick is not None and pick != direct_pick),
        )
    assert observed.all() and not pending
    return selected, blocks, issued


def run(name, cache):
    model, reference, x, y, bins = fit(name, cache)
    summary, costs = {}, {}
    primary_ids = None
    for policy, seed in [
        ("value", 11),
        ("none", 11),
        ("direct", 11),
        ("risk", 11),
        ("uncertainty", 11),
        ("frozen", 11),
        ("global", 11),
        *(("random", s) for s in (11, 29, 47)),
    ]:
        selected, blocks, _ = replay(
            model, reference, x, y, bins, policy, seed=seed, forced=primary_ids
        )
        if policy == "value":
            primary_ids = selected
        key = f"random_{seed}" if policy == "random" else policy
        summary[key] = {
            k: sum(row[k] for row in blocks.values())
            for k in next(iter(blocks.values()))
        }
        summary[key]["queries"] = len(selected)
        costs[key] = np.array(
            [
                blocks.get(b, {}).get("cost", 0)
                for b in range(bins.min(), bins.max() + 1)
            ]
        )
    costs["random"] = np.mean([costs.pop(f"random_{s}") for s in (11, 29, 47)], axis=0)
    primary = costs.pop("value")
    best = min(costs, key=lambda k: costs[k].sum())
    comparator = costs[best]
    width = 7 if name == "secom" else 48
    rng = np.random.default_rng(2026)
    lifts = []
    for _ in range(4000):
        starts = rng.integers(0, len(primary), int(np.ceil(len(primary) / width)))
        sample = ((starts[:, None] + np.arange(width)) % len(primary)).ravel()[
            : len(primary)
        ]
        denom = comparator[sample].sum()
        if denom:
            lifts.append(1 - primary[sample].sum() / denom)
    followup = {}
    for policy in ("value_skip", "direct_skip", "blind"):
        selected, blocks, _ = replay(
            model, reference, x, y, bins, policy, forced=primary_ids
        )
        followup[policy] = {
            k: sum(row[k] for row in blocks.values())
            for k in next(iter(blocks.values()))
        }
        followup[policy]["queries"] = len(selected)
    return dict(
        followup=followup,
        dataset=name,
        train_rows=len(reference),
        test_rows=len(y),
        positives=int(y.sum()),
        bins=len(np.unique(bins)),
        calendar_bins=len(primary),
        policies=summary,
        best=best,
        relative_saving=1 - primary.sum() / comparator.sum(),
        paired_interval=np.quantile(lifts, [0.025, 0.975]).tolist(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=SOURCES)
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    print(json.dumps(run(args.dataset, args.cache), indent=2))
