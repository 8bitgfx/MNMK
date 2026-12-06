"""Reproduce protocol.md. All predictors rank the same hourly queue."""

import argparse
from collections import deque
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import cards, flights
from residual_memory_adapter import (
    BinaryLossBudget,
    ResidualMemoryAdapter,
    SettledEvidenceMixer,
)


def fit(x, y, ids, cats):
    return (
        lgb.LGBMClassifier(
            n_estimators=100,
            num_leaves=15,
            min_child_samples=40,
            learning_rate=0.05,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
        .fit(x[ids], y[ids], categorical_feature=cats)
        .booster_
    )


def adapter(base, x, ids, cats, anchor):
    return ResidualMemoryAdapter(
        base, x[ids[-5000:]], cat_features=cats, window_size=1000, lag_anchor=anchor
    )


def score(y, p):
    return np.where(y, -np.log(p), -np.log1p(-p))


def run(name, folder, anchor, flight_order):
    f, x, base_cols, start = (flights if name == "flights" else cards)(folder)
    order = np.argsort(f.issue, kind="stable")
    if name == "flights" and flight_order == "schedule":
        order = np.lexsort((f.schedule_order, f.issue))
    f, x = f.iloc[order], x[order]
    hour, release, y, groups = (
        f[k].to_numpy() for k in ("issue", "release", "y", "group")
    )
    known = np.isfinite(y)
    eligible = (hour < start) & ((groups != "JFK") if name == "flights" else True)
    seed = np.flatnonzero(eligible & (release <= start - (name == "cards")))
    cats = [6, 7, 8] if name == "flights" else []
    base = fit(x, y, seed, cats)
    plain = fit(x[:, :base_cols], y, seed, cats)
    model = adapter(base, x, seed, cats, anchor)
    refit, hybrid = base, model
    methods = (
        "plain",
        "frozen",
        "rolling",
        "global",
        "rma",
        "evidence",
        "refit",
        "refit_rma",
        "challenge",
        "protected",
    )
    pred = {k: np.full(len(y), np.nan) for k in methods}
    saved = [np.empty((len(model.experts), len(y)), dtype="float32") for _ in range(2)]
    generation = start
    span = 24 * 30 if name == "flights" else 6
    gate, switch = (
        SettledEvidenceMixer(24 if name == "flights" else 6) for _ in range(2)
    )
    bank = BinaryLossBudget(2)
    tickets = np.full(len(y), -1, dtype=int)
    keys = np.unique(groups)
    rates = {k: deque(y[seed[groups[seed] == k]][-200:], maxlen=200) for k in keys}
    network = deque(y[seed][-2000:], maxlen=2000)
    observed = np.flatnonzero(known & ((hour >= start) | eligible))
    timeline = observed[np.argsort(release[observed], kind="stable")]
    cursor = np.searchsorted(release[timeline], start - (name == "cards"), side="right")
    reviewed = []
    switches = 0

    def settle(ids, h):
        for i in ids:
            rates[groups[i]].append(y[i])
            network.append(y[i])
        ids = ids[tickets[ids] >= 0]
        if not len(ids):
            return
        for i in ids:
            bank.settle(tickets[i], int(y[i]))
        gate.update(groups[ids], pred["global"][ids], pred["rma"][ids], y[ids], h)
        fresh = ids[hour[ids] >= generation]
        # A forecast made by the previous base can still supply a newly
        # labeled memory row. Its retired expert predictions cannot train
        # the new model's mixture weights.
        older = ids[hour[ids] < generation]
        if hybrid is not model and len(older):
            for chunk in np.array_split(older, (len(older) + 499) // 500):
                hybrid.update(x[chunk], y[chunk], t=chunk, update_meta=False)
        if len(fresh):
            switch.update(
                groups[fresh],
                pred["evidence"][fresh],
                pred["refit_rma"][fresh],
                y[fresh],
                h,
            )
        for m, rows, stored in [(model, ids, saved[0]), (hybrid, fresh, saved[1])]:
            if m is model and stored is saved[1]:
                continue
            for chunk in np.array_split(rows, max(1, (len(rows) + 499) // 500)):
                if len(chunk):
                    m.update(x[chunk], y[chunk], t=chunk, expert_preds=stored[:, chunk])

    for h, ids in f.groupby("issue", sort=True).indices.items():
        if h < start:
            continue
        end = np.searchsorted(release[timeline], h, side="right")
        settle(timeline[cursor:end], h)
        cursor = end
        if h - generation >= span:
            available = timeline[:end]
            available = np.sort(
                available[hour[available] >= h - (24 * 45 if name == "flights" else 24)]
            )
            refit = fit(x, y, available, cats)
            hybrid = adapter(refit, x, available, cats, anchor)
            generation = h
            switch = SettledEvidenceMixer(24 if name == "flights" else 6)

        def forecast(m, index):
            parts = []
            globals_ = []
            frozen = []
            for chunk in np.array_split(ids, max(1, (len(ids) + 255) // 256)):
                p, diag = m.predict_with_diagnostics(x[chunk], t=chunk)
                saved[index][:, chunk] = diag["expert_preds"]
                parts.extend(p)
                globals_.extend(diag["expert_preds"][2])
                frozen.extend(diag["base_pred"])
            return np.asarray(parts), np.asarray(globals_), np.asarray(frozen)

        raw, g, b = forecast(model, 0)
        refreshed, _, rb = forecast(hybrid, 1) if hybrid is not model else (raw, g, b)
        group = groups[ids]
        net = (1 + sum(network)) / (2 + len(network))
        group_rates = {
            k: (sum(rates[k]) + 20 * net) / (len(rates[k]) + 20) for k in keys
        }
        evidence = gate.predict(
            group, np.clip(g, 1e-12, 1 - 1e-12), np.clip(raw, 1e-12, 1 - 1e-12), h
        )
        promote = (
            np.count_nonzero(switch.weights(keys, h) > 0.5) >= 2 and hybrid is not model
        )
        chosen = refreshed if promote else evidence
        switches += int(promote)
        for key, prob in zip(
            methods[:-1],
            (
                plain.predict(x[ids, :base_cols]),
                b,
                [group_rates[k] for k in group],
                g,
                raw,
                evidence,
                rb,
                refreshed,
                chosen,
            ),
        ):
            pred[key][ids] = np.clip(prob, 1e-12, 1 - 1e-12)
        for i in ids:
            # Compact ledger and fixed ticket limit shared by both tasks.
            ticket = bank.issue(
                pred["frozen"][i], pred["challenge"][i], max_factor=1.02
            )
            tickets[i] = ticket.ticket
            pred["protected"][i] = ticket.probability
        disrupt = np.nanmean(y[ids]) >= 0.30 if known[ids].any() else False
        for key, p in pred.items():
            top = ids[np.argsort(-p[ids], kind="stable")[:20]]
            # Score JFK within the actual shared queue, without reranking.
            reviewed.append(
                (
                    h,
                    key,
                    len(top),
                    int(np.nansum(y[top])),
                    (
                        int(np.nansum(y[top][groups[top] == "JFK"]))
                        if name == "flights"
                        else 0
                    ),
                    disrupt,
                )
            )
    table = pd.DataFrame(
        reviewed, columns=["hour", "model", "slots", "hits", "jfk", "disrupted"]
    )
    rows = (hour >= start) & known
    out = {}
    for key, p in pred.items():
        q = table[table.model == key]
        out[key] = dict(
            hits=int(q.hits.sum()),
            logloss=float(score(y[rows], p[rows]).mean()),
            slots=int(q.slots.sum()),
        )
        if name == "flights":
            out[key].update(
                jfk_hits=int(q.jfk.sum()),
                routine_hits=int(q.loc[~q.disrupted, "hits"].sum()),
                disrupted_hits=int(q.loc[q.disrupted, "hits"].sum()),
            )
    comparison = max(("rolling", "global", "refit"), key=lambda k: out[k]["hits"])
    gain = lambda k: out[k]["hits"] / out[comparison]["hits"] - 1
    peak = max(
        0.0,
        float(
            np.cumsum(
                score(y[rows], pred["protected"][rows])
                - score(y[rows], pred["frozen"][rows])
            ).max()
        ),
    )
    assert peak <= np.log(2) + 1e-7
    summary = dict(
        methods=out,
        training=len(seed),
        issued=int((hour >= start).sum()),
        observed=int(rows.sum()),
        positives=int(y[rows].sum()),
        hours=int(table.hour.nunique()),
        promoted_hours=switches,
        reference=comparison,
        challenge_gain=gain("challenge"),
        protected_gain=gain("protected"),
        observed_prefix_excess=peak,
    )
    if name == "flights":
        days = table.groupby([table.hour // 24, "model"]).hits.sum().unstack()
        draws = np.random.default_rng(42).integers(len(days), size=(4000, len(days)))
        for key in ("challenge", "protected"):
            lift = (
                days[key].to_numpy()[draws].sum(1)
                / days[comparison].to_numpy()[draws].sum(1)
                - 1
            )
            summary[key + "_day_interval"] = np.percentile(lift, [2.5, 97.5]).tolist()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["flights", "cards"])
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--lag-anchor", choices=["neutral", "frozen"], default="neutral"
    )
    parser.add_argument(
        "--flight-order", choices=["source", "schedule"], default="schedule"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.task, args.data, args.lag_anchor, args.flight_order)
    suffix = (
        "_schedule"
        if args.task == "flights" and args.flight_order == "schedule"
        else ""
    )
    Path(__file__).with_name(f"{args.task}_{args.lag_anchor}{suffix}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
