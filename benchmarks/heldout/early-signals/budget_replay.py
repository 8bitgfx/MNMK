"""Compare budgeted forecasts on four binary streams with delayed batch feedback."""

import argparse
import json
import math
from collections import deque
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tabular" / "streaming"))
from run_streaming_benchmark import load_binary_stream, fit_lgb_binary
from residual_memory_adapter import BinaryLossBudget, ResidualMemoryAdapter


def paired_interval(difference, block):
    """Circular moving-block bootstrap for mean paired loss, conditional on the two paths."""
    n = len(difference)
    rng = np.random.default_rng(42)
    prefix = np.r_[0.0, np.cumsum(np.tile(difference, 2))]
    full, tail = divmod(n, block)
    starts = rng.integers(n, size=(4000, full + 1))
    sums = (prefix[starts[:, :full] + block] - prefix[starts[:, :full]]).sum(axis=1)
    sums += prefix[starts[:, -1] + tail] - prefix[starts[:, -1]]
    return np.percentile(sums / n, [2.5, 97.5]).tolist()


def run(dataset):
    X, y, cats, _ = load_binary_stream(dataset)
    if len(np.unique(y)) != 2:
        raise ValueError(f"{dataset} must contain both labels")
    start = len(y) // 5
    base, es = fit_lgb_binary(X[:start], y[:start], cats)
    model = ResidualMemoryAdapter(base, X[:start], cat_features=cats)
    model.update(X[es:start], y[es:start], t=np.arange(es, start), update_meta=False)
    ledger = BinaryLossBudget(2)
    guarded_bayes = BinaryLossBudget(2)
    batch, wait = 50, 4
    lanes = batch * wait
    # A ticket scored on [1e-12, 1-1e-12] can cost < 40 bits.
    # Bank enough to absorb the worst case on a whole outstanding batch.
    credit_bits = 40 * lanes
    deep_ledger = BinaryLossBudget.for_delayed_batches(lanes, 1e-12)
    # One Bayes mixture per outstanding slot. The frozen prior in each lane
    # gives that lane 1/lanes of the total log-loss budget in exact arithmetic.
    initial_odds = math.expm1(math.log(2) / lanes)
    log_odds = np.full(lanes, math.log(initial_odds))
    backlog = deque()
    scores = []

    def settle(entry):
        xb, yb, ts, experts, tickets, likelihoods = entry
        for ticket, label, (lane, f, r, guarded_ticket, deep_ticket) in reversed(
            list(zip(tickets, yb, likelihoods))
        ):
            ledger.settle(ticket, int(label))
            guarded_bayes.settle(guarded_ticket, int(label))
            deep_ledger.settle(deep_ticket, int(label))
            log_odds[lane] += (
                math.log(r) - math.log(f) if label else math.log1p(-r) - math.log1p(-f)
            )
        model.update(xb, yb, t=ts, expert_preds=experts)

    for i in range(start, len(y), batch):
        if len(backlog) == wait:
            settle(backlog.popleft())
        sl = slice(i, min(i + batch, len(y)))
        ts = np.arange(sl.start, sl.stop)
        p, info = model.predict_with_diagnostics(X[sl], t=ts)
        proposed = np.clip(p, 1e-12, 1 - 1e-12)
        frozen = np.clip(info["base_pred"], 1e-12, 1 - 1e-12)
        tickets = []
        likelihoods = []
        for time, f, r, label in zip(ts, frozen, proposed, y[sl]):
            # Spread log headroom across the maximum number of outstanding rows.
            spend = math.exp(math.log(float(ledger.available_factor)) / (batch * wait))
            ticket = ledger.issue(f, r, max_factor=spend)
            tickets.append(ticket.ticket)
            lane = (time - start) % lanes
            weight = math.exp(-np.logaddexp(0.0, -log_odds[lane]))
            lane_prediction = (1 - weight) * f + weight * r
            checked = guarded_bayes.issue(
                f, lane_prediction, max_factor=guarded_bayes.available_factor
            )
            deep = deep_ledger.issue(f, r)
            likelihoods.append((lane, f, r, checked.ticket, deep.ticket))
            probs = np.array(
                [
                    f,
                    r,
                    ticket.probability,
                    lane_prediction,
                    checked.probability,
                    deep.probability,
                ]
            )
            losses = -np.log(probs) if label else -np.log1p(-probs)
            scores.append(
                [
                    *losses,
                    float(ticket.probability == f),
                    float(ticket.probability == r),
                    float(r != f),
                ]
            )
        backlog.append((X[sl], y[sl], ts, info["expert_preds"], tickets, likelihoods))
    while backlog:
        settle(backlog.popleft())
    rows = np.array(scores)
    frozen, proposed, served = rows[:, :3].mean(axis=0)
    lane_loss = rows[:, 3].mean()
    checked_loss = rows[:, 4].mean()
    deep_loss = rows[:, 5].mean()
    different = rows[:, 8] == 1
    return dict(
        n=len(rows),
        batch=batch,
        max_outstanding=batch * wait,
        budget_nats=math.log(2),
        frozen_loss=frozen,
        proposed_loss=proposed,
        served_loss=served,
        captured_gain=(frozen - served) / (frozen - proposed),
        lane_bayes_loss=lane_loss,
        lane_bayes_captured_gain=(frozen - lane_loss) / (frozen - proposed),
        guarded_lane_loss=checked_loss,
        guarded_lane_captured_gain=(frozen - checked_loss) / (frozen - proposed),
        guarded_lane_max_prefix_excess=float(np.cumsum(rows[:, 4] - rows[:, 0]).max()),
        deep_credit_bits=credit_bits,
        deep_loss=deep_loss,
        deep_captured_gain=(frozen - deep_loss) / (frozen - proposed),
        deep_max_prefix_excess=float(np.cumsum(rows[:, 5] - rows[:, 0]).max()),
        lane_minus_deep_interval={
            b: paired_interval(rows[:, 3] - rows[:, 5], b) for b in (200, 1000)
        },
        max_realized_prefix_excess=float(np.cumsum(rows[:, 2] - rows[:, 0]).max()),
        differing=int(different.sum()),
        fallback_among_differing=rows[different, 6].mean(),
        full_proposal_among_differing=rows[different, 7].mean(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["electricity", "airlines", "bank_marketing", "house_16H_stationary"],
        default="electricity",
    )
    dataset = parser.parse_args().dataset
    with threadpool_limits(limits=1):
        result = run(dataset)
    print(result)
    Path(__file__).with_name(f"budget_{dataset}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
