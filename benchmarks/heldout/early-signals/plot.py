"""Render the sensor and delayed-budget comparisons from recorded results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
results = json.loads((here / "results.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(8, 3.25), layout="constrained", sharey=True)
keys = [
    "local_rma",
    "stale_rma",
    "peer_rma",
    "peer_ridge",
    "peer_retrain",
    "peer_frozen",
    "persistence",
]
labels = [
    "RMA · local only",
    "RMA · week-old peers",
    "RMA · fresh peers",
    "Ridge · fresh peers",
    "Retrained trees · fresh peers",
    "Frozen trees · fresh peers",
    "Persistence",
]
for ax, name, unit in zip(axes, ["Beijing", "ETT"], ["PM2.5", "oil temperature"]):
    metrics = results[name]["metrics"]
    values = [metrics[k]["rmse"] for k in keys]
    ax.barh(
        range(len(keys)),
        values,
        color=[
            "#9aa5aa",
            "#9aa5aa",
            "#13698b",
            "#aa582c",
            "#abb6bb",
            "#abb6bb",
            "#abb6bb",
        ],
    )
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
    ax.set(xlim=(0, max(values) * 1.2), xlabel=f"Outage RMSE ({unit})", title=name)
    ax.set_yticks(range(len(keys)), labels)
axes[0].invert_yaxis()
fig.savefig(here.parents[2] / "assets/benchmarks/early_peer_outages.png", dpi=160)

streams = [
    ("electricity", "Electricity (development)"),
    ("airlines", "Airlines"),
    ("bank_marketing", "Bank marketing"),
    ("house_16H_stationary", "Shuffled control"),
]
fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
for offset, key, label, color in [
    (-0.23, "captured_gain", "48-bit ledger", "#9aa5aa"),
    (0, "lane_bayes_captured_gain", "Bayesian lanes", "#aa582c"),
    (0.23, "deep_captured_gain", "8,000-bit ledger", "#13698b"),
]:
    vals = [
        100 * json.loads((here / f"budget_{name}.json").read_text())[key]
        for name, _ in streams
    ]
    ax.barh(
        [i + offset for i in range(len(vals))],
        vals,
        height=0.21,
        color=color,
        label=label,
    )
    for i, value in enumerate(vals):
        ax.text(value + 1, i + offset, f"{value:.0f}%", va="center", fontsize=8)
ax.set_yticks(range(len(streams)), [label for _, label in streams])
ax.invert_yaxis()
ax.set(
    xlim=(0, 110),
    xlabel="Share of raw RMA's log-loss improvement over frozen retained (%)",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, frameon=False)
fig.savefig(here.parents[2] / "assets/benchmarks/delayed_budget_gain.png", dpi=160)
