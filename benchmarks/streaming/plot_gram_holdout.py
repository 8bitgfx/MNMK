"""Render the held-out RMSE results from the two checked-in benchmark runs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = {
    "king_county_house_sales": "King County sales",
    "toulouse_bikes_live": "Toulouse bikes",
    "nyc_yellow_taxis": "NYC taxi duration",
    "online_news_popularity": "Online news",
    "elevators_stationary": "Elevators (shuffled)",
}

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    for seed, offset, color in [(42, 0.12, "#216897"), (73, -0.12, "#ac552d")]:
        rows = json.loads((HERE / f"results_gram_seed{seed}.json").read_text())
        data = {r["dataset"]: r for r in rows}
        values = np.array([data[name]["improvement_pct"] for name in LABELS])
        lo, hi = np.array([data[name]["interval_pct"] for name in LABELS]).T
        ax.errorbar(values, np.arange(len(values)) + offset, xerr=[values-lo, hi-values],
                    fmt="o", capsize=3, color=color, label=f"Model seed {seed}")
    ax.set_yticks(range(len(LABELS)), LABELS.values())
    ax.invert_yaxis()
    ax.axvline(0, color="#444444", linewidth=1)
    ax.set_xlabel("RMSE reduction vs default Hedge (%)  ·  positive favors Gram")
    ax.set_title("Gram regression on five held-out streams", loc="left")
    ax.grid(axis="x", alpha=0.17)
    ax.legend(loc="lower right")
    fig.savefig(HERE.parents[1] / "assets/benchmarks/gram_regression_holdout.png", dpi=150)
