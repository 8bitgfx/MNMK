"""Plot the paired differences behind the four-market transfer report."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
results = json.loads((here / "market_budget_results.json").read_text())
rows = [(s, v) for group in results.values() for s, v in group.items()]
labels = {"DEXUSEU": "EUR/USD", "DEXJPUS": "USD/JPY"}
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4.5), layout="constrained")
for ax, (task, title) in zip(axes, [("direction", "Price rises"), ("large_move", "Large absolute move")]):
    for i, (symbol, entry) in enumerate(rows):
        score = entry[task]
        delta = 1000 * (score["frozen"] - score["budget"])
        lo, hi = 1000 * np.array(score["improvement_over_frozen_ci"])
        ax.hlines(i, lo, hi, color="#758394")
        ax.plot(delta, i, "o", color="#1b6376")
    ax.axvline(0, color="#222", alpha=.55, linewidth=1)
    ax.set_title(title)
    ax.set_xlim(-12, 26)
    ax.grid(axis="x", alpha=.17)
axes[0].set_yticks(range(len(rows)), [labels.get(s,s) for s,_ in rows])
axes[0].invert_yaxis()
fig.supxlabel("Frozen minus budgeted log loss per 1,000 forecasts  ·  positive favors adaptation", fontsize=10)
fig.savefig(here.parents[1]/"assets/benchmarks/market_budget_transfer.png",dpi=150)
