"""Render the flight queue and the rare-event follow-up from measured results."""

import json
from pathlib import Path
import matplotlib.pyplot as plt

here = Path(__file__).parent
flights = json.loads((here / "flights_neutral_schedule.json").read_text())["methods"]
card = [
    json.loads((here / f"cards_{a}.json").read_text())["methods"]
    for a in ("neutral", "frozen")
]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.35), layout="constrained")
arms = ["frozen", "rma", "evidence", "challenge", "refit_rma", "protected"]
lift = [100 * (flights[k]["hits"] / flights["global"]["hits"] - 1) for k in arms]
left.barh(range(6), lift, color="#167188")
left.axvline(10, color="#98461b", linestyle="--")
left.set_yticks(
    range(6),
    ["Frozen", "RMA", "Local evidence", "Challenge", "Retrain + RMA", "Protected"],
)
left.invert_yaxis()
left.set(title="NYC flights", xlabel="Extra late flights identified (%)", xlim=(0, 11))
for i, v in enumerate(lift):
    left.text(v + 0.13, i, f"{v:.1f}%", va="center", fontsize=9)
values = [
    card[0]["frozen"]["logloss"],
    card[0]["rma"]["logloss"],
    card[1]["rma"]["logloss"],
]
right.barh(range(3), values, color=["#909a9f", "#ba673b", "#167188"])
right.set_yticks(range(3), ["Frozen tree", "RMA, neutral anchor", "RMA, frozen anchor"])
right.invert_yaxis()
right.set(
    title="European payment cards",
    xlabel="Mean log loss (lower is better)",
    xlim=(0, 0.18),
)
for i, v in enumerate(values):
    right.text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=9)
fig.savefig(here.parents[2] / "assets/benchmarks/queues_transfer.png", dpi=160)
