"""Summarize run_retrain_matrix.py results: paired intervals and material win/tie/loss counts.

Material = at least 3% relative improvement with a 95% paired block-bootstrap interval
excluding zero (threshold fixed before the runs). Relative change compares RMSE for
regression and mean log loss for binary; negative means the first arm is better.
"""

import json
import sys

import numpy as np

COMPARISONS = [
    ("RMA vs LGBM, neither retrained", "rma_frozen", "lgbm_frozen"),
    ("RMA (no retrain) vs LGBM retrained on all", "rma_frozen", "lgbm_all"),
    ("RMA (no retrain) vs LGBM retrained on recent", "rma_frozen", "lgbm_recent"),
    ("RMA vs LGBM, both retrained on all", "rma_all", "lgbm_all"),
    ("RMA vs LGBM, both retrained on recent", "rma_recent", "lgbm_recent"),
    ("RMA retrained on all vs RMA frozen", "rma_all", "rma_frozen"),
    ("Auto-pick (empirical) vs best single LGBM arm", "auto", "best_lgbm"),
]
THRESH = 3.0


def auto_pick(pb, arms, half_life=10):
    """Causal: each batch use the arm with the lowest discounted loss on earlier batches."""
    d = 0.5 ** (1 / half_life)
    score = np.zeros(len(arms))
    out = []
    for b in range(len(pb[arms[0]])):
        losses = np.array([pb[a][b] for a in arms])
        out.append(losses[np.argmin(score)] if b else pb["rma_frozen"][0])
        score = d * score + losses
    return out


def rel_change(task, a, b):
    return 100 * ((np.sqrt(a / b) if task == "regression" else a / b) - 1)


def interval(task, x, y, draws=2000, block=5, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(draws, (n + block - 1) // block))
    ids = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    return np.percentile(rel_change(task, x[ids].sum(1), y[ids].sum(1)), [2.5, 97.5])


def main(paths):
    for path in paths:
        R = json.load(open(path))
        r0 = R[0]
        print(f"\n### init {r0['init_frac']:.0%}, seed {r0['seed']} ({len(R)} streams)\n")
        print("| stream | lgbm frozen | rma frozen | lgbm all | rma all | lgbm recent | rma recent | auto-pick |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        tallies = {c[0]: [0, 0, 0, []] for c in COMPARISONS}
        for r in R:
            pb = {k: np.array(v) for k, v in r["per_batch"].items()}
            arms = list(pb)
            pb["auto"] = np.array(auto_pick(pb, arms))
            lg = min(("lgbm_frozen", "lgbm_all", "lgbm_recent"), key=lambda a: pb[a].sum())
            pb["best_lgbm"] = pb[lg]
            agg = (lambda s: np.sqrt(s / r["n_eval"])) if r["task"] == "regression" else (lambda s: s / r["n_eval"])
            vals = {a: agg(pb[a].sum()) for a in arms + ["auto"]}
            best = min(vals[a] for a in arms)
            cell = lambda a: (f"**{vals[a]:.4g}**" if vals[a] == best else f"{vals[a]:.4g}")
            print(f"| {r['dataset']} | " + " | ".join(cell(a) for a in arms) + f" | {vals['auto']:.4g} |")
            for label, a, b in COMPARISONS:
                ch = rel_change(r["task"], pb[a].sum(), pb[b].sum())
                lo, hi = interval(r["task"], pb[a], pb[b])
                t = tallies[label]
                t[3].append(ch)
                if ch <= -THRESH and hi < 0:
                    t[0] += 1
                elif ch >= THRESH and lo > 0:
                    t[2] += 1
                else:
                    t[1] += 1
        print("\n| comparison (first arm vs second) | material wins | ties | material losses | median change |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for label, (w, t, l, chs) in tallies.items():
            print(f"| {label} | {w} | {t} | {l} | {np.median(chs):+.1f}% |")


if __name__ == "__main__":
    main(sys.argv[1:])
