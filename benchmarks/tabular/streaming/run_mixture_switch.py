"""Reproducible quiet-to-drift check using real ResidualMemoryAdapter predictions."""

import argparse
import math

import lightgbm as lgb
import numpy as np

from residual_memory_adapter import FrozenAdaptiveMixture, ResidualMemoryAdapter


def run(plot=None):
    rng = np.random.default_rng(14)
    train = rng.normal(size=(512, 3))
    labels = (train[:, 0] > 0).astype(int)
    base = lgb.LGBMClassifier(n_estimators=10, num_leaves=4, verbosity=-1, n_jobs=1)
    base.fit(train, labels)
    model = ResidualMemoryAdapter(base.booster_, train, task="binary", window_size=128)
    # Prime the adaptive learner with the opposite regime, then start with equal
    # outer priors. The quiet prefix gives the frozen expert a genuine lead.
    warm = rng.normal(size=(96, 3))
    model.update(warm, (warm[:, 0] <= 0).astype(int))
    wrapper = FrozenAdaptiveMixture(model)
    losses = np.zeros(3)
    peak_excess = -math.inf
    recovery = None
    history = []
    for step, row in enumerate(rng.normal(size=(192, 3))):
        label = int(row[0] > 0) ^ int(step >= 64)
        prediction = wrapper.predict_one(row)
        probs = np.array([prediction.mixture, prediction.frozen, prediction.adaptive])
        losses -= np.log(probs if label else 1 - probs)
        peak_excess = max(peak_excess, losses[0] - min(losses[1:]))
        wrapper.observe(label)
        history.append((wrapper.adaptive_weight, losses[0] - min(losses[1:])))
        if step == 63:
            print(f"After 64 quiet labels: adaptive posterior {wrapper.adaptive_weight:.4g}")
        if step >= 64 and recovery is None and wrapper.adaptive_weight >= 0.5:
            recovery = step - 63
    print(f"First adaptive majority after switch: {recovery} labels")
    print("Total log loss (mixture, frozen, adaptive):", losses.round(4))
    print(f"Maximum prefix excess vs better expert: {peak_excess:.8f} nats")
    if peak_excess > math.log(2) + 1e-9:
        raise AssertionError("Exceeded the immediate-feedback log-loss budget")


    if plot:
        import matplotlib.pyplot as plt

        weights, excess = np.array(history).T
        ticks = np.arange(1, len(weights) + 1)
        fig, axes = plt.subplots(2, 1, figsize=(7, 4), sharex=True, layout="constrained")
        axes[0].plot(ticks, weights, color="#175c92")
        axes[0].axhline(0.5, color="gray", linestyle=":")
        axes[0].set_ylabel("Adaptive weight")
        axes[1].plot(ticks, excess, color="#175c92")
        axes[1].axhline(math.log(2), color="#9e431c", linestyle="--", label="ln 2 budget")
        axes[1].legend(loc="lower right")
        axes[1].set(ylabel="Excess loss (nats)", xlabel="Labels observed")
        for ax in axes:
            ax.axvline(64, color="gray", linestyle="--")
        axes[0].set_title("A quiet prefix followed by a label-rule reversal at 64")
        fig.savefig(plot, dpi=155)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", metavar="PNG", help="also save the switch trace")
    run(parser.parse_args().plot)
