"""Group-specific mixing based on paired, settled binary log scores."""

import math

import numpy as np


class SettledEvidenceMixer:
    """Mix an anchor and a challenger using their original issued probabilities.

    Time is a nondecreasing settlement/decision clock in caller-defined units.
    Pass the same group keys at issue and settlement. A delayed label updates
    evidence only when observed. No label means no update. Single-owner state.
    """

    def __init__(self, half_life=24.0, prior_weight=0.1):
        if not math.isfinite(half_life) or half_life <= 0 or not 0 < prior_weight < 1:
            raise ValueError(
                "Expected positive finite half_life and 0 < prior_weight < 1"
            )
        self.half_life = half_life
        self.prior = math.log(prior_weight / (1 - prior_weight))
        self._state = {}
        self._clock = -math.inf

    def _advance(self, now):
        if not math.isfinite(now) or now < self._clock:
            raise ValueError("Expected nondecreasing finite time")
        self._clock = now

    def _score(self, group, now):
        score, then = self._state.get(group, (0.0, now))
        return score * 2 ** (-(now - then) / self.half_life)

    def weights(self, groups, now):
        keys = tuple(groups)
        unique = dict.fromkeys(keys)
        self._advance(now)
        weights = {
            g: 1 / (1 + math.exp(-np.clip(self.prior + self._score(g, now), -40, 40)))
            for g in unique
        }
        return np.array([weights[g] for g in keys])

    def update(self, groups, anchor, challenger, labels, now):
        """Update from aligned arrays saved at issue, using the actual label clock."""
        a, b, y = (np.asarray(v) for v in (anchor, challenger, labels))
        if (
            a.ndim != 1
            or a.shape != b.shape
            or a.shape != y.shape
            or len(groups) != len(y)
        ):
            raise ValueError("Expected aligned one-dimensional forecasts and labels")
        if not (
            np.isin(y, [0, 1]).all() and ((a > 0) & (a < 1) & (b > 0) & (b < 1)).all()
        ):
            raise ValueError(
                "Expected binary labels and probabilities strictly inside (0,1)"
            )
        gains = np.where(y, np.log(b) - np.log(a), np.log1p(-b) - np.log1p(-a))
        totals = {}
        for group, gain in zip(groups, gains):
            totals[group] = totals.get(group, 0.0) + gain
        self._advance(now)
        for group, total in totals.items():
            self._state[group] = (self._score(group, now) + total, now)

    def predict(self, groups, anchor, challenger, now):
        """Blend probabilities with weights learned from previously settled cases."""
        a, b = np.asarray(anchor), np.asarray(challenger)
        if a.shape != (len(groups),) or b.shape != a.shape:
            raise ValueError("Expected one forecast pair per group")
        if not ((a > 0) & (a < 1) & (b > 0) & (b < 1)).all():
            raise ValueError("Expected probabilities strictly inside (0,1)")
        w = self.weights(groups, now)
        return a + w * (b - a)
