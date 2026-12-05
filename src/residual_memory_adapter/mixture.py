"""A sequential Bayesian mixture of frozen and adaptive binary predictions."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import expit

from .online import ResidualMemoryAdapter


@dataclass(frozen=True)
class BinaryForecast:
    """Probabilities of class one for the issued forecast and its comparators."""

    mixture: float
    frozen: float
    adaptive: float


class FrozenAdaptiveMixture:
    """Wrap an ResidualMemoryAdapter classifier for immediate, single-row feedback.

    Alternate predict_one and observe. Give this object sole ownership of updates
    to the underlying model during a stream. The budget applies to the clipped
    component probabilities in BinaryForecast, starting at wrapper creation.
    """

    def __init__(self, model: ResidualMemoryAdapter):
        if model.task != "binary":
            raise ValueError("FrozenAdaptiveMixture requires a binary model")
        self.model = model
        self._log_odds = 0.0
        self._pending = None

    @property
    def adaptive_weight(self) -> float:
        return float(expit(self._log_odds))

    def predict_one(self, row: np.ndarray, t: float | None = None) -> BinaryForecast:
        if self._pending is not None:
            raise RuntimeError("Observe the previous label before predicting again")
        row = np.array(row, dtype=np.float32, copy=True)
        if row.ndim != 1:
            raise ValueError("Expected one feature vector")
        features = row.reshape(1, -1)
        adaptive, diag = self.model.predict_with_diagnostics(features, t=t)
        # A disabled model issues the frozen forecast for both components.
        frozen = diag.get("base_pred", adaptive)
        p = float(frozen[0])
        q = float(adaptive[0])
        if not (math.isfinite(p) and math.isfinite(q)):
            raise ValueError("Expected finite component predictions")
        p, q = np.clip([p, q], 1e-12, 1.0 - 1e-12)
        # Interpolate from the heavier component to keep the forecast in range.
        if self._log_odds >= 0:
            mixture = q + expit(-self._log_odds) * (p - q)
        else:
            mixture = p + self.adaptive_weight * (q - p)
        forecast = BinaryForecast(float(mixture), float(p), float(q))
        self._pending = features, t, diag.get("expert_preds"), forecast
        return forecast

    def observe(self, label: int) -> None:
        if self._pending is None:
            raise RuntimeError("Call predict_one before observing a label")
        if label not in (0, 1):
            raise ValueError("Expected binary label 0 or 1")
        features, t, experts, forecast = self._pending
        if label:
            increment = math.log(forecast.adaptive) - math.log(forecast.frozen)
        else:
            increment = math.log1p(-forecast.adaptive) - math.log1p(-forecast.frozen)
        self.model.update(features, np.array([label]), t=t, expert_preds=experts)
        self._log_odds += increment
        self._pending = None
