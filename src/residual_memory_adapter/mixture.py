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


@dataclass(frozen=True)
class BatchForecastTicket:
    """Immutable prequential forecast ticket held until physical label settlement."""

    X: np.ndarray
    t: np.ndarray | float | None
    expert_preds: np.ndarray | None
    frozen: np.ndarray
    adaptive: np.ndarray
    mixture: np.ndarray


class DelayedSafetyEnvelope:
    """Tempered Fixed-Share Frozen-vs-Adaptive wrapper for delayed, batched streams.

    Heuristic batch/delayed counterpart to ``FrozenAdaptiveMixture`` for binary and
    regression streams where labels arrive late or in correlated batches. Unlike
    ``FrozenAdaptiveMixture`` (immediate labels) and ``BinaryLossBudget`` (arbitrary
    settlement order), this wrapper does not carry a formal worst-case log-loss
    guarantee when ``eta != 1`` or ``fixed_share_rate > 0``.

    - Uses a fixed inverse-temperature ``eta`` (default ``0.05``) to damp outer
      evidence updates under overlapping-horizon correlation or low-SNR noise.
    - Keeps a non-zero Fixed-Share wake-up rate (``fixed_share_rate > 0``) so the
      adaptive arm can regain weight after a quiet period.
    - Reduces to the exact immediate-feedback Bayesian rule when ``task='binary'``,
      ``eta=1.0``, ``fixed_share_rate=0.0``, and ``bs=1`` with zero delay.
    """

    def __init__(
        self,
        model: ResidualMemoryAdapter,
        eta: float = 0.05,
        fixed_share_rate: float = 1e-4,
        init_adaptive_weight: float = 0.5,
    ):
        if model.task not in ("binary", "regression"):
            raise ValueError(f"Unsupported model.task={model.task!r}")
        if not (0.0 < init_adaptive_weight < 1.0):
            raise ValueError("init_adaptive_weight must be strictly between 0 and 1")
        self.model = model
        self.eta = float(eta)
        self.fixed_share_rate = float(fixed_share_rate)
        self._log_odds = math.log(init_adaptive_weight / (1.0 - init_adaptive_weight))
        self._reg_var_ema: float | None = None

    @property
    def adaptive_weight(self) -> float:
        return float(expit(self._log_odds))

    def predict_batch(
        self,
        X: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, BatchForecastTicket]:
        """Issue mixture predictions and return a ticket to pass back upon label settlement."""
        X_arr = np.array(X, dtype=np.float32, copy=True)
        adaptive, diag = self.model.predict_with_diagnostics(X_arr, t=t)
        frozen = np.asarray(diag.get("base_pred", adaptive), dtype=np.float64)
        adaptive = np.asarray(adaptive, dtype=np.float64)
        if self.model.task == "binary":
            frozen = np.clip(frozen, 1e-12, 1.0 - 1e-12)
            adaptive = np.clip(adaptive, 1e-12, 1.0 - 1e-12)
        if self._log_odds >= 0.0:
            mixture = adaptive + float(expit(-self._log_odds)) * (frozen - adaptive)
        else:
            mixture = frozen + float(expit(self._log_odds)) * (adaptive - frozen)
        ticket = BatchForecastTicket(
            X=X_arr,
            t=t,
            expert_preds=diag.get("expert_preds"),
            frozen=frozen,
            adaptive=adaptive,
            mixture=mixture,
        )
        return mixture, ticket

    def observe_batch(
        self,
        ticket: BatchForecastTicket,
        y: np.ndarray,
        sample_ids: np.ndarray | list[int] | None = None,
    ) -> np.ndarray:
        """Ingest settled labels into the wrapped OnlineMNMK and update the outer safety weight."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        m = len(y_arr)
        upd_kwargs: dict[str, object] = {"t": ticket.t, "expert_preds": ticket.expert_preds}
        if sample_ids is not None:
            upd_kwargs["sample_ids"] = sample_ids
        ids = self.model.update(ticket.X, y_arr, **upd_kwargs)
        if m == 0:
            return ids

        if self.model.task == "binary":
            ll_f = y_arr * np.log(ticket.frozen) + (1.0 - y_arr) * np.log1p(-ticket.frozen)
            ll_a = y_arr * np.log(ticket.adaptive) + (1.0 - y_arr) * np.log1p(-ticket.adaptive)
            delta = float(np.sum(ll_a - ll_f))
        else:
            se_f = (ticket.frozen - y_arr) ** 2
            se_a = (ticket.adaptive - y_arr) ** 2
            batch_mse = max(float(np.mean(se_f)), 1e-6)
            if self._reg_var_ema is None:
                self._reg_var_ema = batch_mse
            else:
                self._reg_var_ema = 0.95 * self._reg_var_ema + 0.05 * batch_mse
            delta = float(np.sum(se_f - se_a)) / (2.0 * self._reg_var_ema)

        self._log_odds += self.eta * delta
        if self.fixed_share_rate > 0.0:
            wa_new = float(expit(np.clip(self._log_odds, -35.0, 35.0)))
            eps = 1.0 - (1.0 - self.fixed_share_rate) ** m
            wa_mix = float(np.clip((1.0 - eps) * wa_new + 0.5 * eps, 1e-12, 1.0 - 1e-12))
            self._log_odds = math.log(wa_mix / (1.0 - wa_mix))
        return ids

