import math

import numpy as np
import pytest

from residual_memory_adapter import FrozenAdaptiveMixture


class RecordedExperts:
    task = "binary"

    def __init__(self):
        self.updated = []

    def predict_with_diagnostics(self, X, t=None):
        p, q = X[0]
        return [q], {"base_pred": [p], "expert_preds": X.T.copy()}

    def update(self, X, y, t=None, expert_preds=None):
        np.testing.assert_array_equal(X.T, expert_preds)
        self.updated.append((X.copy(), y.item(), t))


def test_log_loss_identity_every_prefix_including_recovery_from_underflow():
    model = RecordedExperts()
    wrapper = FrozenAdaptiveMixture(model)
    losses = np.zeros(3)
    for label in [0] * 120 + [1] * 250:
        forecast = wrapper.predict_one(np.array([0.001, 0.999]))
        probs = np.array([forecast.mixture, forecast.frozen, forecast.adaptive])
        losses -= np.log(probs if label else 1 - probs)
        wrapper.observe(label)
        expected = math.log(2) - np.logaddexp(-losses[1], -losses[2])
        assert losses[0] == pytest.approx(expected, abs=1e-9, rel=0)
    assert wrapper.adaptive_weight > 0.999
    assert len(model.updated) == 370


def test_protocol_preserves_pending_row_and_forecast():
    model = RecordedExperts()
    wrapper = FrozenAdaptiveMixture(model)
    with pytest.raises(RuntimeError):
        wrapper.observe(1)
    row = np.array([0, 1])
    prediction = wrapper.predict_one(row, t=8)
    assert prediction.mixture == pytest.approx(0.5)
    assert 0 < prediction.frozen < prediction.adaptive < 1
    row[:] = 0
    with pytest.raises(RuntimeError):
        wrapper.predict_one(row)
    with pytest.raises(ValueError):
        wrapper.observe(2)
    wrapper.observe(1)
    np.testing.assert_array_equal(model.updated[0][0], [[0, 1]])
    assert model.updated[0][1:] == (1, 8)
    with pytest.raises(ValueError):
        wrapper.predict_one([[0, 1]])
    with pytest.raises(ValueError):
        wrapper.predict_one([float("nan"), 0.1])


def test_rma_enabled_and_disabled_forecasts():
    import lightgbm as lgb
    from residual_memory_adapter import ResidualMemoryAdapter

    rng = np.random.default_rng(42)
    features = rng.normal(size=(128, 2))
    base = lgb.train(
        {"objective": "binary", "verbosity": -1, "num_threads": 1},
        lgb.Dataset(features, label=features[:, 0] > 0),
        num_boost_round=4,
    )
    online = ResidualMemoryAdapter(base, features, task="binary", window_size=128)
    wrapper = FrozenAdaptiveMixture(online)
    for t, row in enumerate(features[:12]):
        if t == 3:
            online.disable()
        if t == 6:
            online.enable()
        p, diag = online.predict_with_diagnostics(row[None, :], t=t)
        issued = wrapper.predict_one(row, t=t)
        assert issued.adaptive == pytest.approx(p[0])
        if diag["enabled"]:
            assert issued.frozen == pytest.approx(diag["base_pred"][0])
        else:
            assert issued.frozen == issued.adaptive
        wrapper.observe(int(row[0] <= 0))
    assert online.n_updates_ == 12
