import numpy as np
import pytest

from residual_memory_adapter import SettledEvidenceMixer


def test_evidence_uses_settled_pairs_and_decays_to_prior():
    mix = SettledEvidenceMixer(half_life=10, prior_weight=0.5)
    groups = ["A", "B"]
    np.testing.assert_allclose(
        mix.predict(groups, [0.2, 0.2], [0.8, 0.8], 0), [0.5, 0.5]
    )
    mix.update(["A"], [0.2], [0.8], [1], now=5)
    np.testing.assert_allclose(mix.weights(groups, 5), [0.8, 0.5])
    np.testing.assert_allclose(mix.weights(groups, 15), [2 / 3, 0.5])
    mix.update(["A"], [0.2], [0.8], [0], now=15)
    np.testing.assert_allclose(mix.weights(groups, 15), [1 / 3, 0.5])
    with pytest.raises(ValueError):
        mix.update(["A"], [0.2], [0.8], [1], now=10)


def test_bad_feedback_is_atomic():
    mix = SettledEvidenceMixer()
    with pytest.raises(ValueError):
        mix.update(["A", "A"], [0.2, 0.2], [0.8, 1], [1, 1], 10)
    np.testing.assert_allclose(mix.weights(["A"], 0), [0.1])


def test_rejects_invalid_forecast_before_advancing_clock():
    mix = SettledEvidenceMixer()
    with pytest.raises(ValueError):
        mix.predict(["A"], [0.1], [np.nan], now=5)
    assert mix.predict(["A"], [0.1], [0.1], now=0)[0] == 0.1
