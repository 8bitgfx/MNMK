from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from residual_memory_adapter.acquisition import verification_values


def test_value_can_favor_shared_errors_over_a_better_direct_choice():
    # 0.17 is the better individual inspection. Past demand suggests the
    # other leaf has many cases whose action flips on either side of 1/6.
    direct, spill = verification_values([0.17, 0.12], [1, 2], [1 / 6] * 20, [2] * 20)
    assert direct.argmax() == 0
    assert (direct + spill).argmax() == 1
    assert spill[0] == 0
    # At the threshold the two branches switch between miss and false-alarm costs.
    p = 0.12
    assert spill[1] == pytest.approx(20 * 6 * p * (1 - p) / 8)


def test_no_decision_change_has_zero_value():
    direct, spill = verification_values([0, 1, 0.3], [1, 1, 1], [0.9, 0.95], [1, 1])
    np.testing.assert_allclose(direct, [0, 0, 0.7])
    np.testing.assert_allclose(spill, 0, atol=1e-14)


def test_input_contract():
    with pytest.raises(ValueError):
        verification_values([np.nan], [1], [], [])
    with pytest.raises(ValueError):
        verification_values([0.2], [], [], [])


def test_early_label_clock_and_matched_receipts():
    path = Path(__file__).resolve().parents[1] / "benchmarks/heldout/acquisition/replay.py"
    spec = spec_from_file_location("acquisition_replay", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(73)
    reference = rng.normal(size=(100, 3))
    model = lgb.LGBMClassifier(n_estimators=12, num_leaves=4, verbosity=-1, n_jobs=1)
    model.fit(reference, reference[:, 0] > 0)
    x = rng.normal(size=(500, 3))
    y = (x[:, 1] > 0).astype(int)
    bins = np.repeat(np.arange(25), 20)

    def run(labels, policy, **kwargs):
        return module.replay(model, reference, x, labels, bins, policy, **kwargs)

    chosen, blocks, p = run(y, "value")
    assert len(chosen) == 25
    assert all(row["verification"] == 0.25 for row in blocks.values())
    # Flip an ordinary label. Neither choices nor forecasts can change before b+4.
    changed = y.copy()
    hidden = next(i for i in np.flatnonzero(bins == 16) if i != chosen[16])
    changed[hidden] ^= 1
    choices, _, revised = run(changed, "value")
    np.testing.assert_array_equal(p[bins < 20], revised[bins < 20])
    assert all(chosen[b] == choices[b] for b in range(20))
    assert np.any(p[bins >= 20] != revised[bins >= 20])
    # Flip the expedited label. Its own bin must be identical.
    changed = y.copy()
    changed[chosen[16]] ^= 1
    choices, _, revised = run(changed, "value")
    np.testing.assert_array_equal(p[bins == 16], revised[bins == 16])
    assert choices[16] == chosen[16]
    assert np.any(p[bins == 17] != revised[bins == 17])
    matched, _, blind = run(y, "blind", forced=chosen)
    np.testing.assert_array_equal(blind, run(y, "none")[2])
    assert matched == chosen


def test_value_ceiling_and_direct_enumeration():
    # Form a consistent binary joint distribution and enumerate both actions.
    for p in (0.02, 0.2, 0.55, 0.98):
        for q in (0.001, 1 / 6, 0.4, 0.99):
            k = min(1 / 8, q / p, (1 - q) / (1 - p))
            cov = k * p * (1 - p)
            joint11 = p * q + cov
            joint01 = q - joint11
            costs = min(5 * joint11, p - joint11) + min(5 * joint01, 1 - p - joint01)
            _, spill = verification_values([p], [0], [q], [0])
            assert spill[0] == pytest.approx(min(5 * q, 1 - q) - costs, abs=1e-14)
            assert spill[0] <= 6 * cov + 1e-14
            if q == 1 / 6:
                assert spill[0] == pytest.approx(6 * cov)
