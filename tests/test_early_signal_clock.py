"""Perturb hidden observations and verify replay features cannot see them."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd


def test_outage_features_respect_both_release_clocks():
    script = Path(__file__).resolve().parents[1] / "benchmarks/heldout/early-signals/run.py"
    spec = spec_from_file_location("early_signal_run", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    index = pd.date_range("2020-01-01", periods=80, freq="h")
    target = pd.Series(np.arange(80, dtype=float), index=index)
    peer = target.to_frame("peer")
    _, release, last, original = module.features(target, peer)
    changed = target.copy()
    changed.iloc[24:48] += 10000
    _, _, _, amended = module.features(changed, peer)
    assert np.all(release[24:48] == 48) and np.all(last[24:48] == 23)
    for arm, check in zip(original, amended):
        np.testing.assert_array_equal(arm[:48], check[:48])
    assert original[0][48, 6] != amended[0][48, 6]
    future = peer.copy()
    future.iloc[36:] += 123
    _, _, _, amended = module.features(target, future)
    np.testing.assert_array_equal(original[1][:37], amended[1][:37])
    assert original[1][37, -4] != amended[1][37, -4]
