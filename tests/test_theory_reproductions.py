"""Run the scripts that check the Lean results against the real implementation.

theory/README.md quotes their output, so these tests keep the quoted claims true.
"""

import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

STREAMING = Path(__file__).resolve().parent.parent / "benchmarks" / "tabular" / "streaming"


def _run(script):
    result = subprocess.run(
        [sys.executable, script], cwd=STREAMING, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_mixture_switch_stays_within_ln2_budget():
    """likelihood_identity / equal_prior_budget, on FrozenAdaptiveMixture over a real adapter."""
    out = _run("run_mixture_switch.py")
    excess = float(re.search(r"Maximum prefix excess vs better expert: ([\d.]+)", out).group(1))
    assert excess <= math.log(2) + 1e-9
    recovery = int(re.search(r"First adaptive majority after switch: (\d+) labels", out).group(1))
    assert 0 < recovery < 128


def test_geometry_crossover_matches_predicted_risk():
    """contamination_crossover / correlated_risk, using the library's candidate retriever."""
    out = _run("run_geometry_crossover.py")
    rows = re.findall(r"^(leaf|distance) (\d+) ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)$", out, re.M)
    assert len(rows) >= 4
    for _, _, tree_pred, tree_obs, raw_pred, raw_obs in rows:
        assert float(tree_obs) == pytest.approx(float(tree_pred), rel=0.03)
        assert float(raw_obs) == pytest.approx(float(raw_pred), rel=0.03)
    variances = re.findall(r"predicted variance ([\d.]+), observed ([\d.]+)", out)
    assert len(variances) == 2
    for predicted, observed in variances:
        assert float(observed) == pytest.approx(float(predicted), rel=0.03)
