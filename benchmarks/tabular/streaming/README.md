# Streaming Tabular GBDT Benchmarks (`benchmarks/tabular/streaming/`)

**Tier 2 — Development Streaming Suites, Gram Holdout, & CI-Verified Theory Scripts.**

## Contents

| Files | Purpose | Verification Status |
| :--- | :--- | :--- |
| `run_mixture_switch.py`, `run_geometry_crossover.py` | Reproduce the Lean theorem checks against the Python implementation (`FrozenAdaptiveMixture` $\ln 2$ budget and regression contamination/geometry risk). | **CI-verified** via `tests/test_theory_reproductions.py` and linked from [`theory/README.md`](../../../theory/README.md). |
| `run_gram_regression.py`, `plot_gram_holdout.py`, `results_gram_seed{42,73}.json` | Paired comparison of `regression_mixture="gram"` vs. default Hedge across 5 held-out regression streams. | **Verified technical note** in [`docs/gram-regression.md`](../../../docs/gram-regression.md). |
| `run_streaming_benchmark.py`, `run_streaming_sota_extras.py`, `run_regression_drift_suite.py`, `results_*.json` | Core development classification and regression drift suites used during `v0.3`–`v0.4` design. | **Development suite.** See caveats below and in [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md). |
| `run_retrain_matrix.py`, `analyze_retrain_matrix.py`, `retrain_matrix/` | Periodic-retrain matrix (64 runs across 16 development streams). | **Development suite.** Retrained LightGBM received no online recalibration between retrains. |
| `run_headroom.py`, `headroom/` | Window-size, initialization-fraction, and $k$-neighbor sensitivity sweeps. | Internal sensitivity diagnostics. |
| `run_capymoa_sgbt_colab.py` | Colab script comparing against CapyMOA SGBT. | Uncalibrated baseline probabilities clipped at `1e-6`. |
| `plot_results.py` | Regenerates `assets/benchmarks/rma_*.png`. | Visualization helper. |

## Important Audit Caveats

- **Classification gains:** ~70% of the headline LogLoss reduction over bare frozen LightGBM is 2-parameter online Platt recalibration. Dropping all 7 residual experts moves 8-stream mean LogLoss from `0.3283` to `0.3332` (`+1.5%`).
- **`covertype` artifact:** The UCI file ordering creates 97.2% consecutive label autocorrelation after row 15,120; River `AMF` (`0.2267`) beats RMA (`0.2322`) here, and River `SRP` (`0.3789`) beats RMA (`0.3853`) on `insects_gradual`.
- **Uncalibrated streaming baselines:** River and CapyMOA baselines were scored on raw clipped probabilities without an online calibration layer.
- **Regression residual gains:** The local residual experts provide a real `1%–16%` (median ~5%) RMSE improvement over global recalibration on the 7 regression streams, though hourly streams lack lagged forecasting baselines and `elevators` adds 4,000 extra labeled rows not seen by the frozen model.

## Reproduce CI Theory Checks

```sh
python -m pip install -e ".[dev]"
pytest tests/test_theory_reproductions.py -v
```
