# Financial Market Benchmarks (`benchmarks/tabular/finance/`)

This directory contains **two distinct evaluation tiers**:

1. **Locked Transfer Audit — [`market-budget.md`](market-budget.md)** (`run_market_budget.py`, `plot_market_budget.py`, `market-budget-protocol.md`, `market_budget_results.json`):
   - Preregistered local test of `BinaryLossBudget` across 8 instruments × 2 binary tasks (42,196 forecasts).
   - **Result:** A training-period constant probability beat budgeted RMA on **8/8 directional forecasts**; frozen trees beat budgeted RMA on 6/8 non-FX large-move tasks; `BinaryLossBudget` enforced the $\ln 2$ ceiling on all 16 streams (`0.693147162` max excess).
2. **Development Finance Suite (Suite F)** (`run_finance_benchmark.py`, `real_market_data.py`, `run_capymoa_finance_colab.py`, `plot_finance_results.py`, `results_finance_sota.json`, `results_capymoa_finance.json`):
   - Single-seed chronological streams across US equities, crypto hourly bars, and FRED credit spreads.
   - Outputs `assets/benchmarks/finance_overview.png` and `assets/benchmarks/finance_regimes.png`.

## Audit Caveats (Development Suite F)

- **Baseline corrections:** On `equity_tail_risk_alert`, River `AMF` (`0.5049`) beats frozen LightGBM (`0.5157`). On `fred_credit_spread_macro` (540 rows covering 2024–2026, not 2010–2026), River `ARF` (`0.2703`) beats both frozen (`0.3512`) and RMA (`0.3222`).
- **Missing standard baselines & uncertainty:** Remaining gains are modest (`1%–3%`), single-seed, with no confidence intervals and no HAR/EWMA volatility baselines. CapyMOA SGBT was scored on uncalibrated probabilities.
- Full details in [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md).

## Reproduce Locked Market-Budget Audit

```sh
python -m pip install -e ".[dev]" matplotlib
python benchmarks/tabular/finance/run_market_budget.py
python benchmarks/tabular/finance/plot_market_budget.py
```
