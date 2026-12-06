# Exploratory Socratic Kill-Test Artifacts (`benchmarks/foundation/socratic-killtest/`)

**Tier 3 — Exploratory Colab T4 Suite (merged via PR #25).**

Preserves the recorded Colab T4 JSON and HTML chart from the guardrail hot-patching and `Laya` early-stopping kill-test run:

- `socratic_killtest_results.json`
- `socratic_killtest_chart.html`

Generated from [`notebooks/socratic_guardrail_and_laya_colab.ipynb`](../../../notebooks/socratic_guardrail_and_laya_colab.ipynb) (built via [`notebooks/build_socratic_killtest_notebook.py`](../../../notebooks/build_socratic_killtest_notebook.py)). Note that the run killed the `Laya` early-stopping hypothesis (`N8`) and identified guardrail and collapse-diagnostic boundaries (`N9`); see [`docs/archive/v05-triage/v05-negative-results.md`](../../../docs/archive/v05-triage/v05-negative-results.md) and [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md).
