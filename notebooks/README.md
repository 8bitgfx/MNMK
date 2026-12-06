# Notebooks

| File | Purpose | Status & Caveats |
| :--- | :--- | :--- |
| [`rma_streaming_benchmark.ipynb`](rma_streaming_benchmark.ipynb) | Interactive streaming GBDT walkthrough for Google Colab / Jupyter. | Runnable walkthrough over development streams; see [`docs/standards-and-gaps.md`](../docs/standards-and-gaps.md) for recalibration and dataset caveats. |
| [`build_decision_rma_notebook.py`](build_decision_rma_notebook.py) | Generator script that builds `decision_model_rma_colab.ipynb`. | Utility script for the exploratory decision-model track. |
| [`decision_model_rma_colab.ipynb`](decision_model_rma_colab.ipynb) | Exploratory Colab notebook for the decision-model / `Laya` track. | **No committed cell outputs.** The standalone trajectory runner for `benchmarks/foundation/decision-models/colab_phase2_results.json` is not yet committed in-repo; do not treat as a verified reproduction artifact. |
| [`build_socratic_killtest_notebook.py`](build_socratic_killtest_notebook.py) | Generator script that builds `socratic_guardrail_and_laya_colab.ipynb`. | Utility script for the PR #25 guardrail and `Laya` kill-test suite. |
| [`socratic_guardrail_and_laya_colab.ipynb`](socratic_guardrail_and_laya_colab.ipynb) | Exploratory Colab T4 notebook for guardrail hot-patching, orthogonal collapse diagnostics, and `Laya` kill-tests. | Tier 3 exploratory notebook; recorded outputs live in [`benchmarks/foundation/socratic-killtest/`](../benchmarks/foundation/socratic-killtest/). |
