# Decision-Model Colab Artifacts (`benchmarks/foundation/decision-models/`)

> [!WARNING]
> **Status: Tier 3 Exploratory Artifacts — Incomplete / Not Reproducible From Repo.**  
> This directory preserves the JSON and HTML outputs from external Colab runs associated with [`paper/decision-models/draft.md`](../../../paper/decision-models/draft.md).

## Preserved Files

- `colab_phase1_results.json`, `colab_phase1_chart.html` — Phase 1 proxy decision-model streams.
- `colab_phase2_results.json`, `colab_phase2_chart.html` — Phase 2 `Laya` early-stopping trajectory results.

## Blocking Audit Gaps (See [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md))

1. **Missing runner code:** No committed `.py` script in this repository loads the trajectory data or reproduces `colab_phase2_results.json`. `notebooks/decision_model_rma_colab.ipynb` has no committed cell outputs.
2. **Omitted trivial baseline:** On the Phase 2 early-stopping table, **`NoEarlyStop` achieves `44.68%` resolve rate**, which beats every adaptive early-stopping policy reported (including RMA at `42.67%`).
3. **Proxy models & synthetic shifts:** Four Phase 1 "frozen" streams are scikit-learn logistic regressions trained on precomputed embeddings rather than the named neural models, and the OpenSWE localized regression is a synthetic 85% label flip on one cluster.
4. **Hyperparameter & reporting drift:** Adapter hyperparameters (`meta_eta`, `meta_forgetting`) varied across runs, and the draft abstract merges best-of-v1/v2 metrics.
