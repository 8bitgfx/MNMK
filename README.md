<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/wordmark-dark.png">
    <img alt="Residual Memory Adapter" src="assets/brand/wordmark-light.png" width="420">
  </picture>
</p>

<p align="center"><b>Fix drift. Keep the model.</b><br>A removable adapter that corrects a frozen LightGBM, CatBoost or XGBoost model<br>from a memory of its recent errors, and does nothing when there is nothing to fix.</p>

<p align="center">
  <a href="https://github.com/aviadr1/residual-memory-adapter/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/aviadr1/residual-memory-adapter/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="v0.4.0" src="https://img.shields.io/badge/version-0.4.0-111214">
  <a href="https://colab.research.google.com/github/aviadr1/residual-memory-adapter/blob/main/notebooks/rma_streaming_benchmark.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-111214"></a>
</p>

```bash
pip install git+https://github.com/aviadr1/residual-memory-adapter.git
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/bento-dark.png">
    <img alt="Residual Memory Adapter results: -41.7% mean LogLoss on 7 drifting streams with -0.8% on 2 zero-drift controls, versus River ARF -36.2% / +57.9% and LGBM.refit -34.1% / +21.2%; 0 material losses in 64 runs against LightGBM given the same retraining; disable() and evict(ids) are exact; global recalibration gives about 70% of the gain; runs on CPU at 0.24-0.60 ms per row" src="assets/readme/bento-light.png" width="830">
  </picture>
</p>

## Use it

```python
from residual_memory_adapter import ResidualMemoryAdapter

# Wrap a frozen, already-audited model. Binary classification or regression.
rma = ResidualMemoryAdapter(frozen_model, X_init, task="binary", cat_features=cat_cols, window_size=5000)

# Prequential loop: predict, then learn from labels when they arrive (late labels are fine).
probs, diag = rma.predict_with_diagnostics(X_batch, t=t_batch)
ids = rma.update(X_batch, y_batch, t=t_batch, expert_preds=diag["expert_preds"])

rma.evict(ids[:50])  # forget specific rows exactly (poisoned or revoked labels)
rma.disable()        # return the exact frozen model's predictions
```

Before the rename, `ResidualMemoryAdapter` was `OnlineMNMK` and the package was `mnmk`. Both old names still import.

For regression, `regression_mixture="gram"` learns from which experts make complementary errors. It reduced mean per-stream RMSE against default RMA by 0.82% and 1.31% across five held-out datasets at two model seeds. [Results, limitations and usage](docs/gram-regression.md).

For low-SNR or delayed-settlement streams (such as 5-day financial markets or overlapping 24-hour bars), wrap the adapter in `DelayedSafetyEnvelope(rma, eta=0.05, fixed_share_rate=1e-4)` and pass back the returned `BatchForecastTicket` when labels settle.

For binary predictions with delayed or batched labels, `BinaryLossBudget(2)` can cap the served stream's **total excess log loss at ln 2** relative to the probabilities issued by the frozen model. It reserves for both outcomes before returning each prediction. This is opt-in and applies across a single live ledger. [API example, proof, and delayed-feedback comparisons](benchmarks/early/README.md#how-do-i-serve-a-budgeted-prediction).

On two sensor networks, fresh peers reduced RMA's outage-hour RMSE by 63% and 17%. Ridge regression with the same inputs scored better on both. [Protocol, chart and full results](benchmarks/early/README.md).

Runnable versions of this loop, on a synthetic drifting stream, are in [`examples/`](examples/): [`lightgbm_quickstart.py`](examples/lightgbm_quickstart.py) (classification and regression) and [`catboost_quickstart.py`](examples/catboost_quickstart.py). Install the extras for your base model first, for example `pip install "residual-memory-adapter[lgbm,catboost] @ git+https://github.com/aviadr1/residual-memory-adapter.git"`. CI runs both scripts from the built wheel on Linux, Windows and macOS.

## What it is

Production tabular models are usually frozen and audited. When the data drifts, the usual fixes each break something:

| Option | Adapts to drift | Base model untouched | Exact rollback | Exact unlearning | Harm when nothing drifts |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Periodic retraining on recent rows | slowly | no, new model to re-audit | keep the old file | retrain | +8.9% LogLoss |
| Periodic retraining on all rows | slowly | no, new model to re-audit | keep the old file | retrain | −9% (better) |
| In-place refit (`LGBM.refit`) | yes | no | no | no | +21.2% |
| Streaming ensemble (River ARF) | yes | replaces it | no | no | +57.9% |
| **Residual Memory Adapter** | **yes** | **yes** | **`disable()`** | **`evict(ids)`** | **−0.8% (better)** |

The harm column is the mean LogLoss change against the frozen model on two zero-drift controls (`house_16H`, 118-feature `nomao`). Retraining on all rows is the strongest option when nothing drifts, and the adapter can sit on top of it: see [With and without retraining](#with-and-without-retraining).

The adapter is in the same family as LoRA adapters and kNN-LM. Like an adapter, it sits beside a frozen model and can be removed. Like kNN-LM, it reads a memory at prediction time. Unlike either, it needs no gradient training. It is nonparametric and closed-form, and it runs on CPU.

## How it works

```mermaid
flowchart TD
  X[Query x] --> B[Frozen model: base margin m0]
  L[Labelled rows arrive, possibly late] --> M[Memory of recent residuals y - m0]
  B --> G[Global correction: recency-weighted recalibration]
  M --> G
  M --> R[Retrieve similar past rows, using the model's own leaves and split gains]
  R --> Lc[Local correction: robust local likelihood fit]
  G --> Lc
  B --> W{Mix experts, frozen model included, weighted by recent loss}
  G --> W
  Lc --> W
  W --> P[Prediction]
```

1. **Memory.** Every labelled row goes into a bounded window as a residual against the frozen model. `evict(ids)` deletes rows from that window. Nothing is ever written into the model.
2. **Two scales of correction.** A global recalibrator removes shifts that affect everyone, such as a changed base rate. A local fit then corrects only the neighbourhood of the query. Neighbours come from the frozen model's own leaf co-occurrence and gain-weighted distance. Two "escape" experts also use plain isotropic distance, for drift that rotates away from the model's original splits.
3. **Abstention.** The frozen model is one of the experts. A tempered fixed-share mixture (SafeBayes) moves weight away from it only when the corrections have been earning it. When nothing has drifted, the frozen model keeps the weight, which is why the zero-drift controls show no harm.
4. **Late labels.** When labels lag behind queries, the adapter widens its uncertainty in proportion to recent drift speed (MacKay's probit approximation). The result is exactly unchanged when there is no lag or no drift.

## Guarantees

- **Classification loss budget.** Wrap a binary adapter in `FrozenAdaptiveMixture` when labels arrive one at a time with no delay. Its cumulative log loss is then at most ln 2 nats above whichever of the frozen model and the adapter did better over the same prefix. The bound is proven in Lean and checked in CI. It does not cover delayed or batched labels. [API example and switch-recovery experiment](theory/README.md#a-loss-budget-for-immediate-feedback-classification).
- **Delayed and batched safety wrapper (`DelayedSafetyEnvelope`).** Generalizes `FrozenAdaptiveMixture` to delayed, batched binary and regression streams via SafeBayes tempering and continuous-time Fixed-Share wake-up. Reduces to the exact Bayesian rule at `eta=1.0`, `fixed_share_rate=0.0`, `bs=1` with zero delay (empirical safety wrapper; Lean proof under delay is next).
- **Regression.** When a local correction is worth the label noise it adds, and how much error delayed feedback can force: [bounds and Lean proofs](theory/README.md).
- **Design bounds (not used by the adapter yet).** Optimal shrinkage, neighbor weights, expert mixing from error products, and when a trend expert pays off: [design bounds](theory/design-bounds.md). These are proven but not implemented.

[Which proofs describe which code, and how CI checks each link](theory/README.md#how-the-proofs-connect-to-the-code).

## Where the gain comes from

Most of the improvement comes from the simple global recalibration, and the local memory adds the rest. Across the 9 binary streams, global recalibration alone takes mean LogLoss from `0.5524` to about `0.40`, and the full adapter reaches `0.3379`. That puts roughly 70% of the gain at the global scale.

The local memory matters most where drift is local:

| Stream | Frozen | Global only | Full adapter | What drifted |
| :--- | :---: | :---: | :---: | :--- |
| `covertype` | 0.6276 | 0.4247 | **0.2322** | one region of a spatial transect |
| `insects_abrupt` | 0.7141 | 0.4750 | **0.3816** | sudden temperature change |
| `electricity` | 0.6375 | 0.4994 | **0.4558** | 30-minute market prices |
| `bank_marketing` | 0.5620 | 0.2664 | **0.2498** | mostly a global base-rate shift |

The tree-leaf similarity helps, but only modestly. On the static benchmarks it beats plain kNN on residuals by 0.003 to 0.009 LogLoss, and it loses on `kin8nm`.

## Results

On the published NYC flight dataset, retraining plus RMA found 10,195 late flights at 40,658 review slots, versus 9,781 for global recalibration. Our evidence-based challenge rule gained 3.90%, below its 10% target. On European payment cards, setting `lag_anchor="frozen"` reduced RMA's delayed-feedback log loss from .14406 to .00789. The original frozen tree with transaction-only inputs still found the most frauds at fixed review capacity. [Methods, independent BankSim transfer and all comparisons](benchmarks/queues/README.md).

Can RMA choose which label to verify early? On two timestamped UCI archives, expedited labels improved later decisions slightly, but purchasing one every bin cost more than the errors avoided. A simple price threshold did better in the occupancy replay. [Protocol, comparisons, proofs and reproduction](benchmarks/acquisition/README.md).


All numbers use one default configuration with no tuning, evaluated prequentially. Raw logs are in [`benchmarks/streaming/`](benchmarks/streaming/) and [`benchmarks/finance/`](benchmarks/finance/).

### Binary classification, 9 real streams (LogLoss, lower is better)

| Stream | Frozen LGBM | `LGBM.refit` | River ARF | **Adapter** |
| :--- | :---: | :---: | :---: | :---: |
| `electricity` | 0.6375 | 0.4911 | 0.4841 | **0.4558** |
| `airlines` | 0.6144 | 0.5809 | 0.5932 | **0.5734** |
| `bank_marketing` | 0.5620 | 0.2674 | 0.2738 | **0.2498** |
| `insects_abrupt` | 0.7141 | 0.4089 | 0.3907 | **0.3816** |
| `insects_gradual` | 0.8896 | 0.4652 | **0.3818** | 0.3853 |
| `covertype` | 0.6276 | 0.3997 | 0.4020 | **0.2322** |
| `churn_burst` | 0.5761 | 0.4318 | 0.4225 | **0.4151** |
| `house_16H` (no drift) | 0.2547 | 0.2810 | 0.3433 | **0.2535** |
| `nomao` (no drift, 118 features) | 0.0956 | 0.1262 | 0.1730 | **0.0945** |
| **Mean** | 0.5524 | 0.3836 | 0.3849 | **0.3379** |

<p align="center">
  <img alt="Suite A: 9 streaming benchmarks and the drift-recovery versus zero-drift-harm Pareto frontier" src="assets/benchmarks/rma_suite_a_overview.png" width="830">
</p>

### Regression, 7 real temporal streams (RMSE, lower is better)

On all 7, the adapter beats River ARF, SRP and AMF, periodic retraining on recent rows, and global linear recalibration. LightGBM retrained on **all** labels so far beats the frozen-base adapter on `Elevators` (by 3–7%) and slightly on `King_County_Houses`; the adapter on top of that retrained model beats both. See [With and without retraining](#with-and-without-retraining).

| Stream | Frozen LGBM | Best other method | **Adapter** | vs frozen |
| :--- | :---: | :---: | :---: | :---: |
| `Bike_Sharing_Demand` | 115.72 | 66.77 (global recal) | **58.31** | −49.6% |
| `NYC_Yellow_Taxis` | 5.407 | 4.856 (global recal) | **4.401** | −18.6% |
| `UK_Air_Quality_PM10` | 7.532 | 7.238 (River AMF) | **6.165** | −18.2% |
| `Toulouse_Bikes` | 6.244 | 5.912 (River SRP) | **5.378** | −13.9% |
| `Elevators` (no drift) | 2.563 | 2.551 (global recal) | **2.454** | −4.3% |
| `Online_News_Popularity` | 0.921 | 0.894 (global recal) | **0.885** | −4.0% |
| `King_County_Houses` | 135.72 | 133.93 (global recal) | **130.96** | −3.5% |

### Real financial markets, 7 chronological streams (2010–2026, exact settlement lag)

Every target is held back until physical settlement (5 trading days for US equities / macro credit / FRED OAS; 24 hours / 96 overlapping rows for Binance hourly crypto). Under real settlement delay and low SNR, mutating/streaming tree baselines (`Wt-Retrain`, `LGBM.refit`, River `ARF`/`SRP`/`AMF`, and Java CapyMOA `SGBR`/`SOKNL`/`SGBT`) degrade +5% to +39% worse than the frozen model.

| Real financial stream | Frozen LGBM | River `SRP` | Java CapyMOA (Colab) | **Adapter** | **`+ DelayedSafetyEnvelope`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `us_equities_vol_panel` *(5d, RMSE ↓)* | 0.4684 | 0.4946 | `SGBR 0.5199` / `SOKNL 0.5317` | **0.4545 (−3.0%)** | 0.4569 (−2.5%) |
| `macro_credit_bonds_vol` *(5d, RMSE ↓)* | 0.4413 | 0.4841 | `SGBR 0.5046` / `SOKNL 0.5264` | 0.4313 (−2.3%) | **0.4309 (−2.4%)** |
| `crypto_hourly_vol` *(24h lag, RMSE ↓)* | 0.4358 | 0.6043 | — | 0.4409 (+1.2%) | **0.4299 (−1.4%)** |
| `fred_credit_spread_macro` *(5d, RMSE ↓)* | 0.3512 | 0.3273 | — | **0.3222 (−8.3%)** | 0.3360 (−4.3%) |
| `equity_tail_risk_alert` *(5d, LL ↓ / AUC ↑)* | 0.5157 / .767 | 0.5262 | `SGBT 2.9354 / .697` | **0.5039 / .774** | 0.5042 / **.774** *(ECE .0135)* |
| `crypto_extreme_move_alert` *(24h, LL ↓)* | **0.4111** | 0.5527 | — | 0.4261 (+3.6%) | 0.4144 (+0.8%) |
| `equity_cross_sectional_alpha` *(low-SNR, LL ↓)* | **0.6929** | 0.7435 | `SGBT 3.3826 / .499` | 0.6984 (+0.79%) | **0.6931 (+0.02%)** |

<p align="center"><img alt="Suite F: Real financial markets under exact physical settlement lag" src="assets/benchmarks/online_mnmk_finance_overview.png" width="830"></p>

An eight-instrument transfer test compared the delayed binary loss budget with frozen and simple forecasts on crypto, ETFs, stocks and spot FX. The historical up rate beat budgeted RMA on direction for all eight instruments. The strongest improvement over frozen was for large moves in EUR/USD, where a rolling event rate still scored better. [Results, intervals and replay protocol](benchmarks/finance/market-budget.md).
<p align="center"><img alt="Suite F: Macro crisis timeline (2014-2026), Java CapyMOA showdown, and 6 of 6 model-agnostic finance parity" src="assets/benchmarks/online_mnmk_finance_regimes.png" width="830"></p>

<details>
<summary>More charts: regression, delayed labels, LightGBM / CatBoost / XGBoost parity, component ablation</summary>

<p align="center"><img alt="Regression: 7 real temporal streams and 9 of 9 model-agnostic wins" src="assets/benchmarks/rma_regression_7datasets.png" width="830"></p>
<p align="center"><img alt="Delayed-feedback sweep with lag tempering" src="assets/benchmarks/rma_regression_and_delay.png" width="830"></p>
<p align="center"><img alt="Model-agnostic parity across LightGBM, CatBoost and XGBoost, and the component ablation" src="assets/benchmarks/rma_model_agnostic_ablation.png" width="830"></p>

Across LightGBM, CatBoost and XGBoost base models, the adapter improves on the frozen model in 12 of 12 binary, 9 of 9 temporal regression, and 6 of 6 financial market runs. Full tables and the ablation are in [`docs/PAPER_OUTLINE.md`](docs/PAPER_OUTLINE.md).

</details>

## With and without retraining

The fair question is not "adapter or retraining" but whether the adapter helps whatever retraining you already do. We ran LightGBM and the adapter under three policies: never retrain, retrain every 10 batches on all labels so far, and retrain every 10 batches on the most recent window. Each adapter arm wraps exactly the model its LightGBM arm uses; disabling the adapter reproduces that model's predictions, and the benchmark asserts it at every retrain.

16 streams (the 9 binary and 7 regression streams above), frozen model trained on the first 25% or 50% of each stream, seeds 42 and 73: 4 configurations, 64 runs per comparison. A **material** difference is at least 3% with a 95% paired block-bootstrap interval that excludes zero, a threshold fixed before the runs.

| Comparison | Adapter wins | Ties | Adapter losses | Median change |
| :--- | :---: | :---: | :---: | :---: |
| Adapter vs LightGBM, neither retrained | 53 | 11 | **0** | −18% |
| Adapter vs LightGBM, both retrained on all labels | 45 | 19 | **0** | −16% |
| Adapter vs LightGBM, both retrained on recent labels | 45 | 19 | **0** | −15% |
| Adapter (never retrained) vs LightGBM retrained on recent labels | 55 | 9 | **0** | −16% |
| Adapter (never retrained) vs LightGBM retrained on all labels | 39 | 16 | 9 | −15% |
| Adapter on a retrained model vs adapter on the frozen model | 18 | 44 | 2 | −1% |

- Given the same retraining, the adapter never loses materially, and the median gain stays around 15–18%. It is not a substitute for retraining; it adds to it.
- The 9 losses in the fifth row are the three calm streams (`nomao`, `house_16H`, `Elevators`), where a model retrained on more labels keeps improving and local corrections cannot match that. Retrain the base and keep the adapter on top.
- Retraining the model under the adapter changes the adapter's error by only about 1% (median); most of what retraining adds, the adapter already captures.

To retrain, move the adapter onto the new model with `rebase`. Refill memory from rows the new model did not train on (its early-stopping tail), and the learned expert weights carry over:

```python
new_model = retrain(X_seen[:cut], y_seen[:cut])          # hold out the most recent rows
rma.rebase(new_model, X_ref, X_mem=X_seen[cut:], y_mem=y_seen[cut:], t_mem=t_seen[cut:])
```

Restarting the weights at each retrain, as earlier versions of the benchmark did, cost up to 3% on calm streams. With `rebase`, the adapter matches or beats its retrained LightGBM in 61 of 64 runs; the other 3 are within 0.3%.

These 16 streams were also used to develop the method, so they are development data, not a held-out test. Per-stream tables: [`benchmarks/streaming/retrain_matrix/analysis.md`](benchmarks/streaming/retrain_matrix/analysis.md) · reproduce with [`run_retrain_matrix.py`](benchmarks/streaming/run_retrain_matrix.py) and [`analyze_retrain_matrix.py`](benchmarks/streaming/analyze_retrain_matrix.py).

## Limits

- **Calm streams without retraining.** On streams that do not drift, a LightGBM retrained on all labels beats the adapter on a never-retrained model by 1–16%. Retrain the base and use `rebase`.
- **Two zero-drift controls is thin evidence** for "no harm" in the default adapter. The proven ln 2 budget applies only to the `FrozenAdaptiveMixture` wrapper with immediate labels. More stationary and mildly drifting controls are the next benchmark to add.
- **Rotating decision boundaries.** On `insects_gradual`, River ARF, which rebuilds its trees, still edges out the frozen adapter (`0.3818` vs `0.3853`). Retraining periodically and then wrapping the result (`Wt-Retrain + adapter`) gets `0.3753`.
- **Very late labels.** At a 2,500-row label lag on `bank_marketing`, `LGBM.refit` is better (`0.3135` vs `0.3235`).
- **Unlearning covers the memory only.** `evict(ids)` removes rows from the adapter. If the frozen model itself was trained on revoked data, retraining the base is still needed.
- **Latency.** 0.24–0.60 ms per row on one CPU core, against about 0.001 ms for the bare GBDT.

## Offline use: the static adapter

The same idea also works as a one-time post-processor on a fitted K-fold ensemble. It applies a local correction learned from out-of-fold residuals, behind a Diebold–Mariano test that turns it into an exact no-op when the evidence is weak.

```python
from residual_memory_adapter import StaticResidualAdapter

adapter = StaticResidualAdapter(seed=42).fit(
    X_train, y_train,
    base_models=fold_models,   # K fitted GBDTs, each trained outside folds[k]
    folds=fold_val_indices,    # K validation index arrays
    oof_m0=oof_raw_margins,    # out-of-fold raw log-odds
    cat_features=cat_cols,
)
probs = adapter.predict_proba(X_test)  # identical to the base model if the gate rejects
```

<details>
<summary>Static benchmark: 8 unseen OpenML datasets, 5-fold CV LogLoss</summary>

The gate activated on 3 of 8 datasets and stayed off on the other 5. Result: 3 wins, 5 ties and 0 losses against the base model, with 0 of 5 false activations on pure noise.

In parentheses: how many of the 5 outer folds the gate turned the adapter on.

| Dataset ($n \times p$) | 4x LGBM | LGBM + adapter | 4x CatBoost | CatBoost + adapter | `TKRClassifier` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `house_16H` (22.8k × 16) | 0.2400 | 0.2400 (0/5) | 0.2396 | 0.2396 (0/5) | **0.2374** |
| `elevators` (16.6k × 18) | 0.2542 | 0.2542 (0/5) | 0.2636 | 0.2636 (0/5) | **0.2320** |
| `ailerons` (13.8k × 40) | 0.2532 | 0.2532 (0/5) | 0.2549 | 0.2549 (0/5) | **0.2527** |
| `cpu_act` (8.2k × 21) | 0.1427 | 0.1427 (0/5) | **0.1396** | **0.1396** (0/5) | 0.1414 |
| `kin8nm` (8.2k × 8) | 0.2824 | 0.2548 (5/5) | 0.2586 | 0.2424 (5/5) | **0.2105** |
| `sylvine` (5.1k × 20) | 0.1553 | 0.1488 (3/5) | 0.1502 | **0.1351** (5/5) | 0.1487 |
| `mozilla4` (15.5k × 5) | 0.1392 | 0.1392 (0/5) | 0.1428 | 0.1428 (0/5) | **0.1390** |
| `churn` (5.0k × 20) | 0.1612 | 0.1568 (3/5) | 0.1499 | **0.1496** (1/5) | 0.1520 |
| **Mean** | 0.2035 | 0.1987 | 0.1999 | 0.1959 | **0.1892** |

`TKRClassifier` stacks LightGBM, the static adapter and a periodic PLR-MLP:

```python
from residual_memory_adapter import TKRClassifier

clf = TKRClassifier(n_folds=4, random_state=42).fit(X_train, y_train, cat_features=cat_cols)
```

On `elevators`, where the adapter stayed off, `TKRClassifier`'s gain comes entirely from stacking with the MLP, not from the adapter.

</details>

## Paper and research notes

- Paper draft: [`paper/main.tex`](paper/main.tex), with a Markdown mirror in [`paper/article.md`](paper/article.md)
- Streaming results and method write-up: [`docs/PAPER_OUTLINE.md`](docs/PAPER_OUTLINE.md)
- Audit, positioning and falsification experiments: [`docs/RESEARCH_PROGRAM.md`](docs/RESEARCH_PROGRAM.md)

The project was previously named MNMK. Old import paths (`mnmk`, `tree_kernel_newton`, `OnlineMNMK`, `MNMKernel`) still work.

---

<sub>MIT Licence · Created by <a href="https://github.com/8bitgfx/mnm">MnM</a> · Styled with <a href="https://github.com/8bitgfx/drip">Drip</a> · Contributors: <a href="https://github.com/8bitgfx">@8bitgfx</a> &amp; <a href="https://github.com/aviadr1">@aviadr1</a></sub>
