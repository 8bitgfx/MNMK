# Learning regression mixture weights from paired forecast errors

Use `regression_mixture="gram"` to optimize squared error of the combined prediction. The default Hedge selector scores each expert individually. If two experts err in opposite directions, their blend can outperform both.

```python
adapter = ResidualMemoryAdapter(base_model, X_init, task="regression",
                                regression_mixture="gram")
prediction, info = adapter.predict_with_diagnostics(X_batch)
# When this batch's labels arrive, score the predictions issued for that batch.
adapter.update(X_batch, labels, expert_preds=info["expert_preds"])
```

For each labeled row with expert errors e, the adapter adds eeᵀ to a discounted sum G. The squared error of a convex mixture with weights w is wᵀeeᵀw. The adapter fits w by minimizing wᵀGw subject to nonnegative weights summing to one. Its history decays by observed label count, with half-life window_size/4 (at least one row). It stores one expert-by-expert matrix and solves once per labeled update. Prediction uses the same weighted average as Hedge. The Gram state is aggregate history; evicting a memory row does not undo prior mixture-weight updates. [Mathematical result in PR #9](https://github.com/aviadr1/residual-memory-adapter/pull/9)

## Paired real-stream benchmark

![RMSE reductions with paired intervals, two model seeds](../assets/benchmarks/gram_regression_holdout.png)

We reserved five datasets for evaluating this selector while using two others for development. The project had previously used these datasets for benchmarking other methods. Across 88,660 held-out forecast rows, equal-weight mean **per-dataset** RMSE reduction versus default RMA was 0.82% at seed 42 and 1.31% at seed 73. Each seed uses the same rows. The second run checks sensitivity to model initialization. It does not double the sample size.

| Held-out stream | Seed 42 Hedge → Gram RMSE | Reduction, seed 42 (95% interval) | Reduction, seed 73 (95% interval) |
| --- | ---: | ---: | ---: |
| King County house sales ($k) | 130.962 → 130.420 | 0.41% [−0.46, 1.27] | 1.27% [−0.95, 4.43] |
| Toulouse bikes | 5.379 → 5.231 | 2.75% [−1.34, 6.84] | 4.03% [0.69, 7.29] |
| NYC taxi duration (min) | 4.401 → 4.403 | −0.05% [−0.51, 0.44] | 0.19% [−0.28, 0.66] |
| Online news (log1p shares) | 0.8846 → 0.8825 | 0.23% [0.15, 0.33] | 0.27% [0.16, 0.38] |
| Elevators (shuffled control) | 2.454 → 2.436 | 0.75% [0.44, 1.03] | 0.78% [0.47, 1.08] |

**Where the improvement comes from.** A third arm runs Hedge with the same 1,000-row half-life as Gram. Gram beats that control on four of five streams at seed 42 and five of five at seed 73. On elevators, matched-memory Hedge already reaches 2.4381 at seed 42; Gram reaches 2.4359. On Toulouse, lengthening Hedge's memory moves RMSE from 5.3793 to 5.37, while Gram reaches 5.2313. Differences between these two arms include the aggregation objective and optimizer. [Seed 42 measurements](../benchmarks/tabular/streaming/results_gram_seed42.json) · [Seed 73 measurements](../benchmarks/tabular/streaming/results_gram_seed73.json)

**Selection protocol.** With seed 42, development RMSE reductions on bike demand / UK air quality were −0.30% / +0.34% for short-memory Gram, −0.29% / +0.41% for separate up/down blends and −0.12% / +0.45% for the final global, longer-memory Gram. We froze the latter before the five-dataset comparison. No per-dataset parameter fitting used holdout outcomes.

**Evaluation conditions.** Each comparison uses the existing stream loader, first-quarter initialization, frozen LightGBM, identical memory warmup, window size 4,000, and the suite's batch size. Each model predicts an entire batch before receiving its labels. The benchmark checks exact equality of the per-expert predictions in all three arms at every batch. It follows the suite's label-availability assumption. For example, final article share counts may arrive much later in a deployed system.

Intervals use 4,000 paired circular bootstrap draws of five consecutive batches, resampling the squared-error sums and recomputing the RMSE ratio. They describe uncertainty within each observed stream, with no multiple-comparison adjustment. They depend on the block length and do not measure uncertainty across future datasets. The observed differences support opting in for these regression workloads; the default remains Hedge.

## Reproduce

From an editable installation with the dev and streaming extras, run:

```sh
python benchmarks/tabular/streaming/run_gram_regression.py bike_sharing_demand uk_air_quality_pm10 king_county_house_sales toulouse_bikes_live nyc_yellow_taxis online_news_popularity elevators_stationary --out benchmarks/tabular/streaming/results_gram_seed42.json
python benchmarks/tabular/streaming/run_gram_regression.py --seed 73 king_county_house_sales toulouse_bikes_live nyc_yellow_taxis online_news_popularity elevators_stationary --out benchmarks/tabular/streaming/results_gram_seed73.json
python benchmarks/tabular/streaming/plot_gram_holdout.py
```

The plot requires Matplotlib. Data come from the suite's OpenML and River loaders. The recorded run used LightGBM 4.7.0, NumPy 2.5.5, SciPy 1.18.1 and River 0.27.0.
