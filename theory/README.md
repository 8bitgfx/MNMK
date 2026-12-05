# When does a local regression correction help?

RMA estimates how much a fixed base predictor misses by averaging recent neighbors' residuals. For one query, the local regression branch computes

    base prediction + envelope × Σ Wᵢ (labelᵢ − base predictionᵢ) / (Σ Wᵢ + λ).

With positive total weight S, write pᵢ = Wᵢ/S and a = envelope × S/(S+λ). The parameter a controls how much of the neighbor estimate reaches the prediction. [Python implementation](../src/residual_memory_adapter/online.py) · [Lean proofs](RMA.lean)

For choosing neighbor weights, mixing experts from past forecast errors, and handling delayed trends, see the [design bounds and their assumptions](design-bounds.md).

## How much drift justifies correction?

Fix the features, timestamps, base predictor and neighbor weights. Let δ be the current conditional mean minus the base prediction. Let μ be the weighted mean of the neighbors' true residuals. Suppose their label noises have zero mean, common variance σ² and zero pairwise covariance. Write Q = Σ pᵢ², the reciprocal effective sample size. Then the expected squared error against the query's conditional mean is exactly

    (δ − aμ)² + a²σ²Q.                         [correction_risk]

The frozen prediction incurs δ². For a full correction (a = 1) and matching drift (μ = δ), correcting improves expected error exactly when δ² > σ²Q. For example, 25 equally weighted neighbors with noise standard deviation 10 give a threshold of 2 target units in absolute drift. At zero drift the same full correction adds 4 squared units of error. Concentrating most of the weight on one row raises the threshold even when the retrieved row count stays at 25.

## Which neighborhood should win?

Assume each neighbor differs from the current residual by at most L times its feature distance plus v times its label age. Lean bounds the squared bias by (L × weighted mean distance + v × weighted mean age)². Add σ²Q for the full correction's risk bound. The geometry-specific L matters when comparing distances measured on different scales. [geometry_bias](RMA.lean)

For two full corrections with the same label-noise variance, tree retrieval beats raw-feature retrieval exactly when the reduction in squared bias exceeds σ² times the increase in Q. For example, on a drifting leaf with neighbors of the same residual, tree retrieval can lower bias. When a new decision boundary cuts across that leaf, the same retrieval can mix opposite residuals. A smaller upper bound alone does not establish smaller actual error.

## What can a delayed learner know?

Consider histories identical through the last label with residual zero. Over the next D steps the residual can rise at speed v or fall at the same speed. Both streams satisfy the same drift-speed restriction and present identical observations up to prediction. For any common point forecast c, the larger of (c−vD)² and (c+vD)² is at least (vD)². Forecasting zero attains the bound for this pair. The Lean results verify this endpoint inequality and its attainment. An observed benchmark loss at delay D does not establish that either stream occurred.

## Scope and open question

The proofs use exact rational arithmetic and finite outcome distributions. The risk identity follows from explicit individual moments. Statistical interpretation assumes nonnegative probability masses summing to one. The calculations condition on weights and base predictions fixed independently of the label noises, or on a design under which the stated moments still hold. Dependence induced by fitting global recalibration to those same labels requires separate analysis. The regression calculations cover a single local expert. The classification guarantee below applies to an outer mixture with immediate feedback. Formal verification of the floating-point implementation remains open.

**Conjecture to investigate.** Under bounded squared loss, a causal selector of tree and raw-feature experts could track the better sequence of neighborhoods with a penalty depending on regime switches and label delays. A theorem for the deployed selector would need to account for its actual discount, fixed-share rate, batch updates and delayed-label scoring. A fixed positive share can incur persistent per-round cost even on a stationary stream. Any proposed bound must allow that cost or specify a different schedule.

## A loss budget for immediate-feedback classification

Wrap a binary RMA instance and alternate predictions and labels in chronological order. Each forecast includes the two component probabilities so an evaluation can score exactly what the wrapper used.

```python
from residual_memory_adapter import FrozenAdaptiveMixture

stream = FrozenAdaptiveMixture(online)
for row, label in labeled_stream:
    forecast = stream.predict_one(row)
    record_prediction(forecast.mixture)
    stream.observe(label)
```

At every prefix the sequence likelihood is exactly the arithmetic mean of the two experts' likelihoods in exact arithmetic. Taking negative logarithms gives cumulative mixture loss at most min(frozen loss, adaptive loss) + ln 2. Lean checks the likelihood identity and the equivalent factor-of-two inequality over positive rationals. This is standard Bayesian expert aggregation. The comparator is the better single expert over the entire prefix. The protocol requires the label before the next forecast. The Python implementation uses log odds and compares against component probabilities clipped to [1e−12, 1−1e−12]. Numerical checks use a tolerance.

![Adaptive posterior weight and excess loss by prefix on a synthetic switch stream](../assets/benchmarks/frozen_adaptive_switch.png)

The seeded LightGBM experiment primes adaptive memory with the opposite regime, then issues 64 quiet and 128 flipped-label forecasts. Adaptive weight fell to 0.00003474 before the switch and recovered a majority after 28 new labels. Cumulative losses were 120.1342 for the mixture, 232.1345 for frozen, and 119.4411 for adaptive. This illustrates the price of the quiet prefix on one constructed stream. Run [the switch benchmark](../benchmarks/streaming/run_mixture_switch.py) to reproduce it.

## Contamination and correlated labels

Let q be the weight assigned to the wrong regime when the true residual takes values +δ and −δ. For a full correction its squared bias is 4q²δ². With centered but correlated neighbor noise the exact variance term is pᵀΣp, the sum of every pair's covariance multiplied by its two neighbor weights. The shrunken expert scales this term by a².

A constructed stump splits at zero with a query at +0.01. Sixteen near rows lie just below zero and sixteen distant rows lie above zero. Calling the library's candidate retriever with either leaf-only or distance-only top-k gives disjoint neighbors. We pool uniformly to isolate selection. If residual shifts follow the stump, the leaf estimator with n neighbors has risk 16/n. The 16-neighbor distance estimator has risk 5 (squared bias 4 plus noise variance 1). The predicted first winning integer n is 4. If shifts instead follow proximity to the query, distance pooling has risk 1 and leaf pooling has risk 4 + 16/n.

| Residual regime | Leaf neighbors | Predicted leaf / distance MSE | Simulated leaf / distance MSE |
| --- | ---: | ---: | ---: |
| Stump aligned | 2 | 8 / 5 | 7.974 / 4.991 |
| Stump aligned | 4 | 4 / 5 | 3.999 / 4.991 |
| Proximity aligned | 4 | 8 / 1 | 8.032 / 1.005 |

A second simulation uses 25 equal weights, noise standard deviation 10 and pairwise correlation 0.2. The predicted variance is 23.20 and the measured value is 23.01 over 20,000 neighborhoods. Independent labels give 4.00. Both experiments use known noise distributions. Estimating covariance and contamination from field data is a separate statistical problem. [Reproduce both simulations](../benchmarks/streaming/run_geometry_crossover.py).

## Reproduce

Install elan, enter this directory and run the same checks as CI.

```sh
lake build --wfail              # any warning fails, including "declaration uses `sorry`"
lake env lean CheckAxioms.lean  # every theorem in RMA, found automatically
lake env lean Audit.lean        # pinned axiom output for each public theorem
```

The toolchain is pinned and the package uses only Lean's standard library.

`CheckAxioms.lean` walks every theorem in the `RMA` module, including private and compiler-generated ones. It fails if the module declares an `axiom` or if any theorem depends on anything other than `propext`, `Classical.choice` and `Quot.sound`. An unfinished proof (`sorry`) depends on `sorryAx`, so it fails too. New theorems are covered without editing the check.

`Audit.lean` pins the exact `#print axioms` output for each public theorem, so a change to any of them shows up in review.

[Forecast disagreement and memory length](forecast-disagreement.md) derives the attainable gain from blending two policies and the optimal label-age weights for a directional confidence bound.
