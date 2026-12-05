# When does a local regression correction help?

OnlineMNMK estimates how much a fixed base predictor misses by averaging recent neighbors' residuals. For one query, the local regression branch computes

    base prediction + envelope × Σ Wᵢ (labelᵢ − base predictionᵢ) / (Σ Wᵢ + λ).

With positive total weight S, write pᵢ = Wᵢ/S and a = envelope × S/(S+λ). The parameter a controls how much of the neighbor estimate reaches the prediction. [Python implementation](../src/tree_kernel_newton/online.py) · [Lean proofs](MNMK.lean)

## How much drift justifies correction?

Fix the features, timestamps, base predictor and neighbor weights. Let δ be the current conditional mean minus the base prediction. Let μ be the weighted mean of the neighbors' true residuals. Suppose their label noises have zero mean, common variance σ² and zero pairwise covariance. Write Q = Σ pᵢ², the reciprocal effective sample size. Then the expected squared error against the query's conditional mean is exactly

    (δ − aμ)² + a²σ²Q.                         [correction_risk]

The frozen prediction incurs δ². For a full correction (a = 1) and matching drift (μ = δ), correcting improves expected error exactly when δ² > σ²Q. For example, 25 equally weighted neighbors with noise standard deviation 10 give a threshold of 2 target units in absolute drift. At zero drift the same full correction adds 4 squared units of error. Concentrating most of the weight on one row raises the threshold even when the retrieved row count stays at 25.

## Which neighborhood should win?

Assume each neighbor differs from the current residual by at most L times its feature distance plus v times its label age. Lean bounds the squared bias by (L × weighted mean distance + v × weighted mean age)². Add σ²Q for the full correction's risk bound. The geometry-specific L matters when comparing distances measured on different scales. [geometry_bias](MNMK.lean)

For two full corrections with the same label-noise variance, tree retrieval beats raw-feature retrieval exactly when the reduction in squared bias exceeds σ² times the increase in Q. For example, on a drifting leaf with neighbors of the same residual, tree retrieval can lower bias. When a new decision boundary cuts across that leaf, the same retrieval can mix opposite residuals. A smaller upper bound alone does not establish smaller actual error.

## What can a delayed learner know?

Consider histories identical through the last label with residual zero. Over the next D steps the residual can rise at speed v or fall at the same speed. Both streams satisfy the same drift-speed restriction and present identical observations up to prediction. For any common point forecast c, the larger of (c−vD)² and (c+vD)² is at least (vD)². Forecasting zero attains the bound for this pair. The Lean results verify this endpoint inequality and its attainment. An observed benchmark loss at delay D does not establish that either stream occurred.

## Scope and open question

The proofs use exact rational arithmetic and finite outcome distributions. The risk identity follows from explicit individual moments. Statistical interpretation assumes nonnegative probability masses summing to one. The calculations condition on weights and base predictions fixed independently of the label noises, or on a design under which the stated moments still hold. Dependence induced by fitting global recalibration to those same labels requires separate analysis. These statements cover a single local regression expert. Extending them to the learned ensemble, classification and floating-point execution remains open.

**Conjecture to investigate.** Under bounded squared loss, a causal selector of tree and raw-feature experts could track the better sequence of neighborhoods with a penalty depending on regime switches and label delays. A theorem for the deployed selector would need to account for its actual discount, fixed-share rate, batch updates and delayed-label scoring. A fixed positive share can incur persistent per-round cost even on a stationary stream. Any proposed bound must allow that cost or specify a different schedule.

## Reproduce

Install elan, enter this directory and run the same checks as CI.

```sh
lake build
lake env lean Audit.lean
```

The toolchain is pinned and the package uses Lean's standard library. The audit checks the transitive axioms of every public theorem against the expected standard Lean axioms.
