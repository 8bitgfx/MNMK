# Designing regression corrections from risk bounds

There are two decisions. Inside a local expert, choose which labels to trust and how much correction to apply. Across experts, choose how much weight to give each forecast. The first decision needs assumptions about local residual mismatch. The second can use the errors of forecasts actually issued.

## A usable guarantee for the expert mixture

Take a fixed, finite menu of m expert **identities**, including frozen. Each expert may adapt using previously revealed labels. At round t, save its prediction before observing the target. After the target arrives form the vector of signed prediction errors eₜ. A mixture with nonnegative weights summing to one has squared error (wᵀeₜ)² = wᵀ(eₜeₜᵀ)w. Retain cross-products, including those between competing experts. Scoring each expert separately discards precisely the information that tells us when their mistakes cancel.

Let Gₜ be the conditional expected matrix of those products at the target round, given the information available for the decision. Choose weights minimizing wᵀHw to within η over the simplex, where H estimates Gₜ. On any event where every entry differs by at most ε,

    conditional MSE(chosen) ≤ min_w conditional MSE(w) + 2ε + η.

**Proof.** For any feasible w, the quadratic-form error is a weighted sum of entry errors. Its coefficients wᵢwⱼ are nonnegative and sum to one. Pay ε at the chosen weights, η for the optimization, and ε at the comparator. The bound holds simultaneously over the simplex, so the same data may select the weights. The comparator is the best convex blend of the forecasts available at that round. The frozen forecast is a feasible vertex. Lean checks the product identity and the deterministic inequality in [Weights.lean](RMA/Weights.lean).

### When can history estimate the next matrix?

Here is one sufficient condition with a paper proof. Fix the evaluation round, a window of n ≥ 1 consecutive previously revealed rounds, m ≥ 1 expert identities and a confidence level δ in (0,1) in advance. Assume the absolute forecast errors are almost surely at most R. The target and all historical conditional means use the same information convention. Forecasts are issued before their labels, and each historical product is observed before the next round. Assume each entry of the next conditional matrix differs from the average of the window's conditional matrices by at most Δ. Then using the observed window average H gives, with probability at least 1−δ,

    ε ≤ Δ + R² sqrt(2 log(2m²/δ) / n),

where ε denotes the maximum absolute entry error. For each pair, the observed product lies in [−R²,R²]. Subtract its predictable conditional mean. Conditional Hoeffding's lemma bounds the one-step exponential moment by exp(λ²R⁴/2). Iterating conditional expectations over the window, applying Markov's inequality and optimizing λ bounds the two-sided sampling tail at x by 2 exp(−nx²/(2R⁴)) for R>0. A union bound over the m² pairs and the triangle inequality give the result. R=0 is immediate. The calculation allows serial dependence through the conditional means. The deterministic transfer above is machine-checked. This concentration argument is given here in ordinary mathematics. [Hoeffding (1963)](https://doi.org/10.1080/01621459.1963.10500830)

This gives a **memory-length rule**. If each conditional matrix entry changes by at most γ per round, a window ending one round before prediction has Δ ≤ γ(n+1)/2 by averaging ages 1 through n. Minimizing that bound plus the sampling term gives the continuous optimum

    n = [R² sqrt(2 log(2m²/δ)) / γ]^(2/3)     for R,γ > 0.

Use adjacent feasible integers, constrained by available history. For γ=0 the sampling term favors the longest available window. Unknown γ, label-dependent missingness, heavy-tailed errors, or choosing the best window after seeing outcomes require further assumptions or a simultaneous bound. A calibration window spanning a sudden change can have large Δ even if it contains millions of rows. This reasoning does not identify a distribution-free window length.

## Joint neighbor weighting and shrinkage

Condition on the query, reference features and times, and any prior calibration information. Write D for an upper bound on the frozen predictor's absolute mean error. Let bᵢ bound the difference between neighbor i's mean residual and the current required correction. Let Σ be the conditional covariance of centered neighbor noise. Use nonnegative weights and retain unused weight on the frozen prediction. Include frozen as coordinate 0 with bias budget D, zero noise, and w₀ equal to one minus the sum of neighbor weights. Then

    F(w) = (Σᵢ wᵢ bᵢ)² + wᵀΣw,      b₀=D.

The signed worst-case bias is attained when the allowed errors have the same sign. Its square is an exact supremum under the rectangular uncertainty model. If simultaneous extremes are impossible under additional constraints, F remains an upper bound. The covariance identity follows from the existing correlated-risk theorem; [box_bias](RMA/Weights.lean) bounds the signed bias. Weights chosen from historical data require these conditional moment and mismatch assumptions to remain valid after that selection.

**What if the inputs are estimated?** Let both bias-budget vectors lie in [0,M], with maximum entry error εᵦ, and let every covariance entry be accurate to κ. A solution within η of the estimated optimum satisfies

    F(chosen) ≤ min_w F(w) + 4M εᵦ + 2κ + η.

The weighted bias changes by at most εᵦ. Squaring changes it by at most 2Mεᵦ. The covariance quadratic form changes by at most κ by the same simplex argument as above. Apply this uniform comparison at both solutions. [estimated_design](RMA/Weights.lean) proves the result for any feasible comparator. It holds pointwise on the joint accuracy event, including when the estimated optimizer is data-dependent. This compares worst-case design objectives. Two upper bounds alone cannot rank the actual MSEs of two choices.

### The optimal rule for independent labels

Suppose the neighbor variances vᵢ are strictly positive, errors are uncorrelated, and bᵢ and D are nonnegative. Use the following scalar construction.

1. Set sᵢ(τ)=(τ−bᵢ)₊/vᵢ and H(τ)=Σᵢ bᵢsᵢ(τ). Use τ=D if H(D)≤1. Otherwise use the root H(τ)=1 in [0,D]. It exists because H is continuous, H(0)=0, and H(D)>1. It is unique on the positive part of H because any positive contributing bᵢ gives a strictly positive slope from there on. Sorting the bᵢ identifies the linear segment and gives the root by a linear equation.
2. Compute B=D/[1+Σᵢ(D−bᵢ)sᵢ(τ)] and wᵢ=B sᵢ(τ). Set w₀=1−Σᵢwᵢ. The denominator is at least one because τ≤D. The numerator of w₀ over that denominator equals 1−H(τ), so the weights are feasible.
3. Return the frozen prediction plus the weighted sum of neighbor residuals.

**Why this is optimal.** B is the achieved weighted bias budget. Half the objective gradient at neighbor i is B bᵢ+vᵢwᵢ. On positive-weight coordinates it equals Bτ. On unused coordinates it is at least Bτ. The frozen coordinate has gradient BD; it can carry positive weight only when τ=D. Thus every feasible displacement has nonnegative first-order cost. The remaining terms are a squared bias displacement and a sum of nonnegative variance terms. The solution is globally optimal, including ties, the all-neighbor regime, and D=0. Lean checks the normalization identities, threshold conditions, and global optimality certificate. Root existence and the sorting recipe are the elementary paper argument above. For correlated labels use the full convex quadratic objective; the diagonal threshold formula assumes zero off-diagonal covariances. [Proofs](RMA/Weights.lean)

For one pooled correction with mismatch B and variance V≥0, the scalar objective is ((1−a)D+aB)²+a²V for a in [0,1]. Use a=0 when B≥D. Otherwise clip D(D−B)/((D−B)²+V) at one. The square-completion identity and the endpoint inequalities cover zero variance and ties. [Scalar proofs](RMA/Design.lean)

## When a delayed trend estimate is worth its noise

For the same local residual at equally spaced times, let recent and old estimates target r(t+h) and r(t). Forecast r(t+2h) by twice recent minus old. If every unit second difference is bounded in magnitude by A, the absolute bias is at most Ah². The lag-h second difference sums h increments of lag-h slopes; each slope increment sums h unit second differences. Linear trends therefore extrapolate exactly in the noiseless case. This discrete assumption concerns time, holding the target neighborhood fixed.

With centered errors of common variance V and covariance c, the trend forecast has variance 5V−4c. The recent-only forecast has variance V. If each unit first difference has magnitude at most v, its bias is at most vh. The trend rule has the tighter of these two upper bounds exactly when

    A²h⁴ + 4(V−c) < v²h².

Shared noise can make a difference of observations less noisy. An abrupt trend reversal can invalidate a small curvature budget. The comparison justifies a candidate trend expert under the stated conditions. It gives no unconditional ranking of the two forecasts. [Discrete curvature and risk proofs](RMA/Trend.lean)
