# When does forecast disagreement justify a correction?

Gram learns weights from paired errors. Its holdout results leave a practical question. When a new blend offers little gain, is there little room for improvement, or did the selector lack evidence to find it? The following results separate these explanations and give a target for studying memory length.

## The size of the opportunity

Fix two forecasts issued before the label, f and g. They can be entire policies, such as Hedge and Gram, that update using past labels. For one target distribution, write d=g−f, A=E[(y−f)d], and Q=E[d²]. Q is the mean squared disagreement. A measures whether the proposed change points toward the outcome. For a single mixture fraction a shared across the target population, let L(a) be the MSE of f+ad.

    L(0) − L(a) = 2aA − a²Q.

**Exact test.** Name the better endpoint f and write Δ=L(1)−L(0)≥0. A convex blend beats f strictly if and only if Q>Δ. If it does, the best fraction is (Q−Δ)/(2Q) and the exact available MSE improvement is (Q−Δ)²/(4Q). At equality there is no strict gain. At Q=0 the forecasts agree almost surely. To see the criterion, set a=1 in the identity to obtain 2A=Q−Δ, then minimize the quadratic on [0,1]. For example, with endpoint MSEs 10 and 11 and Q=4, moving 3/8 of the way toward the worse endpoint reduces MSE to 9.4375. The formal opportunity result is for arbitrary nonnegative finite rational masses. Normalizing masses gives the MSE interpretation. [Lean proofs](RMA/Disagreement.lean)

**Extension to the expert bank (paper argument).** Starting from any feasible blend f, define Aᵢ=E[(y−f)(gᵢ−f)] for every expert vertex. A positive Aᵢ gives a strict improvement for a sufficiently small positive step. Conversely, every possible convex blend has change d=Σwᵢ(gᵢ−f), so its gain is at most 2ΣwᵢAᵢ ≤ 2 maxᵢ Aᵢ. If all edges are nonpositive, f is already optimal over that bank. This separates a representation problem from a weight-estimation problem. The upper bound is the Frank–Wolfe gap for the squared-loss objective, and the pairwise identity is related to the classical ensemble ambiguity decomposition. These are established connections. [Krogh and Vedelsby](https://proceedings.neurips.cc/paper_files/paper/1994/hash/b8c37e33defde51cf91e1e03e51657da-Abstract.html) · [Jaggi](https://proceedings.mlr.press/v28/jaggi13.html)

## What can be decided before labels arrive?

On a known batch of query features, the forecasts give Q exactly for the empirical distribution of those queries. The missing quantity is A. Two worlds can issue identical forecasts f=0,g=1 and have y=1 or y=−1, respectively. Every positive fraction up to one improves the first world and worsens the second. Lean checks this counterexample. Disagreement alone cannot certify a switch.

Suppose historical evidence gives a valid lower bound L on the target edge A and an upper bound U>0 on Q. Use a=clip(L/U,0,1). The true gain is at least **2aL−a²U**, with strict improvement whenever L>0. The guarantee holds on the event that the bounds cover the target moments. A particularly useful feature is that the cost of delaying a movement decision depends on directional uncertainty.

**Fast rate.** For a plug-in line search using estimated moments Â and Q̂, let ε bound the error in the half-gradient at the chosen a, namely |(Qa−A)−(Q̂a−Â)|. Suppose the estimated first-order condition holds to tolerance η against a comparator u: (Q̂a−Â)(a−u)≤η. Exact constrained minimization of a convex quadratic gives η=0 for every feasible u, including boundary solutions. When Q>0,

    L(a) − L(u) ≤ 2η + ε²/Q.

Expand the excess loss around a. The term −Q(a−u)² absorbs the linear estimation error by completing the square. If Q is observed on the target queries then ε=|A−Â| suffices. If Q is tiny, the exact opportunity formula or the direct gain certificate can be more informative. [Machine-checked inequalities](RMA/Disagreement.lean)

## How to weight older labels

Consider estimating A from past observed products Zᵢ=(yᵢ−fᵢ)(gᵢ−fᵢ). At a prespecified target round, assume each historical conditional mean differs from the target edge by at most bᵢ. Suppose the historical product is in [−S,S] almost surely, and use deterministic weights wᵢ≥0 summing to one. Conditional Hoeffding's lemma for centered observations, followed by iteration and a one-sided tail bound, gives with probability at least 1−α

    A ≥ Σ wᵢZᵢ − Σ bᵢwᵢ − c sqrt(Σ wᵢ²),     c = S sqrt(2 log(1/α)).

This uses forecasts issued before outcomes and feedback revealed in sequence. The bound is for a specified pair and time. Searching many experts or repeatedly deciding when to stop requires simultaneous coverage. If |y−f|≤R and |g−f|≤D, one can use S=RD. D must bound the historical forecast differences too. The weighted concentration step is a paper corollary of the [finite-window argument](design-bounds.md).

**Which schedule minimizes this uncertainty bound?** For finite nonempty history and c>0, choose λ such that Σ(λ−bᵢ)₊²=c². Then

    wᵢ = (λ−bᵢ)₊ / Σⱼ(λ−bⱼ)₊.

The minimum penalty is exactly λ. For any competitor, λ−Σbᵢwᵢ ≤ Σ(λ−bᵢ)₊wᵢ ≤ c sqrt(Σwᵢ²) by Cauchy–Schwarz. The displayed weights attain both inequalities. A unique real λ exists since the left side of the defining equation is continuous, strictly increasing above the smallest bᵢ, and unbounded. Ties are allowed. Equal costs give uniform weights; if bᵢ grows linearly with age the optimal schedule tapers linearly and cuts off old labels entirely. A known feedback lag increases the ages even at the newest available label. Lean checks the finite rational lower-bound and attainment certificates in squared form. The real root existence and concentration statements are paper arguments. This optimizes the stated confidence bound; empirical MSE and minimax risk across all estimators are separate questions. [Recency proofs](RMA/Recency.lean)

## Research conjectures and ways to falsify them

1. **A directional gate can exploit drift with less stationary harm.** Use default Hedge as f, Gram as g, and allow a positive step only when a simultaneous lower bound for the edge is positive. The question is whether realized improvements survive the labels spent waiting for that certificate. Frequent wrong-sign edges immediately after changes would explain failure. Estimating the gate on the same historical labels used to fit a hindsight blend would invalidate an ordinary prequential evaluation.
2. **The drift rate of the paired error product can be more stable than the error level.** A common additive conditional noise variance cancels in the comparison of expected squared losses if the conditional mean stays fixed. It can still increase the variance of the observed product. Estimate those two effects separately. If the directional moment changes as fast as the raw losses, the proposed advantage in memory choice disappears.
3. **A drift-aware taper can improve the evidence used to select experts.** Compare against exponential decay at matched effective sample size, with a drift budget chosen using earlier data only. The theorem predicts a smaller worst-case confidence penalty under the specified budget. A detectable advantage in realized loss needs both a reasonably calibrated drift budget and enough genuine directional gain. An abrupt reversal violating the age budget is a direct counterexample to an unconditional safety claim.

These are hypotheses for subsequent algorithm work. The paired estimand and its calibration target should be specified before tuning any gate or taper.
