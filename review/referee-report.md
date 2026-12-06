# Residual Memory Adapter: independent technical review

Reviewed: `main` at `c0ccd4c`, plus PRs #20, #21 and #22 · 6 December 2026. PR #21 was merged during the review (`main` is now `0852221`); PR #23, opened afterwards, is not covered.
Reviewer reruns: [`review/scripts/`](scripts/), raw outputs in [`review/results/`](results/). The review changed nothing in the repository. File paths in this report are as they were at `c0ccd4c`; the benchmarks have since moved under `benchmarks/tabular/`, `benchmarks/heldout/` and `benchmarks/foundation/`.

## Verdict

The numbers are real and the big claims are not. I reran the main classification benchmark and the flagship regression stream in a fresh environment and reproduced the committed result files to four decimals, so nothing I checked is fabricated. The method is a reasonable piece of engineering. What it supports is a modest result, and the repository's later, more careful experiments already say so.

**What holds up.** A frozen gradient-boosted model, plus a two-parameter online recalibration, plus nearest-neighbour corrections from recent labelled rows, plus an exponential-weights mixer that keeps the frozen model as one option. This beats online recalibration alone on every stream I reran, by about 1–9% log loss on five classification streams and by more on three where the frozen model turns out not to matter. On regression it beats recalibration by 1–16% RMSE. It does no harm on the two shuffled controls.

**What does not hold up.**

1. **The headline percentages are measured against a baseline that is worse than guessing.** On four of six drifting classification streams the frozen model loses to a predictor that ignores every feature and outputs the recent label frequency. "−41.7%" is mostly the cost of never updating a base rate. About 70% of the headline gain is the two-parameter recalibration.
2. **On classification, the "residual memory" the method is named for adds about 1.5%.** Removing all seven experts that correct the frozen model's errors, and keeping only recalibration and a time-weighted nearest-neighbour vote on labels, moves mean log loss from 0.3283 to 0.3332.
3. **On the streams with the largest wins, the frozen model is irrelevant.** On covertype and both insects streams a ten-line nearest-neighbour classifier with no base model recovers most of the adapter's gain, and with a short window beats the adapter on `insects_gradual`. The covertype "drift" is an artifact of the file's row order.
4. **Tests on data the method was not developed on mostly came back null or negative.** The adapter lost to ridge regression, to a constant, and to the frozen model itself. The positives are small.
5. **"Exact unlearning" is false for the served prediction.** After evicting a poisoned batch, predictions differ from a never-poisoned run by up to 0.40 in probability.
6. **The formal proofs are trivial.** They check textbook identities and do not cover the algorithm that runs.
7. **Novelty is thin.** Each component is established prior work, and the static core has a close 2026 precedent; see section 5.

**Publishability.** Not as "big results", and not at KDD, NeurIPS or ICML main tracks in this form. A scoped, honest version is a plausible workshop paper or software note; section 7 says what that would take. The extensions to language, vision and tabular foundation models are the weakest part and are assessed in section 6.

## 1. What the repository is

**The method.** Keep a production model frozen. Store the last few thousand labelled rows with the frozen model's error on each. To predict, blend twelve predictors with weights that track which has been right lately:

- the frozen model, untouched;
- two *recalibrators*, each a two-parameter rescaling of the frozen score refitted on recent rows;
- seven *residual experts*, which find stored rows similar to the query and shift the prediction by the frozen model's recent errors on them. Similarity is how often two rows land in the same leaf of the frozen trees, optionally combined with distance on scaled features. These are the "residual memory" of the title;
- two *escape experts*, which ignore the frozen model and take a time-weighted nearest-neighbour vote on recent labels.

**Provenance.** The history on `main` up to the reviewed commit spans about 8 hours 20 minutes (5 December 16:57 to 6 December 01:16, same timezone): 56 commits, 19 merged pull requests, about 14,000 lines of code, Lean proofs and seven benchmark suites. The paper draft says the work was "developed with the MnM adversarial research workflow" and the README footer says "Created by MnM", so by its own account it is agent-generated. That does not make it wrong, and I checked the code rather than assuming either way. It does mean no claim has had a human reader between "experiment finished" and "README updated".

**Two voices.** The repository reads as two interleaved authors. One writes "UNDEFEATED CLEAN SWEEP", "crushing", "breakthrough wedge", and names five "first-principles mathematical contributions" (`docs/PAPER_OUTLINE.md`, `docs/RESEARCH_PROGRAM.md`, PRs #2, #4, #11, #21). The other writes locked protocols, reports its own missed targets, and cites the existing method that already does what it built (`benchmarks/queues/`, `benchmarks/early/`, `benchmarks/finance/market-budget.md`, `theory/README.md`). The second voice has already retracted much of what the first claims. The README mixes both, which is why it is hard to tell what is being asserted.

## 2. What I verified by rerunning

All reruns use the repository's own model code, data loaders, parameters and protocol: train LightGBM on the first 20% of the stream, then predict 250 rows, reveal their labels, repeat. Lower log loss is better. I added baselines the repository does not report. Their settings were fixed before the first run, and every variant I ran appears in the tables below. Environment: a new virtualenv on Python 3.12; the datasets were already cached on this machine.

### 2.1 Main classification benchmark

**Table 1. Reference points.**

| Stream | Label frequency only | Frozen model | + online recalibration | **Adapter** | Best River model (repo's run) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| electricity | 0.6905 | 0.6375 | 0.4994 | **0.4558** | 0.4841 |
| airlines | 0.6203 | 0.6144 | 0.5814 | **0.5736** | 0.5932 |
| bank_marketing | 0.3350 | 0.5620 | 0.2664 | **0.2498** | 0.2738 |
| insects_abrupt | 0.5986 | 0.7141 | 0.4750 | **0.3816** | 0.3907 |
| insects_gradual | 0.5884 | 0.8896 | 0.5483 | 0.3853 | **0.3789** |
| covertype | 0.5381 | 0.6276 | 0.4247 | 0.2322 | **0.2267** |
| house_16H (shuffled) | 0.6081 | 0.2547 | 0.2551 | **0.2535** | 0.3433 |
| nomao (shuffled) | 0.5986 | 0.0956 | 0.0962 | **0.0945** | 0.1730 |

- *Label frequency only*: an exponentially weighted mean of recent labels (half-life 100 rows). It uses no features.
- *Adapter*: the repository's default. All eight match the committed result files to four decimals. The README's airlines figure differs in the last digit (0.5734).
- *Best River model*: the lowest of ARF, SRP and AMF in the repository's result files. Only ARF was run on airlines, insects_abrupt and nomao.
- I did not rerun `churn_burst`, a real dataset with a synthetic label flip injected by the benchmark.

**Table 2. Where the adapter's gain comes from.**

| Stream | Plain kNN, last 1,000 rows | Plain kNN, last 5,000 rows | 50/50 blend of recalibration and kNN-1,000 | Adapter without residual experts | Adapter without escape experts | **Adapter** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| electricity | 0.6122 | 0.6162 | 0.5127 | 0.4637 | 0.4614 | **0.4558** |
| airlines | 0.6333 | 0.6273 | 0.5922 | 0.5818 | 0.5738 | **0.5736** |
| bank_marketing | 0.3341 | 0.3445 | 0.2768 | 0.2533 | 0.2521 | **0.2498** |
| insects_abrupt | 0.3922 | 0.4854 | 0.4040 | 0.3932 | 0.3959 | **0.3816** |
| insects_gradual | **0.3722** | 0.4348 | 0.4291 | 0.3883 | 0.4295 | 0.3853 |
| covertype | 0.2731 | 0.2736 | 0.3146 | 0.2329 | 0.2753 | **0.2322** |
| house_16H (shuffled) | 0.3923 | 0.3409 | 0.2981 | 0.2556 | **0.2532** | 0.2535 |
| nomao (shuffled) | 0.2475 | 0.1986 | 0.1527 | 0.0970 | **0.0941** | 0.0945 |
| **Mean** | 0.4071 | 0.4152 | 0.3725 | 0.3332 | 0.3419 | **0.3283** |

- *Plain kNN*: the 32 nearest of the last 1,000 or 5,000 labelled rows on z-scored raw features, majority vote with Laplace smoothing. No frozen model, no time weighting, no tuning.
- *Without residual experts*: the repository's adapter with the seven residual experts removed, leaving the frozen model, two recalibrators and two escape experts.
- *Without escape experts*: the adapter with the two escape experts removed.

What the two tables show:

- **The frozen reference is not a meaningful baseline.** It loses to the feature-free predictor on covertype, bank_marketing and both insects streams, and is within 0.006 of it on airlines. A log loss of 0.71 or 0.89 is worse than always predicting 50% (0.693).
- **The adapter beats online recalibration on all eight streams**: by 8.7% (electricity), 6.2% (bank), 1.3% (airlines), 0.6% and 1.8% (controls), and by 20%, 30% and 45% (insects and covertype). It is also the best method in Table 2 on five of eight. That is a real result.
- **Little of it comes from residual memory.** Dropping all seven residual experts costs between 0.3% and 3.0% per stream and 1.5% on the mean. A mixer over recalibration and a time-weighted label vote gets nearly everything. The tree-leaf kernel, the only part specific to gradient-boosted trees and the basis of the original paper draft, lives inside those seven experts.
- **On covertype and insects the frozen model is beside the point.** Dropping the two escape experts costs 19%, 4% and 12% on covertype, insects_abrupt and insects_gradual. Plain kNN with a 1,000-row window recovers 79%, 89% and 108% of the adapter's gain over recalibration on those three streams. With a 5,000-row window it recovers 78%, none and 70%, so the benefit is recency. On the other five streams plain kNN is poor.
- **The covertype "spatial drift" is a file artifact.** The first 15,120 rows of the UCI file are a class-balanced sample; the rest is the original data in its original order. The share of the target class jumps from 14% to 79% at that row, and after it 97.2% of consecutive rows share a label (`results/covertype_order.txt`). The repository's largest single win ("−42% vs ARF") is on this stream, and River's AMF, which the README omits, beats the adapter on it.

### 2.2 "Never loses to LightGBM given the same retraining"

The README's strongest table compares LightGBM retrained every 10 batches with the adapter wrapped around that same model, and reports 0 material losses in 64 runs with a median gain of 15–18%. The adapter arm sees labels after every batch. The LightGBM arm uses no labels between retrains. I added the missing middle arm: the same retrained LightGBM with a two-parameter recalibration refreshed every batch.

| Stream (init 25%, seed 42) | Retrained LightGBM | + online recalibration | Adapter on retrained model | Adapter vs recalibrated |
| :--- | ---: | ---: | ---: | ---: |
| electricity | 0.5930 | 0.5142 | 0.4678 | −9.0% |
| covertype | 0.4506 | 0.3974 | 0.2220 | −44.1% |
| bank_marketing | 0.3963 | 0.2825 | 0.2588 | −8.4% |
| airlines | 0.5762 | 0.5629 | 0.5595 | −0.6% |
| house_16H (shuffled) | 0.2465 | 0.2469 | 0.2464 | −0.2% |
| nomao (shuffled) | 0.0770 | 0.0770 | 0.0768 | −0.3% |
| insects_abrupt | 0.6138 | 0.5111 | 0.3835 | −25.0% |
| insects_gradual | 0.6907 | 0.5601 | 0.3996 | −28.7% |

My rerun reproduces the repository's first and third columns. On these eight streams the median gain falls from −27.9% against bare retrained LightGBM to −8.7% once that model is recalibrated online. The large gains that remain are again covertype and insects. I ran one of the repository's four settings and only the classification streams.

### 2.3 Regression

**Flagship claim: bike sharing, "−49.6% RMSE".**

| Method | RMSE |
| :--- | ---: |
| Frozen LightGBM | 115.72 |
| Same hour one week earlier | 116.21 |
| Frozen + last week's error carried over | 83.09 |
| Two-parameter recalibration, half-life 500 (the repo's baseline) | 66.77 |
| Two-parameter recalibration, half-life 168 | 63.89 |
| Two-parameter recalibration, half-life 50 | 63.20 |
| **Adapter** | **58.31** |

Mean hourly demand rises from 125 in the training period to 211 in the test period, and the frozen model cannot know that. The repository's own recalibration baseline recovers 85% of the "−49.6%"; the best of the three half-lives I tried recovers 91%. The adapter's margin over recalibration is 8–13%. My two naive forecasting baselines did not come close.

**The other regression streams.** I did not rerun these. The repository's `headroom/default.json` stores each expert's stand-alone loss, which gives the same decomposition:

| Stream | Better of the two recalibrators | Best residual expert | Better escape expert | Adapter |
| :--- | ---: | ---: | ---: | ---: |
| bike_sharing_demand | 64.17 | 58.30 | 130.39 | 58.31 |
| uk_air_quality_pm10 | 7.320 | 6.272 | 6.754 | 6.165 |
| toulouse_bikes | 5.927 | 5.183 | 7.622 | 5.379 |
| nyc_yellow_taxis | 4.627 | 4.477 | 4.707 | 4.401 |
| king_county_houses | 133.49 | 129.98 | 168.06 | 130.96 |
| online_news | 0.8942 | 0.8944 | 0.9124 | 0.8846 |
| elevators (shuffled) | 2.549 | 2.433 | 3.776 | 2.454 |

Here the picture reverses. The residual experts do the work and the base-model-free vote is poor. The adapter beats recalibration by 1% to 16%, median 5%. So residual correction of a frozen regressor is the part of the method with the clearest support. Two cautions: the recalibrator and expert columns are each picked in hindsight, and three of these streams are hourly sensor or demand series whose frozen model has no lagged features, so a standard forecasting model with lags is the missing comparison. The 4.3% gain on shuffled Elevators is the adapter drawing on a rolling window of 4,000 labelled rows the frozen model never trained on, which is extra data, not adaptation.

### 2.4 "Exact unlearning"

I ran two copies of the adapter on the same stream. One ingested a batch of 250 flipped labels and then called `evict()` on them. The other never saw the batch.

| Quantity after eviction | Value |
| :--- | ---: |
| Largest difference in per-expert predictions (the memory) | 2.5 × 10⁻¹¹ |
| Largest difference in served probability | 0.403 |
| Mean difference in served probability | 0.123 |
| Largest difference in an expert weight | 0.666 |

`evict()` removes rows from the buffer exactly. It does not undo what those labels did to the mixing weights or the drift estimate, so the poisoned run ends with 98% of its weight on two experts while the clean run is spread across twelve. One document concedes this for an optional mode ("evicting a memory row does not undo prior mixture-weight updates", `docs/gram-regression.md`), but the README still says rows are forgotten "exactly", and the repository's test passes only because it evicts every row and checks the empty-memory case. `disable()` is exact, as claimed; it is a flag.

## 3. Claim ledger for `main`

| Claim | Status | Evidence |
| :--- | :--- | :--- |
| "−41.7% mean LogLoss on 7 drifting streams" | Arithmetic right, reference meaningless | Frozen loses to a feature-free predictor on 4 of 6 drifting streams (2.1). Against recalibration the mean gain is −17%, concentrated in three streams where the frozen model does not matter. |
| "River ARF: +57.9% harm when nothing drifts" | Misframed | ARF is a different, smaller model trained online on a 5,000-row warm start. On shuffled data a batch GBDT beats a Hoeffding forest; that is well known and is not "harm from adapting". |
| Adapter beats streaming state of the art | Selectively reported | In the repo's own files AMF wins covertype (0.2267 vs 0.2322) and SRP wins insects_gradual (0.3789 vs 0.3853). The README table shows only ARF. Comparisons use log loss on the River models' raw, uncalibrated probabilities clipped at 10⁻⁶, while the adapter has a calibration layer. On AUC the gaps are small (e.g. 0.9097 vs 0.9098). |
| "5.8× lower LogLoss" than CapyMOA SGBT | Artifact | SGBT is recorded at log loss 2.94 with AUC 0.70 and Brier 0.242. A log loss four times worse than a coin flip alongside a usable ranking means near-0/1 uncalibrated outputs clipped at 10⁻⁶. The comparison measures calibration, which the adapter has a layer for and SGBT was not given. |
| "0 material losses in 64 runs given the same retraining" | True as run, unfair as designed | The LightGBM arm gets no feedback between retrains (2.2). The 64 runs are 16 development streams × 4 settings. |
| "Does nothing when there is nothing to fix" | True on two shuffled controls, false elsewhere | Controls: −0.5%, −1.2%. But on card fraud the default adapter's log loss is 0.144 against the frozen model's 0.0085, 17 times worse, and 0.065 vs 0.010 on BankSim (`benchmarks/queues/README.md`). Crypto alerts: +3.6%. |
| `disable()` is exact | Confirmed | 0 difference. |
| `evict(ids)` is exact | False for predictions | Section 2.4. |
| "Proven in Lean and checked in CI" | Trivial (CI-checked; I did not build them) | The theorems are a bias–variance identity for a weighted mean, the textbook ln 2 bound for a two-expert Bayes mixture, and algebraic rearrangements closed by one tactic. `theory/README.md` itself says "This is standard Bayesian expert aggregation" and that the deployed mixer, batching, delay and the classification branch "are not covered". |
| "Five first-principles mathematical contributions" | Contradicted by the repo's ablation | Replacing a one-step Newton update with the "exact IRLS" (Contribution 1) changes log loss by at most 0.0003 on all five ablation streams (`results_streaming_sota.json`, suite D). The full system is worse than the naive version on `churn_burst` (0.4181 vs 0.4153). |
| "SafeBayes-tempered" | Misnomer | SafeBayes learns its learning rate from data. The code fixes it at 0.15 (`online.py:315`). |
| Cited literature | Real, with minor errors | One reference not found, two misattributed (section 5). |
| "One default configuration with no tuning" | True per stream, misleading overall | The twelve experts and their constants were developed across three versions on these same streams. The README concedes this: "development data, not a held-out test". |
| Regression: "beats everything on 7 of 7" | Overstated | Section 2.3. LightGBM retrained on all data beats the frozen-model adapter on two streams (README concedes). The adapter does beat recalibration by 1–16% (2.3), which is the real result. The "no-drift" Elevators gain is extra data, not adaptation. |
| Finance: streaming baselines are "+5% to +39% worse than the frozen model" | False in 2 of 7 rows | AMF beats frozen on tail-risk alerts (0.5049 vs 0.5157) and all three River models beat frozen on FRED spreads (`results_finance_sota.json`). |
| Finance: adapter wins FRED credit spreads | Loss presented as a win | ARF scores 0.2703 against the adapter's 0.3222. The README table omits ARF and bolds the adapter. The stream is 540 evaluation rows from 2024–2026, under a heading that says 2010–2026. |
| Finance gains on the other six streams | Small and unquantified | −3.0%, −2.3%, +1.2%, −2.3%, +3.6%, +0.8% against frozen; about 1–1.5% against recalibration on the two volatility panels. One seed, no intervals, so I cannot say whether they differ from zero. No standard volatility baseline (HAR, EWMA). |
| "12 of 12, 9 of 9, 6 of 6 across LightGBM, CatBoost, XGBoost" | Pseudo-replication | The same streams with three similar base models, each compared with its own frozen version. |
| Static adapter: "pre-registered, zero-peeking" on 8 datasets | Not verifiable | Protocol, code, results and paper all arrive in the first commit. Result is 3 wins, 5 no-ops, Wilcoxon p = 0.125, against untuned base models; the draft says this itself. |
| "Locked" protocols | Ordered, not independent | Lock commits precede result commits by 4 to 18 minutes in the same session. The results reported under them are nonetheless the most credible in the repository. |

### Scoreboard on data the method was not developed on

| Test | Target | Outcome |
| :--- | :--- | :--- |
| NYC flights review queue | +10% hits | +3.9% for the new rule; the plain adapter found +3.6% more late flights than recalibration and had the best log loss. A small real win. |
| European card fraud queue | +10% hits | Frozen model found the most frauds. Default adapter log loss 17× worse than frozen. |
| BankSim (after a post-hoc fix) | Beat frozen on log loss | Missed. |
| Beijing PM2.5 and ETT sensors | Beat same-information ridge | Ridge won both. |
| Eight market instruments, direction | Beat simple baselines | A constant equal to the training-period up frequency won all eight. |
| SECOM and occupancy label buying | −10% cost | Missed on both. |
| Five regression streams, new mixer | — | +0.8% and +1.3% over the default mixer. |
| Delayed-label loss budget on airlines and bank marketing | Beat a same-budget comparator | Met, with positive intervals. This compares two ways of capping loss, not the adapter against a baseline, and the repository notes that the comparator without the cap is stronger on electricity and bank marketing. |

## 4. Strengths worth keeping

- **It reproduces.** Deterministic scripts, raw result files, and numbers that came out identical in a fresh environment.
- **The no-harm behaviour on stationary data is real** on the two controls tested, and it is the right design goal.
- **Residual correction of a frozen regressor has consistent support** across seven streams, at 1–16% over recalibration.
- **The later experiments are honestly run and honestly reported.** `benchmarks/early/README.md` states that Joulani, György and Szepesvári (2013) already gives the same guarantee and that their construction scored better on two of four streams.
- **The software is a usable wrapper** with working LightGBM, CatBoost and XGBoost support and a clean rollback switch.

## 5. Novelty against prior work

**The citations are real.** I expected invented references, which is the usual mark of machine-written research, and did not find them. Of about 30 works and models named in the bibliography and research notes, all but one were located in primary records (arXiv, Crossref, OpenReview, Hugging Face). "DyGB" could not be found anywhere. Two are misattributed: the ModernNCA entry has an invented title and drops an author, and the KDD 2026 stream paper is cited under a title it does not have. One draft credits a model and two datasets to the wrong organisation and year. Works dated after mid-2026 were verified by web search only; I have no independent knowledge of them.

**The method's parts are each established.** The table gives the closest prior work for each component.

| Component in the repository | Closest prior work | Distance |
| :--- | :--- | :--- |
| Recency-weighted two-parameter recalibration of a fixed model | Gupta & Ramdas, "Online Platt Scaling with Calibeating" (ICML 2023); online label-shift adaptation (Wu et al. 2021; Bai et al. 2022) | Same idea. The repository cites none of these. This component delivers about 70% of the reported gain. |
| Sliding-window nearest-neighbour memory for drift | SAM-kNN (Losing, Hammer & Wersing, ICDM 2016); kNN with adaptive windows (Bifet et al. 2013) | Same idea without a base model. Not benchmarked, although on three streams it is what the adapter reduces to (section 2.1). |
| Neighbours defined by shared tree leaves | Random-forest proximities (Breiman 2001); Lin & Jeon (2006); generalized and local linear forests; RF-GAP (2023); IBUG (Brophy & Lowd, NeurIPS 2022), which retrieves neighbours with a GBDT kernel | Same kernel, long lineage. |
| Local residual correction of a fitted GBDT using that kernel | **MoDeVa 2.0 "GBDT Leaf Kernel", `residual_gnw` head (July 2026)**: a wrapper on a fitted, unchanged XGBoost model whose kernel is leaf co-membership ("two inputs are close when the trees route them to the same leaves") and whose head is "the base model plus a cluster-gated Nadaraya-Watson correction of out-of-fold residuals". For its neighbour-based heads "the retrieval memory can be swapped without refitting". I read this page directly. | Nearly identical to the repository's static adapter and original paper draft. The page has nothing on drift, streaming or time weighting, so the online part is not anticipated there. The research notes list MoDeVa as something to "cite and benchmark against"; neither was done. |
| Local likelihood fit around a query | Tibshirani & Hastie, "Local Likelihood Estimation" (1987) | Same technique. |
| Exponential-weights mixing with switching and forgetting | Fixed share (Herbster & Warmuth 1998); dynamic model averaging (Raftery et al. 2010), which uses the same forgetting-exponent update | Same algorithm with hand-set constants. |
| Keeping a safe default expert, ln 2 bound | Standard Bayes-mixture bound; safe-baseline online learning (Even-Dar et al. 2008; Sani et al. 2014) | Textbook. |
| Delayed-label budget | Joulani, György & Szepesvári (ICML 2013) | The repository says this itself. |
| "SafeBayes" tempering | Grünwald & van Ommen (2017) | Misnomer. SafeBayes is a method "to learn the learning rate from the data". The repository fixes it at 0.15 (and 0.25 and 0.45 in the open PRs). This is ordinary tempered Bayes. |
| "MacKay lag tempering" | MacKay (1992), eq. 2.3 | The formula is MacKay's. The variance plugged into it, a disagreement between two recalibrators, is a heuristic of the repository's own, and it is the component that made fraud predictions 17 times worse. |
| "Exact unlearning" by deleting stored rows | Ginart et al. (NeurIPS 2019): for lazy learners, deleting a point "directly translates to an updated model at inference time" | A known property of instance-based methods, and here not actually exact (section 2.4). |
| Memory adapters on frozen language and vision models | kNN-LM (2020); Tip-Adapter (2022); TDA, a training-free dynamic cache for CLIP (CVPR 2024) | The extension PRs compare with the first two and omit TDA, the closest. |
| kNN residual memory on a frozen tabular foundation model under temporal shift | Wang et al., "The Anatomy and Boundary of Adaptation under Temporal Tabular Shift" (arXiv:2609.12136, 10 Sept 2026). The abstract, which I read, covers prequential adaptation of frozen tabular foundation models under temporal drift on eight streams and finds it "helps some deployments and harms others". The delegated read of the body reports the mechanism as an embedding-space kNN residual corrector over a past-only buffer with recency weighting and global debiasing, on the TabReD streams. | If the body is as reported, very close to the TabPFN track, three months earlier, on a better benchmark, with a more cautious conclusion. Also a 2026 study finding that simply refreshing a foundation model's context with recent rows matches more elaborate memory schemes (arXiv:2610.05352). |

**What is left.** I found no single prior work that assembles all of these around a frozen GBDT, and the search for one was reasonably thorough. So the combination is new in the narrow sense. But a combination of known parts is a contribution only if it does something the parts do not, and the reruns show the parts doing most of the work: recalibration alone on some streams, plain kNN alone on others. What remains for the combination is the mixer's ability to pick between them, about 1.5% from residual memory on classification, and a median 5% on regression.

**The benchmark problems are also documented.** Souza et al. (2020) report that predicting the previous label scores 85% on Electricity and 95% on Covertype, above standard drift-aware learners, and Žliobaitė (2013) made the Electricity point earlier. The repository's 250-row batches blunt this on Electricity (my label-frequency baseline gains nothing there) and not on Covertype. The realistic benchmark for this problem is TabReD (2024), which has real timestamps from industrial data; the repository does not use it.

## 6. The extensions: PR #21 (merged during this review), #20 and #22 (open)

These extend the adapter from gradient-boosted trees to any frozen model that exposes an embedding: language models (FinBERT, ToxicBERT, Qwen2.5-1.5B), TabPFN-v2 and CLIP. PR #21 was merged into `main` at 09:53 UTC on 6 December while this review was running, so its draft paper is now on the default branch. PR #23, opened afterwards, bundles all three; I did not review it. I audited these by reading runners, result files and prose, not by rerunning: they need a GPU.

This is the weakest part of the repository. The pattern from `main` repeats with less restraint: the result files are internally consistent (22 numbers spot-checked against JSON, 15 match), but the abstracts claim things the tables beside them contradict. Every result is one run at one seed with no interval.

**The headline claim is contradicted by the paper's own tables.** The abstract of `paper/universal_rma_draft.md` claims "universal dominance over all frozen-model adapters (7/7 benchmark families)", naming tuned online linear heads, kNN-LM, Tip-Adapter and sliding-window TabPFN.

| Track | What the abstract says | What the result files say |
| :--- | :--- | :--- |
| CLIP, Office-Home | "#1 frozen VLM adapter" | An online linear head scores 81.36% / NLL 0.683 against the adapter's 81.24% / 0.694, at 21 ms per batch against 580. kNN-LM reaches 81.71%. LoRA reaches 82.98%. (`benchmarks/universal_vlm/REPORT.md`, which I checked directly.) |
| CLIP, label-swap test | "3.1×–3.5× Tip-Adapter" | The ratio divides an ablation variant of the adapter (not the default) by the weakest Tip-Adapter setting. |
| TabPFN | "−26.5% mean drifting error, wins 6/8 vs sliding window" | A TabPFN whose context is half old rows, half recent rows scores about −29% and wins 5 of 8 head-to-head. The sliding-window baseline is capped at 2,000 rows while the adapter's memory holds 5,000. Recalibration alone gives −21.2%. |
| FinBERT | "#1 overall NLL (0.5210)" | kNN-LM scores 0.5211 with better F1, no forgetting and about 20× lower cost. The linear-probe baseline was given the model's pooled output, which the report itself calls "collapsed", while the adapter got the richer pre-pooling features. |
| Qwen | "+20.9 points accuracy, ties oracle-tuned LoRA" | The zero-shot model's loss (1.54) is worse than a uniform guess over three classes (1.10); recalibration alone gives 52% of the accuracy gain; a linear head on the same features reaches 80.87% against 81.31%. The LoRA sweep stops one setting short, with loss still falling. The result file was transcribed from a 40-line log that ends before the script's output marker. |
| Qwen | "beats LoRA under delay", "bit-exact recovery from 1,000-sample poisoning" | No such Qwen runs exist. The delay result is from FinBERT and ToxicBERT with LoRA fixed at a non-best learning rate; the poisoning result is from CLIP. |
| Unlearning | "bit-exact (< 10⁻¹⁰), including interleaved poisoning" | Holds when the poisoned rows are the most recent. With rows interleaved, final predictions differ by 0.06–0.19 across three tracks; on FinBERT the result file records `exact_recovery_lt_1e10: false`. This is the same defect I measured in section 2.4. |

**The "Decision-Axis Collapse Law".** Stated as "localized residual memory succeeds if and only if" the embedding has high effective rank and low linear predictability from the model's output, and called "a single predictive geometric law". It rests on seven table rows from four models. It was written after the results it explains, and no prediction from it was tested. The "collapsed" and "uncollapsed" ranges overlap on both statistics; a third category was added for the one row that did not fit; the rank column mixes two different statistics; and the TabPFN geometry was computed on a different embedding from the one benchmarked. On the embedding actually used, electricity sits in the "uncollapsed" range, and the stream the law calls most favourable puts 98% of its weight on global recalibration. It is an after-the-fact description of four models. Calling it a law is the clearest overstatement in the repository.

**Verdict inflation along the way.** The language-model report concludes "CONDITIONAL GO"; the research program upgrades that to "SOLID_GO_SIGNAL" and the pull request to "GO". The vision report concludes "PIVOT_RECOMMENDED"; the pull request calls it "#1 Frozen VLM Adapter". Several go/no-go criteria written 95 minutes before the results were not met, including "match or beat online LoRA" on CLIP and "0% source-domain forgetting".

**PRs #20 and #22 ("decision models", "System 1.5").**

- The flagship benchmark has no code. Nothing in the branch loads the trajectory data or runs the early-stopping replay; there is a result file and nothing that produced it. The notebook cited as "executed" has no outputs.
- "Frozen" on four of the streams is a scikit-learn logistic regression on supplied embeddings, not the named model. The "localized regression" stream is a synthetic flip of 85% of labels in one cluster. Neither is stated in the paper.
- The claim that the adapter "rescues" an early-stopping policy (10% → 43% resolve rate) omits that never stopping early scores 44.7%, higher than every adaptive policy.
- The abstract's numbers for "RMA v2" are the better of v1 and v2 per metric. The paper's own tables bold a plain kNN over the adapter on its stationary control and recalibration over the adapter on early-stop precision, while the abstract says the adapter "consistently outperforms" both.
- Adapter settings changed between runs on the same streams, with the best reported.

I could not determine whether the Hugging Face model and datasets these PRs cite exist as described.

## 7. Publishability, and what a publishable version would need

**As it stands.** A reviewer at KDD, NeurIPS or ICML would reject the GBDT paper on three grounds that are each sufficient: the reference baseline is not competitive, the obvious simple baselines are missing, and all positive results are on development data while the held-out tests are null. The "universal" paper would be rejected faster, because its abstract contradicts its tables and its central "law" is untested. Submitting either under a real name carries reputational risk, since the contradictions are in the repository's own files and take minutes to find.

**What could be published honestly.** One of two things:

- *A short empirical paper or workshop paper*: "How much of drift adaptation for a frozen tabular model is recalibration?" The finding that a two-parameter online rescaling recovers about 70% of the gain usually attributed to adaptation (51–95% per stream here), that a base-model-free kNN recovers most of the rest on the classic stream benchmarks, and that a mixer over both adds a few percent with no harm on stationary data, is modest, true on this evidence, and useful to practitioners. The negative results on fraud, sensors and markets belong in it.
- *A software note* for the wrapper itself, without performance claims beyond the above.

**What that would take.**

1. **Change the reference.** Report every result against (a) the model with online recalibration and (b) the same model retrained on a schedule and recalibrated. Drop comparisons with the bare frozen model from headlines.
2. **Add the missing baselines.** Sliding-window kNN and SAM-kNN; an online logistic regression on the frozen score plus features; River forests given the same recalibration layer and scored on AUC as well as log loss; MoDeVa's leaf-kernel head; LightGBM retrained at matched compute; a TabPFN-class model with a refreshed context; HAR or EWMA for the volatility streams.
3. **Replace the benchmark.** Drop covertype in file order and the synthetic label flip. Use TabReD and streams with real timestamps and realistic label delay. Fix the evaluation streams before any further method changes, ideally chosen by someone else.
4. **Report uncertainty everywhere.** Several seeds, block-bootstrap intervals on every table (the retraining matrix already does this well), and a rank test across streams. Stop counting the same stream under three base models as three wins.
5. **Simplify, then ablate.** The repository's own ablation suggests three or four experts would do. Show which components survive on held-out data, and remove the ones that do not, including the IRLS refinement and probably the lag tempering.
6. **Correct the named claims.** "Exact unlearning" becomes "exact removal from memory", or the mixer state is reset on eviction and the cost measured. "SafeBayes" becomes "tempered". The Lean proofs are described as sanity checks of textbook identities, or dropped. The "law" is dropped unless a prediction from it is registered and then tested on new models.
7. **Engage the close prior work** in section 5, especially online Platt scaling, SAM-kNN, MoDeVa and Wang et al.

None of this is quick, and the likely outcome is a smaller claim than the repository now makes. That smaller claim is the one the evidence supports.

## 8. Limits of this review

- Reruns cover eight of nine classification streams and one regression stream, at one seed each. The other regression figures in 2.3 are the repository's own. I did not rerun the finance, CatBoost/XGBoost, static-adapter or Lean suites; for those I read the code and the committed result files.
- I did not run River or CapyMOA models. Statements about them use the repository's own numbers.
- My baselines were chosen in advance and not tuned. A tuned or time-weighted kNN, or a calibrated streaming forest, might narrow the adapter's margins further; I did not test that.
- Commit timestamps are author-supplied and can be rewritten. I took them at face value.
- Sections 5 and 6 rest on two delegated audits (a web literature check and a read of the PR branches). I spot-checked the PR audit against the branches on five points and all held: the Office-Home table, the abstract's wording, the unexecuted notebook, the truncated Qwen log, and the early-stopping numbers. For the literature I opened the MoDeVa page and the arXiv abstract of Wang et al. myself; the other records are as the delegated search reported them, and everything dated after mid-2026 is outside my own knowledge.
- The extension tracks were not rerun.
