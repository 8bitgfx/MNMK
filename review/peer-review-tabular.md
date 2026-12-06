# Peer review: the tabular core

Scope: the adapter for frozen gradient-boosted models (`ResidualMemoryAdapter`, the loss-budget wrapper, and the benchmarks under `benchmarks/tabular/` and `benchmarks/heldout/`) · `main` at `d24d492` · 6 December 2026
The language-model, vision and decision-model work is reviewed separately in [`reviewer-reply.md`](reviewer-reply.md). The audit this builds on is [`referee-report.md`](referee-report.md).
New reviewer runs for this document: [`scripts/regression_retrain_recal_check.py`](scripts/regression_retrain_recal_check.py) and [`scripts/bike_lag_check.py`](scripts/bike_lag_check.py), outputs in [`results/`](results/).

## Summary and recommendation

The tabular core is a sound, reproducible piece of engineering with one result that deserves to be taken further. Correcting a frozen regression model from its recent errors beats online recalibration on all seven regression streams, and I have now checked that the gain survives a fair retraining baseline: it is positive on all seven against the best alternative, including a model that is both retrained and recalibrated, with a median of 3.7%. On classification the picture is unchanged from the audit: most of the benefit is recalibration, and the part the method is named for adds little.

The README at this commit states the evidence accurately and has withdrawn the earlier headline claims. What is missing is confirmation: nearly every positive number comes from streams the method was developed on, at one seed.

**Recommendation: major revision.** A scoped empirical paper is within reach. A method paper for a main track is not, until the regression result holds on streams the project has never used.

| Criterion | Assessment |
| :--- | :--- |
| Reproducibility | High. Every number I reran matched to four decimals, including the seven regression streams in this review. |
| Soundness | Fair. Claims now match the evidence, but the evidence is development data at one seed with some baselines still missing. |
| Novelty | Low for the components, each of which is established. Moderate for the empirical finding about where residual correction helps. |
| Significance | Modest and practical. A few percent on a production model without retraining is useful to practitioners. |

## What is promising

### 1. Residual correction of a regression model

This is the strongest result, and my new check supports it more than I expected.

The repository compares the adapter with a model retrained on all data every ten batches. As in the classification comparison, that retrained model received no feedback between retrains. I added the fair middle arm: the same model with a two-parameter recalibration refreshed every batch. Figures are RMSE; "recalibrated" is the better of the adapter's two stand-alone recalibration experts, chosen in hindsight, which favours the baseline.

| Stream | Frozen, recalibrated | Frozen + adapter | Gain | Retrained, recalibrated | Retrained + adapter | Gain | Best adapter vs best non-adapter |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UK air quality (hourly) | 7.320 | 6.165 | −15.8% | 7.289 | 6.388 | −12.4% | −15.4% |
| Toulouse bikes | 5.927 | 5.378 | −9.3% | 6.479 | 5.463 | −15.7% | −9.3% |
| Bike sharing (hourly) | 64.17 | 58.31 | −9.1% | 58.79 | 54.40 | −7.5% | −7.5% |
| NYC taxis | 4.627 | 4.401 | −4.9% | 4.452 | 4.286 | −3.7% | −3.7% |
| Elevators (shuffled control) | 2.549 | 2.454 | −3.7% | 2.286 | 2.253 | −1.5% | −1.5% |
| King County houses | 133.49 | 130.96 | −1.9% | 126.87 | 125.11 | −1.4% | −1.4% |
| Online news | 0.8942 | 0.8846 | −1.1% | 0.8828 | 0.8778 | −0.6% | −0.6% |
| **Median** | | | **−4.9%** | | | **−3.7%** | **−3.7%** |

The last column is the fairest single figure: the best adapter cell in the row against the best cell without the adapter. It matters on Toulouse, where retraining on all data makes the base model worse than the frozen one, so the −15.7% there is against a weak baseline and −9.3% is the honest number. Elevators is a shuffled control with no drift, where the gain comes from extra labelled rows; leaving it out raises the median, so it is not flattering the result.

What this shows:

- **The gain is additive.** The adapter improves on recalibration in all fourteen comparisons, on frozen and on retrained models alike. An adapter configuration is the best cell in every row.
- **The fair figure is smaller than the repository's.** Against the bare retrained model the median gain is 13.8%. Against the best alternative it is 3.7%. The same thing happened on classification.
- **The gain is concentrated.** It is 7 to 16% on the three streams with strong short-term structure (air quality, both bike streams) and 0.6 to 1.9% on houses and news.
- **On four of seven streams the adapter substitutes for retraining.** A frozen model with the adapter matches or beats a retrained and recalibrated model on air quality, both bike streams and taxis. Where more training data is what matters (houses, news, elevators), retraining wins and the adapter adds a little on top.

**The forecasting baselines I expected to explain the gain did not, on the one stream where I tested them.** The audit noted that the frozen models have no lagged features and that a forecaster would add them. On bike sharing I added the same hour one week earlier, the mean of the last revealed week and of the last revealed day:

| Bike sharing, RMSE | Bare | Recalibrated | With adapter |
| :--- | ---: | ---: | ---: |
| Frozen, original features | 115.72 | 64.17 | 58.31 |
| Retrained, original features | 83.99 | 58.79 | 54.40 |
| Frozen, with lag features | 94.85 | 75.41 | 68.61 |
| Retrained, with lag features | 79.42 | 67.01 | 61.27 |
| Ridge on the frozen prediction and the lags | 67.09 | | |

The lag features made the recalibrated models worse, and the adapter added 7 to 9% on top of every base model. The ridge (67.09) did not beat recalibration at the same half-life of 500 rows (66.77). My hypothesis was wrong for this stream, under its one-week label delay. With labels arriving hourly, a lag of one hour would be a much stronger competitor, and that case is untested.

Limits, which keep this at "promising":

- **These are the development streams, at one seed.** There are no intervals. The README's "5 held-out streams" are five of these same seven; they were held out only for choosing the optional Gram mixer, and the adapter was developed on them. That note does supply a second seed for five streams: the adapter's RMSE moves by 0.2 to 3.3% between seeds, and on King County the move (1.9%) is as large as the gain.
- **The lag test covers one stream.** Toulouse and the air-quality data interleave several stations and need per-station lags, which I did not build.
- **The nearest held-out regression audit was negative.** On the Beijing PM2.5 and ETT sensor outages, a ridge regression given the same information beat the adapter's peer-sensor variant on both. That audit tested a different question from the table above, but it is the only regression evidence on data the method was not built on.
- **The recalibration baseline could be a little stronger.** On bike sharing a half-life of 50 rows, which I tried in the audit, gives 63.20. Against that the frozen-model gain is 7.7%, not 9.1%.
- **The README calls the result "verified".** "Supported on development streams" is what the evidence allows.

### 2. The loss-budget wrapper

`BinaryLossBudget` caps how much worse than the frozen model the served predictions can be, in cumulative log loss, when labels arrive late and out of order. The bound is proved, it held on all 16 market streams, and on the held-out airlines and bank-marketing audit it kept 85 to 98% of the adapter's gain. This is the one component with a guarantee and a passed held-out test. The underlying bound is textbook and the delayed-feedback idea is Joulani et al. (2013), which the repository says itself; the contribution is a careful implementation.

### 3. Safe behaviour when nothing has changed

On the two shuffled controls the adapter costs nothing (−0.5% and −1.2%), and `disable()` returns the frozen model exactly. For a tool that sits on a production model this is the right priority. It is not unconditional: see item 5 below.

### 4. Classification gains that survive a fair baseline

Against a retrained and recalibrated model the adapter still improves log loss by 9.0% on electricity and 8.4% on bank marketing. On the held-out flights audit the adapter with retraining found 3.9% more late flights than recalibration, with an interval that excludes zero. These are small and real.

### 5. The recalibration finding

"About 70% of the gain from adapting a frozen tabular model is a two-parameter online rescaling" is a useful result for practitioners, and the repository now states it. It tells a team what to try first.

### 6. Reproducibility and the corrected record

The scripts are deterministic and the result files match. The README and `docs/standards-and-gaps.md` at this commit report the null and negative held-out results beside the positive ones. That is uncommon and worth keeping.

## What needs more work

Ranked by how much each would change the assessment.

| # | Issue | Action | Confirms the result | Kills it |
| :--- | :--- | :--- | :--- | :--- |
| 1 | The regression result has no held-out confirmation | Run at least eight regression streams with real timestamps that were never used in development (TabReD is the obvious source), against the retrained and recalibrated baseline | A paired block-bootstrap interval that excludes zero on most streams, with a median gain near 3% or better | Gains indistinguishable from zero, as on the sensor audit |
| 2 | Forecasting baselines are tested on one stream | Per-station lag features and an online ridge on Toulouse and air quality; explain why ridge won on the held-out sensors | The adapter still adds to a lag-feature model | A lag-feature model or ridge matches the adapter on the streams where the gain is largest |
| 3 | One seed, no intervals | Block bootstrap over each stream and a sign or rank test across streams. Count each stream once, not once per boosting library | Intervals that exclude zero | Intervals that include it |
| 4 | Twelve experts where three may do | The repository's own per-expert file shows a single residual expert, chosen in hindsight, matching or beating the full adapter on four of seven regression streams. Test a three-expert version (frozen, one recalibrator, one residual expert) on held-out data | The small version matches the full one, which simplifies the method and the paper | The full bank is needed, which would then be a finding in its favour |
| 5 | The default delay handling can do serious harm | On card fraud the default made log loss 17 times worse than the frozen model. Make the safe setting (`lag_anchor="frozen"`) the default or remove the heuristic, then rerun fraud and BankSim | No stream where the default adapter is materially worse than frozen | The harm persists on rare-event streams |
| 6 | Classification lacks the simple baselines | Add a time-weighted nearest-neighbour classifier (SAM-kNN) and give the streaming forests the same recalibration layer. Drop covertype in file order | The mixer beats recalibration plus nearest neighbours on held-out streams | It does not, and the classification claim reduces to "recalibrate, and add nearest neighbours" |
| 7 | The regression suite's own retraining baseline is handicapped | `Wt-Retrain` refits on at most the last 4,000 rows and is worse than the frozen model on four of seven streams. Replace it with all-data retraining plus recalibration, as in the table above | — | — |
| 8 | Finance and the static adapter | Finance: add standard volatility baselines (HAR, EWMA) and intervals. Static: tune the base models and benchmark against MoDeVa's leaf-kernel residual head | Gains beyond the 1 to 3% now reported | Current evidence (3 wins, 5 ties, p = 0.125) stays as it is |
| 9 | Eviction in the tabular adapter | Port the replay fix from the neural adapter, or keep the documented limit | — | — |

Items 1 to 3 decide whether there is a positive result to publish. Items 4 to 6 decide how simple and safe the method is. The rest is housekeeping.

## What this supports as a paper

**Now:** an empirical paper for a venue that judges correctness over novelty, such as TMLR or DMLR. Its content would be: how much of adaptation for a frozen tabular model is recalibration; where correcting from recent errors adds to that (regression, most on streams with short-term structure) and where it does not (classification, held-out fraud, sensors and markets); and the loss-budget wrapper as the safety mechanism. The negative results belong in it.

**After items 1 to 3, if they pass:** a stronger version of the same paper with the regression result as its positive finding. It would still need to position itself against online Platt scaling (Gupta & Ramdas, ICML 2023), which the README now cites and which owns the recalibration mechanism, and against local linear forests, the established way to correct a tree ensemble with a local fit.

**Not supported:** a claim of a new method that beats the state of the art in stream learning.

## Small corrections to the current README

- "Verified" for the regression gain should read "supported on development streams", and the fair figure against retraining (median 3.7%) should sit beside the 5%.
- The regression table's "best non-RMA" for bike sharing (66.77) uses a slower recalibration than the adapter's own fast expert achieves alone (64.17).
- The caveat about missing lag baselines can note that bike sharing has now been tested under its weekly label delay and the gain held.
- "5 held-out streams" for the Gram mixer should say they were held out for that mixer only.

## Limits of this review

- **New runs.** Seven regression streams at one seed, with the repository's protocol. They reproduce the repository's own figures for the bare and adapter arms exactly; the recalibrated arm is the new part. The recalibrator is the better of two half-lives picked after the fact.
- **Lag features.** One stream, three hand-chosen lags, settings fixed before running. A more careful forecasting model might do better than mine.
- **Not rerun.** The held-out audits, finance, the static adapter, the other boosting libraries and the Lean proofs. For those I rely on the repository's files as read during the audit.
- **Code version.** I ran the tabular adapter from the commit I audited (`c0ccd4c`). At `d24d492` its source differs only in a docstring.
