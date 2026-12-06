# How much adaptation can we keep while labels are missing?

Two experiments address different decisions. A binary forecaster can spend a fixed log-loss budget while it waits for labels. A regression forecaster can use neighboring sensors that report sooner. The first produced a proved bound and a policy that beat a same-budget comparator on two transfer streams. In the second, a simple regression won the same-information comparison.

## Can the binary adapter keep most of its gain under a hard budget?

We used the repository's frozen LightGBM and raw RMA on identical rows. Each batch contained 50 predictions. Labels became available four batch starts later, with up to 200 outstanding predictions, and settled in reverse order within a batch. All methods saw the same forecasts and releases. The first 20% initialized the models. Each ledger started with a total budget of ln 2 nats. Both classes had a probability floor of approximately 1e-12 in the scored expert forecasts.

| Stream | Test rows | Frozen log loss | Raw RMA | Bayesian lanes | 48-bit ledger | Batch-sized ledger | Raw gain retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Electricity, development | 36,250 | 0.63746 | 0.46586 | 0.49713 | 0.53386 | **0.47638** | 93.9% |
| Airlines, transfer | 32,000 | 0.61440 | 0.57434 | 0.60309 | 0.59338 | **0.58013** | 85.5% |
| Bank marketing, transfer | 36,169 | 0.56203 | 0.25810 | 0.28944 | 0.31198 | **0.26346** | 98.2% |
| Shuffled house control | 18,228 | 0.25472 | 0.25322 | 0.25470 | 0.25450 | **0.25450** | 14.9% |

Lower mean log loss is better. Gain retained is (frozen loss minus served loss) divided by (frozen loss minus raw RMA loss). On the control the denominator was just 0.00150 nats per row. Bold identifies the batch-sized ledger. [Transfer criterion fixed before scoring the last three streams](budget-transfer.md).

![Share of unconstrained RMA gain retained by each method](../../../assets/benchmarks/delayed_budget_gain.png)

**Why does the choice of precision matter?** The ledger multiplies liability by the actual frozen-to-served likelihood ratio when an outcome arrives. Rounding liability upward keeps the accounting conservative. With a 48-bit grid, even a long run of correct forecasts can bank only about 48 bits of gains. Splitting this across 200 outstanding rows can clip a useful correction indefinitely. With a 1e-12 floor a single ticket can cost up to 40 bits, so the batch policy banks up to 8,000 bits before gains meet the grid floor. Both settings enforce the same external loss limit. The width controls how much *earned* improvement remains available to spend.

**Could an existing method do this?** Yes. Give each of 200 lanes its own Bayesian mixture of frozen and raw RMA, and reuse a lane only after its label arrives. With frozen prior 2^(-1/200), each lane's mixture assigns at least that prior times the frozen likelihood to its entire outcome sequence. Multiplying the lane inequalities gives the same ln 2 cap in exact arithmetic. This is a direct application of the independent-learner reduction for delayed feedback. Our comparator uses log odds in floating point. The JSON files also include its predictions passed through the exact-ratio ledger. The unguarded lane comparator is the stronger one on electricity and bank marketing. [Joulani, György and Szepesvári, ICML 2013](https://proceedings.mlr.press/v28/joulani13.html).

**How certain is the ranking?** Exploratory 95% paired moving-block intervals for the Bayesian lanes' excess mean loss over the batch-sized ledger were [0.0156, 0.0309] on airlines and [0.0072, 0.0539] on bank marketing with 1,000-row blocks. Both stayed positive with 200-row blocks. On the shuffled control both intervals spanned zero. These intervals resample the observed prediction paths. They do not measure variability across retrainings, datasets, or delay schedules. Bank marketing's worst realized prefix spent **0.6911** of **0.6931** allowed nats. The experiment uses the existing benchmark feature matrices, including bank campaign features. It establishes a comparison between serving policies on the same forecasts. Claims about pre-call bank decisions would require checking feature availability.

## How do I serve a budgeted prediction?

```python
from residual_memory_adapter import BinaryLossBudget

# Create once for the entire binary stream. Keep this instance across batches.
budget = BinaryLossBudget.for_delayed_batches(max_outstanding=200, probability_floor=1e-12)

# On prediction. The frozen comparator is the exact probability passed to issue.
p, diag = rma.predict_with_diagnostics(X_batch, t=t_batch)
tickets = [budget.issue(float(f), float(q)) for f, q in zip(diag["base_pred"], p)]
served = [item.probability for item in tickets]
# Keep the ticket ID with each forecast. Serve these probabilities at full precision.

# On feedback for a row. Settle once on the same ledger, in any order.
budget.settle(tickets[row].ticket, int(label))
# Update rma separately using the original features, times and saved expert predictions.
```

The frozen class-1 probability must lie strictly between 0 and 1. If your base can output an endpoint, clip it first and use that exact clipped value as the comparator. The floor supplied to the batch policy sizes its credit grid. The caller controls any clipping of the input probabilities. For a custom allocation use `BinaryLossBudget(2).issue(frozen, proposed, max_factor=k)` on a persistent instance. Each call reserves one new ticket. A missing label leaves its reservation outstanding. The ticket identity, process lifetime and full precision of the issued number are part of the contract. Durability across restarts, multi-process coordination and deployment latency remain open engineering work.

**What exactly did Lean prove?** For each ticket, reserve the larger of the two ratios of frozen to served outcome probability. The product of settled ratios and outstanding reservations starts at one and stays within the cap at every issue or settlement. Every assignment of pending outcomes respects the bound. Taking logs gives cumulative excess log loss at most ln 2 at every issuance prefix, for any outcome sequence or settlement order. Lean checked the rational projection, trace invariant, and completion theorem. Python computes ratios from the actual returned floats, rounds the ledger conservatively, and tests numeric boundaries and concurrent issue. This is a stream-wide log-score guarantee. Individual rows, groups, accuracy and financial loss have separate meanings. A frozen comparator can be paired with any prediction source, including a retrained model. [Lean proofs](../../../theory/RMA/DelayedBudget.lean) · [Python implementation](../../../src/residual_memory_adapter/budget.py).

**Why not promise ln 2 against the better of frozen and adaptive under arbitrary delays?** Consider a batch of n binary forecasts issued before any labels, with experts predicting all zeros and all ones. If the served probabilities are q₁,…,qₙ, the product of the probabilities assigned to these two constant sequences is ∏qᵢ(1−qᵢ) ≤ 4⁻ⁿ. At least one sequence costs ≥ n ln 2, and its matching expert scores zero. The same example with interior expert probabilities approaches the bound. For squared loss with a known outcome interval, the worst excess occurs at one of its endpoints because the excess is affine in the outcome. Lean checks that endpoint result. A regression serving policy still needs its own implementation and tests.

## Can timely peers beat local residual memory during an outage?

We withheld local readings for alternating 24-hour periods and released them together the next midnight. Peers were available after one hour. Both assumptions are simulated. Each dataset used its initial 40% for frozen training, its next 20% to warm online models, and its final 40% for evaluation. Ridge and periodically retrained LightGBM used the same augmented features, most recent 4,000 released training rows and 30-day refit schedule. All RMA arms updated daily. [Locked protocol](protocol.md) · [Complete results](results.json).

![Outage RMSE for seven methods on the two sensor networks](../../../assets/benchmarks/early_peer_outages.png)

| Question | Beijing PM2.5, 6,846 outage hours | ETT oil temperature, 3,488 outage hours |
| --- | --- | --- |
| How much does fresh peer information help RMA? | RMSE 66.21 → 24.62, a 62.8% reduction [59.2%, 66.4%] | 1.948 → 1.611, a 17.3% reduction [12.8%, 21.6%] |
| Does a week-old feed work? | 66.09 RMSE | 1.971 RMSE |
| Does peer RMA beat same-information periodic tree retraining? | 24.62 vs 30.19 | 1.611 vs 1.848 |
| Does peer RMA beat same-information ridge? | 24.62 vs **23.84**. Relative reduction interval [−10.2%, 3.1%]. | 1.611 vs **1.438**. Relative reduction interval [−18.2%, −5.3%]. |

**Verdict.** The locked success criterion failed. Ridge scored lower RMSE on both. Peer speed mattered, especially late in an outage. During the first six ETT hours, fresh-peer RMA scored 1.087 versus 1.081 for local RMA. The paired intervals use seven successive outage days per block and 4,000 draws. Feature perturbation tests cover withheld targets and future peers. One target per network, assumed peer latency and an alternating outage schedule leave performance during real or correlated outages unresolved. No drift event labels were used. [UCI observations](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) · [ETT source revision](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small).

## Reproduce

From the repository root, install dependencies and run the same evaluations. The sensor loader verifies input hashes. The binary loader uses the repository's OpenML sources and preprocessing.

```sh
python -m pip install -e ".[dev,streaming]" matplotlib
python benchmarks/heldout/early-signals/run.py --cache ../signal-cache --out benchmarks/heldout/early-signals/results.json
python benchmarks/heldout/early-signals/budget_replay.py --dataset electricity
python benchmarks/heldout/early-signals/budget_replay.py --dataset airlines
python benchmarks/heldout/early-signals/budget_replay.py --dataset bank_marketing
python benchmarks/heldout/early-signals/budget_replay.py --dataset house_16H_stationary
python benchmarks/heldout/early-signals/plot.py
python -m pytest -q
```

The [Lean CI commands](../../../theory/README.md#reproduce) check all imported proofs and audit the public theorems.
