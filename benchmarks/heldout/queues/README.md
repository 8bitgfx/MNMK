# Can RMA find more cases in a fixed review queue?

We ranked NYC flights before departure and European card transactions after each hour of activity. The primary target was 10% more observed positive cases at the same review capacity than the best of periodic retraining, rolling group frequency and global recalibration. **The decision rule missed that target on both real datasets.** It found 381 more delayed flights in the schedule-ordered replay (+3.90%) and exactly as many fraudulent payments as its reference. A separate change to delayed-feedback handling substantially improved the quality of rare-event probabilities.

![Queue results and the fraud lag-anchor ablation](../../../assets/benchmarks/queues_transfer.png)

## NYC flights

Train on EWR and LGA before September 2013. Test September–December on all three origins. JFK was held out of initial training and could supply feedback during evaluation. At the start of each hour, review up to 20 departures scheduled 60–119 minutes ahead. Include cancellations and other missing outcomes in the queue, count only observed delays of at least 15 minutes as hits, and score log loss only on labeled flights. There were 111,866 forecasts, 109,619 known outcomes, 22,677 late arrivals and 40,658 review slots. The replay assumes events are visible when they occur. Actual publication latencies are unavailable. [Original dataset and field definitions](https://nycflights13.tidyverse.org/reference/flights.html).

| Method | Late flights found | Mean log loss | JFK hits | Routine-hour hits | Disrupted-hour hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen, schedule only | 9,729 | .50239 | 2,432 | 4,976 | 4,753 |
| Frozen, plus recent departures | 9,781 | .46205 | 2,227 | 4,933 | 4,848 |
| Rolling origin rate | 8,815 | .51429 | 2,320 | 4,298 | 4,517 |
| Global recalibration | 9,781 | .46809 | 2,227 | 4,933 | 4,848 |
| Ordinary RMA | 10,134 | **.45649** | **2,559** | 5,248 | 4,886 |
| Group evidence mixture | 10,140 | .45890 | 2,438 | 5,251 | 4,889 |
| Periodically retrained tree | 9,706 | .47390 | 1,983 | 4,932 | 4,774 |
| Retrained tree plus RMA | **10,195** | .45825 | 2,376 | **5,264** | **4,931** |
| Evidence-based challenge rule | 10,162 | .45888 | 2,449 | 5,262 | 4,900 |
| Challenge under the original frozen loss budget | 9,815 | .46007 | 2,243 | 4,985 | 4,830 |

The paired 95% interval for the challenge rule's lift over global recalibration was **+2.20% to +5.75%**, resampling whole UTC days. For protected predictions it was **−0.02% to +0.74%**. A disrupted hour has at least 30% late arrivals among known outcomes. That grouping is used only after prediction. Of the 381 additional hits, 329 came in routine hours and 52 in disrupted hours. JFK counts are within the shared queue and depend on how many alerts each method assigns to the airport.

The [protocol](protocol.md) fixed source-order ties before scoring. Under those rules the challenge found 10,170 versus 9,782 (+3.97%, interval +2.30% to +5.86%). For the headline operational replay we also sorted each queue by scheduled fields, since archive row order is unavailable before departure. This materially changes the coarse rolling-rate baseline and barely changes the conclusion about the challenge rule. [Source order](flights_neutral.json) · [Schedule order](flights_neutral_schedule.json).

## European card fraud

Use the original 284,807-row ULB/Worldline file. Train at the end of day one on its 94,252 already-settled transactions. Rank day two's 140,021 transactions in 24 hourly queues, reviewing 480 in total. There were 211 frauds. The six-hour verification delay for **all** transactions is an assumption. The public data omit card and merchant identities, investigation-selection decisions and actual verification times. Prior-hour volume and mean amount are available to all augmented models. Amount bands define the groups. This evaluates retrospective review, with no estimate of prevented losses. [Worldline/ULB data and public download](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data).

| Method | Frauds found | Mean log loss |
| --- | ---: | ---: |
| Frozen, original transaction features | **157** | .00849 |
| Frozen, plus previous-hour signals | 155 | .00854 |
| Rolling amount-band rate | 0 | .01433 |
| Global recalibration | 155 | .00873 |
| Ordinary RMA | 153 | .14406 |
| Group evidence mixture / challenge rule | 155 | .01091 |
| Periodic retraining | 141 | .01799 |
| Retrained tree plus ordinary RMA | 141 | .18710 |
| Protected challenge | 155 | .00855 |
| RMA with frozen lag anchor, follow-up | 155 | **.00789** |

The broad-challenge rule never promoted a retrained base on this short stream. The new evidence mixture recovered two detections versus ordinary RMA. The transaction-only frozen model still caught the most. A one-day holdout cannot establish performance across fraud campaigns. [Locked arms](cards_neutral.json) · [Follow-up arms](cards_frozen.json).

## Why did the lag anchor matter?

At long label delays, the original binary adapter shrinks predicted log odds toward zero. That moves a rare fraud probability toward 50%. The opt-in alternative shrinks the *correction* toward zero, leaving the frozen model's own log odds as the anchor. If the lag scale is s, the new log odds are (1−s) times the frozen log odds plus s times the adaptive log odds. The same predictions at full scale are used under either setting.

```python
from residual_memory_adapter import ResidualMemoryAdapter, SettledEvidenceMixer

rma = ResidualMemoryAdapter(frozen_model, X_init, lag_anchor="frozen")
mixer = SettledEvidenceMixer(half_life=24, prior_weight=0.1)
served = mixer.predict(groups, global_probs, rma_probs, now=issue_hour)
# Save both probability arrays and their group keys with the issued decisions.
mixer.update(settled_groups, saved_global, saved_rma, labels, now=feedback_hour)
```

**Independent transfer.** The anchor was conceived after examining the ULB holdout. Before scoring BankSim we locked a separate test. BankSim is a published agent-based simulation of bank payments. We used the distributed transaction file as supplied and assumed seven-day label delay. On 324,155 test transactions across 90 days, mean log loss was **.06525 for neutral RMA, .01046 for frozen-anchor RMA and .01025 for the frozen tree**. At 1,800 reviews, these methods found 1,773, 1,775 and 1,773 frauds respectively. The anchor's advantage over neutral RMA transferred. It missed the requirement to beat the base on log loss. The two additional catches came in a nearly saturated synthetic queue. [Authors' paper](https://www.msc-les.org/proceedings/emss/emss2014/emss2014_144.html) · [Transfer protocol](banksim-protocol.md) · [Results](banksim.json).

## How the improvements were measured

* Every augmented arm uses the same information. Flight signals are origin-level departure count and mean observed delay over the previous two hours. Target arrivals enter memory only after reconstructed arrival time. No record in the flight data had departed at its own queue cutoff.
* Each group starts with 10% weight on RMA. Each settled case adds the challenger-minus-global log likelihood for the observed outcome to its group evidence. Evidence decays toward the prior with a 24-hour half-life on flights and six hours on cards. A simple global comparator uses the adapter's medium-horizon global calibration expert. The rolling comparator shrinks up to 200 group labels toward the latest 2,000 network labels with 20 pseudo-observations.
* Retrain every 30 days on flights and six hours on cards, using matured labels from the latest 45 days or 24 hours respectively. Compare retrained RMA against the evidence mixture. Serve the challenger when its weight exceeds one half in at least two groups. Reset this comparison on each retrain. Outcomes arriving across a model refresh can train the new memory, while model-specific expert weights learn only from that model's issued forecasts.
* Trees use 100 rounds and 15 leaves. RMA uses a 1,000-row memory. The protected arm uses the original frozen expert's probability and an independent factor-two ledger per dataset, with a 1.02 ticket limit. Loss protection applies to stream-wide binary log loss. It gave up most of the additional flight alerts.

## Reproduce

From the repository root:

```sh
python -m pip install -e ".[dev]" matplotlib
python -m pip install --no-deps --target ../queue-cache/pkg nycflights13==0.0.3
python benchmarks/heldout/queues/run.py flights ../queue-cache/pkg/nycflights13/data
python benchmarks/heldout/queues/run.py flights ../queue-cache/pkg/nycflights13/data --flight-order source
python benchmarks/heldout/queues/run.py cards ../queue-cache
python benchmarks/heldout/queues/run.py cards ../queue-cache --lag-anchor frozen
python benchmarks/heldout/queues/banksim.py ../queue-cache
python benchmarks/heldout/queues/plot.py
```

For the flight lag-anchor sensitivity, add `--lag-anchor frozen` to either flight command. Input transaction and flight files are SHA-256 checked. If Kaggle requests authentication for BankSim, download the publisher's ZIP into the cache as `banksim.zip`. [Publisher's dataset](https://www.kaggle.com/datasets/ealaxi/banksim1).
