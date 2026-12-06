# When is a faster label worth buying?

We tested whether an adapter can choose one verification that helps both the case being checked and later decisions. **The locked selector missed the 10% cost-reduction target on both archives.** It selected a different ticket from the best individual inspection on just 5 of 41 semiconductor days and 4 of 408 nonempty time bins in the room study (evaluated on the selector's own forecasts). The main practical improvement in the follow-up came from allowing the system to skip verification.

## Recorded outcomes, simulated operations

[UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom) records timestamped semiconductor process measurements and pass/fail outcomes. [UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection) records room sensors and occupancy determined from timestamped photographs. Every evaluated row has an eventual outcome. The replay assumes the outcome is available to an expedited verifier, that verification is perfect, and that deferring that one action by one bin has no additional cost. The archive timestamps stand in for issue times. Actual service times, costs, effects of intervening and willingness to pay are unknown.

SECOM contributed 618 fitting and 831 test rows, with 37 failures in 41 test days. Occupancy contributed 8,224 fitting and 12,185 test rows, with 2,637 occupied readings in 408 nonempty half-hours from one office. Consecutive readings are dependent. Initial training used complete bins before the 40% boundary. Testing began after the embargo. Each policy observed its own selected label one bin later and all others four bins later. The full stream was scored, including queries and startup. [Protocol committed before outcomes were scored](protocol.md).

## Cost on the full test stream

A miss costs 5 units, a false alarm 1, and a verification 0.25. Lower is better. All mandatory-query policies buy the same number of verifications on each dataset. Random is the mean of three fixed seeds.

| Serving and inspection policy | SECOM | Occupancy |
| --- | ---: | ---: |
| RMA, ordinary feedback only | 184.00 | **347.00** |
| RMA, random | 187.58 | 437.33 |
| RMA, highest probability | **181.25** | 422.00 |
| RMA, closest to 0.5 | **181.25** | 404.00 |
| RMA, direct decision value | 182.25 | 415.00 |
| RMA, direct plus downstream value | 187.25 | 410.00 |
| Frozen tree, direct decision value | 183.25 | 479.00 |
| Global recalibration, same tickets as downstream selector | 195.25 | 456.00 |

The selector cost 3.31% more than the best observed comparator on SECOM and 18.16% more on occupancy. The exploratory 95% paired circular-block intervals for relative **savings** were [−14.50%, 0.00%] and [−78.77%, −6.85%]. These intervals hold the realized prediction paths and identity of the selected comparator fixed. They do not account for comparator selection or variation across sites. On occupancy the strongest compulsory-query competitor also beat the proposed selector, 404 versus 410.

## Where did the money go?

In a diagnostic replay, the verifier resolved the *same* tickets but withheld their labels from RMA until ordinary release. This isolates the realized change from early learning while keeping direct interventions fixed. The following accounting is exact for these paths.

| Relative to ordinary feedback only | SECOM | Occupancy |
| --- | ---: | ---: |
| Errors avoided by directly verifying tickets on the ordinary-feedback path | +6 | +31 |
| Additional error cost saved by learning from those labels early | +1 | +8 |
| Cost of verification | −10.25 | −102 |
| Net saving | **−3.25** | **−63** |
| Break-even price per locked ticket | 0.171 | 0.096 |

In a [follow-up specified after the primary results](followup.md), the adapter could skip purchases when its best estimated value was at most the stated price. The downstream selector spent 40 tickets on SECOM (cost 187.00) and 32 on Occupancy (327.00). The simpler direct-risk selector used 37 (181.25) and 31 (325.75). In occupancy that simpler policy saved 6.1% against ordinary feedback; on SECOM it saved 1.5%. These are exploratory results on the same archives. They give no basis for promoting the group-based rule to the default.

## What the proof contributes

With two actions and a binary early label, write the two actions' expected costs across the label branches as (a,b) and (c,d), including branch probabilities. The exact value of a perfect report on this decision is

    min(a+b,c+d) − min(a,c) − min(b,d).

Lean proves this value is nonnegative and is strictly positive exactly when opposite actions are strictly preferred in the two branches. This is the usual value-of-information calculation applied to acquisition. It gives a concrete screening criterion for the adapter.

There is also a tight ceiling. Let C be the sum of false-positive and false-negative costs, and let v be the nonnegative conditional covariance of the candidate's true label and a later case's true label, given what is already known. If the old difference between the two expected action costs is z and the candidate has probability p, its weighted shares are x=(1−p)z and y=pz. After the report the two weighted differences become x−Cv and y+Cv: expand the joint positive probability as p*q+v. Subtracting the branch cost of the reference action from both actions leaves the value unchanged. The formal bound therefore gives a maximum downstream gain of C*v per later decision, attained when z=0. Positive covariance alone can still yield zero gain if neither branch crosses the action threshold. The algebraic ceiling and equality case are checked in Lean; its interpretation requires coherent probabilities.

The prototype estimates these probabilities using same-first-tree-leaf membership, a fixed slope, and the last three bins as a proxy for future traffic. This implies v=k*p*(1−p); the implementation caps k so both branch probabilities stay feasible. **Lean does not establish that these estimates are calibrated.** A separate selection bound limits one-query regret to twice a uniform error bound on estimated candidate values. The experiment has no measured uniform error bound. Multiple simultaneous queries and their overlapping effects would require a joint model. [Lean proofs](../../../theory/RMA/Acquisition.lean) · [Estimator](../../../src/residual_memory_adapter/acquisition.py).

## Reproduce

Install the package with the LightGBM extra and pandas. From the repository root run:

```sh
python -m pip install -e ".[lgbm]" pandas
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/heldout/acquisition/replay.py secom ./uci-cache
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/heldout/acquisition/replay.py occupancy ./uci-cache
```

The script checks the original archive hashes, scores chronological releases, verifies exactly-once settlement and prints per-policy counts and costs. [SECOM output](secom.json) · [Occupancy output](occupancy.json).
