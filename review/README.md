# Independent technical review

An outside review of this repository's claims, carried out on 6 December 2026, with the reviewer's own reruns. `docs/standards-and-gaps.md` summarises its findings; these are the source documents.

## Documents

Read in this order.

| Document | What it is | Repository state reviewed |
| :--- | :--- | :--- |
| [`referee-report.md`](referee-report.md) | The original audit: what reproduces, a claim-by-claim ledger, novelty against prior work, and the first look at the foundation-model pull requests. | `main` at `c0ccd4c`, plus PRs #20 to #22 |
| [`author-response.md`](author-response.md) | The author's rebuttal and proposed way forward. | — |
| [`reviewer-reply.md`](reviewer-reply.md) | The reviewer's reply: an assessment of the proposed "frozen adaptation against online LoRA" paper, with a literature check. | `main` at `22c0eb3` |
| [`peer-review-tabular.md`](peer-review-tabular.md) | A forward-looking peer review of the tabular core: what is promising, and what needs more work, ranked. | `main` at `d24d492` |

The documents are dated snapshots. Later ones correct earlier ones where the repository changed or a new run changed the assessment, and say so. The most important such change: `peer-review-tabular.md` finds the regression result stronger than the first report suggested.

## Reviewer reruns

Each script states its protocol and which settings were fixed before running. Outputs are in [`results/`](results/).

| Script | Question | Output |
| :--- | :--- | :--- |
| [`scripts/baseline_check.py`](scripts/baseline_check.py) | Classification: how much of the gain do simple baselines and ablations recover? | `baseline_results.json` |
| [`scripts/retrain_recal_check.py`](scripts/retrain_recal_check.py) | Classification: does the gain hold against a retrained and recalibrated model? | `retrain_recal_results.json` |
| [`scripts/regression_retrain_recal_check.py`](scripts/regression_retrain_recal_check.py) | Regression: the same question, on all seven streams. | `regression_retrain_recal_results.json` |
| [`scripts/bike_check.py`](scripts/bike_check.py) | Bike sharing: how much of the headline is recalibration? | `bike_results.json` |
| [`scripts/bike_lag_check.py`](scripts/bike_lag_check.py) | Bike sharing: does the gain survive lag features and a ridge forecaster? | `bike_lag_results.json` |
| [`scripts/covertype_order_check.py`](scripts/covertype_order_check.py) | Is the covertype "drift" the file's row order? | `covertype_order.txt` |
| [`scripts/evict_check.py`](scripts/evict_check.py) | Tabular adapter: does eviction restore a never-poisoned model's predictions? | `evict_check.txt` |
| [`scripts/evict_universal_check.py`](scripts/evict_universal_check.py) | Representation adapter: the same, after the replay fix, with its cost. | `evict_universal_ABCD.txt`, `evict_universal_E.txt` |

To rerun one, install the package with the LightGBM and streaming extras. Most scripts take an output path as their first argument, and the multi-stream ones take stream names after it. The two eviction scripts print to the terminal.

```sh
pip install -e ".[lgbm,streaming]"
python review/scripts/bike_lag_check.py /tmp/bike_lag_results.json
python review/scripts/regression_retrain_recal_check.py /tmp/regression.json bike_sharing_demand uk_air_quality_pm10
```

The recorded outputs were produced on the tabular adapter at `c0ccd4c` and the representation adapter at `ae08271`. The tabular adapter's code at `d24d492` differs from `c0ccd4c` only in a docstring, and a spot check at `d24d492` (two regression streams and both eviction scripts) gave identical numbers. Every run is one seed.

## Limits

Each document ends with its own limits section. In short: the GPU experiments were audited by reading and not rerun, literature dated after mid-2026 was checked by web search only, and all reruns use a single seed.
