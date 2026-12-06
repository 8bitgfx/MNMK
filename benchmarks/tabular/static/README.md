# Static Tabular GBDT Benchmark (`benchmarks/tabular/static/`)

**Tier 2 — Historical Static Benchmark (`v0.1`).**

Tests `StaticResidualAdapter` (offline K-fold leaf-kernel post-processor) on eight tabular datasets (`run_preregistered_8unseen.py`, recorded output in `results_preregistered_8unseen.json`).

## Audit Notes

- Evaluated against untuned default GBDTs: **3 wins, 5 ties** (sign test $p = 0.125$).
- Committed in the initial repository commit; treat as historical baseline data rather than an externally timestamped preregistration.
- Closely related to prior tree-leaf kernel post-processors (IBUG, RF-GAP, MoDeVa 2.0 `residual_gnw`); see [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md).

## Reproduce

```sh
python -m pip install -e ".[dev]"
python benchmarks/tabular/static/run_preregistered_8unseen.py
```
