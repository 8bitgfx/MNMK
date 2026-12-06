# Internal Falsification Diagnostics (`benchmarks/tabular/falsification/`)

**Tier 2 — Internal Development Diagnostics.**

Targeted scripts written during `v0.3`–`v0.4` development to probe failure modes of `ResidualMemoryAdapter`:

| File | Purpose |
| :--- | :--- |
| `falsification_showdown.py` | Multi-scenario stress-test harness (`results_falsification_summary.json`). |
| `test_A2_exact_local_likelihood.py` | Compares 1-step Newton vs. multi-step Pseudo-Huber local IRLS on extreme margin flips. |
| `test_A3_adversarial_stream_check.py` | Probes adversarial / severe rotation streams and escape-expert routing. |

Note that on standard tabular classification streams, replacing 1-step Newton with 5-step IRLS changes LogLoss by $\le 0.0003$; see [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md).
