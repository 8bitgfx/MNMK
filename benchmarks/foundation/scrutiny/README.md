# Exploratory Scrutiny Gauntlets (`benchmarks/foundation/scrutiny/`)

**Tier 3 — Exploratory GPU Stress-Test Suite (merged via PR #24).**

Contains the RTX 3090 scrutiny runners, figure generator, and recorded JSON artifacts comparing `RepresentationAdapter` against RAG-ICL, anti-forgetting LoRA sweeps, and Spike B2 falsifications:

- `scrutiny_gauntlet_1_antiforgetting.py` → `results/scrutiny_1a_fintwit_results.json`, `results/scrutiny_1b_civil_results.json`
- `scrutiny_gauntlet_2_rag_icl_vs_urma.py` → `results/scrutiny_2_rag_icl_results.json`
- `spike_b2_clean.py` → `results/spike_b2_results.json`
- `generate_figures.py` → writes figures into [`docs/archive/v05-triage/figures/`](../../../docs/archive/v05-triage/figures/)

Associated historical triage write-ups live in [`docs/archive/v05-triage/`](../../../docs/archive/v05-triage/). See [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md) for the multi-seed, equal-feature, and uncertainty gates required before external claims.
