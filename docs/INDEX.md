# Repository Documentation & Epistemic Map

This index organizes all documentation, paper drafts, benchmark suites, and formal proofs in `residual-memory-adapter` by **current status** so readers can immediately tell what is verified, what is historical development log, and what requires revision. Nothing has been deleted; historical files are preserved for transparency and auditability.

---

## 1. Governance, Standards & Active Strategy (Start Here)

| Document | Status | Purpose |
| :--- | :--- | :--- |
| [`README.md`](../README.md) | **Active (Audited)** | Package overview, quickstart, reproduced results with honest baseline context and known limitations. |
| [`docs/STANDARDS_AND_GAPS.md`](STANDARDS_AND_GAPS.md) | **Active Standard** | Complete gap ledger across all tracks, missing prior-work checklist, and the 10 mandatory scientific/reproducibility gates. |
| [`docs/OPPORTUNITIES.md`](OPPORTUNITIES.md) *(in companion PR)* | **Active Strategy** | Post-audit ROI triage of research directions and the 2-week preregistered kill-test plan (Frozen Adapters vs. Online LoRA, Layer-Depth Collapse, System 1.5, Tabular Recalibration). |
| [`docs/gram-regression.md`](gram-regression.md) | **Verified Technical Note** | Honest results, usage, and limitations of error-Gram regression mixing (`+0.82%` / `+1.31%` over default mixer on 5 held-out datasets). |

---

## 2. Core Software & Formal Verification

| Path | Status | Notes |
| :--- | :--- | :--- |
| [`src/residual_memory_adapter/online.py`](../src/residual_memory_adapter/online.py) | **Working GBDT Library** | `ResidualMemoryAdapter` (LightGBM, CatBoost, XGBoost). Note: `evict()` removes rows from memory exactly but does not replay meta-weight history; default lag tempering can destabilize rare-event fraud streams (use `lag_anchor="frozen"` or disable). |
| [`src/residual_memory_adapter/universal.py`](../src/residual_memory_adapter/universal.py) | **Experimental (`v0.6`)** | `RepresentationAdapter` for arbitrary `(phi, m0)` predictors (2-scale & 3-scale). Includes `evict(..., exact_interleaved=True)` ($O(B_{\text{post}} \cdot W)$ prefix replay) and `diagnose_representation` (unvalidated diagnostic). |
| [`src/residual_memory_adapter/core.py`](../src/residual_memory_adapter/core.py) | **Working Offline Wrapper** | `StaticResidualAdapter` (leaf-kernel + continuous post-processor; closely overlaps MoDeVa 2.0 `residual_gnw`). |
| [`src/residual_memory_adapter/mixture.py`](../src/residual_memory_adapter/mixture.py) / [`budget.py`](../src/residual_memory_adapter/budget.py) | **Working Safety Wrappers** | `FrozenAdaptiveMixture`, `DelayedSafetyEnvelope`, `BinaryLossBudget`. |
| [`theory/README.md`](../theory/README.md) | **CI-Checked (Scoped)** | Lean 4 rational-arithmetic proofs covering textbook identities, single-expert regression risk, `FrozenAdaptiveMixture` ($\ln 2$ immediate feedback), and `BinaryLossBudget` (delayed tickets). Does **not** cover the deployed multi-expert IRLS / Fixed-Share mixer. |
| [`examples/`](../examples/) & [`tests/`](../tests/) | **CI-Checked** | Deterministic quickstarts and unit tests verified across Linux, Windows, and macOS. |

---

## 3. Benchmark Suites (Grouped by Epistemic Reliability)

### A. Locked / Held-Out & Honest Negative-Result Audits *(Most Credible)*
| Directory | Summary |
| :--- | :--- |
| [`benchmarks/queues/`](../benchmarks/queues/) | NYC flights (`+3.6%` hits over recalibration; below `+10%` target), European card fraud (default adapter 17× worse LL; frozen found most frauds), BankSim transfer (missed). |
| [`benchmarks/early/`](../benchmarks/early/) | Delayed binary loss budget & Beijing PM2.5 / ETT sensor transfer (same-information ridge beat RMA on both; notes Joulani et al. 2013 precedence). |
| [`benchmarks/acquisition/`](../benchmarks/acquisition/) | Early-label value replays on SECOM & occupancy (missed `-10%` cost target on both). |
| [`benchmarks/finance/market-budget.md`](../benchmarks/finance/market-budget.md) | 8-instrument market direction transfer (training-period constant beat budgeted RMA on all 8). |

### B. GBDT & Finance Development Suites *(Reproducible, Development Data — Missing Baselines)*
| Directory | Summary & Key Caveat |
| :--- | :--- |
| [`benchmarks/streaming/`](../benchmarks/streaming/) | 9 classification + 7 regression + retrain matrix + headroom. Deterministic and reproducible, **but** these are the development streams; classification headlines lack SAM-kNN and recalibrated-retrain arms, Covertype is a file-order artifact, and River log-losses are uncalibrated. Regression residual gains (`1%–16%`, median ~5% over recal) are real but lack lagged forecasting baselines. |
| [`benchmarks/finance/`](../benchmarks/finance/) | 7 real-market volatility/risk streams with exact settlement lags. Small single-seed gains (`1%–3%`), missing HAR/EWMA volatility baselines, CapyMOA SGBT LL is an uncalibrated `1e-6` clipping artifact, and River ARF (`0.2703`) beats RMA (`0.3222`) on `fred_credit_spread_macro`. |
| [`benchmarks/falsification/`](../benchmarks/falsification/) | Early v0.1/v0.2 CPU falsification scripts (`Tests A–C`). |

### C. Foundation-Model & Decision-Model Exploratory Suites *(Single-Seed — Gaps Documented)*
| Directory | Summary & Key Caveat |
| :--- | :--- |
| [`benchmarks/universal_llm/`](../benchmarks/universal_llm/) | `FinBERT`, `ToxicBERT`, `Qwen2.5-1.5B` vs. Online LoRA / ER-LoRA / kNN-LM. Contains genuine signals (LoRA forgetting & stability cliffs), **but** single-seed, FinBERT linear probe used collapsed `pooler`, Qwen LoRA sweep truncated early, and delay test used non-best LoRA LR. |
| [`benchmarks/universal_vlm/`](../benchmarks/universal_vlm/) | `CLIP ViT-B-32` on Office-Home, CIFAR-100-C, S20, and sustained poisoning. Honestly records LoRA winning pixel corruptions (`+12.1 pp`) and `OnlineLin_lr3e-2` edging U-RMA on Office-Home; omits TDA (CVPR 2024). |
| [`benchmarks/universal_tfm/`](../benchmarks/universal_tfm/) | `TabPFN-v2` across 8 datasets. `Anchored-SW (1k+1k)` wins 5/8; heavily overlaps Wang et al. (arXiv:2609.12136). |
| [`benchmarks/decision_models/`](../benchmarks/decision_models/) | Result JSONs only; **missing committed runner scripts** for Phase 2 Laya trajectory replay; notebook has no saved outputs. |

---

## 4. Paper Drafts & Historical Research Programs *(Preserved — Do Not Submit As-Is)*

| Document | Current Readiness | Known Blocking Issues |
| :--- | :--- | :--- |
| [`paper/article.md`](../paper/article.md) & [`paper/main.tex`](../paper/main.tex) | **Historical (`v0.1` Static Draft)** | Small static effect (`3/8` active, `p = 0.125`) vs. untuned base models; overlaps MoDeVa 2.0 (`residual_gnw`). |
| [`paper/universal_rma_draft.md`](../paper/universal_rma_draft.md) | **Do Not Submit — Major Revision Required** | Abstract contradicts tables on CLIP, TabPFN, FinBERT, and Qwen; post-hoc "Collapse Law"; single-seed; missing TDA & Wang et al. |
| [`paper/decision_models/draft_paper.md`](../paper/decision_models/draft_paper.md) | **Do Not Submit — Needs Full Rebuild** | Missing runner code for flagship Laya table; omits `NoEarlyStop = 44.68%`; undisclosed logistic-regression proxies & synthetic 85% flip. |
| [`docs/PAPER_OUTLINE.md`](PAPER_OUTLINE.md) | **Historical (`v0.3–v0.4` Log)** | Overclaimed "5 first-principles contributions", uncalibrated SOTA comparisons, omitted recalibrated-retrain & SAM-kNN baselines. |
| [`docs/RESEARCH_PROGRAM.md`](RESEARCH_PROGRAM.md) | **Historical (`v0.1–v0.5` Log)** | Contains early hype framing ("UNDEFEATED CLEAN SWEEP", "10× Bet") alongside useful chronological falsification notes. |
| [`docs/DECISION_MODEL_RMA_PROGRAM.md`](DECISION_MODEL_RMA_PROGRAM.md) | **Historical (`PR #20` Log)** | Unaudited Phase 1/2 decision-model notes; superseded by [`STANDARDS_AND_GAPS.md`](STANDARDS_AND_GAPS.md). |
| [`docs/UNIFIED_RMA_PROGRAM.md`](UNIFIED_RMA_PROGRAM.md) | **Historical (`v0.6` Merge Plan)** | Carries forward unverified claims from PRs #20–#22; kept as engineering changelog for the `universal.py` unification. |
