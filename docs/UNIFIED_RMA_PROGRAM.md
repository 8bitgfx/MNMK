# Unified Residual Memory Adapter Research Program (`v0.6.0` Roadmap)

> [!NOTE]
> **Historical Merge Plan (`PR #23` / `v0.6.0` Engineering Changelog) — Epistemic Audit & Known Gaps:**  
> Preserved below as the engineering unification record for [`src/residual_memory_adapter/universal.py`](../src/residual_memory_adapter/universal.py). Note that the "Signature Empirical Proof" and "Core Cross-Pollination Learnings" sections carry forward unverified or overstated claims from PRs #20–#22 (including the post-hoc "Decision-Axis Collapse Law", single-seed/asymmetric LLM and VLM comparisons, and unreproducible `Laya` Phase 2 numbers), and `evict(..., exact_interleaved=True)` is $O(B_{\text{post}} \cdot W)$ worst-case rather than $O(W)$. Furthermore, adding Scale 2 frozen-anchored Ridge linear residuals inside `UNIVERSAL_3SCALE_EXPERTS` makes standalone **Frozen-Anchored Ridge** a mandatory baseline for all future evaluations. See [`docs/STANDARDS_AND_GAPS.md`](STANDARDS_AND_GAPS.md) and [`docs/INDEX.md`](INDEX.md).

**Unifying PR #21 (Cross-Modality U-RMA: LLMs, TFMs, VLMs, GBDTs) & PR #20/#22 (System 1.5 Decision Models: 3-Scale RMA v2, Agentic Routing/Verifiers & Delayed Loss Budgeting)**

> **Purpose of this document:** Record all cross-track learnings, exact technical gaps, high-leverage opportunities, and a sequenced execution plan *before* merging and extending code—so neither track loses hard-won invariants, benchmarks, or theoretical findings.

---

## 1. Strategic Synthesis: Two Halves of One Foundation

PR #21 (`feat/universal-rma-v05`) and PR #20/#22 (`feat/decision-model-rma-phase1` + `paper/decision-model-rma-draft`) branched independently from `main` and both built on the same minimal interface:
$$x \;\longmapsto\; \big(\phi(x) \in \mathbb{R}^d,\; m_0(x) \in \mathbb{R}^C\big)$$
inside [`src/residual_memory_adapter/universal.py`](../src/residual_memory_adapter/universal.py). Remarkably, only **three files** overlap (`__init__.py`, `universal.py`, `tests/test_universal_adapter.py`), while the two tracks discovered **complementary scientific breakthroughs**:

| Track | Core Contributions | Signature Empirical Proof | Unique Capabilities Missing from the Other Track |
| :--- | :--- | :--- | :--- |
| **PR #21 (`universal_rma_draft.md`)**<br>*Cross-Modality Breadth & Geometry* | 2-scale `RepresentationAdapter` across LLMs (`Qwen2.5-1.5B`, `FinBERT`, `ToxicBERT`), TFMs (`TabPFN-v2`, 204k rows), VLMs (`CLIP ViT-B-32`), and GBDT/Finance; **Cross-Modality Decision-Axis Collapse Law**; head-to-head white-box `Online LoRA` falsification | `FinBERT` `#1` NLL (`0.5210`), `>90%` less forgetting than LoRA; `Qwen2.5-1.5B` `+20.9 pp` Acc at `2.26×` less VRAM; `TabPFN-v2` `-26.5%` error (`1.7×–2.5×` faster than sliding); `CLIP` `3.1×–3.5×` over Tip-Adapter/kNN-LM on S20; `N=1,000` poison unlearning (`0.8% → 73.4%`, `<1e-10`) | 1. **Decision-Axis Collapse Law** ($\text{PR}(\phi)$, $R^2(m_0 \to \phi)$)<br>2. **Bit-exact interleaved `evict(..., exact_interleaved=True)`** (`<1e-10`)<br>3. **MacKay predictive lag tempering** (`enable_lag_tempering=True`)<br>4. **22.7× faster BLAS multiclass global refit** (`505 → 22.3 ms` at $C=65$)<br>5. **White-box `Online LoRA` / `ER-LoRA` empirical boundary** |
| **PR #20/#22 (`paper/decision_models/draft_paper.md`)**<br>*Agentic System 1.5 Depth & 3-Scale Risk Control* | **3-scale hierarchical RMA v2** (`Frozen → Global → Frozen-Anchored Ridge-Logistic Linear Residual (Newton-CG) → Pseudo-Huber Local IRLS`); zero-LLM-rerun counterfactual replay; selective bandit feedback; Lean 4–verified **`BinaryLossBudget` ($\le \ln 2$)** | `RouterBench` 67-domain shift (`0.5654` vs. `LinearProbe 0.5782` — **2.4× wider lead** than 2-scale, flips Pareto AUC `0.7784`); `OpenSWE` slice regression (`0.6522` full, `0.6821` bandit); **4,512 real `convaiinnovations/laya` 421M checkpoints** (`0.9469 → 0.5410` LL, `+17.0 pp` AUROC; `+5.1 pp` stationary AUROC where `LinearProbe` loses `-4.9 pp`); early-stop rescue (`10.45% → 42.67%`) | 1. **Scale 2 frozen-anchored Newton-CG linear semantic residual** (`UNIVERSAL_3SCALE_EXPERTS`) stacked beneath Scale 3 IRLS<br>2. **Lean 4 `BinaryLossBudget` ($\le \ln 2$)** wired to delayed/bandit streams<br>3. **Zero-LLM-rerun agentic counterfactual replay** (`RouterBench`, `OpenSWE`, `Laya` early-stopping)<br>4. **Selective-audit asymmetry diagnosis** (overconfident vs. pessimistic frozen routers) |

---

## 2. Core Cross-Pollination Learnings (What Each Track Teaches the Other)

### Learning 1 (#21 $\to$ #22): The Decision-Axis Collapse Law Explains `Laya`'s `0.706` AUROC Ceiling
- **Observation in #22:** Frozen 421M `convaiinnovations/laya` plateaued at `0.706` AUROC on `termination-lag-trajectories` when using its final pooled representation, capping aggressive early-stopping precision at `42%–44%`.
- **Insight from #21:** Supervised classification bottlenecks collapse $\phi(x)$ onto $m_0(x)$ ($\text{PR}(\phi) \approx 2\text{–}3$, $R^2(m_0 \to \phi) \approx 0.65\text{–}0.84$). Tapping one layer upstream (pre-pooler hidden state) or appending orthogonal raw input features (`RelWt-Raw/Euc` on `TabPFN-v2` dropped $R^2$ from `0.798 → 0.011`) restores orthogonal geometry and dramatically lifts local IRLS accuracy.
- **Actionable Extension:** Promote the Collapse Law into a first-class library diagnostic `diagnose_representation(phi, m0)` in `universal.py`, then audit `Laya`'s ModernBERT layers + structured harness signals (`[phi_laya, step_ratio, exit_code, test_pass_delta, diff_lines, repeat_cmd_count]`) to break the `0.706` ceiling.

### Learning 2 (#22 $\to$ #21): 3-Scale Linear+Local Stacking Fixes 2-Scale U-RMA's Only Remaining Gap vs. Linear Heads
- **Observation in #21:** On `CLIP ViT-B-32` Office-Home (global visual domain shift across 65 classes), `Online Linear Head` narrowly edged 2-scale U-RMA (`0.683` vs. `0.694` NLL; `81.36%` vs. `81.24%` Acc). Similarly, global semantic rotations on `Qwen2.5` / `ToxicBERT` / `TabPFN` have strong linear components that 2-scale U-RMA had to approximate via kNN alone.
- **Insight from #22:** Anchoring a recency-weighted Ridge-Logistic linear residual at $m_0$ (Scale 2) and stacking Pseudo-Huber local IRLS *on top* of Scale 2 (`local_on_lin_med`) expanded RMA's lead over `LinearProbe` by **2.4×** (`-0.0054 → -0.0128` nats) without hurting stationary controls.
- **Actionable Extension:** Generalize Scale 2 Newton-CG linear semantic residuals (`include_linear_residual=True`, `UNIVERSAL_3SCALE_EXPERTS`) from binary-only to **multiclass ($C$-class softmax) and scalar regression**, then evaluate 3-scale U-RMA on #21's `CLIP Office-Home`, `Qwen2.5-1.5B`, `ToxicBERT`, and `TabPFN-v2` tracks!

### Learning 3 (#21 $\to$ #20/#22): Closing the Interleaved Unlearning Gap in 3-Scale `evict()`
- **Subtle gap caught during unification:** In #20, `evict()` refit Scale 1 & Scale 2 from scratch and replayed cached `_meta_scores`. That is exact when evicted records sit at the tail of memory, **but not exact when poisoned records were interleaved in earlier batches** (because surviving later batches' cached `_meta_scores` were scored while poisoned rows were alive).
- **Fix from #21:** Combine #21's `_batch_ids` + `exact_interleaved=True` causal prefix recomputation with #20's `_refit_linear_residuals(reset_init=True)` inside each post-eviction batch step, guaranteeing `< 1e-10` bit-exact unlearning for **both 2-scale and 3-scale modes across binary, multiclass, and regression**.

### Learning 4 (#21 $\leftrightarrow$ #22): Pairing MacKay Lag Tempering with Lean 4 `BinaryLossBudget`
- #21 contributed MacKay predictive lag tempering (`enable_lag_tempering=True`) to widen uncertainty during blind delay windows; #22 wired [`BinaryLossBudget`](../src/residual_memory_adapter/budget.py) (verified in [`DelayedBudget.lean`](../theory/RMA/DelayedBudget.lean)) to enforce a hard $\le \ln 2$ cumulative excess log-loss ceiling under arbitrary settlement order.
- Together, MacKay tempering reduces overconfident bets during delay *before* they hit the `BinaryLossBudget` projection boundary, preserving budget credit while keeping worst-case loss formally bounded.

### Learning 5 (#22 $\to$ #21): Bandit Censoring & Pessimistic-Router Selective-Audit Asymmetry
- #21 evaluated full-label supervised streams; #22 showed that real decision systems face selective bandit censoring with an asymmetric failure mode: overconfident frozen models self-correct rapidly (`OpenSWE` bandit `+82.7 nats`), while pessimistic frozen models escalate ~83% of traffic and starve the adapter of labels (`RouterBench` bandit `+1.24 nats`).
- Pairing [`theory/RMA/Acquisition.lean`](../theory/RMA/Acquisition.lean) (early-label value pricing) with `BinaryLossBudget` yields a clean research frontier: **audit-budgeted exploration under hard worst-case loss ceilings**.

---

## 3. Master Opportunities Inventory (Ranked by Impact / Effort)

| Rank | Opportunity | Track Lineage | Target Outcome / Metric |
| :---: | :--- | :---: | :--- |
| **O1** | **Unified `v0.6.0` `RepresentationAdapter` Engine** (BLAS multiclass + 3-scale binary/multiclass/regression + `diagnose_representation` + 3-scale bit-exact interleaved `evict` + MacKay lag tempering + `BinaryLossBudget` exports) | #20 + #21 + #22 | Zero merge conflicts; 100% pass across merged test suite + new 3-scale multiclass/regression & interleaved unlearning invariants (`< 1e-10`) |
| **O2** | **Laya Layer Collapse Audit + Structured Harness-Signal Fusion** (`termination-lag-trajectories`, Colab T4, \$0 LLM re-runs) | #21 Collapse Law $\to$ #22 Laya | Break `0.706` AUROC ceiling (target $\ge 0.80$) and achieve strict **Pareto win over `NoEarlyStop`** at $\tau \in [0.75, 0.90]$ |
| **O3** | **3-Scale Multiclass U-RMA on CLIP Office-Home, Qwen2.5-1.5B, ToxicBERT & TabPFN-v2** (Colab T4) | #22 3-Scale $\to$ #21 Tracks | Beat `Online Linear Head` on `CLIP Office-Home` (`< 0.683` NLL, `> 81.4%` Acc) and narrow/flip `Online LoRA` gaps on `Qwen2.5`/`ToxicBERT` |
| **O4** | **Audit-Budgeted UCB Exploration for Pessimistic Frozen Routers** (`Acquisition.lean` + `BinaryLossBudget`) | #22 L1 + Lean Theory | Fix `RouterBench` bandit+2-lag credit starvation (`0.6269 → < 0.605`) while retaining formal excess-loss guarantee |
| **O5** | **Large-Scale Chronological & Multi-Arm Agent Benchmarks** (`arena-human-preference-140k`, multi-arm `RouterBench`/`tblite`/`tau2`) | #21 §6.1 + #22 §8.1 | Validate $C \ge 10$ 3-scale multiclass routing & 140k chronological human preference drift |
| **O6** | **Hybrid Fast-Loop / Slow-Loop (`U-RMA` + Escape-Triggered `LoRA`/Retrain) & 4-Scale Multi-Tenant Memory (`Frozen → Fleet → Tenant`)** | #21 §6.3 + #22 §8.2 | Automated drift-trigger handoff to offline LoRA; per-tenant isolated RAM adapters for hosted APIs (`Jev`) |
| **O7** | **Lean 4 Decision-Regret Proofs & Sub-ms ANN (`HNSW`/`FAISS`) Scaling** | Theory + Systems | Connect $\le \ln 2$ excess log-loss to bounded cost-sensitive routing/early-stop regret; `< 0.05 ms/row` at $W \ge 10^5$ |

---

## 4. Sequenced Execution Program & Falsification Gates

### Phase U1 — Unified Engine & Invariant Suite *(COMPLETED — Pure CPU, Zero Local GPU)*
- [x] **U1.1:** Merge PR #21 (`origin/feat/universal-rma-v05`) and PR #20/#22 (`paper/decision-model-rma-draft`) cleanly onto `feat/unified-urma-v06`.
- [x] **U1.2:** Unify `src/residual_memory_adapter/universal.py`:
  - Retain all #21 upgrades: BLAS `exact_multiclass_irls_step`, active-support `22.7×` faster `_fit_global_recal_multiclass` (`max_global_bias_classes`), MacKay `_lag_temper_scale` (`enable_lag_tempering=True`), and `_batch_ids` + `exact_interleaved=True` in `evict()`.
  - Retain & generalize #20's 3-scale engine (`UNIVERSAL_3SCALE_EXPERTS`, `include_linear_residual=True`) from binary-only to **binary, multiclass ($C$-class softmax Newton-CG), and scalar regression (weighted ridge CG)**, including full `local_on_linear` stacking for all 3 tasks.
  - Upgrade `evict(..., exact_interleaved=True)` to also refit Scale 2 linear residuals during post-eviction causal batch replay so **3-scale interleaved unlearning is bit-exact (`< 1e-10`)**.
  - Add first-class `diagnose_representation(phi, m0, metric="cosine")` implementing #21's Decision-Axis Collapse Law ($\text{PR}(\phi)$, $R^2(m_0 \to \phi)$, pairwise cosine mean/std, regime verdict).
- [x] **U1.3:** Unify `src/residual_memory_adapter/__init__.py` exporting all unified classes & helpers (`RepresentationAdapter`, `UNIVERSAL_DEFAULT_EXPERTS`, `UNIVERSAL_3SCALE_EXPERTS`, `diagnose_representation`, `exact_multiclass_irls_step`, `BinaryLossBudget`, `SettledEvidenceMixer`) and bump version to `0.6.0-dev`.
- [x] **U1.4:** Unify and expand `tests/test_universal_adapter.py` (**17/17 passed**; **43/43** core/budget/theory/universal repo tests passed):
  - Multiclass 3-scale (`include_linear_residual=True`) beats frozen by `> 0.50` NLL and allocates `> 40%` SafeBayes weight to Scale 2/3.
  - Regression 3-scale (`include_linear_residual=True`) cuts hybrid-drift MSE by `> 75%`.
  - Bit-exact interleaved unlearning (`max_diff < 1e-10`) passes across **all 3 tasks (`binary`, `multiclass`, `regression`) in 3-scale mode**.
  - `diagnose_representation` cleanly separates `collapsed`, `prompt_dominated`, and `uncollapsed` geometries.
- [x] **U1.5:** Pure-CPU verification benchmark ($C=12, D=48, N=1{,}200$ hybrid global semantic rotation + 3-class localized flip, `1.11s` total): `Frozen` `3.4553` NLL (`13.40%` Acc) $\to$ `LinearSGD` `2.5255` (`16.78%`) $\to$ `U-RMA 2-scale` `2.1031` (`27.22%`) $\to$ **`U-RMA 3-scale` `1.9239` NLL (`37.09%` Acc, `+9.87 pp` over 2-scale, `+20.31 pp` over LinearSGD, `local_on_lin_sharp` weight `99.73%`)**.
- **Gate U1 (GO/NO-GO):** **PASSED.** Ready to execute Phase U2 (`Laya` Collapse-Law audit + harness-signal fusion) and Phase U3 (multiclass 3-scale on `CLIP Office-Home` / `Qwen2.5-1.5B` / `ToxicBERT`) on Colab T4.

### Phase U2 — Cross-Pollination Experiment A: Laya Collapse Audit + Harness-Signal Fusion *(Next — Colab T4)*
- Run `diagnose_representation` across `Laya` ModernBERT layers (`pre-pooler` vs `pooler`) and `[phi_laya, structured_harness_signals]` on `musacim/termination-lag-trajectories`.
- Sweep $\tau \in \{0.65, 0.75, 0.85, 0.90\}$ under strict single-verdict bandit early-stopping replay with `RMA v2B + MacKay lag tempering + BinaryLossBudget`.
- **Gate U2:** AUROC $\ge 0.78$–$0.82$ (breaking the `0.706` ceiling) and strict net-utility / Pareto win over `NoEarlyStop`.

### Phase U3 — Cross-Pollination Experiment B: 3-Scale Multiclass U-RMA on #21 Foundation-Model Tracks *(Colab T4)*
- Evaluate unified multiclass 3-scale `RepresentationAdapter(include_linear_residual=True)` on `CLIP ViT-B-32` Office-Home, `Qwen2.5-1.5B-Instruct`, `ToxicBERT`, and `TabPFN-v2` (regression + binary), plus `BinaryLossBudget` on #21's binary tracks.
- **Gate U3:** Beat `Online Linear Head` on `CLIP Office-Home` (`< 0.683` NLL) with zero stationary harm on P1 controls.

### Phase U4 — Audit-Budgeted Exploration & Multi-Arm Scale-Up
- Implement `AuditBudgetedBanditWrapper` combining `Acquisition.lean` gain pricing with `BinaryLossBudget` and test on `RouterBench` bandit+2-lag + multi-arm `RouterBench` / `arena-human-preference-140k`.
- **Gate U4:** Close the pessimistic-router bandit gap (`0.6269 → < 0.605`) while maintaining anytime-valid `minCr > 0`.

### Phase U5 — Unified Publication Synthesis
- Decide between:
  - **Option A (Single Flagship Paper — NeurIPS/ICML/ICLR):** Combine `paper/universal_rma_draft.md` + `paper/decision_models/draft_paper.md` + Phases U1–U3 results into one landmark 5-paradigm paper.
  - **Option B (Two Complementary Venues):** Paper 1 (#21 + U3 $\to$ ICLR/NeurIPS ML Methods) and Paper 2 (#22 + U2 + U4 $\to$ MLSys/COLM Agentic Systems).

---

## 5. Execution Log

- **2026-12-06 (Step 1):** Recorded unified research program (`docs/UNIFIED_RMA_PROGRAM.md`) on `feat/unified-urma-v06` prior to merging code.
- **2026-12-06 (Step 2 — Phase U1 Complete):** Merged PR #21 (`feat/universal-rma-v05`) + PR #20/#22 (`paper/decision-model-rma-draft`), built unified `universal.py` (3-scale binary/multiclass/regression + BLAS multiclass + MacKay lag tempering + 3-scale bit-exact `< 1e-10` interleaved `evict` + `diagnose_representation`), passed **17/17** unified universal tests & **43/43** core/budget/theory/universal tests, and verified `+9.87 pp` Acc / `-0.1792` NLL multiclass 3-scale gain over 2-scale on CPU (`1.11s`).

