# Unified Residual Memory Adapter Research Program (`v0.6.0` Roadmap)

> [!NOTE]
> **Historical Merge Plan (`PR #23` / `v0.6.0` Engineering Changelog) — Epistemic Audit & Known Gaps:**  
> Preserved below as the engineering unification record for [`src/residual_memory_adapter/universal.py`](../../src/residual_memory_adapter/universal.py). Note that the "Signature Empirical Proof" and "Core Cross-Pollination Learnings" sections carry forward unverified or overstated claims from PRs #20–#22 (including the post-hoc "Decision-Axis Collapse Law", single-seed/asymmetric LLM and VLM comparisons, and unreproducible `Laya` Phase 2 numbers), and `evict(..., exact_interleaved=True)` is $O(B_{\text{post}} \cdot W)$ worst-case rather than $O(W)$. Furthermore, adding Scale 2 frozen-anchored Ridge linear residuals inside `UNIVERSAL_3SCALE_EXPERTS` makes standalone **Frozen-Anchored Ridge** a mandatory baseline for all future evaluations. See [`docs/standards-and-gaps.md`](../standards-and-gaps.md) and [`docs/README.md`](../README.md).

**Unifying PR #21 (Cross-Modality U-RMA: LLMs, TFMs, VLMs, GBDTs) & PR #20/#22 (System 1.5 Decision Models: 3-Scale RMA v2, Agentic Routing/Verifiers & Delayed Loss Budgeting)**

> **Purpose of this document:** Record all cross-track learnings, exact technical gaps, high-leverage opportunities, and a sequenced execution plan *before* merging and extending code—so neither track loses hard-won invariants, benchmarks, or theoretical findings.

---

## 1. Strategic Synthesis: Two Halves of One Foundation

PR #21 (`feat/universal-rma-v05`) and PR #20/#22 (`feat/decision-model-rma-phase1` + `paper/decision-model-rma-draft`) branched independently from `main` and both built on the same minimal interface:
$$x \;\longmapsto\; \big(\phi(x) \in \mathbb{R}^d,\; m_0(x) \in \mathbb{R}^C\big)$$
inside [`src/residual_memory_adapter/universal.py`](../../src/residual_memory_adapter/universal.py). Remarkably, only **three files** overlap (`__init__.py`, `universal.py`, `tests/test_universal_adapter.py`), while the two tracks discovered **complementary scientific breakthroughs**:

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
- #21 contributed MacKay predictive lag tempering (`enable_lag_tempering=True`) to widen uncertainty during blind delay windows; #22 wired [`BinaryLossBudget`](../../src/residual_memory_adapter/budget.py) (verified in [`DelayedBudget.lean`](../../theory/RMA/DelayedBudget.lean)) to enforce a hard $\le \ln 2$ cumulative excess log-loss ceiling under arbitrary settlement order.
- Together, MacKay tempering reduces overconfident bets during delay *before* they hit the `BinaryLossBudget` projection boundary, preserving budget credit while keeping worst-case loss formally bounded.

### Learning 5 (#22 $\to$ #21): Bandit Censoring & Pessimistic-Router Selective-Audit Asymmetry
- #21 evaluated full-label supervised streams; #22 showed that real decision systems face selective bandit censoring with an asymmetric failure mode: overconfident frozen models self-correct rapidly (`OpenSWE` bandit `+82.7 nats`), while pessimistic frozen models escalate ~83% of traffic and starve the adapter of labels (`RouterBench` bandit `+1.24 nats`).
- Pairing [`theory/RMA/Acquisition.lean`](../../theory/RMA/Acquisition.lean) (early-label value pricing) with `BinaryLossBudget` yields a clean research frontier: **audit-budgeted exploration under hard worst-case loss ceilings**.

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
- **2026-12-06 (Step 2 — Phase U1 Complete):** Merged PR #21 (`feat/universal-rma-v05`), PR #22 (`paper/decision-model-rma-draft`), PR #20 (`feat/decision-model-rma-phase1`), and PR #23 (`feat/unified-urma-v06`) cleanly into `main`. Unified `universal.py` (`v0.6.0-dev`) passes 17/17 unified universal tests & 43/43 core/budget/theory/universal tests.
- **2026-12-06 (Step 3 — Socratic Crystallization & Part A/B/C):** Conducted an adversarial Socratic audit across Q1–Q5 (below), upgraded `diagnose_representation` with Orthogonal-Subspace Effective Rank ($\text{PR}(\phi_\perp)$) and DoF-adjusted orthogonal variance fraction (`adj_orthogonal_var_frac`) to eliminate the high-$C$ confound, added unsupervised `auto_select_layer(...)` (19/19 tests passing), and built the self-contained Tier-1 Colab T4 Kill-Test Suite (`notebooks/socratic_guardrail_and_laya_colab.ipynb`).

---

## 6. Socratic Crystallization (Post-PR #23 Strategic Reset)

After unifying PR #20, #21, #22, and #23 into `main`, we subjected the entire roadmap to an adversarial Socratic critique across five core assumptions. The audit sharpened the value proposition, killed low-ROI distractions, and established strict pre-registered **Go/Kill gates** for all subsequent Colab experiments.

### 6.1 Adversarial Audit (Q1–Q5)

| Question | Critical Vulnerability Identified | Actionable Resolution |
| :--- | :--- | :--- |
| **Q1 (`Laya` Early-Stop ROI)** | Text-only `Laya` early stopping loses `-2.1` to `-4.5 pp` resolve rate to save `5%–9%` steps (negative ROI vs. `NoEarlyStop`); `RMA v2B` slightly trailed `RMA v1` on `Laya` while `PlainKNN` tied/beat `RMA` on B3. | Run a mandatory **`Harness-Only` (8 telemetry signals, no Laya)** ablation + threshold sweep $\tau \in \{0.65, 0.75, 0.85, 0.90\}$. If `Laya + Harness + RMA` does not beat **both** `NoEarlyStop` and `Harness-Only`, demote early-stopping from the flagship headline. |
| **Q2 (`RouterBench` Margins & Missing `LoRA`)** | Standalone `lin_sharp` (`0.5655`) nearly tied full 11-expert `RMA v2B` (`0.5654`) on `RouterBench`. Real value is **minimax cross-regime adaptivity** + **localized confident flips** + **multi-tenant isolation** + **bit-exact `evict()`**, not cherry-picking 0.0001 nats on one clean stream. | Always benchmark against **`Online LoRA` (3-LR sweep)** and **`ER-LoRA`** on new encoder tracks, emphasizing zero-day localized shifts, stationary zero-harm, and multi-tenant unlearning. |
| **Q3 (`BinaryLossBudget` Positioning)** | On clean drift streams, `BinaryLossBudget` adds a `+5` to `+21 mnats` conservatism tax while unbudgeted RMA already exhibits near-zero stationary harm. | Position `BinaryLossBudget` honestly where it *saves* production deployments: **adversarial label-poisoning bursts, low-SNR appeal streams, and regulated compliance envelopes**—not as a clean-drift accuracy booster. |
| **Q4 (`diagnose_representation` $C$-Confound)** | Raw `r2_phi_from_m0` mechanically grows with output dimension $C$ (`CLIP` $C=100$ hit `0.534–0.649 > 0.55` despite being uncollapsed). | **Fixed in `universal.py`:** Project out $m_0$ first ($\phi_\perp = (I - P_{m_0})\phi_c$) and classify via **orthogonal effective rank** $\text{PR}(\phi_\perp)$ + **DoF-adjusted orthogonal variance fraction** $1 - R^2_{\text{adj}}(m_0 \to \phi)$, plus `auto_select_layer(...)`. Validate **prospectively** on 2 unseen encoders before calling it a Law. |
| **Q5 (10× Value Prop & Scope)** | Spreading across 7+ tracks (`CLIP`, `140k Arena`, multi-arm bandits, `Hybrid LoRA`, `Laya`, `RouterBench`) dilutes focus and hides the single unmistakable killer wedge. | Crystallize one unmistakable 10× wedge (below), prune low-ROI tracks, and adopt **Modified Option B** publication sequencing. |

### 6.2 Crystallized 10× Value Proposition Wedge

> **Hot-Patchable Episodic Memory (System 1.5) for frozen, shared, high-QPS neural decision models and guardrails:** turning one immutable 22M–1.5B GPU/ONNX/API model into thousands of isolated ~5 MB per-tenant CPU memories that fix confident localized failures (`2.5×–3.5×` over LoRA/Tip-Adapter), preserve zero-harm stationary accuracy, bound worst-case poisoning loss (`BinaryLossBudget` $\le \ln 2$), and bit-exactly unlearn poisoned or GDPR-revoked labels (`< 1e-10` in `< 90 ms`) with **zero backpropagation**.

### 6.3 Pruned / Killed Bets vs. Promoted Tier-1 Targets

- **Pruned / Killed / Deferred:**
  - **KILL** further `CLIP ViT-B-32` Office-Home tuning (keep existing results as a 1-table honest falsification boundary).
  - **KILL** `lmarena-ai/arena-human-preference-140k` (slow, weak signal vs. our core Systems/Guardrail wedge).
  - **DEMOTE** multi-arm bandit expansion (`tblite`/`tau2`) and audit-budgeted UCB exploration until Tier-1 gates clear.
  - **DEFER** Hybrid `U-RMA + Slow-Loop LoRA` handoff to `v0.7.0`.
  - **PRUNE** Phase U3 to `ToxicBERT` + `Qwen2.5-1.5B` only (skip `CLIP` & `TabPFN` re-runs unless needed for Paper 1 camera-ready).

- **Promoted Tier-1 Execution Targets (All in `notebooks/socratic_guardrail_and_laya_colab.ipynb`, ~15 min Colab T4, \$0 LLM cost):**
  1. **T1.1 — Orthogonal Collapse-Law Upgrade & `auto_select_layer` *(DONE — CPU Verified)***: Eliminates high-$C$ confound via $\text{PR}(\phi_\perp)$ and `adj_orthogonal_var_frac` (`19/19` unit tests passing).
  2. **T1.2 — Guardrail Hot-Patching Kill-Test *(Colab T4)***: Frozen prompt-injection guardrail (`meta-llama/Llama-Prompt-Guard-2-86M` with automatic ungated fallback `ProtectAI/deberta-v3-base-prompt-injection-v2`) across 4 causal phases (*P1 Stationary Benign/Standard Attacks → P2 Zero-Day Indirect Attack Cluster → P3 Tenant-Specific False-Positive Whitelist Cluster → P4 Adversarial Appeal Poisoning + bit-exact `evict()`*) head-to-head against `Frozen`, `GlobalRecal`, `LinearProbe`, `kNN-LM`, **`Online LoRA` (3-LR sweep)**, **`ER-LoRA`**, `U-RMA 3-scale`, and `U-RMA + BinaryLossBudget`.
  3. **T1.3 — Decoupled Black-Box Hosted API Proof *(Colab T4)***: Pair frozen guardrail logits $m_0(x)$ (treated as an opaque API output) with an independent 22M–33M CPU embedder (`BAAI/bge-small-en-v1.5` / `all-MiniLM-L6-v2`) touching **zero internal weights or layers**.
  4. **T1.4 — Prospective Orthogonal Collapse-Law Validation + Tightened `Laya` `Harness-Only` Ablation *(Colab T4)***: Predict the winning layer *a priori* via `auto_select_layer` on **both** unseen encoders (`Guardrail` layers + `convaiinnovations/laya` ModernBERT layers `pooler`, `L-1`, `L-4`, `L-8`), and evaluate `Laya + Harness` vs. mandatory `Harness-Only` ablation across $\tau \in \{0.65, 0.75, 0.85, 0.90\}$ on `musacim/termination-lag-trajectories`.

### 6.4 Pre-Registered Go / Kill Gates & Observed Colab T4 Verdicts (`benchmarks/foundation/socratic-killtest/socratic_killtest_results.json`)

| Target | Pre-Registered GO Gate | Observed Colab T4 Result (2026-12-06) | Verdict |
| :--- | :--- | :--- | :---: |
| **T1.2 Guardrail Hot-Patching** | `U-RMA 3-scale` beats best `Online LoRA` / `ER-LoRA` on P2+P3 NLL/F1 with `< 0.5 pp` P1 forgetting, `BinaryLossBudget` bounds P4 poison, `evict()` `< 1e-10`. | **`U-RMA 3-scale`: `0.2163` P2+3 NLL / `0.9652` F1 / `0.00 pp` forgetting** vs. `OnlineLoRA_best` (`0.5935` NLL / `0.8179` F1 / **`38.67 pp` forgetting**) and `ER-LoRA_256` (`0.6193` NLL / `0.8254` F1); `P4` budget `min_credit = 0.2496 nats > 0`; `evict(160)` restores `82.1% -> 100.0%` at **`max_diff = 0.00e+00`**! | **GO [PASS]** |
| **T1.3 Decoupled Black-Box API** | `m0_blackbox + phi_33M_cpu` retains `>= 85%` of white-box `U-RMA` NLL gain over `Frozen` on P2+P3. | `BAAI/bge-small-en-v1.5` + frozen guardrail `m0` ONLY (zero internal weights): `0.2293` P2+3 NLL / `0.9592` F1 / `0.00 pp` forgetting = **`99.65%` retention**! | **GO [PASS]** |
| **T1.4A Prospective Collapse Law** | `auto_select_layer` predicts best layer within `0.01` NLL of oracle on **2/2 unseen encoders** (`Guardrail` + `Laya`). | **2/2 PASS:** Guardrail (`ProtectAI DeBERTa-v3`) predicted `layer_-8` (`0.21634`) vs. oracle `layer_-4` (`0.21612`), gap **`+0.00022 nats`** (collapsed `pooler` = `0.27891`); `Laya` (4,530 ckpts, causally centered) predicted `layer_-1` (`0.56140` / `0.7163` AUROC) = **exact #1 oracle, gap `+0.00000 nats`**, exact 4/4 Spearman $\rho = +1.000$ vs. `pooler` (`0.60994` / `0.6095` AUROC)! | **GO [PASS]** |
| **T1.4B `Laya` Early-Stop ROI** | `Laya + Harness + RMA` saves `>= 10%` steps at `<= 1.0 pp` resolve drop vs. `NoEarlyStop` **AND** beats `Harness-Only`. | Full-stream AUROC breaks old `0.706` ceiling: `Laya+Harness` **`0.7771`** (`0.5129` NLL) > `Harness-Only` `0.7682` (`0.5163`) > `Laya-Only` `0.7163` (`0.5614`). In strict bandit replay at $\tau=0.65$, `Laya+Harness` beats `Harness-Only` (`2.92%` vs. `0.62%` steps saved, `61.95%` vs. `53.85%` prec, `-0.26 pp` drop), **but stays below `10%` steps saved** at $\tau \ge 0.65$. | **KILL/PIVOT [FAIL]** *(Demote early-stopping from flagship headline per pre-registered rule!)* |

### 6.5 Locked Publication Strategy (Modified Option B — Post-Kill-Test)
- **Paper 1 (NeurIPS / ICLR — Flagship Methods + Systems):** *Decoupled & Hot-Patchable Episodic Memory for Frozen Neural Decision Models & Guardrails* — unified U-RMA (2-scale default per PR #24 `N1`; 3-scale scoped to high-dim routing), Decoupled Black-Box Sidecar (`BGE-33M` / `MiniLM-22M`) across 4 models / 3 architectures (`FinBERT`, `ToxicBERT`, `Qwen2.5-3B` vs `RAG-ICL`, and `DeBERTa-v3` Guardrail), Prospective Orthogonal Collapse Law (`PR(phi_perp)` + `auto_select_layer`, scoped intra-encoder alongside PR #24's Goldilocks band), bit-exact `0.00e+00` interleaved `evict()`, Lean 4 `BinaryLossBudget`, and Cross-Modality U-RMA.
- **Paper 2 (MLSys / COLM — Agentic System 1.5):** Scoped to **Agentic Routing & Verifier Calibration** (`RouterBench`, `OpenSWE`, `Laya` checkpoint verification `0.5454 -> 0.7771` AUROC) and loop-boundary early-exit, honestly demoting SWE-agent single-verdict early-stopping per T1.4B (`N8`).

---

### 6.6 Objective Peer-Review Cross-Audit (PR #24 vs. PR #25)

Cross-auditing PR #24 (`docs/v05_{negative,positive,next_steps}.md`) and PR #25 (`src/residual_memory_adapter/universal.py`, `benchmarks/foundation/socratic-killtest/socratic_killtest_results.json`) as adversarial reviewers exposes concrete vulnerabilities in **both** PRs that must be explicitly scoped to withstand NeurIPS/ICLR peer review:

#### Vulnerabilities in PR #25 (Caught by PR #24 & First-Principles Review)
1. **Guardrail P2/P3 Semi-Synthetic / Cross-Style Scope (`PR #24 N7`):** While base payloads come from real prompt-injection corpora, P2 (`ZERO_DAY_WRAPPERS`) and P3 (`TENANT_FP_TEMPLATES`) introduce distinct template/style structure relative to P1. Per PR #24's matched-plasticity audit (`N7`), `BGE-33M`'s `0.00 pp` P1 forgetting and `99.65%` retention demonstrate **cross-style / template-shift isolation**, *not* universal free anti-forgetting on organic **same-style** adversarial jailbreaks (where `Hybrid [Internal + BGE]` or per-tenant memory partitions are required).
2. **Missing 2-Scale Ablation on Guardrail (`PR #24 N1`):** PR #25 evaluated `U-RMA_3scale` (`include_linear_residual=True`) without a matched 2-scale (`include_linear_residual=False`) run. Because PR #24's `N1` (`Spike B2 KILLED`) proved quadratic L2 linear residuals lose `5/5` times on CLIP and ToxicBERT via the Ridge-Anchor Trap, `universal.py` correctly retains `include_linear_residual=False` as default; Tier-2 must run 2-scale vs. 3-scale on Guardrail and log SafeBayes weights to prevent any inconsistency with `N1`.
3. **Cumulative-Credit Budget Blindness to Undetected Label Poisoning (`P4` Nuance):** In Phase P4 (`160` mislabeled attacks, `y_obs=0` while `y_true=1`), `U-RMA_Budget` had identical poisoned accuracy (`82.08%`) to unbudgeted `U-RMA` (`min_credit = +0.2496 nats > 0`). Mechanistically, `BinaryLossBudget` bounds cumulative excess log-loss *against the observed feedback stream* $y_{\text{obs}}$; when labels themselves are adversarially flipped (especially when frozen $m_0$ also predicts `0` on zero-day bypasses), an observed-loss budget cannot detect label corruption. **Bit-exact `evict()`** (`82.1% -> 100.0%`, `max_diff = 0.00e+00`) is the actual poison-recovery mechanism, not `BinaryLossBudget`.
4. **Intra-Encoder Scope of `auto_select_layer()` vs. PR #24's Goldilocks Band:** Prospective `2/2` validation (`DeBERTa-v3` `+0.00022` nats; `Laya` ModernBERT `+0.00000` nats, $\rho = +1.000$) is strong initial evidence ($N=2$ unseen encoders, 8 layers total), **but** `PR(phi_perp)` measures orthogonal geometric capacity, not task alignment. Per PR #24, comparing an internal layer (`PR ~ 4–38`) directly against an independent external embedder (`BGE-33M`, `PR ~ 85–126`) by `PR(phi_perp)` alone would mis-rank `BGE-33M` above `ToxicBERT` internal `mean` (`HO_tgt 0.7266` vs `0.7801`). Scope `auto_select_layer()` strictly to **intra-encoder layer selection**.
5. **Single-Seed & Online-LoRA Compute Budget Disclosure:** Guardrail results are single-seed (`SEED=42`) with `OnlineLoRA` (`r=8`, `alpha=16`, `steps_per_batch=2`, `lr in {1e-4, 5e-4, 1e-3}`, `ER-LoRA replay=256`). Multi-seed CIs, organic non-template jailbreak corpora (`WildGuardMix` / `JailbreakBench`), and `Hybrid [Internal + BGE]` + `RAG-ICL` baselines are required before camera-ready claims.

#### Vulnerabilities in PR #24 (Caught by PR #25 & First-Principles Review)
1. **Direction 2 Gate 1 (`Laya` Early-Stop ROI) is Now Empirically Falsified (`N8`):** PR #24 (`v05_next_steps.md`) proposed breaking `Laya`'s `0.706` AUROC ceiling (`>= 0.80` + strict Pareto win over `NoEarlyStop`). PR #25 executed that exact gate on all 4 splits (`1,510` runs / `4,530` ckpts): AUROC reached `0.7771` (`< 0.80`), **`Harness-Only` alone already achieved `0.7682`** (`Laya`'s 421M encoder adds only `+0.89 pp` AUROC over 10 cheap causal counters), and strict bandit replay saved only `2.92%` steps at $\tau=0.65$ (`-0.26 pp` drop) / `0.56%` at $\tau=0.75$ (`0.00 pp` drop). Direction 2 must pivot off SWE-agent early stopping.
2. **Gauntlet 2 (`Qwen2.5-3B` vs. `RAG-ICL`) Scale & Calibration Confound:** On a small 3B model, raw `RAG-ICL` degraded 0-shot performance (`CivilComments` AUROC `0.7135 -> 0.6939`; `FinTwit` Acc `77.25% -> 65.62%`, NLL `2.19`). While `Decoupled U-RMA`'s `+7.5 pp` AUROC gain over `Global-Recal` on `CivilComments` is threshold-invariant and genuine, **calibrated `RAG-ICL + Global-Recal`** was not included as a standalone baseline, and a reviewer will demand verification on a `>= 7B–70B` / closed API model where ICL actually helps.
3. **Small Holdout Positive Counts & Single-Seed Uncertainty:** Gauntlet 2's `CivilComments` holdout (`n=320`, `5.0%` positive base rate $\approx 16$ positive rows) carries high AUROC variance ($\sim \pm 3\text{–}5$ pp), and `FinTwit` (`n=800`) / `Auditor` (`n=400`) lack bootstrap CIs.
4. **Reproducibility Gap on RTX 3090 Audits:** PR #24 records Spike A and Gauntlets 1–2 in Markdown referencing `task-1311.log` without committing the scripts or JSON logs in-repo (unlike PR #25's `benchmarks/foundation/socratic-killtest/socratic_killtest_results.json` and notebook). Those scripts and JSON outputs must be archived in `benchmarks/` for auditability.
5. **Retrospective Collapse Law Upgraded:** PR #24's raw `PR(phi)` + `R^2(m0 -> phi)` (`N3`) is high-$C$ confounded and retrospective; PR #25 supersedes it with `PR(phi_perp)` + DoF-adjusted `adj_orthogonal_var_frac` and prospective 2/2 verification.




