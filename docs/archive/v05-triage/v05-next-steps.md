# Strongest Research Directions & Socratic Roadmap (`v0.6.0+`)

> **Filter applied:** Every direction below survived Socratic falsification against our verified negative results (`docs/archive/v05-triage/v05-negative-results.md`) and positive results (`docs/archive/v05-triage/v05-positive-results.md`). We explicitly dropped diminishing-returns engineering (e.g., tuning linear probes on frozen CLIP/ToxicBERT embeddings after Spike B2 falsified them, and obsolete 70B-VRAM router framing) to focus exclusively on directions that **genuinely advance the field**.

---

## 1. The Three Strongest Research Directions (Ranked by Field Advancement)

### Direction 1 (Flagship): **Decoupled Black-Box Episodic Memory Sidecars & Domain-Isolated Anti-Forgetting**

- **Empirical foundation:** Directly validated by **RTX 3090 Spike A + Scrutiny Gauntlets 1 & 2** (`docs/archive/v05-triage/v05-positive-results.md`, `docs/archive/v05-triage/v05-negative-results.md` N7):
  - On `FinBERT -> FinTwit`, an independent `22M–33M` CPU embedder (`MiniLM` / `BGE-small`) with zero target access **beats white-box `Online LoRA`** (`0.5341` / `0.5372` vs. `0.5388` NLL), cuts cross-style kernel bleed **`5.6x–10.9x`** (`W_cross/W_self: 71.9% -> 12.9% / 6.6%`), and achieves a **strict matched-plasticity Pareto win** over internal hidden states (`MiniLM lam=0.25`: `0.5174` NLL & `89.37%` Auditor vs. internal `lam=1.0`: `0.5231` & `87.20%`).
  - On **pure black-box `Qwen/Qwen2.5-3B-Instruct`**, `Decoupled U-RMA (BGE-33M)` decisively beats both `RAG-ICL (Cos k=5)` and `RAG-ICL (Recency k=5)`—and beats `Global-Recal-Only` by **`+7.5 pp` P2 AUROC (`0.7791` vs. `0.7046`)** and **`+7.2 pp` Holdout Target AUROC (`0.8098` vs. `0.7379`)** on same-style `CivilComments` (holding **`+11.9 pp`** over `RAG-ICL` under `15%` label noise) and beats both `Global-Recal` (`+4.0 pp` Auditor retention) and `RAG-ICL` (`+13.9 pp` FinTwit Acc, `12.9x` lower ECE) on `FinTwit`, with **`0` extra prompt tokens** and **`2.9x–3.4x` faster latency**.
- **Why this advances the field (not incremental):**
  1. **Eliminates the white-box assumption of continual learning:** Works on **any closed frontier API, hosted System 1 decision model (`Jev`), quantized ONNX/Rust gateway, or audited enterprise model** where weights and hidden states are physically inaccessible.
  2. **Solves implicit enterprise risk & multi-tenant isolation:** Recent empirical audits of frontier models on routine enterprise workflows (law, banking, consulting, and expert-authored workplace benchmarks such as `APEX-1` / `APEX-Agents` / `APEX-Accounting`) reveal a sharp jump in unsafe or incorrect actions whenever business constraints are **implicit** rather than explicitly prompted. Retraining or hosting a custom LoRA per enterprise client is operationally infeasible, `RAG-ICL` multiplies prompt cost `4x+` while degrading calibration and AUROC, expert feedback is sparse, delayed, and legally revocable (`evict()`), and Client A's compliance rules must never bleed into Client B. Decoupled U-RMA enables thousands of isolated `~5 MB` per-tenant CPU memories (`< 1 ms` lookup) sitting outside one frozen model.
  3. **Scoped Geometric Law ("Two-Sided Goldilocks Collapse Law" + Cross-Style vs. Same-Style Boundary):**
     - **Collapsed ($\text{PR} < 4,\; R^2 > 0.65$):** Local IRLS degenerates to global Platt scaling (`FinBERT/ToxicBERT pooler`, `TabPFNClassifier emb`).
     - **Task-Aligned Orthogonal ($\text{PR} \in [8, 50],\; R^2 \in [0.12, 0.50]$):** Peak in-domain accuracy (`FinBERT cls`, `Qwen2.5 last_token`, `Hybrid [Internal + BGE-33M]` — strictly Pareto-dominating internal features even on same-style policy switches).
     - **Decoupled General-Purpose ($\text{PR} \in [83, 126],\; R^2 \in [0.006, 0.03]$):** Zero target access + **`5.6x–10.9x` lower kernel bleed on cross-style shifts**; on identical-style multi-policy shifts, requires explicit per-tenant/policy memory partitioning or Hybrid features rather than relying on style separation (`v05_negative_results.md` N7).
- **Remaining validation gates (post-Gauntlet 1 & 2 + PR #25 cross-audit `N9`):**
  1. **Frontier-Scale Implicit Enterprise Risk Stream (`>= 7B–70B` / Closed API Logprobs) + Calibrated `RAG-ICL + Global-Recal`:** Replicate the showdown on frontier-scale models where ICL actually improves over zero-shot (closing the `Qwen2.5-3B` scale & calibration confound), adding **`RAG-ICL + Global-Recal`** as a mandatory baseline and multi-seed bootstrap CIs (fixing small `n=320` holdout variance).
  2. **Organic Same-Style Guardrail Jailbreaks + 2-Scale Ablation (`N1` / `N7`):** Validate PR #25's guardrail hot-patching (`ProtectAI DeBERTa-v3` + `BGE-33M` / `Hybrid [Internal + BGE]`) on non-template public jailbreak corpora (`WildGuardMix` / `JailbreakBench`), comparing 2-scale vs. 3-scale explicitly and logging SafeBayes weights.
  3. **Multi-Tenant Partitioned vs. Shared Interference (`K = 5–10` Same-Style Policies) & Reproducibility Archival:** Quantify exact zero-bleed per-tenant isolation (`<= 0.0 pp` cross-tenant leakage), `< 1e-10` bit-exact `evict()` recovery under interleaved poisoning, and archive the RTX 3090 Spike A / Gauntlet 1–2 scripts and JSON logs into `benchmarks/`.
  4. **Formal Mechanism Proposition:** Write down the closed-form bound on cross-domain kernel bleed $W_{\text{cross}}/W_{\text{self}} \le \exp(-\kappa \Delta_{\cos})$ and the Pseudo-Huber vs. L2 Ridge-Anchor logit-flip threshold.

---

### Direction 2 (Pivoted Post-`N8`): **Provably Safe, Budget-Guaranteed Online Verification, Routing & Loop-Boundary Early-Exit**

- **Empirical & theoretical foundation:** Unites (a) our **Prospective Orthogonal Collapse Law** (`PR(phi_perp)` + `auto_select_layer()`, validated `2/2` on unseen encoders in PR #25), (b) **`convaiinnovations/laya` 421M** multi-step checkpoint calibration (`0.5454 -> 0.7771` AUROC across 4,530 checkpoints), and (c) our **Lean 4–verified `BinaryLossBudget` ($\le \ln 2$ cumulative excess log-loss on observed streams)** (`theory/RMA/DelayedBudget.lean`) + `Acquisition.lean`.
- **Honest Cross-PR Update (`N8` — SWE-Agent Early-Stop Gate FALSIFIED in PR #25):**
  - Gate 1 (`Break Laya's 0.706 AUROC ceiling -> >= 0.80 AUROC & strict Pareto early-stop win over NoEarlyStop`) was **executed on Colab T4 in PR #25 (`T1.4B`)** across all 4 splits (`1,510` runs / `4,530` ckpts) using `auto_select_layer()` (`layer_-1`, exact 4/4 $\rho=+1.000$) + 10 strictly causal runtime harness signals.
  - **Result:** Full-stream AUROC rose to **`0.7771`** (`< 0.80`), **`Harness-Only` alone reached `0.7682`** (only `+0.89 pp` neural backbone lift), and strict single-verdict bandit early stopping saved only **`2.92%` steps** at $\tau=0.65$ (`-0.26 pp` resolve drop) and **`0.56%`** at $\tau=0.75$ (`0.00 pp` drop) — **failing the `>= 10%` savings gate**.
  - **Pivot:** Demote SWE-agent single-verdict early-stopping from the flagship headline; refocus Direction 2 on **Verifier Calibration**, **Audit-Budgeted Bandit Routing**, and **Loop-Boundary Early-Exit (`Looped-MoE`, `arXiv:2605.09165`)** where per-loop hidden states have stronger exit separation than noisy SWE trajectories.
- **Remaining validation gates (post-`N8` pivot):**
  1. **Audit-Budgeted Bandit Exploration (`Acquisition.lean` + `BinaryLossBudget`):** Solve pessimistic-router label starvation on `RouterBench` bandit+2-lag (`0.6269 -> < 0.605` LL) while keeping cumulative excess log-loss formally bounded by $\le \ln 2$.
  2. **Loop-Boundary / Iterative-Depth Early-Exit Prototype:** Demonstrate zero-backprop, budget-guaranteed online halting at iterative depth boundaries (`Looped-MoE` / multi-pass reasoning) under shifting task-difficulty distributions, proving `>= 10%` compute savings at `<= 0.5 pp` quality drop (the exact bar SWE-agent halting missed in `N8`).

---

### Direction 3: **Two-Timescale Continual Architecture — Fast Episodic Memory (`U-RMA`) + Slow Low-Rank Consolidation (`LoRA`)**

- **Empirical foundation:** Directly motivated by our honest **Negative Result N2** (`docs/archive/v05-triage/v05-negative-results.md`): on severe pixel corruptions (`CLIP CIFAR-100-C`), white-box `Online LoRA + Replay` wins by **`+12.14 pp`** (`43.89%` vs. `31.75%`) because early visual features break upstream of $\phi(x)$. Conversely, `Online LoRA` suffers catastrophic forgetting (`-10.9 pp` on FinBERT), `3x` LR cliffs (`1.4%–3.7%` collapse on CLIP), delayed-feedback instability, and complete unlearning failure (`2.0%` vs. U-RMA `73.4%`).
- **Why this advances the field:** Replaces the false dichotomy between nonparametric memory and parametric weight adaptation with a **principled two-timescale phase diagram and closed-loop handoff**:
  - **Fast Loop (milliseconds, CPU, zero-forgetting, exact `evict()`):** `U-RMA` serves live traffic, patches localized exceptions immediately, isolates per-tenant edits, and screens out poisoned or transient labels.
  - **Principled Consolidation Trigger:** Persistent SafeBayes posterior weight on U-RMA's **unanchored `escape` expert** ($m_{\text{base}} \equiv 0$) provides a quantitative signal that the base representation/decision boundary has permanently rotated rather than suffered a localized glitch.
  - **Slow Loop (offline, GPU, audited):** Only when the escape signal persists on clean, verified data does the system trigger offline `LoRA` / weight consolidation—then resets U-RMA memory cleanly upon validated promotion (`Wt-Retrain + RMA` already won `9/9` on tabular streams).
- **Required preliminary validation gate:**
  - Build a unified non-stationary stress benchmark (`clean -> abrupt localized flip -> poisoned burst + evict -> sustained representation corruption`) demonstrating that **Fast U-RMA + Escape-Triggered Slow LoRA** strictly dominates both standalone `U-RMA` (closing the representation-damage gap) and standalone `Online LoRA` (eliminating LR cliffs, forgetting, and poison collapse).

---

## 2. Scope Guardrails & Engineering Enablers

1. **Strict Scope Discipline on 3-Scale Linear Residuals (per Negative Result N1):**
   - Keep `include_linear_residual=False` (2-Scale Pseudo-Huber IRLS) as the default for classification, vision, toxicity, and abrupt flips where Spike B2 proved quadratic L2 linear heads suffer from the Ridge-Anchor Trap (`5/5` losses).
   - Reserve `UNIVERSAL_3SCALE_EXPERTS` (`include_linear_residual=True`) specifically for high-dimensional, moderate-margin broad semantic shifts (e.g., 67-domain `RouterBench` routing).
2. **Sub-Millisecond Serving (`HNSW`/`FAISS`):** Optional ANN backend in `RepresentationAdapter` so $W \ge 10^5$ memory adds `< 0.5 ms` next to `15–35 ms` System 1 models.
3. **Mechanized Lean 4 Decision-Utility Regret (`theory/RMA/`):** Bridge the existing $\le \ln 2$ cumulative excess log-loss theorem (`DelayedBudget.lean`) to bounded cost-sensitive routing and early-stopping utility regret.
