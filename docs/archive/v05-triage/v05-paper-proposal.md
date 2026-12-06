# Paper Proposal & Hostile Peer-Review Defense

**Working Title:** *Decoupled Episodic Residual Memory: Zero-Access Continual Adaptation of Black-Box Foundation Models with Domain-Isolated Anti-Forgetting and Bit-Exact Unlearning*

**Target Venues:** NeurIPS / ICML / ICLR (Main Track — Continual Learning, Foundation Model Adaptation, & Calibration)

> **Epistemic Standard of This Proposal:** Every claim below is backed by strictly causal prequential experiments, matched-plasticity ablations, raw JSON artifacts (`benchmarks/foundation/scrutiny/results/`), and explicit falsifications (`docs/archive/v05-triage/v05-negative-results.md`). Where a hypothesis failed or required tighter scoping—including our own **Spike B2 kill (`5/5` losses)**, our **self-catch N7** on same-style anti-forgetting, and our **`-12.1 pp` loss to white-box LoRA** on pixel corruptions—we put the boundary directly in the main text and figures rather than hiding it.

---

## Abstract

Adapting deployed foundation models to shifting policies, domains, and tenant-specific rules currently forces an undesirable choice between **white-box weight updates** (`Online LoRA`, full fine-tuning)—which are physically impossible on closed APIs and quantized gateways, suffer catastrophic forgetting (`-10.9 pp`), brittle learning-rate cliffs, and failed machine unlearning (`2.0%` post-unlearn accuracy)—and **black-box prompt stuffing (`RAG-ICL`)**, which multiplies input tokens and latency by `4x–5x` while degrading probability calibration and AUROC under policy shift and label noise.

We introduce **Decoupled Universal Residual Memory Adaptation (`Decoupled U-RMA`)**, a zero-access episodic sidecar that requires **neither weights nor internal hidden states** from the target foundation model. Given only the target model's black-box output logits $m_0(x)$ and an independent, lightweight CPU embedding $\phi_{\text{ext}}(x)$ (`22M–33M` parameters), `Decoupled U-RMA` maintains a SafeBayes mixture of global recalibration and localized Pseudo-Huber iteratively reweighted least-squares (IRLS) residual experts (`0.255 ms/query` CPU overhead). Across four foundation paradigms (`>400,000` real stream rows) and controlled RTX 3090 scrutiny audits, we establish four core findings:

1. **Zero-Access Black-Box Dominance Over `RAG-ICL` and `Global-Recal`:** On pure black-box `Qwen/Qwen2.5-3B-Instruct` (next-token verbalizer logprobs only) using the exact same `BGE-33M` retriever, `Decoupled U-RMA` beats `Global-Recal-Only` by **`+7.5 pp` P2 AUROC (`0.7791` vs. `0.7046`)** and **`+7.2 pp` Holdout Target AUROC (`0.8098` vs. `0.7379`)** on same-style policy switches—where both Cosine and Recency `RAG-ICL` fall *below* 0-shot (`0.681–0.692`) at `4.6x` token cost and `3.4x` slower latency—and retains **`+11.9 pp`** over `RAG-ICL` under `15%` annotator label noise (`0.7858` vs. `0.6666`). On cross-domain `FinTwit -> Auditor`, `Decoupled U-RMA` beats both `Global-Recal` (`+4.0 pp` retention) and `RAG-ICL` (`+13.9 pp` target Acc, `12.9x` lower ECE) with **zero extra prompt tokens**.
2. **Scoped External-Geometry Anti-Forgetting (Cross-Style vs. Same-Style Boundary):** On cross-style shifts (`FinTwit` tweets $\to$ `Auditor` formal news), independent embedders preserve stylistic cues discarded by task-specific heads, cutting top-64 cross-domain kernel bleed **`5.6x–10.9x`** (`W_cross/W_self: 71.9% -> 12.9% / 6.6%`) and achieving a **strict matched-plasticity Pareto win** over internal hidden states while beating white-box `Online LoRA` (`0.5341` vs. `0.5388` NLL; `89.8%` vs. `78.3%` retention). Crucially, a matched-plasticity audit reveals this automatic isolation **does not hold on identical-style policy switches** (`W_std/W_tgt >= 1.0`, Negative Result N7), where true Pareto dominance requires **`Hybrid [Internal + BGE-33M]`** (`0.8114 / 0.9093` vs. internal `0.7981 / 0.9027`) or explicit per-tenant memory partitions.
3. **Two-Sided Goldilocks Representation Law & Pseudo-Huber Escape:** We characterize representation suitability via $(\text{PR}(\phi), R^2(m_0 \to \phi))$, separating collapsed penultimate/pooler layers ($\text{PR} < 4, R^2 > 0.65$), task-aligned orthogonal bands ($\text{PR} \in [8, 52]$), and decoupled general-purpose bands ($\text{PR} \in [83, 126]$). We further falsify exact-convex L2 linear residual heads (`Spike B2`: `5/5` losses due to the *Ridge-Anchor Trap*) while demonstrating why bounded-gradient Pseudo-Huber local residuals flip confident errors cleanly.
4. **Formal Safety & Bit-Exact Unlearning:** Under arbitrary arrival/settlement delays, a **Lean 4–verified** excess-loss budget guarantees cumulative excess log-loss $\le \ln 2$ over the frozen base model, and selective eviction (`evict()`) restores clean-oracle predictions to `< 1e-10` max absolute difference in `6–86 ms` (`73.4%` vs. `Online LoRA` gradient-ascent `2.0%` after `N=1,000` poisoned updates).

---

## 1. Motivation: The Black-Box & Multi-Tenant Adaptation Gap

Modern production AI deployments operate in two regimes where classical white-box continual learning (`Online LoRA`, `ER-LoRA`, `TENT`) is structurally mismatched:

1. **Closed Frontier APIs & Hosted Enterprise Evaluators:** Weights and internal hidden states are physically inaccessible; only output probabilities/logprobs are exposed. Yet enterprise workflows (legal review, compliance, accounting, financial triage) exhibit severe **implicit policy and domain shifts** that differ per client and evolve weekly.
2. **High-Throughput System 1 Decision Models (`22M–3B`) & Multi-Tenant Isolation:** Production routers, guardrails, and verifiers (`Llama Prompt Guard 2`, `ModernBERT`, `TinyLettuce`, `Qwen3Guard-Stream`, `TabPFN-v2`) run inside frozen ONNX/TensorRT/Rust gateways serving hundreds of tenants. Maintaining one fine-tuned LoRA per tenant introduces checkpoint sprawl, forgetting (`-10.9 pp`), `3x` learning-rate cliffs, and legally unacceptable machine unlearning failures.

Existing black-box alternatives fail on complementary axes:
- **Global Recalibration (Platt / Temperature Scaling):** Zero-cost and well-calibrated, but strictly **monotone** in $m_0(x)$—it is mathematically incapable of improving ranking (AUROC) or flipping localized semantic errors.
- **In-Context Retrieval (`RAG-ICL`):** Injecting $k=5$ retrieved labeled examples inflates prompt tokens and latency by `4x–5x`, severely miscalibrates verbalizer probabilities (`ECE 0.24–0.29`), degrades AUROC on subtle policy switches, and collapses under realistic annotator noise (`15%` label flips).

---

## 2. Method & Theoretical Mechanisms

### 2.1 Decoupled Universal Residual Memory (`Decoupled U-RMA`)

Given a frozen black-box target model $f_0$ emitting logits (or regression predictions) $m_0(x) \in \mathbb{R}^C$ and an independent frozen CPU embedder $\phi_{\text{ext}}(x) \in \mathbb{R}^d$ (e.g., `bge-small-en-v1.5`, `33M`, `384d`, or `all-MiniLM-L6-v2`, `22M`, `384d`), `Decoupled U-RMA` stores a recency-indexed episodic buffer $\mathcal{B}_t = \{(\phi_i, m_{0,i}, y_i, \tau_i)\}_{i=1}^{n_t}$ (capacity $W$) and forms predictions via a **SafeBayes exponential-weights mixture** over two complementary residual families:

$$p_t(y \mid x) = \sum_{e \in \mathcal{E}} w_{t,e}\, p_{t,e}\!\left(y \mid m_0(x) + \Delta_{t,e}(\phi_{\text{ext}}(x), m_0(x))\right)$$

- **Scale 0 (Global Recalibration Expert):** Recency-weighted affine calibration $a_t m_0(x) + b_t$, absorbing global prior/temperature shift immediately.
- **Scale 1 (Multi-Bandwidth Localized Pseudo-Huber IRLS Experts):** For query $\phi = \phi_{\text{ext}}(x)$, retrieves top-$K$ neighbors weighted by $u_i(x) = \exp\!\big(\kappa\, \langle \hat{\phi}, \hat{\phi}_i \rangle\big) \cdot 2^{-(t - \tau_i)/H}$ and solves a 1D (or $C$-way) **Pseudo-Huber–regularized** local residual problem anchored at $m_0(x)$:

$$\hat{\Delta}(x) = \arg\min_{\Delta} \sum_{i \in \mathcal{N}_K(x)} u_i(x)\, \ell\!\left(m_0(x) + \Delta,\, y_i\right) + \lambda\, \delta^2\!\left(\sqrt{1 + (\Delta/\delta)^2} - 1\right)$$

- **Unanchored Escape Expert:** A companion local expert with $m_{\text{base}} \equiv 0$ inside the SafeBayes pool; sustained posterior mass on the escape expert serves as a quantitative detector of permanent upstream boundary rotation.
- **Bit-Exact Unlearning (`evict(ids)`):** Because the episodic buffer and expert sufficient statistics are replay-deterministic, removing compromised or revoked records and replaying the lightweight scalar SafeBayes updates reproduces a never-seen clean oracle to `< 1e-10` in milliseconds.

### 2.2 Three Formal Mechanisms (Two Propositions + One Mechanized Theorem)

1. **Proposition 1 (Cross-Domain Kernel Bleed & Same-Style Scope Corollary):**
   Let $\mathcal{D}_{\text{src}}$ and $\mathcal{D}_{\text{tgt}}$ denote a native and shifted domain, and let $\Delta_{\cos}(\phi) = \mathbb{E}_{x,x' \sim \mathcal{D}_{\text{tgt}}}[\langle \hat{\phi}(x), \hat{\phi}(x') \rangle] - \mathbb{E}_{x \sim \mathcal{D}_{\text{src}}, x' \sim \mathcal{D}_{\text{tgt}}}[\langle \hat{\phi}(x), \hat{\phi}(x') \rangle]$. Under exponential cosine kernel weighting with sharpness $\kappa > 0$, the expected cross-domain kernel bleed ratio satisfies:
   $$\frac{W_{\text{cross}}}{W_{\text{self}}} \approx \exp\!\big(-\kappa\, \Delta_{\cos}(\phi)\big)$$
   - *Cross-style regime:* Task-fine-tuned internal heads discard domain/style variance ($\Delta_{\cos} \approx 0 \implies W_{\text{cross}}/W_{\text{self}} = 71.9\%$ on `FinBERT cls`), whereas general-purpose external embedders preserve style ($\Delta_{\cos} > 0 \implies 12.9\%$ on `BGE-33M`, $6.6\%$ on `MiniLM-22M`: **`5.6x–10.9x` lower bleed**).
   - *Same-style corollary (explaining Negative Result N7):* When $\mathcal{D}_{\text{src}}$ and $\mathcal{D}_{\text{tgt}}$ share identical input distributions ($\Delta_{\cos}(\phi_{\text{ext}}) \le 0$), external geometry provides **zero automatic anti-forgetting**; isolation requires either explicit tenant/policy memory keys or `Hybrid [Internal + External]` geometry.

2. **Proposition 2 (Pseudo-Huber Bounded Escape vs. The L2 Ridge-Anchor Trap):**
   Suppose a confident base model emits logit $m_0(x) = +M$ ($M \gg 1$) on a flipped slice with true label $y = 0$, requiring residual $\Delta \approx -2M$ to cross the decision boundary.
   - Under quadratic L2 regularization $\frac{\lambda}{2} \|\Delta\|_2^2$ (as in Ridge-Logistic linear residuals `m_0 + w^T \phi + b`), the restoring gradient grows linearly as $\lambda |\Delta| = O(\lambda M)$, pinning predictions near $m_0(x)$ whenever effective local sample weight $N_{\text{eff}} < \lambda M$.
   - Under Pseudo-Huber regularization, the restoring gradient is strictly bounded by $|\psi'_\delta(\Delta)| \le \lambda \delta$ independent of $M$, enabling immediate sign-flips once $N_{\text{eff}} > \lambda \delta$ while retaining quadratic shrinkage near $\Delta = 0$ on stationary streams.
   - *Empirical confirmation:* Directly explains **Falsification N1 (Spike B2)**, where exact-convex L2 linear residuals lost `5/5` on `CLIP` and `ToxicBERT` (`70%–96%` SafeBayes weight stayed on 2-Scale Pseudo-Huber U-RMA).

3. **Theorem 3 (Mechanized Lean 4 Delayed Excess-Loss Guarantee — `theory/RMA/DelayedBudget.lean`):**
   When the frozen base model $e_0$ is included in the SafeBayes exponential-weights pool with prior mass $w_{0,e_0} \ge \frac{1}{2}$ and loss updates are applied asynchronously upon label arrival under any causal arrival/settlement permutation, the cumulative excess log-loss of the mixture over the frozen base model satisfies:
   $$\sum_{t=1}^{T} \Big(\ell_{\text{mix}}(t) - \ell_{e_0}(t)\Big) \;\le\; \ln\!\left(\frac{1}{w_{0,e_0}}\right) \;\le\; \ln 2 \approx 0.6931\text{ nats}$$
   mechanically verified in Lean 4 (`BinaryLossBudget`).

---

## 3. Core Empirical Evidence & Figures

All scrutiny results below are generated directly from verified JSON artifacts in [`benchmarks/foundation/scrutiny/results/`](../../../benchmarks/foundation/scrutiny/results/) via [`benchmarks/foundation/scrutiny/generate_figures.py`](../../../benchmarks/foundation/scrutiny/generate_figures.py).

### 3.1 Pure Black-Box LLM Showdown (`Qwen/Qwen2.5-3B-Instruct`, Figure 1)

![Figure 1: Pure Black-Box Qwen2.5-3B-Instruct Showdown](figures/fig1_blackbox_rag_icl_showdown.png)

* **Takeaway (Panel A — CivilComments Same-Style Policy Switch):** `Global-Recal-Only` resolves zero-shot miscalibration (`NLL 2.9904 -> 0.2460`) but is **mathematically locked at the monotone AUROC ceiling** (`0.7046` P2 / `0.7379` Holdout Target). Both `RAG-ICL (Cos k=5)` and `RAG-ICL (Recency k=5, hl=400)` degrade AUROC *below* 0-shot (`0.6811` / `0.6915`) at `4.6x` prompt tokens (`397` vs. `87`) and `3.4x` slower latency (`53.0` vs. `15.5 ms/q`). **`Decoupled U-RMA (BGE-33M)` breaks the monotone ceiling by `+7.5 pp` P2 AUROC (`0.7791`) and `+7.2 pp` Holdout Target AUROC (`0.8098`)** with **`0` extra prompt tokens** and only **`0.255 ms/q` CPU adapter time**, holding **`0.7858` (`+11.9 pp` over `RAG-ICL`)** under `15%` annotator label noise.
* **Takeaway (Panel B — FinTwit Cross-Domain Shift & Auditor Retention):** Raw `RAG-ICL` collapses accuracy (`65.62%`, `NLL 2.1906`, `ECE 0.2908`) at `4.4x` tokens (`298` vs. `68`). `Decoupled U-RMA` achieves **`79.50%` FinTwit Acc (`0.5206` NLL, `0.0225` ECE)** while lifting formal-news `Auditor` retention to **`78.25%`** (`+4.0 pp` vs. `Global-Recal 74.25%`). Pairing `Hybrid RAG-ICL + U-RMA` rescues RAG-ICL's calibration collapse to hit the highest FinTwit F1 (`0.7598`), showing U-RMA also works as a post-hoc RAG-ICL calibrator.

### 3.2 Matched-Plasticity Anti-Forgetting Audit (Figure 2)

![Figure 2: Matched-Plasticity Anti-Forgetting Audit](figures/fig2_pareto_antiforgetting_audit.png)

* **Takeaway (Panel A — Cross-Style `FinTwit -> Auditor`):** Sweeping regularization $\lambda_{\text{scale}} \in \{0.25, 0.5, 1.0, 2.5, 6.0\}$ proves external geometry genuinely improves the plasticity-stability frontier—not via under-adaptation. `MiniLM-22M (lam=0.25)` (`0.5174` NLL, `89.37%` Auditor) strictly dominates `Internal FinBERT cls (lam=1.0)` (`0.5231`, `87.20%`) on *both* axes, driven by **`10.9x` lower cross-style kernel bleed** (`6.6%` vs. `71.9%`, inset). `Hybrid [Internal + BGE] (lam=0.25)` sets a new record **`80.33%` Acc / `0.4998` NLL**, while white-box `Online LoRA` sits far off-frontier (`0.5388` NLL, `78.33%` retention: `-10.9 pp`).
* **Takeaway (Panel B — Same-Style `CivilComments`, Honest Catch N7):** On identical-style policy switches, `Decoupled BGE-33M (lam=1.0)` (`0.7890 / 0.9253`) lands on the *same* curve as `Internal (lam=2.5)` (`0.7923 / 0.9278`) because `W_std/W_tgt = 1.00`. However, **`Hybrid [Internal + BGE-33M]` strictly lifts the entire Pareto frontier** (`0.8114 / 0.9093` vs. `0.7981 / 0.9027` at `lam=1.0`).

### 3.3 Two-Sided Goldilocks Decision-Axis Collapse Law (Figure 3)

![Figure 3: Two-Sided Goldilocks Decision-Axis Collapse Law](figures/fig3_two_sided_collapse_law.png)

* **Takeaway:** Across 4 foundation model paradigms (`FinBERT`, `ToxicBERT`, `Qwen2.5`, `CLIP ViT-B-32`, `TabPFN-v2`), `diagnose_representation(phi, m0)` cleanly predicts whether local residual adaptation will succeed *before* deployment:
  1. **Collapsed Zone ($\text{PR} < 4,\; R^2 > 0.65$):** Supervised poolers and classifier penultimate layers collapse onto $m_0(x)$; local IRLS degenerates to global Platt scaling.
  2. **Task-Aligned Orthogonal Band ($\text{PR} \in [8, 52],\; R^2 \in [0.12, 0.65]$):** Pre-pooler internal layers and `Hybrid [Internal + BGE]` deliver peak in-domain accuracy.
  3. **Decoupled General-Purpose Band ($\text{PR} \in [83, 126],\; R^2 \in [0.006, 0.033]$):** Independent `22M–33M` CPU embedders require zero target access and cut cross-style kernel bleed `5.6x–10.9x`.

### 3.4 Honest Falsifications & Phase Boundary vs. White-Box LoRA (Figure 4)

![Figure 4: Honest Falsifications and Hard Boundaries](figures/fig4_honest_boundaries_and_falsifications.png)

* **Takeaway (Panel A — Falsification N1):** Exact-convex L2 linear residual experts (`ExactLinRes`, Spike B2) degraded NLL on **`5/5`** vision and toxicity benchmarks (`+4.0%` to `+44.2%` worse NLL), with SafeBayes keeping `70%–96%` posterior weight on 2-Scale U-RMA.
* **Takeaway (Panel B — Phase Boundary N2):** Frozen U-RMA **cannot** beat white-box `Online LoRA + Replay` when severe pixel corruptions (`CLIP CIFAR-100-C`, `-12.1 pp`) or fine-grained attention shifts (`ToxicBERT`, `-3.5 pp`) destroy information upstream of $\phi(x)$. Conversely, U-RMA dominates by **`+11.4 pp` to `+71.4 pp`** on retention, abrupt localized flips (`2.5x`), delayed feedback, black-box APIs, and bit-exact unlearning (`73.4%` vs. `2.0%`).

### 3.5 Cross-Modality Summary (`v0.5.0`–`v0.6.0-dev`, One Fixed Zero-Tuning Default)

| Paradigm & Benchmark | Frozen Base | Strongest Frozen / Black-Box Baseline | White-Box `Online LoRA` (tuned) | **U-RMA (Fixed Default)** | Key Operational Win |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Black-Box `Qwen2.5-3B` CivilComments** *(P2 / HO_tgt AUC)* | `0.7135 / 0.7379` | `Global-Recal 0.7046 / 0.7379`; `RAG-ICL 0.6895 / 0.6915` | *Impossible (black-box)* | **`0.7791 / 0.8098`** *(Decoupled BGE-33M)* | `+7.2 pp` over Platt ceiling, `0` extra tok, `3.4x` faster |
| **Black-Box `Qwen2.5-3B` FinTwit -> Auditor** *(NLL / Ret Acc)* | `1.1541 / 76.5%` | `Global-Recal 0.5658 / 74.3%`; `RAG-ICL 2.1906 / 73.5%` | *Impossible (black-box)* | **`0.5206 / 78.3%`** *(Decoupled BGE-33M)* | Beats both on every metric; `0` extra tok |
| **`FinBERT` FinTwit -> Auditor** *(NLL / Ret Acc)* | `0.7111 / 89.3%` | `Online Head 0.5965`; `Global 0.5867` | `0.5388 / 78.3%` (`-10.9 pp`) | **`0.5341 / 89.8%`** *(BGE)*; **`0.4998`** *(Hybrid)* | Zero-access beats LoRA; `5.6x–10.9x` less bleed |
| **`Qwen2.5-1.5B` FinTwit** *(Acc / Macro-F1 / Ret)* | `60.4% / —` | `kNN-LM (best/24) 77.1%`; `Head 80.9%` | `81.8% / 0.7810 / 78.5%` | **`81.3% / 0.7809 / 79.5%`** | Ties LoRA F1, beats transfer, `2.26x` less VRAM |
| **`TabPFN-v2` (8 Streams, `204k` Rows)** *(Mean Drift Cut)* | `0.0%` | `Sliding TabPFN` (beats on `6/8`); `Anchored-SW -28.9%` | *In-context only* | **`-26.5%`** (`1.89x` faster than Anchored-SW) | `#1` on stationary controls; `6–16 ms` exact `evict()` |
| **`CLIP ViT-B-32` S20 Flip / Unlearning** *(S20 Acc / Post-Evict)* | `5.76% / —` | `Tip-Adapter 6.28%`; `kNN-LM 7.07%`; `Head 15.45%` | `34.03%` / **`2.00%`** *(GA collapse)* | **`21.99%`** / **`73.40%`** *(`5.9e-11` diff)* | `3.1x–3.5x` frozen SOTA; `86 ms` exact unlearning |
| **Financial Markets (7 Streams, 5d/24h Lag)** *(vs. CapyMOA)* | `0.6929` *(alpha)* | `CapyMOA SGBR/SGBT` (`3.3826` alpha) | N/A | **`-12.4%` to `-18.0%` RMSE**, `0.6931` alpha | `3.3x–5.3x` faster CPU; Lean 4 $\le \ln 2$ budget |

---

## 4. Hostile Peer-Review Interrogation & Honest Defense Matrix

Below are the 8 sharpest objections a skeptical NeurIPS/ICML reviewer or grant panel will raise—and the exact empirical/theoretical evidence (plus honest boundaries) that answers each one.

| # | Hostile Reviewer Objection | Honest Defense (Backed by Exact Evidence & Ablations) |
| :-: | :--- | :--- |
| **R1** | *"Your `2.99 -> 0.23` NLL win on `Qwen2.5-3B` looks suspicious—isn't that just trivial Platt scaling fixing a badly calibrated zero-shot prompt?"* | **Explicitly isolated via `Global-Recal-Only` ablation (`scrutiny_2_rag_icl_results.json`, Fig. 1A).** Global recalibration indeed captures the prior/temperature drop (`2.9904 -> 0.2460` NLL), **but is strictly monotone in $m_0(x)$ and cannot improve AUROC** (`0.7046` P2 / `0.7379` Holdout Target). `Decoupled U-RMA` breaks that monotone ceiling by **`+7.45 pp` P2 AUROC (`0.7791`)** and **`+7.19 pp` Holdout Target AUROC (`0.8098`)**—proving genuine nonparametric semantic repair, not Platt scaling. |
| **R2** | *"Isn't your 'free anti-forgetting' on external embedders just a plasticity confound—i.e., higher retention simply because the external embedder adapted less?"* | **Audited via matched-plasticity `lam_scale ∈ [0.25..6.0]` Pareto sweeps + direct top-64 kernel bleed `W_cross/W_self` (Fig. 2).** On **cross-style shifts (`FinTwit -> Auditor`)**, the mechanism is real: `MiniLM-22M` cuts bleed **`10.9x`** (`6.6%` vs. `71.9%`) and strictly Pareto-dominates `Internal FinBERT cls` at matched plasticity (`0.5174 / 89.37%` vs. `0.5231 / 87.20%`). On **same-style shifts (`CivilComments`)**, our audit **caught and falsified the confound (Negative Result N7)**: `BGE-33M` has `W_std/W_tgt = 1.00` and sits on the same curve as `Internal`. We report both halves openly and show `Hybrid [Internal + BGE]` strictly lifts the entire same-style Pareto frontier (`0.8114 / 0.9093`). |
| **R3** | *"Why wouldn't a practitioner just use recency-weighted `RAG-ICL` with the same `BGE-33M` retriever?"* | **Tested head-to-head with the exact same `BGE-33M` retriever (`scrutiny_2_rag_icl_results.py`, Fig. 1).** Both Cosine and Recency (`hl=400`) `RAG-ICL` (`k=5`) **degrade AUROC below 0-shot** on CivilComments (`0.681–0.692` vs. `0.738`), blow up NLL `6x` (`1.43–1.55` vs. `0.23`), cost **`4.4x–4.6x` prompt tokens** and **`3.4x–4.2x` latency**, and crumble to `0.667` AUROC under `15%` label noise (vs. `Decoupled U-RMA` **`0.786`**). Even on `FinTwit`, `RAG-ICL` drops accuracy `-11.6 pp` (`65.6%` vs. `79.5%`). When prompt budget *is* available, `Hybrid RAG + U-RMA` rescues `RAG-ICL` to `0.7598` F1—making U-RMA strictly complementary. |
| **R4** | *"Isn't this just `kNN-LM` or `Tip-Adapter` with a different name?"* | **Three concrete mechanistic and empirical separations:** (1) `kNN-LM`/`Tip-Adapter` require **target internal hidden states**; `Decoupled U-RMA` operates on **zero-access black-box logits + an independent `22M–33M` CPU embedder**. (2) `kNN-LM`/`Tip-Adapter` linearly interpolate probability distributions, failing when base logits are confidently wrong (`|m_0| >= 4`); U-RMA solves **Pseudo-Huber local IRLS in residual logit space**, delivering **`3.1x–3.5x`** accuracy on `CLIP S20` (`21.99%` vs. `Tip-Adapter 6.28%` / `kNN-LM 7.07%`) and **`+4.25 pp`** over best-of-24 `kNN-LM` on `Qwen2.5-1.5B`. (3) U-RMA adds SafeBayes delayed-feedback safety (Lean 4 $\le \ln 2$ budget) and `6–86 ms` bit-exact `evict()`. |
| **R5** | *"You only tested `Qwen2.5-3B` for black-box `RAG-ICL`. Won't a `70B` or frontier API model handle `RAG-ICL` much better?"* | **Valid critique—and Pre-Submission Gate #1 (Section 5).** We explicitly do **not** claim `RAG-ICL` loses on `70B+` models before running it. However, three structural properties are scale-invariant: (a) `RAG-ICL` still pays `4x–5x` prompt-token cost and KV-prefill latency on every query (which is *more* expensive at `70B`/API pricing, not less); (b) few-shot prompt examples remain vulnerable to noisy labels and cannot provide bit-exact `evict()` or Lean-verified excess-loss safety; and (c) `22M–3B` is *itself* the dominant 2026 serving tier for production routers, guardrails, and verifiers. |
| **R6** | *"Where does a frozen residual memory hit a hard wall? Are you claiming it replaces LoRA?"* | **Explicitly no—documented in Negative Result N2 & Fig. 4B.** When severe pixel corruptions (`CLIP CIFAR-100-C`, `-12.1 pp`) or fine-grained token-attention shifts (`ToxicBERT`, `-3.5 pp`) destroy discriminative information *upstream* of $\phi(x)$, white-box `Online LoRA + Replay` wins cleanly. U-RMA is the **fast, zero-forgetting, black-box / multi-tenant / revocable loop**; where white-box access exists and representation damage persists, U-RMA's unanchored `escape` expert provides a clean trigger for slow offline LoRA consolidation. |
| **R7** | *"Couldn't a simple online Ridge-Logistic residual head (`m_0 + w^T \phi + b`) on the same frozen features match or beat your local IRLS?"* | **Tested and falsified (`Spike B2`, Negative Result N1, Fig. 4A).** Exact-convex recency-weighted Ridge-Logistic (`ExactLinRes`, L-BFGS) lost **`5/5`** across `CLIP Office-Home`, `CLIP S20`, `CLIP C100-C`, `ToxicBERT internal`, and `ToxicBERT BGE-33M`, with SafeBayes routing `70%–96%` posterior mass back to 2-Scale U-RMA. Mechanistically, quadratic L2 penalties trigger the *Ridge-Anchor Trap* against confident base logits (Proposition 2). |
| **R8** | *"How does memory lookup scale to large streams or 1,000 enterprise tenants?"* | Measured `Decoupled U-RMA` CPU overhead is **`0.255 ms/query`** at `n=1,024` (less than `2%` of a `15 ms` 3B forward pass), and each tenant's episodic memory is `~5 MB` of float32 vectors (`384d x 2,048`)—meaning `1,000` isolated tenants fit in `~5 GB` of cheap host RAM with zero GPU VRAM overhead and zero cross-tenant bleed. For single-tenant buffers $W \ge 10^5$, exact top-$K$ cosine retrieval drops cleanly onto `HNSW`/`FAISS` (`< 0.5 ms`). |

---

## 5. Pre-Submission Experimental Checklist (Required Before Camera-Ready / Submission)

To ensure the full manuscript is airtight under top-tier peer review, four targeted validations remain before submission:

1. **Frontier-Scale Black-Box Replication (`>= 7B–70B` / Closed API Logprobs):** Replicate Gauntlet 2 (`Frozen` vs. `Global-Recal-Only` vs. `RAG-ICL` vs. `Decoupled U-RMA` vs. `Hybrid`) on a `>= 7B–70B` instruction model or frontier API exposing top-$k$ logprobs, specifically on an **implicit enterprise risk / compliance workflow** (`APEX`-style implicit constraints) with delayed expert feedback.
2. **Multi-Seed Statistical Significance (`>= 3–5` Stream Orderings):** Report mean $\pm$ std and paired bootstrap CIs across randomized stream permutations for Gauntlets 1 & 2 (all current runs are deterministic single-seed chronological streams).
3. **Multi-Tenant Partitioned Isolation Stress Test (`K = 5–10` Same-Style Policies):** Quantify exact `0.0 pp` cross-tenant leakage under interleaved multi-policy traffic and `< 1e-10` bit-exact `evict()` recovery under targeted single-tenant poisoning.
4. **Formal Proof Appendix for Propositions 1 & 2:** Complete non-asymptotic concentration bounds for $W_{\text{cross}}/W_{\text{self}}$ under sub-Gaussian embedding projections and the exact $N_{\text{eff}} / (\lambda \delta)$ sign-flip threshold separating Pseudo-Huber from L2 Ridge-Anchor heads.

---

## 6. Reproducibility & Verification Index

Every number and figure in this proposal traces directly to committed code, raw JSON outputs, and mechanized proofs in this repository:

| Artifact | Path | Description |
| :--- | :--- | :--- |
| **Gauntlet 1A Raw Data** | [`benchmarks/foundation/scrutiny/results/scrutiny_1a_fintwit_results.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_1a_fintwit_results.json) | `FinBERT -> FinTwit/Auditor` kernel bleed & matched-plasticity Pareto sweep (`lam_scale ∈ [0.25..6.0]`) |
| **Gauntlet 1B Raw Data** | [`benchmarks/foundation/scrutiny/results/scrutiny_1b_civil_results.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_1b_civil_results.json) | `ToxicBERT CivilComments` same-style Pareto audit (Honest Catch N7 + Hybrid dominance) |
| **Gauntlet 2 Raw Data** | [`benchmarks/foundation/scrutiny/results/scrutiny_2_rag_icl_results.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_2_rag_icl_results.json) | Pure black-box `Qwen2.5-3B-Instruct` showdown (`RAG-ICL`, `Global-Recal-Only`, `Decoupled U-RMA`, `15%` noise) |
| **Spike B2 Raw Data** | [`benchmarks/foundation/scrutiny/results/spike_b2_results.json`](../../../benchmarks/foundation/scrutiny/results/spike_b2_results.json) | Exact-convex Ridge-Logistic falsification (`5/5` losses across CLIP & ToxicBERT) |
| **Scrutiny Scripts** | [`benchmarks/foundation/scrutiny/`](../../../benchmarks/foundation/scrutiny/) | Standalone reproducible runners (`scrutiny_gauntlet_1_antiforgetting.py`, `scrutiny_gauntlet_2_rag_icl_vs_urma.py`, `spike_b2_clean.py`) |
| **Figure Generator** | [`benchmarks/foundation/scrutiny/generate_figures.py`](../../../benchmarks/foundation/scrutiny/generate_figures.py) | Deterministic 300-DPI generator for Figures 1–4 (`docs/figures/fig1..fig4.png`) |
| **Separated Results & Roadmap** | [`docs/archive/v05-triage/v05-positive-results.md`](v05-positive-results.md), [`docs/archive/v05-triage/v05-negative-results.md`](v05-negative-results.md), [`docs/archive/v05-triage/v05-next-steps.md`](v05-next-steps.md) | Clean separation of verified wins, falsifications/boundaries (N1–N7), and next research bets |
| **Mechanized Lean 4 Theory** | [`theory/RMA/DelayedBudget.lean`](../../../theory/RMA/DelayedBudget.lean) | Machine-checked proof of the $\le \ln 2$ cumulative excess log-loss bound under arbitrary delays |
| **Unit & Unlearning Suite** | [`tests/test_universal_adapter.py`](../../../tests/test_universal_adapter.py) | `43/43` tests green including `< 1e-10` bit-exact `evict()` across binary, multiclass, and regression |
