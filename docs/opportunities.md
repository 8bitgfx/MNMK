# Research Opportunities, ROI Triage, and Preregistered Kill-Test Plan

**Status:** Active Strategic Roadmap (Post-Audit Synthesis)  
**Scope:** Identifies which directions in `residual-memory-adapter` have genuine scientific or publication ROI, which directions should be retired, and the exact 2-week kill-test required before committing to a major paper.

---

## 1. Honest Triage: What Failed vs. What Survives Scrutiny

An independent technical audit of `main` and PRs #20–#22 established that several original theses in this repository **do not hold up** and should not be pushed toward submission:

- **Retired — GBDT classification "residual memory" headline:** On the 8 classification development streams, removing all 7 residual experts (including the tree-leaf kernel) moves mean LogLoss by only `+1.5%` (`0.3283 -> 0.3332`). Roughly `70%` of the headline improvement over bare frozen LightGBM is 2-parameter online Platt recalibration, and plain sliding-window kNN recovers `79%–108%` of the remaining gain on Covertype and Insects.
- **Retired — "Universal 7/7 dominance" across all modalities:** Contradicted by the repository's own tables (e.g., `OnlineLin_lr3e-2` and `kNN-LM` beat 2-scale U-RMA on CLIP Office-Home; `Anchored-SW TabPFN` beats U-RMA on 5/8 TFM streams; `Online LoRA + Replay` wins CLIP CIFAR-100-C pixel corruptions by `+12.1 pp`).
- **Retired — Post-hoc "Decision-Axis Collapse Law" framing:** Rests on 7 table rows from 4 models with overlapping statistics and zero out-of-sample preregistered validation. Calling it a "law" is unsustainable.
- **Retired — TabPFN-specific residual memory paper:** Crowded by Wang et al. (*"The Anatomy and Boundary of Adaptation under Temporal Tabular Shift"*, arXiv:2609.12136, Sept 2026) and recent context-refresh studies (arXiv:2610.05352), on a stronger industrial benchmark (TabReD).
- **Retired — PR #20/#22 decision-model draft as currently written:** Missing runner code for its flagship Laya benchmark, relies on synthetic 85% flips and logistic-regression proxies, and omits that `NoEarlyStop` (`44.68%`) beats every adaptive early-stopping policy.

**What genuinely survives scrutiny — and points to real opportunities:**
1. **Frozen-backbone neural adaptation vs. Online LoRA** under realistic operational constraints (no oracle LR sweeps, source retention, VRAM/multi-tenant serving, delayed feedback, exact unlearning).
2. **Neural Collapse / layer-depth trade-offs** as a *falsifiable scientific hypothesis* (not a post-hoc law) governing when frozen-feature adapters succeed or fail relative to backbone fine-tuning.
3. **Agentic "System 1.5" decision models (routers, verifiers, guardrails)** as an operationally compelling, less-crowded systems setting — *if* rebuilt from scratch on real benchmarks where adaptation beats trivial policies.
4. **Frozen tabular regression residuals (+1% to +16%, median ~5% RMSE over recalibration)** and a **diagnostic empirical paper** quantifying how much of frozen tabular drift adaptation is simple online recalibration.

---

## 2. Ranked Research Opportunities

### Opportunity 1 (Highest Ceiling — Main-Track Paper Candidate): Zero-Backprop Frozen-Representation Adaptation vs. Online LoRA

#### Why This Problem Matters
In production LLM, VLM, and encoder deployments (quantized 4-bit/8-bit weights, vLLM/TensorRT-LLM serving, hosted APIs, multi-tenant inference), **Online LoRA / continual fine-tuning faces real structural barriers**:
- **Optimization stability cliffs without oracle LR tuning:** In a live non-stationary stream, practitioners do not get an oracle 5-LR sweep over future data. In the repository's own CLIP logs (`benchmarks/foundation/vlm/README.md`), moving `OnlineLoRA` just 3× above `lr=1e-3` (`lr=3e-3`) collapses accuracy to `58.03%` (Office-Home), `1.44%` (CIFAR-100-C), and `3.03%` (S20).
- **Source-domain forgetting even with replay:** On `FinBERT -> FinTwit`, reaching ~80% shifted accuracy costs `Online LoRA` `-10.9` to `-11.3 pp` on native formal news (`0.8927 -> 0.7833`), and `ER-LoRA` with a 512-sample replay buffer still loses `-9.3 pp`.
- **Serving & governance cost:** Backpropagation requires `2x–3x` GPU VRAM (`7.0 GB` vs. `3.1 GB` on Qwen2.5-1.5B), breaks shared multi-tenant batching, and cannot cleanly unlearn poisoned/revoked batches (gradient-ascent unlearning collapsed to `2.0%` after 1,000 poisoned rows in the CLIP stress test).

#### The Clean Scientific Boundary Hypothesis
Rather than claiming universal dominance, frame a sharp, falsifiable dichotomy:
- **Representation / perceptual shift** (where mutual information $I(\phi(X); Y)$ drops upstream, e.g., severe pixel corruptions on CIFAR-100-C or attention-level shifts): **backbone mutation (Online LoRA / TTT) is strictly necessary.**
- **Decision-boundary / concept / calibration / slice shift** (where $\phi(X)$ preserves separability and only $P_t(Y \mid \phi(X))$ shifts): **frozen-representation convex/residual adaptation can match or Pareto-dominate realistic (causally tuned) Online LoRA** with zero backprop, bounded forgetting, multi-tenant isolation, and exact window-level unlearning.

#### Two Lethal Threats That Must Be Tested Honestly First
Before investing months in this paper, two serious failure modes must be confronted head-on:
1. **The Anchored-Ridge Simplification Threat:** Once a frozen-anchored, recency-weighted Ridge-Logistic/Softmax residual (`m_0(x) + W phi(x)`) is given the *exact same* pre-pooler features $\phi(x)$ as RMA — which is strictly convex, LR-free, zero-backprop, fast (`~20 ms/batch`), and exact-unlearnable on a window via refitting — it may capture **95–100%** of 11-expert RMA's gains on real neural streams. Note that even on CLIP CIFAR-100 S20 (`benchmarks/foundation/vlm/README.md`), 1-step IRLS (`58.94%`) beat 5-step Pseudo-Huber IRLS (`58.66%`) overall and trailed by only `1.57 pp` on Shifted-20 test (`17.54%` vs `19.11%`).
   - *Strategic takeaway:* **Do not defend dead complexity.** If a simple frozen-anchored convex ridge residual (or a minimal 3–4 expert variant) beats or ties the full 11-expert bank, **make simplicity the centerpiece** (e.g., an *"Embarrassingly Simple Frozen Residual vs. Online LoRA"* / boundaries paper).
2. **The Real vs. Synthetic Localized Shift Threat:** Almost every win of localized residual memory over linear heads in the repository so far (`$` cashtag flip on FinBERT, CIFAR-100 S20 swap, OpenSWE 85% cluster flip) is **synthetic**. We do not yet have verified proof that localized nonparametric residual memory beats a fair frozen-anchored Ridge linear residual + TDA (CVPR 2024) on *real, non-synthetic* shifts.

---

### Opportunity 2 (Mechanistic & Theory-Backed Angle): Neural Collapse, Layer-Depth Selection, and Shift Diagnosis

#### The Reframed Hypothesis (Demoting the "Law")
Drop the claim of a "Decision-Axis Collapse Law." Instead, investigate a well-grounded, falsifiable mechanistic question connecting **Neural Collapse** (Papyan, Han, & Donoho, PNAS 2020) to **frozen-backbone continual adaptation**:
- Supervised classification bottlenecks (`pooler` / final layers) compress intra-class variation onto the subspace spanned by the original classifier weights, leaving little orthogonal variance to repair localized or non-monotone shifts.
- Earlier/pre-bottleneck layers preserve higher effective rank and orthogonal variance at the cost of lower zero-shot linear separability, creating a **layer-depth trade-off** for frozen-representation adapters.
- **High-leverage extension (Fast-Loop / Slow-Loop Handoff):** Can comparing frozen-adapter residual error across intermediate vs. final layers (or monitoring residual error saturation) *diagnose online* whether an incoming shift is a boundary shift (fixable zero-backprop) vs. a representation shift (triggering offline LoRA / retraining)?

#### What Makes This Publishable
- **Preregistration:** Compute geometric invariants (`PR(phi_l)`, `R^2(m0 -> phi_l)`, anisotropy) on **new, unseen backbones** (e.g., `DeBERTa-v3`, `Llama-3.2-3B`, `SigLIP`, `DINOv2`) and **register the predicted optimal tap layer before running adaptation**.
- Compare across all frozen adapters (Anchored Ridge, kNN-LM, TDA, Minimal RMA) so the geometric finding is paradigm-general rather than specific to one heuristic.

---

### Opportunity 3 (Systems / Agentic Track — High Potential, Zero Current Proof): "System 1.5" Adaptation for Frozen Routers, Verifiers, and Guardrails

#### Why This Niche Is Structurally Attractive
Generic image/text benchmarks are heavily crowded by TTA, TDA, kNN-LM, and PEFT papers. By contrast, **fast frozen System-1 decision models inside agentic stacks** (LLM routers, coding-agent patch verifiers, safety guardrails, triage classifiers) operate under four simultaneous constraints where Online LoRA is genuinely awkward:
1. **Multi-tenant / multi-repo isolation** on a single shared frozen checkpoint (cannot fine-tune a 400M–7B model separately per customer or repo).
2. **Delayed verification** (CI / Docker test suites settle minutes later; human moderation settles hours later).
3. **Selective bandit censoring** (escalating to System 2 censors the cheap arm's outcome; early-stopping censors later steps).
4. **Hard worst-case loss governance** (`BinaryLossBudget` / `FrozenAdaptiveMixture` anytime-valid excess log-loss ceiling).

#### Hard Prerequisites Before Pursuing
PR #20/#22 cannot be salvaged by editing prose; this track must be **rebuilt from zero**:
- Fully reproducible, committed runner scripts and executed notebooks for every table.
- Real benchmarks (e.g., chronological `arena-human-preference-140k`, real multi-arm `RouterBench`, real verifier streams) where an adaptive policy **strictly beats trivial baselines** (`NoEarlyStop`, always-escalate, constant base rate) on real net decision utility.
- Solve pessimistic-router bandit starvation cleanly (e.g., pairing `theory/RMA/Acquisition.lean` gain pricing with `BinaryLossBudget` audit-budgeted exploration) rather than relying on synthetic cluster flips.

---

### Opportunity 4 (Honest, Low-Risk Salvage Track — TMLR / DMLR / Workshop): "How Much of Drift Adaptation for a Frozen Tabular Model Is Online Recalibration?"

#### The Core Contribution
Turn Step 1's most concrete empirical finding into a clean, practitioner-valuable diagnostic paper:
- Across standard tabular streaming benchmarks, a **2-parameter online recalibrator** (online Platt / affine scaling; Gupta & Ramdas, ICML 2023) recovers ~70% (`51%–95%`) of the gain usually credited to complex drift adaptation.
- On classic UCI classification streams, base-model-free recency kNN (SAM-kNN) recovers most of the rest, and `covertype` drift is largely a file-ordering artifact.
- On **regression**, localized residual correction delivers a real `1%–16%` (median `~5%`) RMSE improvement over recalibration — which must be tested fairly against lagged-feature forecasting models and on **TabReD** (industrial timestamps).
- **Include the negative results as first-class findings:** fraud queues (where naive lag tempering blew up 17×), sensor networks (where same-information ridge won), market direction (where a training-period constant won 8/8), and early-label acquisition (where buying labels cost more than errors avoided).

---

### Opportunity 5 (Software Artifact): Lean, Honest Library Wrapper

Regardless of which paper track succeeds, the Python package itself is already clean, well-tested, deterministic, and usable for LightGBM / CatBoost / XGBoost / generic `(phi, m0)` wrappers. Worthwhile engineering cleanups:
- Simplify default expert banks (3–4 justified experts instead of 10–12) once ablations confirm what survives on held-out data.
- Fix or remove the unstable lag-tempering variance heuristic (which caused the 17× fraud regression).
- Align `online.py` eviction semantics clearly (or add optional causal prefix replay / document its exact scope).
- Expose a clean standalone **Frozen-Anchored Ridge Residual** mode alongside the mixed adapter.

---

## 3. Dispassionate ROI Matrix

| Path | Target Venue | Est. Acceptance Odds | Effort | Scientific / Strategic ROI |
| :--- | :--- | :---: | :---: | :--- |
| **Do Not Pursue:** Polish current GBDT or "Universal 4-Paradigm RMA" drafts | NeurIPS / ICML / KDD | `< 5%` | High | **Negative ROI.** Sunk-cost trap; contradictions are immediately visible to reviewers. |
| **Opportunity 4:** Tabular Recalibration & Negative-Results Diagnostic Paper (on TabReD + real timestamps) | TMLR / DMLR / Workshop | `65%–75%` | Low–Med (2–3 wks) | **Positive, modest ROI.** Honest, useful, low risk; not a headline flagship paper. |
| **Opportunity 1 + 2:** Frozen-Representation Convex/Residual Adaptation vs. Online LoRA + Preregistered Layer-Depth Analysis | NeurIPS / ICML / ICLR / MLSys | `35%–50%` *(if Kill-Test passes)* | Med–High (4–8 wks + GPU) | **Highest ROI — best shot at a major paper.** Succeeds only if we let the *simplest* winning method win and run fair, multi-seed, non-synthetic benchmarks. |
| **Opportunity 3:** System 1.5 Decision Models (Bandit + Delay + Multi-Tenant Routers/Verifiers) | MLSys / COLM | `30%–45%` *(after full rebuild)* | High (6–10 wks) | **High upside, currently unverified.** High risk until a real task beats trivial baselines reproducibly. |
| **Opportunity 5:** Pared-down Software Note / Package | JMLR MLOSS / JOSS | `70%+` | Low (1–2 wks) | **Solid secondary output** once claims match code exactly. |

---

## 4. The 2-Week Preregistered Go/No-Go Kill-Test Protocol

**Rule:** Do **not** draft a new paper until these three focused experiments run with committed scripts, complete logs, 3+ seeds, and block-bootstrap confidence intervals.

### Kill-Test 1 — Anchored-Ridge & TDA vs. Causal & Oracle Online LoRA (Days 1–5)
- **Datasets (all real, non-synthetic shifts):**
  1. `FinBERT -> FinTwit` (natural domain shift) + `Auditor` source retention
  2. `ToxicBERT -> CivilComments` (real moderation policy switch) + standard-policy retention
  3. `Qwen2.5-1.5B` or `Llama-3.2-3B` on a chronological shift (e.g., `FinTwit` + `arena-human-preference-140k` or WildTime/TemporalWiki)
  4. `CLIP ViT-B-32` on `Office-Home` + a second real vision shift (`DomainNet` / `FMoW` or `CLEAR`)
- **Strict fairness constraints:**
  - All frozen-feature methods receive **identical pre-pooler $\phi(x)$** (no `pooler` vs `cls` handicap).
  - Run `Online LoRA` and `ER-LoRA` under **both**: (a) full untruncated oracle LR sweep (upper bound, extending past where loss is still falling), and (b) **realistic causal online LR selection** (no hindsight peeking).
  - Include **all missing strong frozen baselines**: `Online Platt/Temp`, **`Frozen-Anchored Recency Ridge-Softmax` (standalone)**, `kNN-LM`, **`TDA` (CVPR 2024)**, and **`Minimal 3-Scale` (4 experts: Frozen, Global, Anchored Ridge, 1 Local Residual)**.
  - Measure: target NLL & Acc/AUROC, source retention, peak VRAM, wall-clock ms/batch, delayed feedback (`D = 0, 5, 20` with LoRA at its *best* LR, not a crippled LR), and post-poisoning unlearning.
- **Decision Gates:**
  - **GO (Method + Analysis Paper):** `Minimal 3-Scale` beats standalone `Anchored Ridge` by a statistically significant margin on real shifts *and* Pareto-dominates realistic `Online LoRA` on retention/stability/VRAM/unlearning.
  - **PIVOT TO SIMPLICITY (High-Impact Analysis / Simple-Baseline Paper):** Standalone `Frozen-Anchored Ridge` ties or beats `Minimal 3-Scale` *and* matches/Pareto-dominates realistic `Online LoRA` across concept-shift benchmarks. Retire the 11-expert RMA framing and publish the cleaner, stronger result.
  - **KILL Opportunity 1:** Causally tuned `Online LoRA / ER-LoRA` (with simple regularization/replay) cleanly beats all frozen-feature methods on accuracy, retention, and stability without collapsing. Fall back to Opportunity 4 (Tabular Recalibration paper) or Opportunity 5 (software note).

### Kill-Test 2 — Preregistered Layer-Depth & Shift-Type Diagnostic (Days 6–8)
- Select 3 **new** pretrained backbones not previously inspected (`DeBERTa-v3`, `Llama-3.2-3B`, `SigLIP` or `DINOv2`).
- Compute geometric statistics (`PR(phi_l)`, `R^2(m0 -> phi_l)`, pairwise cosine spread) across layers $l \in \{L/2, \dots, L-1, \text{pooler}\}$ on unlabeled/source data and **commit the predicted best layer ranking before running any adaptation script**.
- Evaluate adaptation gain by layer across all frozen baselines and test whether layer-wise residual error predicts when backbone LoRA beats frozen adaptation.
- **Decision Gate:** Only include the representation-geometry analysis as a main contribution if the preregistered ranking correlates positively with actual adaptation gains across unseen backbones (Spearman $\rho > 0.6$, reported honestly either way).

### Kill-Test 3 — Exact Unlearning Scaling & Stateless Alternative Audit (Days 9–10)
- Benchmark `RepresentationAdapter.evict(exact_interleaved=True)` at `W = 5,000` when poisoned rows sit at **batch 1** (worst-case $O(B_{\text{post}} \cdot W)$ prefix replay) across binary, multiclass ($C=65$), and 3-scale modes.
- Compare latency and exactness directly against **stateless convex window refit** (Anchored Ridge alone, which has zero meta-weight history contamination and true $O(W)$ exact eviction).
- **Decision Gate:** Report true worst-case complexity and wall-clock latency; never claim "$O(W)$ bit-exact interleaved unlearning" for a prefix-replaying stateful mixer.
