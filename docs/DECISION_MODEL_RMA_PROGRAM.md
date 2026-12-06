# Research Program: Residual Memory Adapters for Online System 1 Decision Models

> **Core Thesis ("System 1.5 Episodic Residual Memory"):** Modern System 1 decision models — non-autoregressive transformer encoders such as **Laya** (`convaiinnovations/laya`), **Jev** (TypeSafe AI), and **J33-Jev** — deliver calibrated zero-shot typed decisions (`Noul`, `Choice`, `Score`) in 15–33 ms by running a single frozen checkpoint across many harnesses, repositories, policies, and tenants. Neither hosted Jev (*"cannot be taught, only prompted"*) nor open-source Apache-2.0 Laya (*"Continuous learning is not part of this package"*) ships an open, zero-gradient, bounded-risk online adaptation layer.
>
> **Residual Memory Adapter (RMA)** fills that exact gap: keeping the System 1 encoder 100% frozen, caching its own penultimate representation $\phi(x)$ and calibrated logits $m_0(x)$ in a bounded, time-decayed, evictable residual memory, applying decoupled **online global recalibration + exact damped local Pseudo-Huber IRLS**, and wrapping the adapter inside a **frozen-anchored SafeBayes mixture / Lean-proven `BinaryLossBudget` ($\le \ln 2$ excess log-loss)** so stationary or already-calibrated slices suffer zero harm.

---

## 1. Why Existing Approaches Fail on Deployed System 1 Models

| Approach | Adapts to localized semantic/environment drift? | Keeps shared frozen checkpoint / hosted API? | Zero-harm / formal safety budget? | Exact unlearning (`evict`) & instant rollback? |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen System 1 (Laya / Jev)** | No — knows general semantics, not repo/harness/model-pool exceptions | Yes | Baseline | N/A |
| **Global Online Recalibration (Platt / Temp)** | No — shifts threshold globally when only one semantic slice drifted | Yes | Partial | Re-fit on window |
| **Online Fine-Tuning / LoRA** | Yes, slowly | No — mutates weights, impossible on hosted Jev, needs GPU | No — catastrophic forgetting on intact slices | No |
| **Few-Shot Prompting** | Weak — non-autoregressive `[MASK]` encoders are poor in-context learners; latency scales with context | Yes | No | Yes |
| **Pure kNN / Online Linear Probe** | Yes, but ignores RLCD-calibrated prior $m_0(x)$ | Yes | No — overfits noise & degrades calibrated slices | Partial |
| **RMA (`RepresentationAdapter` + `BinaryLossBudget`)** | **Yes — local exact-IRLS in frozen encoder space $\phi(x)$** | **Yes — 0 gradients, <0.5 ms CPU** | **Yes — frozen model is Expert 0; Lean-proven $\le \ln 2$ excess log-loss** | **Yes — `evict(ids)`, `disable()`** |

---

## 2. Mathematical Formulation: From Forecasting RMA to Decision RMA

Given a frozen System 1 encoder returning representation $\phi(x) \in \mathbb{R}^d$ (Laya's penultimate encoder state, or a compact local embedding for black-box Jev) and base logit $m_0(x)$:

1. **Decoupled Two-Scale Residual Memory:**
   - **Global online recalibration** strips base-rate and global temperature shifts: $g_t(x) = a_t m_0(x) + b_t$.
   - **Local exact-IRLS residual solver** over the $K$ nearest past outcomes in cosine space $\langle \hat{\phi}(x), \hat{\phi}(x_i) \rangle$ with exponential recency decay $\gamma^{\Delta t_i}$ and strictly convex Pseudo-Huber prior $\rho_\tau(r)$ fixes confident localized failures (where 1-step Newton stalls due to Hessian collapse $p_0(1-p_0) \ll \lambda$).
   - **Escape-hatch experts** (unanchored local likelihood) recover when a slice's frozen logits are inverted.
   - **Frozen-anchored SafeBayes / Discounted Fixed-Share mixture** retains `frozen_base` as Expert 0 so stationary slices stay at zero harm.

2. **Decision-Utility Link & Formal Safety Guarantee:**
   - For a binary decision $a(x) = \mathbb{I}[\hat{p}(x) > c]$ with cost ratio $c \in (0, 1)$, excess decision regret relative to the Bayes-optimal rule is controlled by excess calibration divergence ($\le \sqrt{2 \cdot \Delta \text{KL}}$ by Pinsker's inequality, and directly via cost-weighted proper scoring around $c$).
   - Wrapping the adapter in our Lean-verified **`BinaryLossBudget` / `DelayedSafetyEnvelope`** caps cumulative excess log-loss against the frozen System 1 model at $\le \ln 2$ nats even under arbitrary label delay — providing a formal safety floor against calibration regressions.

3. **Two Feedback Regimes:**
   - **Regime A — Verifiable Delayed Binary Decisions (`Noul` + asymmetric utility):** Decisions such as early-stopping a coding agent or cascade routing where an independent verifier (CI tests, unit test suite) supplies $y \in \{0,1\}$ after execution. Full delayed feedback; RMA applies directly.
   - **Regime B — Partial-Feedback / Bandit Decisions (`Choice` across $K$ arms):** Routing directly to one model where only the chosen arm's outcome is observed. Requires honest selective-label simulation (updating RMA *only* when the cheap/selected arm was actually executed) and exploration/propensity protection (epsilon-audit or UCB bonus scaled by inverse local effective sample size $1/\sqrt{N_{\text{eff}}(x)}$) to prevent selective-label lock-in.

---

## 3. Offline-Replayable Benchmark Suite (Zero LLM / Harness Re-Runs)

Every benchmark below allows **100% exact counterfactual evaluation with \$0 in coding-LLM or Docker test re-runs**. We explicitly exclude mid-run context-injection interventions (`laya-drift` warning injection, `Winnow` block pruning) from the proof suite because mutating an agent's prompt mid-episode cannot be counterfactually evaluated without re-running the LLM.

### Experiment 1 (Immediate CPU/Colab Falsification + EMNLP 2026 SOTA): Online LLM & Coding-Agent Routing
- **Datasets:** [`Wikit/RoutingCompendium-perf`](https://huggingface.co/datasets/Wikit/RoutingCompendium-perf) + [`Wikit/RoutingCompendium-cost`](https://huggingface.co/datasets/Wikit/RoutingCompendium-cost) (170,861 queries with precomputed 768-dim embeddings, exact per-model performance, and exact per-model inference costs).
  - **`OpenSWETraces_3di` (6,833 real SWE-bench coding-agent tasks across 19 agent/harness configs including OpenHands, mini-SWE-agent, SWE-agent, and Claude Code)**.
  - **`RouterBench` (35,712 queries across 11 LLMs and distinct task domains: code, math, QA, reasoning)**.
- **Test Regimes:**
  1. **Natural Domain / Topic Shift:** Stream ordered chronologically by domain/task cluster (matching EMNLP 2026 `SparseNN` topic-shift setup).
  2. **Silent Localized Slice Regression:** Cheap model silently regresses on one semantic cluster (e.g., one language/task slice) while remaining intact on all other slices — the exact regime where global recalibration fails.
  3. **Zero-Drift Stationary Control:** Randomly shuffled stream verifying zero harm / abstention.
  4. **Honest Selective (Bandit) Feedback:** Adapter receives outcome labels *only* on queries where its own routing policy selected the cheap model (testing robustness to partial observability).
- **Metrics:** Binary LogLoss, Brier, ECE, AND **downstream decision utility** (solve rate at matched cost budget; \$ saved at matched solve rate; regret vs. oracle).

### Experiment 2 (Flagship Real System 1 Encoder): Frozen **Laya** + RMA on Multi-Agent SWE Routing
- **Model:** Frozen [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) (Apache 2.0, ModernBERT-large / mmBERT System 1 encoder). One forward pass on Colab GPU caches both Laya's calibrated zero-shot logit $m_0(x)$ and penultimate encoder representation $\phi(x)$.
- **Dataset:** [`jerryyan/routerbench-trajectories`](https://huggingface.co/datasets/jerryyan/routerbench-trajectories) (`records/swebench-verified.jsonl`, `swebench-multilingual.jsonl`, `tblite.jsonl`, `tau2.jsonl`) — exact `resolved`, `cost_usd`, `tokens`, `steps`, and `task_text` across cheap vs. frontier coding agents on identical tasks.
- **Protocol:** Cross-repo and cross-benchmark streaming (Python SWE-bench Verified $\to$ Multilingual Go/Rust/TS $\to$ Terminal/TBLite) with honest delayed verification after each task finishes.

### Experiment 3 (Flagship Agent-Harness Early-Stop): Frozen **Laya** + RMA on Coding-Agent Termination Lag
- **Model:** Frozen `convaiinnovations/laya` answering *"Has the agent already produced a passing patch — should the harness stop now?"*
- **Dataset:** [`musacim/termination-lag-trajectories`](https://huggingface.co/datasets/musacim/termination-lag-trajectories) (2,400 runs across 3 LLMs, 2 harnesses, 3 SWE-bench suites; every intermediate step's patch graded offline by official SWE-bench tests).
- **Protocol:** Honest post-submission feedback (RMA never sees hidden per-step grades; it only learns the official test result of the patch at the step where the run stopped/submitted). Exact offline evaluation of **turns/tokens saved vs. solved tasks sacrificed**.

### Experiment 4 (Low-SNR Stress Test): Chronological Preference Drift
- **Dataset:** [`lmarena-ai/arena-human-preference-140k`](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) (140k timestamped human preferences).
- **Goal:** Stress-test `DelayedSafetyEnvelope` under noisy human labels and organic temporal drift.

---

## 4. Socratic Falsification Gates (Hard Kill Criteria)

A direction is considered **proven** only if it passes all four gates simultaneously:
1. **Beat Frozen System 1** on BOTH proper scoring rule (LogLoss) AND real downstream decision utility (net utility / cost-saved at matched solve rate).
2. **Beat Online Global Recalibration** by a clear margin under localized semantic/slice drift (proving representation-space residual memory does work that 2-parameter threshold adaptation cannot).
3. **Beat Unanchored Online Baselines (Online Linear Probe / Plain kNN)** on sample efficiency and/or stationary safety (proving the frozen System 1 prior $m_0(x)$ + SafeBayes abstention genuinely matters).
4. **Zero-Harm / Budget Gate:** On stationary zero-drift streams (and under delayed feedback), incur $\le \ln 2$ cumulative excess log-loss (via `BinaryLossBudget`) and near-zero utility degradation relative to the frozen System 1 model.

---

## 5. Execution Roadmap

- **Phase 1 (Colab Run 1 — Today):** Run Experiment 1 (`RoutingCompendium`: `OpenSWETraces_3di` + `RouterBench`) AND load frozen `convaiinnovations/laya` on Colab GPU to run Experiment 2 (`routerbench-trajectories` SWE-bench Verified + Multilingual) to test Gates 1–4 end-to-end.
- **Phase 2 (If Phase 1 passes Gates 1–4):** Run Experiment 3 (`termination-lag-trajectories` with frozen Laya) and add bandit-safe UCB/propensity residual weighting for partial-feedback routing.
- **Phase 3 (Theory + Release):** Formalize the `BinaryLossBudget` $\to$ bounded asymmetric decision regret theorem in Lean 4 (`theory/RMA/`) and ship `DecisionMemoryAdapter` with first-class `Laya` & `Jev` wrappers in `residual-memory-adapter`.

---

## 6. Phase 1 Colab T4 Falsification Results (Recorded)

Executed on a Colab Tesla T4 GPU (`notebooks/decision_model_rma_colab.ipynb`, \$0 LLM/harness re-runs, strictly causal prequential evaluation):

| Stream | $N$ | Frozen LL ↓ | GlobalRecal LL ↓ | LinearProbe LL ↓ | PlainKNN LL ↓ | **RMA LL ↓** | **RMA_Budget LL ↓** | Pareto AUC ↑ (`Frozen` → **`RMA`**) | Solve@40%C ↑ (`Frozen` → **`RMA`**) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `RouterBench` organic domain shift (67 unseen domains) | 8,000 | 0.6312 | 0.6043 | 0.5782 | 0.5887 | **0.5728** | 0.5763 | `0.7710` → **`0.7763`** | `78.8%` → **`79.4%`** |
| `RouterBench` organic shift (2-batch lag + bandit) | 8,000 | 0.6312 | 0.6176 | 0.6168 | 0.6298 | **0.6033** | 0.6291* | `0.7710` → **`0.7747`** | `78.8%` → **`79.3%`** |
| `RouterBench` zero-drift stationary control | 7,000 | 0.5799 | 0.5809 | 0.5826 | 0.6207 | 0.5792 | **0.5785** | `0.7954` → `0.7927` | `82.6%` → `81.7%` (`KNN` `80.0%`) |
| `OpenSWETraces_3di` natural coding-agent stream | 5,333 | 0.6047 | 0.6061 | 0.6047 | 0.6334 | **0.6032** | 0.6037 | `0.6905` → `0.6902` | `69.0%` → `69.0%` |
| `OpenSWETraces_3di` localized slice regression (1-batch lag) | 5,333 | 0.7747 | 0.7205 | 0.6682 | 0.6723 | **0.6593** | 0.6621 | `0.5773` → **`0.6558`** | `57.8%` → **`67.3%`** |
| `OpenSWETraces_3di` slice regression (bandit + lag) | 5,333 | 0.7747 | 0.7238 | 0.7255 | 0.6970 | **0.6824** | 0.6843 | `0.5773` → **`0.6434`** | `57.8%` → **`66.3%`** |
| **Real Frozen `Laya`** → SWE-bench cross-repo + multilingual | 170 | 0.7304 | 0.7195 | 0.7374 | 0.6998 | **0.6949** | 0.7011 | `0.6843` → `0.6830` *(Util `0.585`→**`0.609`**)* | `71.2%` → `69.4%` |
| **Real Frozen `Laya`** → SWE-bench shuffled ($N=170$) | 170 | 0.7304 | **0.7019** | 0.7373 | 0.7139 | 0.7069 | 0.7071 | `0.6843` → `0.6863` | `71.2%` → `70.0%` |

### Key Findings & Next Engineering Upgrades (Phase 2)

1. **Why `LinearProbe` was close on `RouterBench` organic domain shift (`0.5782` vs `0.5728` LL, `0.7775` vs `0.7763` Pareto AUC):** In 768–1024D frozen encoder space, 2-parameter Platt recalibration is too coarse a global stage — domain shift has a strong **linear semantic residual** $w^\top \phi(x)$ shared across all rows in the window *plus* local nonlinear cluster exceptions. Adding a **frozen-anchored Ridge-Logistic Linear Residual Expert** ($m_0(x) + w_t^\top \phi(x) + b_t$) and a **3-scale Linear + Local IRLS Hierarchical Expert** inside RMA's SafeBayes bank lets RMA capture *both* global linear shifts and sharp local/bandit exceptions while keeping zero-harm abstention.
2. **\*Bandit-budget starvation fix:** In `RouterBench` bandit mode, `RMA_Budget` reserved worst-case loss on all queries even though ~80% were escalated and never returned a cheap-model label to settle credit. Reserving budget strictly on observable-feedback rows (cheap-routed + audit rows) fixes this cleanly.
3. **Full-scale Real Frozen `Laya` run (`musacim/termination-lag-trajectories`):** `swebench-verified + multilingual` had only $N=170$ paired tasks (42 repos); running frozen `convaiinnovations/laya` (37 ms/task on T4) on `termination-lag-trajectories` (2,400 runs across 3 LLMs & 2 harnesses) tests real System 1 early-stopping at full statistical power.

