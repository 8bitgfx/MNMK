# Negative Results, Falsifications & Hard Boundaries (`v0.5.0`–`v0.6.0-dev`)

> **Why this document stands alone:** Negative results are first-class scientific outputs. Every falsification below prevented weeks of wasted engineering, demarcated the exact boundary between frozen-model adaptation and white-box backpropagation, and sharpened our theory into falsifiable laws rather than marketing claims.

---

## Executive Summary of What Failed (or Was Killed)

| # | Hypothesis / Method Tested | Empirical Verdict | Quantitative Evidence | Root Cause & What Not to Pursue |
| :-: | :--- | :---: | :--- | :--- |
| **N1** | **Spike B2: Adding Exact-Convex Windowed Linear Residual (`m_0 + w^T \phi + b`) to beat `Online LoRA` / `Online Linear Head` on CLIP & ToxicBERT** | **KILLED (5/5 losses)** | `CLIP Office-Home`: `URMA 80.92% / 0.7047` vs `ExactLin 79.40% / 0.7574` (`3-Scale 80.64%`). `CLIP S20`: `19.63%` vs `6.28%`. `CLIP C100-C`: `31.41%` vs `29.53%`. `ToxicBERT`: `0.2676 / 0.7505` vs `0.2922 / 0.7305` (`BGE-33M`: `0.2816` vs `0.4061`). | **Ridge-Anchor Trap:** Quadratic L2 regularization on `(w, b)` pins `m_0 + w^T \phi + b` to confident old logits (`ToxicBERT HO_std` frozen at `0.9296`). Confirms `v0.5.0` U-RMA is already near the frozen-feature ceiling on these shifts. |
| **N2** | **Frozen U-RMA vs. White-Box `Online LoRA + Replay` on Pixel Corruptions & Fine-Grained Attention Shifts** | **LOST (Hard Ceiling)** | `CLIP CIFAR-100-C`: `LoRA+Replay 43.89%` vs `U-RMA 31.75%` (`-12.1 pp`). `CLIP S20`: `LoRA(1e-3) 34.03%` vs `U-RMA 21.99%`. `CLIP Office-Home`: `82.78%` vs `81.24%`. `ToxicBERT AUROC`: `LoRA 0.7859` vs `U-RMA 0.7507` (`-3.5 pp`). | **Information Loss Upstream of `\phi(x)`:** Severe pixel noise/blur and subtle identity-attack syntax destroy or entangle features *before* `\phi(x)` is produced. No frozen-feature head can recover discarded information. |
| **N3** | **Tapping Collapsed Penultimate / Pooler / Prompt-Dominated Layers (`Decision-Axis Collapse`)** | **FAILED (Local IRLS Disabled)** | `TabPFNClassifier emb` (`PR=1.87–3.78, R^2=0.583–0.798`), `FinBERT pooler` (`2.83, 0.836` -> drops to `77.4%` vs Global-Only `76.5%`), `ToxicBERT pooler` (`2.14, 0.653`), `Qwen2.5 mean_pool` (`PR=4.93, cos=0.968` -> `-3.9 pp`). | Low-rank supervised bottlenecks collapse `\phi(x)` onto `m_0(x)`, stripping orthogonal coordinates needed for local neighborhoods. Never blindly plug U-RMA into a model's `.pooler` or classifier penultimate layer. |
| **N4** | **Beating `Anchored-SW TabPFN-v2 (1k+1k)` on Mean Multi-Regime Tabular Drift** | **2ND PLACE (Latency vs. Peak Accuracy Trade-off)** | `Anchored-SW (1k+1k)`: **`-28.9%`** mean drift cut across 6 drifting streams (`us_eq_vol 0.4852`, `crypto_vol 0.4393`, `bike_share 52.68`) vs `U-RMA (RelWt-Raw/Euc)`: `-26.5%` (`0.5074`, `0.4819`, `64.73`). | Re-running TabPFN-v2 in-context attention over `1k old + 1k new` rows adapts nonlinear feature interactions across regimes, at `1.89x` GPU latency (`1,202` vs `637 ms/b`) and without instant rollback/exact unlearning. |
| **N5** | **Raw Un-Tempered U-RMA Under High-Lag Shock & Low-SNR Efficient-Market Alpha** | **OVERSHOT (Required Mitigations)** | March 2020 COVID shock under 5d lag (`us_equities_vol_panel` 2020 RMSE `0.7410` vs Frozen `0.7151`); `+1.2%–3.6%` tax on 96-row overlapping 24h crypto / efficient-market alpha before lag tempering & `DelayedSafetyEnvelope`. | 5-day delayed labels cause naive local experts to over-bet into transient volatility reversals; low-SNR daily equity direction (`AUC ~ 0.50`) causes unbudgeted adapters to chase noise. Solved only after adding MacKay lag tempering + `DelayedSafetyEnvelope` / `BinaryLossBudget`. |
| **N6** | **Pitching U-RMA as "Saving 40 GB VRAM on 70B Production Routers & Guardrails"** | **OBSOLETE FRAMING (Killed)** | 2026 production routers/guardrails/verifiers run on `22M–2B` small System 1 models (`Llama Prompt Guard 2` `22M/86M`, `TinyLettuce` `17M–68M`, `ModernBERT`, `Laya` `322M–421M`, `vLLM-SR d3-lite` `0.85B`, `Qwen3Guard-Stream 0.6B`). | Framing around 70B VRAM misunderstands modern serving reality. The real bottleneck on small decision models is **frozen ONNX/Rust/hosted APIs, multi-tenant isolation, zero-day localization, delayed bandit feedback, and exact unlearning**—not VRAM. |
| **N7** | **Claiming Decoupled External Embedders Give "Free Anti-Forgetting" on *Same-Style* Policy Shifts (Gauntlet 1B Audit)** | **FALSIFIED ON SAME-STYLE (Scoped to Cross-Style Only)** | `CivilComments` same-style (`ToxicBERT`): `cos_gap = -0.012` (`BGE-33M`), `-0.003` (`MiniLM-22M`), `W_std/W_tgt >= 1.0`. Matched-plasticity sweep: `decoupled BGE (lam=1.0)` (`0.7890 / 0.9253`) lies on the **exact same curve** as `internal (lam=2.5)` (`0.7923 / 0.9278`). | Genuine `5.6x–10.9x` kernel-bleed reduction holds on **cross-style shifts** (`FinTwit -> Auditor`), NOT on identical-style policy switches. On same-style shifts, higher `HO_std` at default `lam=1.0` was simply lower kernel mass (`1.45` vs `33.4`); true Pareto gain on same-style requires **Hybrid `[Internal + BGE]`** or explicit tenant/context scoping. |
| **N8** | **`Laya` Multi-Step SWE-Agent Early-Stop ROI (`PR #25 Gate T1.4B`, Colab T4: 1,510 runs / 4,530 ckpts)** | **KILLED / PIVOT (`< 10%` saved, `< 0.80` AUROC)** | Full-stream AUROC reached `0.7771` (`Laya+Harness+RMA`) vs `0.7682` (`Harness-Only` 10 causal sigs, **`+0.89 pp` lift only**). Strict bandit replay @ $\tau=0.65$: `2.92%` steps saved (`-0.26 pp` resolve drop); @ $\tau=0.75$: `0.56%` saved (`0.00 pp` drop). | Falsifies Direction 2 Gate 1 (`>= 0.80` AUROC & `>= 10%` safe step savings) on `termination-lag-trajectories`. Single-verdict halting is too conservative at safe thresholds; demote SWE-agent early-stopping from flagship headline and retain `Laya` as a calibration/collapse study. |
| **N9** | **Cross-PR Peer-Review Boundaries: `BinaryLossBudget` Poison Blindness, Semi-Synthetic Guardrail Scope & `Qwen2.5-3B` Gauntlet 2 Confounds** | **OPEN PEER-REVIEW CAVEATS (Must Scope & Close)** | **PR #25:** P4 `U-RMA_Budget` had identical poisoned Acc (`82.08%`) to unbudgeted `U-RMA` (`min_credit=+0.250 > 0`); P2/P3 use template wrappers (`N7` cross-style scope); missing 2-scale ablation (`N1`). **PR #24:** `Qwen2.5-3B` `RAG-ICL` degraded 0-shot (`0.694` vs `0.714`), lacks `RAG-ICL + Global-Recal` ablation, `n=320` holdout has `~16` positives, and RTX 3090 scripts/JSON are not yet committed in `benchmarks/`. | `BinaryLossBudget` bounds excess loss against *observed* labels $y_{\text{obs}}$, not undetected label flips (**`evict()`** is the poison defense). Before camera-ready claims: add calibrated `RAG-ICL + Global-Recal` on `>= 7B`/API, organic non-template jailbreaks, 2-scale guardrail ablation, multi-seed CIs, and archived RTX 3090 logs. |

---

![Figure 4: Honest Falsifications and Hard Boundaries](figures/fig4_honest_boundaries_and_falsifications.png)

*(Raw JSON data & scripts: [`benchmarks/foundation/scrutiny/results/spike_b2_results.json`](../../../benchmarks/foundation/scrutiny/results/spike_b2_results.json), [`benchmarks/foundation/scrutiny/results/scrutiny_1b_civil_results.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_1b_civil_results.json), and [`docs/archive/v05-triage/v05-paper-proposal.md`](v05-paper-proposal.md). See also [Figure 2B](figures/fig2_pareto_antiforgetting_audit.png) for the matched-plasticity N7 Pareto audit.)*

## N1. Deep Dive: Falsification of Exact-Convex Linear Residual Experts on Vision & Toxicity Shifts (RTX 3090 Spike B2)

### Hypothesis Tested
Following PR #20/#22's strong win of 3-Scale Linear+Local stacking (`m_0 + w^\top \phi + b` beneath local IRLS) on `RouterBench` (`67`-domain semantic routing shift) and synthetic hybrid rotations (`docs/UNIFIED_RMA_PROGRAM.md`, Opportunity O3), we tested whether adding an exact-convex recency-weighted Ridge-Logistic linear residual expert (`ExactLinRes`, L-BFGS solved to convergence) could:
1. Beat `Online Linear Head` on `CLIP ViT-B-32` Office-Home (`< 0.683` NLL, `> 81.4%` Acc), and
2. Close white-box `Online LoRA`'s remaining edge on `CLIP CIFAR-100-C/S20`, `ToxicBERT CivilComments`, and `FinBERT FinTwit`.

### Complete Empirical Results (RTX 3090, `spike_b2_results.json` & `task-1311.log`)

#### Table N1-A: `CLIP ViT-B-32` (Office-Home `C=65`, CIFAR-100 S20, CIFAR-100-C)

| Benchmark | `U-RMA` (`v0.5.0` 2-Scale) | Standalone `ExactLinRes` (best cfg) | `3-Scale Clean` (`U-RMA + ExactLinRes`) | SafeBayes Final Weight on `U-RMA` |
| :--- | :---: | :---: | :---: | :---: |
| **Office-Home** (`C=65`, shifted domains) | **80.92% / 0.7047 NLL** | 79.40% / 0.7574 NLL (`hl=400, l2=5`) | 80.64% / 0.7083 NLL | **`73.8%`** (`ExactLin`: `12.3%`, `13.9%`) |
| **CIFAR-100 S20** (20-class flip / All-100) | **19.63% S20 / 62.05% All** (`1.4187` NLL) | 6.28% S20 / 57.90% All (`1.6921` NLL) | 19.37% S20 / 61.90% All (`1.4225` NLL) | **`96.4%`** (`ExactLin`: `1.7%`, `1.9%`) |
| **CIFAR-100-C** (Noise / Blur / Tint mean) | **31.41% / 2.9619 NLL** | 29.53% / 3.0804 NLL (`hl=400, l2=5`) | 31.20% / **2.9533** NLL | **`96.0%`** (`ExactLin`: `1.8%`, `2.1%`) |

#### Table N1-B: `ToxicBERT` CivilComments Policy Switch & `FinBERT` FinTwit

| Benchmark & Representation | `U-RMA` (`v0.5.0` 2-Scale) | Standalone `ExactLinRes` (`l2=1.0` / `l2=5.0`) | `3-Scale Clean` (`U-RMA + ExactLinRes`) | SafeBayes Weight on `U-RMA` |
| :--- | :---: | :---: | :---: | :---: |
| **ToxicBERT (`internal 768d`)** P2 NLL / AUC | **0.2676 / 0.7505** (`HO_tgt 0.7801`) | `0.2922 / 0.7305` (`l2=1`), `0.3631 / 0.7090` (`l2=5`) | `0.2737 / 0.7402` (`HO_tgt 0.7631`) | **`70.0%`** |
| **ToxicBERT (`decoupled BGE-33M`)** P2 NLL / AUC | **0.2816 / 0.7337** (`HO_tgt 0.7266`) | `0.4061 / 0.7332` (`l2=1`), `0.4444 / 0.7160` (`l2=5`) | `0.2841 / 0.7286` (`HO_tgt 0.7227`) | **`93.5%`** |
| **FinBERT (`internal cls 768d`)** FinTwit Acc / NLL | **79.77% / 0.5231** | — | `78.15% / 0.5410` *(3-Scale mixture)* | `50.3%` on local |
| **FinBERT (`decoupled BGE-33M`)** FinTwit Acc / NLL | **78.25% / 0.5341** | — | `76.95% / 0.5506` *(3-Scale mixture)* | `60.3%` on local |

### Why It Failed (Mechanism & Scope Calibration)
1. **The Ridge-Anchor Trap recurs in linear residual heads:** Penalizing $\frac{\lambda}{2}\|w\|_2^2$ on a residual anchored at $m_0(x)$ creates an unbounded linear restoring force whenever confident base logits ($|m_0| \ge 4$) must flip sign. Notice that on `ToxicBERT`, `ExactLinRes (l2=5)` kept standard-policy holdout AUROC almost completely frozen (`0.9296` vs Frozen `0.9280`) while collapsing on the target policy (`0.6916` vs U-RMA `0.7801`), and on `CLIP S20` it collapsed to `6.28%` (barely above Frozen `5.76%`).
2. **Sharp scope distinction for `v0.6.0`:** Scale-2 Ridge-Logistic linear residuals (`UNIVERSAL_3SCALE_EXPERTS`) **are NOT a universal upgrade over 2-Scale U-RMA**. They shine specifically on **broad, moderate-margin semantic domain rotations** (like `RouterBench`'s 67-domain shift where Scale 2 expanded RMA's lead by `2.4x`), whereas on **abrupt high-confidence flips, pixel corruptions, and policy inversions** (`CLIP`, `ToxicBERT`, `FinTwit`), SafeBayes immediately downweights Scale 2 (`70%–96%` weight stays on 2-Scale U-RMA) and adding Scale 2 incurs a small mixture-dilution tax (`-0.003` to `-0.017` NLL) plus `1.7x` compute overhead.
3. **Research implication:** Do **not** spend further cycles tuning linear heads or shallow probes on frozen $\phi(x)$ trying to beat white-box `Online LoRA` on `CLIP` or `ToxicBERT`. U-RMA is already at the frozen-feature ceiling there.

---

## N2. Hard Ceiling vs. White-Box Backpropagation (`Online LoRA + Replay`)

When the input distribution breaks *upstream* of $\phi(x)$, no frozen-representation adapter—including U-RMA—can match updating early layers via backpropagation:

| Benchmark | Frozen Base | U-RMA (`v0.5.0`) | White-Box `Online LoRA` (+Replay) | Gap (`U-RMA - LoRA`) | Why Backprop Wins Here |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CLIP CIFAR-100-C** (Noise / Blur / Tint) | `27.20%` | `31.75%` | **`43.89%`** | **`-12.14 pp`** | ViT patch/early-attention updates denoise corrupted pixels; frozen CLIP embeddings lose class discriminability before $\phi(x)$ is formed. |
| **CLIP CIFAR-100 S20** (20-class swap) | `5.76%` | `19.11%` (`21.99%` `no_global`) | **`34.03%`** (`lr=1e-3`, `+Replay`) | **`-12.04 pp`** | Fine-grained 100-class boundaries benefit from reshaping the ViT feature projection when replay prevents forgetting. |
| **CLIP Office-Home** (4 domains, `C=65`) | `77.57%` | `81.24%` / `0.694` | **`82.78%` / `0.621`** | **`-1.54 pp`** | Modest visual style shift (Clipart/Art/Product) is cleaner when early visual filters adapt. |
| **ToxicBERT CivilComments** (Policy Switch) | `0.7010` AUC | `0.7507` AUC | **`0.7859` AUC** (`lr=1e-3`) | **`-3.52 pp`** | Distinguishing subtle `identity_attack`/`threat` from general profanity benefits from re-weighting token-level self-attention. |

**Important operational caveat (not a contradiction):** White-box `Online LoRA` achieves these wins **only** under oracle LR tuning, GPU backprop memory, replay buffers, and zero unlearning requirements—tripling the LR on CLIP collapses LoRA to `1.44%–3.66%`, and gradient-ascent unlearning collapses Office-Home to `2.00%`. Where representation damage is real and white-box compute exists, the right architecture is **Hybrid Fast-Loop / Slow-Loop** (U-RMA as real-time shock absorber $\to$ escape-triggered offline audited LoRA), not pretending a frozen adapter can replace representation learning.

---

## N3. Representation Failure Modes (Decision-Axis Collapse)

Before formulating the Collapse Law, four intuitive plug-in choices failed outright:

| Model & Failed Plug-In Tap | $\text{PR}(\phi)$ | $R^2(m_0 \to \phi)$ | Mean Pairwise Cos | Observed Failure |
| :--- | :---: | :---: | :---: | :--- |
| `TabPFNClassifier` penultimate emb | `1.87–3.78` | `0.583–0.798` | — | Collapsed onto binary logit axis; local IRLS degenerated to global Platt scaling (`0%` local lift over Global-Recal). |
| `ProsusAI/finbert` `.pooler` (`tanh`) | `2.83` | `0.836` | — | Collapsed; FinTwit accuracy dropped to `77.4%` (barely above Global-Only `76.5%`), losing `-2.5 pp` vs pre-pooler `cls`/`mean`. |
| `unitary/toxic-bert` `.pooler` (`tanh`) | `2.14` | `0.653` | — | Collapsed; could not separate `identity_attack` from general toxicity locally. |
| `Qwen2.5-1.5B-Instruct` `mean_pool` (static prompt) | `4.93` | `0.045` | **`0.968`** | Shared static prompt tokens dominated the average, crushing cosine contrast and losing `-3.9 pp` vs `last_token`. |

**Rule derived:** Never trust a default pooled embedding without checking `diagnose_representation(phi, m0)` first.

---

## N4. Where `Anchored-SW TabPFN-v2` Still Edges U-RMA

Across the 6 drifting streams in the 8-dataset `TabPFN-v2` suite (`204,831` rows):
- **`Anchored-SW (1k old + 1k new)`** achieved **`-28.9%`** mean error reduction vs. **`U-RMA (RelWt-Raw/Euc)`** at **`-26.5%`** (and **`U-RMA (Embed/Cos)`** at **`-25.4%`**).
- Specifically, `Anchored-SW` beat U-RMA on `bank_marketing` (`0.2342` vs `0.2548`), `bike_sharing` (`52.68` vs `59.50`/`64.73`), `us_equities_vol` (`0.4852` vs `0.5074`), and `crypto_vol` (`0.4393` vs `0.4788`).
- **Trade-off:** `Anchored-SW` pays **`1.89x` GPU latency** (`1,202` vs `637 ms/b`), degrades slightly on stationary `house_16H`/`elevators`, and lacks $O(1)$ rollback and `6–16 ms` exact unlearning. If GPU budget is abundant, latency is non-critical, and governance/unlearning are not required, `Anchored-SW` is a strong, honest competitor for TabPFN-v2.

---

## N5. High-Lag Shock Overshoot & Low-SNR Finance Noise Tax (Pre-Mitigation)

In `v0.4.0` real financial market stress tests (`benchmarks/tabular/finance/`):
- **March 2020 COVID shock under 5-day settlement lag:** Raw un-tempered residual memory temporarily overshot the sudden volatility reversal on `us_equities_vol_panel` (`2020 RMSE 0.7410` vs Frozen `0.7151`) because fast experts fitted the 5-day-old spike just as volatility mean-reverted.
- **Overlapping 24h crypto & efficient-market equity alpha:** On 96-row overlapping 24h crypto windows and daily S&P 500 direction (`AUC ~ 0.50`), raw unconstrained adaptation paid a **`+1.2%` to `+3.6%` log-loss / RMSE variance tax** chasing irreducible noise.
- **Resolution (and remaining limit):** MacKay predictive lag tempering + `DelayedSafetyEnvelope` / Lean-verified `BinaryLossBudget` eliminated `97%` of the efficient-market noise tax (`0.6931` vs Frozen `0.6929`), but U-RMA cannot manufacture alpha where true conditional predictability does not exist.

---

## N6. Strategic Positioning Failure: Why the "70B Router VRAM" Story Was Wrong

An earlier framing positioned U-RMA primarily as saving `>40 GB` of backpropagation VRAM when adapting 70B LLM routers and guardrails. Auditing the **2026 production landscape** falsified that framing:
- Production routers, hallucination detectors, and prompt-injection guardrails now run on **`22M–2B` specialized System 1 decision models** (`Llama Prompt Guard 2` `22M/86M`, `TinyLettuce` `17M–68M`, `ModernBERT`, `DeBERTa-v3`, `Laya` `322M–421M`, `vLLM-SR d3-lite` `0.85B`, `Qwen3Guard-Stream 0.6B`, hosted `Jev`).
- **Why this kill matters:** Pitching VRAM savings on 70B guardrails signals out-of-date market intuition to serious ML researchers. The *real* reasons frozen-model adaptation matters in 2026 are: **(1) closed/hosted APIs with zero weight or hidden-state access**, **(2) multi-tenant per-customer / per-repo isolation without checkpoint sprawl**, **(3) zero-forgetting surgical hot-patching**, **(4) delayed/bandit feedback stability**, and **(5) millisecond bit-exact machine unlearning**.

---

## N7. Self-Scrutiny Catch: Scoping External-Geometry Anti-Forgetting (Cross-Style vs. Same-Style)

Initial Spike A observations showed decoupled `BGE-33M` retaining higher `HO_std` (`0.9075` vs. internal `0.8669`) on `ToxicBERT CivilComments`. A matched-plasticity Pareto audit (`lam_scale in [0.25, 0.5, 1.0, 2.5, 6.0]`) plus direct measurement of top-64 kernel bleed $W_{\text{cross}}/W_{\text{self}}$ revealed an essential boundary:

- **Cross-Style (`FinTwit` tweets $\to$ `Auditor` formal news):** External geometry genuinely cuts kernel bleed **`5.6x–10.9x`** (`W_cross/W_self`: `0.7190` internal $\to$ `0.1293` `BGE-33M`, `0.0660` `MiniLM-22M`) and achieves a **strict matched-plasticity Pareto win** (`MiniLM lam=0.25` dominates `internal lam=1.0` on *both* FinTwit NLL and Auditor retention).
- **Same-Style (`CivilComments` policy switch, identical comment style):** External embedders have **zero style cue to separate policies** (`cos_gap = -0.0124` for `BGE-33M`, `-0.0033` for `MiniLM-22M`; `W_std/W_tgt = 1.0008` and `2.4995`). Sweeping `lam_scale` proved `decoupled BGE-33M (lam=1.0)` (`HO_tgt 0.7890 / HO_std 0.9253`) sits on the **exact same plasticity-stability frontier** as `internal (lam=2.5)` (`0.7923 / 0.9278`)—its higher default retention was simply weaker effective kernel mass (`1.45` vs. `33.4`), *not* free anti-forgetting.
- **Exact methodological takeaway:** Never claim universal "free anti-forgetting" for decoupled embedders across same-style policy switches. External geometry isolates **style/domain shifts** automatically; for **same-style** multi-policy isolation, either **Hybrid `[Internal + BGE]`** (which *does* strictly Pareto-dominate `Internal` across the full sweep) or **explicit tenant/policy-scoped memory partitions** is required.

---

## N8. Falsification of `Laya` Multi-Step SWE-Agent Early-Stop ROI (`PR #25 Gate T1.4B`, Colab T4)

Executing `docs/archive/v05-triage/v05-next-steps.md` Direction 2 Gate 1 on all 4 splits of `musacim/termination-lag-trajectories` (`1,510` runs, `4,530` multi-step checkpoints, causal source-mean centering, `auto_select_layer()` optimal `layer_-1` + 10 strictly causal runtime harness signals) produced a **clear KILL / PIVOT**:

- **Full-Stream Discrimination (`4,530` ckpts):** `Laya+Harness+RMA` reached **`0.7771` AUROC** (`0.5129` NLL) — breaking the prior `0.706` pooled ceiling, **but short of `0.80`**, and `Harness-Only` (10 cheap tabular counters, zero neural forward pass) already reached **`0.7682` AUROC** (`0.5163` NLL). Thus `Laya`'s 421M ModernBERT backbone adds only **`+0.89 pp` AUROC** over harness counters alone (`Laya-Best-Only` = `0.7163`, `Frozen Laya` = `0.5454`).
- **Strict Single-Verdict Bandit Early-Stop Replay (`NoEarlyStop = 46.29%`):**
  - At $\tau=0.65$: `Laya+Harness+RMA` beat `Harness-Only` (`2.92%` vs `0.62%` steps saved; `61.95%` vs `53.85%` early-stop precision; `-0.26 pp` resolve drop), **but stayed far below the pre-registered `>= 10%` steps-saved bar**.
  - At $\tau=0.75$: `0.00 pp` resolve drop, but only `0.56%` steps saved. At $\tau \ge 0.85$: `0.00%` saved.
- **Honest verdict:** Single-verdict SWE-agent early-stopping on noisy coding trajectories is **killed as a flagship Paper 1 headline**. Retain `Laya` as a multi-step calibration & prospective representation-collapse study ($\rho=+1.000$ across 4 ModernBERT layers), and pivot Direction 2 compute-control work to **loop-boundary early-exit (`Looped-MoE`)** and **audit-budgeted bandit routing**.

---

## N9. Cross-PR Peer-Review Boundaries (Objective Audit of PR #24 & PR #25)

To ensure every claim across both PRs withstands adversarial NeurIPS/ICLR peer review, five open methodological boundaries are logged explicitly:

1. **Cumulative-Credit `BinaryLossBudget` Does Not Detect Label Poisoning (`PR #25 P4`):** In Guardrail Phase P4 (`160` mislabeled attacks, `y_obs=0` while `y_true=1`), `U-RMA_Budget` had identical poisoned accuracy (`82.08%`) to unbudgeted `U-RMA` (`min_credit = +0.2496 nats > 0`). Mechanistically, `BinaryLossBudget` bounds excess loss *relative to the observed feedback stream* $y_{\text{obs}}$; when labels themselves are adversarially flipped (especially when frozen $m_0$ already predicts `0`), an observed-loss budget cannot distinguish poisoning from drift. **Bit-exact `evict()`** (`82.1% -> 100.0%`, `max_diff = 0.00e+00`) is the actual poison-recovery mechanism, not `BinaryLossBudget`.
2. **Guardrail P2/P3 Semi-Synthetic / Cross-Style Scope & Missing 2-Scale Ablation (`PR #25 T1.2/T1.3`):** Base payloads are real prompt-injection texts, but P2 (`ZERO_DAY_WRAPPERS`) and P3 (`TENANT_FP_TEMPLATES`) introduce distinct template/style cues relative to P1. Under `N7`, `BGE-33M`'s `0.00 pp` forgetting and `99.65%` retention prove **cross-style / template-shift isolation**, *not* free anti-forgetting on organic same-style jailbreaks. Moreover, `T1.2` ran `U-RMA_3scale` (`include_linear_residual=True`) without a matched 2-scale ablation (`N1`), on a single seed (`SEED=42`), with `OnlineLoRA` (`r=8`, `2` steps/batch).
3. **Intra-Encoder Scope of `auto_select_layer()` (`PR #25 T1.4A` vs. `PR #24` Goldilocks Band):** `PR(phi_perp)` + `auto_select_layer()` passed prospectively `2/2` (`DeBERTa-v3` `+0.00022` nats; `Laya` ModernBERT `+0.00000` nats, $\rho=+1.000$), **but** $N=2$ unseen encoders (8 layers) is initial validation and `PR(phi_perp)` measures orthogonal geometric capacity, not task alignment. Comparing an internal layer (`PR ~ 4–38`) against an independent external embedder (`BGE-33M`, `PR ~ 85–126`) by `PR(phi_perp)` alone would mis-rank `BGE-33M` above `ToxicBERT` internal `mean` (`HO_tgt 0.7266` vs `0.7801`). Scope `auto_select_layer()` strictly to **intra-encoder layer selection**.
4. **`Qwen2.5-3B` Gauntlet 2 Scale, Calibration & Variance Confounds (`PR #24` Table P1-C/D):** On a small `3B` model, raw `RAG-ICL` *degraded* 0-shot performance (`CivilComments` AUROC `0.7135 -> 0.6939`; `FinTwit` Acc `77.25% -> 65.62%`, NLL `2.19`). While `Decoupled U-RMA`'s `+7.5 pp` AUROC gain over `Global-Recal` on `CivilComments` is threshold-invariant and genuine, **calibrated `RAG-ICL + Global-Recal`** was not ablated separately, the `n=320` holdout at `5.0%` positive base rate has only $\approx 16$ positive rows (high AUROC variance, single seed, no bootstrap CIs), and frontier `>= 7B–70B` / closed-API verification where ICL works is required.
5. **RTX 3090 Reproducibility Archival (`PR #24`):** Spike A and Gauntlets 1–2 cite `task-1311.log` in Markdown without committing the scripts or raw JSON dumps into `benchmarks/` (unlike PR #25's `benchmarks/foundation/socratic-killtest/socratic_killtest_results.json` and notebook). Those scripts and JSON outputs must be archived in-repo before submission.


