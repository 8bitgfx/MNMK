# Exploratory LLM & Text Benchmark Report (`benchmarks/foundation/llm/`)

> [!NOTE]
> **Status: Tier 3 Exploratory GPU Suite (Single-Seed, Pre-Audit Report Preserved Below).**  
> All scripts and JSON artifacts are preserved here verbatim. Audit caveats documented in [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md):
> - **Single-seed runs with no confidence intervals** across all 3 models (`FinBERT`, `ToxicBERT`, `Qwen2.5-1.5B-Instruct`).
> - **Baseline asymmetry on FinBERT:** `Online Head-Only` used the collapsed `pooler` representation while `RepresentationAdapter` received pre-pooler `cls`.
> - **Qwen2.5-1.5B sweep truncation & zero-shot calibration:** Zero-shot loss (`1.54`) is worse than uniform guessing (`1.10`); recalibration drives >50% of the accuracy gain; `qwen_colab_stdout.txt` truncates mid-sweep while LoRA loss is still declining (`0.6534 -> 0.5157 -> 0.4417`).
> - **Delay test LR pinning:** Online LoRA was fixed at a non-best `lr=2e-4` instead of `5e-4`/`1e-3`.
> - **Missing equal-feature baseline:** Standalone frozen-anchored online Ridge on identical `cls` / last-token features has not yet been benchmarked here.

---

## Original Report (`v0.5` Track 2)

**Original Verdict: CONDITIONAL GO (VALIDATED WITH TWO SURGICAL CODE RECOMMENDATIONS)**

We stress-tested `RepresentationAdapter` (`src/residual_memory_adapter/universal.py`) across **three authentic pretrained production Transformer architectures** — spanning fine-tuned encoder classifiers and a modern 1.54B autoregressive decoder LLM — on **real non-stationary text benchmarks** against genuinely strong, fairly-tuned competing baselines (`Online LoRA` swept over 4–5 LRs, `ER-LoRA` with replay buffer, `Online Head-Only AdamW` initialized at exact frozen classifier weights, 12–24 config `kNN-LM`, `Global-Recal-Only` ablation, and `Frozen Base`).

All evaluations are strictly causal (prequential: predict batch `t` **before** observing `y_t` and updating state).

---

## 1. Models, Real Datasets & Data Hygiene

1. **`ProsusAI/finbert` (110M encoder, 3-class financial sentiment `{0: pos, 1: neg, 2: neu}`)**
   - **Native clean retention domain**: `FinanceInc/auditor_sentiment` (`test` n=969; formal financial news, mapped `[1,2,0]`). Frozen base Acc = `0.8927`, Macro-F1 = `0.8889`, NLL = `0.2866`.
   - **Real shifted stream**: `zeroshot/twitter-financial-news-sentiment` (FinTwit, n=11,931 total, mapped `[1,0,2]`).
     - *Data hygiene catch*: Raw `train` split is sorted into contiguous label blocks (only 58 label transitions in 9,543 rows). Deterministically shuffled (`seed=42`) so no online method can exploit artificial block autocorrelation.
2. **`unitary/toxic-bert` (110M encoder, binary toxicity head `logits[:, 0]`)**
   - **Real stream**: `google/civil_comments` (`test` split, natural ordering verified near-i.i.d.: 298 transitions vs 312.8 expected).
   - **100% real non-monotone abrupt policy switch**: Phase 1 standard moderation (`toxicity >= 0.5`, n=1,600) → Phase 2 targeted harm (`identity_attack >= 0.15 | threat >= 0.15`, n=3,200) + holdout (n=1,000).
     - *Socrates Round 1 diagnostic*: A threshold relaxation (`tox >= 0.2 | insult >= 0.3`) proved 96.4% global Platt scaling (`Global-Recal-Only` NLL `0.7256 → 0.4036`), whereas `identity_attack >= 0.15 | threat >= 0.15` is genuinely non-monotone where `Global-Recal-Only` collapses (`AUROC 0.6785`, `F1 0.0000`).
3. **`Qwen/Qwen2.5-1.5B-Instruct` (1.54B 28-layer autoregressive decoder LLM, Colab T4 FP16)**
   - **Frozen `m0(x)`**: Zero-shot prompted next-token logits over single-token verbalizers (`' Positive'`, `' Negative'`, `' Neutral'`).
   - **Frozen `phi(x)`**: Final-layer hidden state (`1536-d`), comparing `last_token` vs `mean_pool`.

---

## 2. Headline Empirical Results

### Regime A — FinBERT Natural Real-World Domain Shift (Formal News → FinTwit, n=4,000, bs=32, RTX 3090)
Source: `benchmarks/foundation/llm/results_llm_killtest.json`

| Method | FinTwit Acc | FinTwit F1 | **FinTwit NLL** | **Auditor Ret Acc** | **Auditor Ret NLL** | Pred / Upd / Tot (ms/b) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Base (`FinBERT`) | 0.7238 | 0.6699 | 0.6929 | 0.8927 | 0.2866 | 19.9 / 0.0 / 19.9 | ~300 MB |
| Global-Recal-Only | 0.7652 | 0.6922 | 0.5867 | 0.9112 | 0.2988 | 3.5* / 22.5 / 45.9 | ~300 MB |
| Online Head-Only (best `lr=5e-4`) | 0.7660 | 0.6919 | 0.5965 | 0.9061 | 0.3173 | — / 1.1 / 21.0 | ~300 MB |
| kNN-LM (best of 12: `a=0.7, t=0.05`) | 0.7940 | 0.7338 | 0.5211 | 0.8927 | 0.2789 | — / 2.7 / 22.6 | ~300 MB |
| Online LoRA (best of 5: `lr=5e-4`, 1 step) | 0.7975 | 0.7337 | 0.5388 | **0.7833 (-10.9 pp)** | **0.5302 (+85%)** | 32.9 / 63.7 / 96.6 | 1,312 MB |
| Online LoRA (`lr=5e-4`, 2 steps/batch) | 0.8060 | 0.7442 | 0.5250 | **0.7802 (-11.3 pp)** | **0.6681 (+133%)** | 28.5 / 99.7 / 128.2 | 1,313 MB |
| ER-LoRA (best of 3: `lr=5e-4`, 512 replay) | 0.7997 | 0.7356 | 0.5286 | **0.7998 (-9.3 pp)** | **0.4480 (+56%)** | 29.5 / 65.1 / 94.5 | 1,658 MB |
| **Universal RMA (default, zero source access)** | **0.7985** | **0.7292** | **0.5210** | **0.8824 (-1.0 pp)** | **0.3109 (+0.024)** | 11.2* / 43.8 / 74.9 | ~300 MB |
| **Universal RMA (frozen source-centered)** | 0.7940 | 0.7256 | 0.5264 | **0.8844 (-0.8 pp)** | **0.2902 (+0.004)** | 11.0* / 43.9 / 74.8 | ~300 MB |

*\*Adapter predict/update ms shown; Total ms includes `19.9 ms/b` frozen backbone forward pass.*

**Key Takeaways:**
- Zero-tuning `Universal RMA` achieves the **lowest NLL (`0.5210`) of all 8 methods**, outperforming `Global-Recal-Only` by **+3.33 pp Acc / +3.70 pp F1 / -0.0657 NLL**, proving substantial localized representation repair.
- **Catastrophic Forgetting**: Reaching ~80% FinTwit accuracy costs `Online LoRA` **-10.9 to -11.3 pp** on FinBERT's native formal-news domain (`NLL +85% to +133%`), and even `ER-LoRA` loses **-9.3 pp** (`NLL +56%`), whereas `RMA` preserves `0.8824` (`0.2902` NLL with causal source centering).
- **Honest `kNN-LM` nuance**: Oracle-swept `kNN-LM` (best of 12 configs) tied zero-tuning RMA on stationary i.i.d. Regime A (`0.5211` vs `0.5210`), **but degrades significantly under abrupt non-stationary shifts** (Regimes B1 & B2 below).

---

### Regime B1 — FinBERT Stationary Phase 1 (n=1,280) → Abrupt Localized `$` Cashtag Slice Flip (n=1,920)
Source: `benchmarks/foundation/llm/results_llm_killtest.json`

| Method | P1 Stationary NLL (Acc) | **P2 Flipped `$` Acc (Late)** | **P2 All NLL** | Auditor Ret Acc (NLL) | Intact Non-`$` Acc |
|---|---:|---:|---:|---:|---:|
| Frozen Base | 0.3153 (0.8883) | 0.0714 (0.1099) | 0.9631 | 0.8927 (0.2866) | 0.7112 |
| Global-Recal-Only | 0.2596 (0.9094) | 0.0408 (0.0659) | 0.7529 | 0.9020 (0.3940) | 0.7787 |
| Online Head-Only (best) | 0.2762 (0.9016) | 0.1378 (0.1319) | 0.7418 | 0.8442 (0.4727) | 0.7787 |
| Online LoRA (best of 4 LRs) | 0.2765 (0.9016) | 0.1276 (0.1429) | 0.7291 | 0.8349 (0.4132) | 0.7746 |
| kNN-LM (best) | 0.2667 (0.9055) | 0.2500 (0.3407) | 0.6928 | 0.9123 (0.2368) | 0.7935 |
| **Universal RMA (default)** | **0.2566 (0.9102)** | **0.2908 (0.3516)** | **0.6364** | **0.8885 (0.3101)** | **0.8070** |

- **Complete dominance**: RMA is #1 on Phase 1 stationary safety (zero harm — improves NLL `-0.0587` over Frozen Base), **2.5× higher late flipped-slice accuracy than Online LoRA (`0.3516` vs `0.1429`)**, beats `kNN-LM` by **-0.0564 NLL**, and retains `0.8885` on formal news while LoRA drops to `0.8349`.

---

### Regime B2 — ToxicBERT 100% REAL Abrupt Moderation Policy Switch (`google/civil_comments`)
Phase 1: standard `tox >= 0.5` (n=1,600) → Phase 2: `identity_attack >= 0.15 | threat >= 0.15` (n=3,200) + Holdout (n=1,000).

| Method | P1 Std NLL (AUC) | **P2 Targeted NLL** | **P2 Targeted AUC (Late)** | Holdout Tgt AUC | **Holdout Std Ret AUC (NLL)** | Upd / Tot (ms/b) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Base | 0.1949 (0.9180) | 0.4722 | 0.7010 (0.6906) | 0.6772 | 0.9280 (0.1759) | 0.0 / 27.7 |
| Global-Recal-Only | 0.1818 (0.9107) | 0.2983 | 0.6785 (0.6745) | 0.6772 | 0.9280 (0.2142) | 1.36 / 37.7 |
| kNN-LM (best of 12) | 0.1829 (0.9101) | 0.3094 | 0.7502 (0.7563) | 0.7600 | 0.9097 (0.1861) | — / 37.1 |
| Online Head-Only (`2e-3`) | 0.1915 (0.8965) | 0.2831 | 0.7293 (0.7461) | 0.8026 | 0.7240 (0.2688) | — / 31.1 |
| **Universal RMA (default)** | **0.1780 (0.9117)** | **0.2678** | **0.7507 (0.7614)** | **0.7797** | **0.8751 (0.2260)** | **1.75 / 43.0** |
| Online LoRA (best `1e-3`) | 0.1789 (0.9116) | **0.2659** | **0.7859 (0.8126)** | **0.8149** | 0.8290 (0.2414) | **82.86 / 124.6** |

- **Honest trade-off**: RMA beats `Global-Recal-Only` (`+7.22 pp` AUROC, `-0.0305` NLL), `kNN-LM` (`-0.0416` NLL), and `Head-Only` (`-0.0153` NLL), capturing **99% of LoRA's NLL reduction (`0.2678` vs `0.2659`)** at **47.3× faster updates (`1.75` vs `82.86 ms/b`)**, **+4.6 pp better standard-policy retention AUROC (`0.8751` vs `0.8290`)**, and instant zero-cost rollback. Where attention-level feature reshaping is needed to separate a brand-new fine-grained harm subtype, aggressive `Online LoRA (1e-3)` unlocks `+3.5 pp` extra AUROC at 47× update cost and 1,872 MB GPU training VRAM.

---

### Modern Autoregressive Decoder LLM Track — `Qwen/Qwen2.5-1.5B-Instruct` (1.54B, 28 Layers, Colab T4 FP16)
Source: `benchmarks/foundation/llm/results_qwen25_1p5b.json` (FinTwit n=1,600, bs=16 + Auditor n=969)

| Method (`Qwen2.5-1.5B-Instruct`, zero-shot verbalizers) | FinTwit Acc | **FinTwit F1** | **FinTwit NLL** | **Auditor Acc** | **Auditor F1** | **Auditor NLL** | Upd / Tot (ms/b) | **Peak VRAM** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Zero-Shot Base | 0.6038 | 0.6070 | 1.5407 | 0.6997 | 0.7191 | 0.8821 | 0.0 / 174.3 | **3,109 MB** |
| Global-Recal-Only | 0.7119 | 0.6288 | 0.6165 | 0.6760 | 0.5109 | 0.6143 | — | 3,109 MB |
| kNN-LM (best of 24: `last_a=0.7_t=0.05`) | 0.7706 | 0.7487 | 0.5274 | 0.7688 | 0.7624 | 0.4642 | — | 3,109 MB |
| Online Head-Only (`lr=5e-4`) | 0.8087 | 0.7690 | 0.5359 | 0.7926 | 0.7651 | 0.5685 | — | 3,109 MB |
| Online LoRA (`lr=5e-5`) | 0.7350 | 0.6746 | 0.6534 | 0.7781 | 0.7472 | 0.4861 | 426.7 / 613.2 | 7,027 MB |
| Online LoRA (`lr=2e-4`) | 0.7950 | 0.7395 | 0.5157 | 0.7884 | 0.7557 | 0.5048 | 470.8 / 680.4 | 7,027 MB |
| Online LoRA (`lr=5e-4`, best) | **0.8244** | **0.7810** | **0.4417** | 0.7853 | 0.7457 | 0.5202 | **472.8 / 682.6** | **7,027 MB** |
| Universal RMA (`mean_pool`) | 0.7738 | 0.7080 | 0.5299 | 0.7503 | 0.7063 | 0.5395 | — | 3,109 MB |
| **Universal RMA (`last_token`, default)** | **0.8131** | **0.7809** | **0.4617** | **0.7946** | **0.7691** | **0.5024** | **CPU / ~210** | **3,109 MB** |

- **Massive zero-backprop adaptation on a 1.54B decoder LLM**: `RMA (last_token)` lifts zero-shot Qwen2.5-1.5B by **+20.9 pp Acc / +17.4 pp F1 / -1.079 NLL**, crushing `Global-Recal-Only` (+10.1 pp Acc, +15.2 pp F1, -0.155 NLL), `kNN-LM` (+4.25 pp Acc, -0.066 NLL), and `Online Head-Only` (-0.074 NLL), **matching tuned 28-layer LoRA's Macro-F1 (`0.7809` vs `0.7810`)** and achieving the **#1 formal-news Auditor transfer (`0.7946` Acc / `0.7691` F1)** while saving **3.92 GB GPU VRAM (2.26× lower)** and avoiding `472.8 ms/b` backprop updates! (On the 2,400-row run, `rma_last_token` reached `0.8150` Acc / `0.7826` F1 / `0.4523` NLL).

---

### Regime C — Adversarial Label Poisoning & Exact Machine Unlearning (`evict`)
1,280 clean FinTwit → 256 cyclically flipped `(y+1)%3` poison rows → immediate eviction AND delayed discovery (+320 clean rows before eviction).

| Scenario | RMA Clean Ref (Acc/NLL) | Poisoned (Acc/NLL) | **Post-Evict / Recovery (Acc/NLL)** | Max Prob Diff / Meta-Weight Diff |
|---|---|---|---|---|
| **Immediate Evict (RMA, `28.4 ms`)** | 0.781 / 0.5587 | 0.269 / 1.0968 | **0.781 / 0.5587** | `max_diff=1.65e-04`*, `w_diff=0.00e+00` |
| **Immediate Poison (Online LoRA)** | 0.776 / 0.5860 | 0.749 / 0.6522 | *No unlearning* | AudRet NLL `0.2717 → 0.3694` |
| **Delayed+10 Evict (RMA, `41.6 ms`)** | 0.789 / 0.5449 | 0.772 / 0.6336 | **0.773 / 0.5512 (+0.0063)** | `exp_diff=1.60e-03`, `comb=0.149`, `w_l1=1.055` |
| **Delayed+10 Clean (Online LoRA)** | 0.780 / 0.5521 | — | **0.780 / 0.6223 (+0.0702)** | `max_diff=0.397` (**11× worse NLL residual**) |

---

### Delayed Feedback Stress Test (`D = 0, 5, 20` Batches)
Source: `benchmarks/foundation/llm/results_delayed_and_geom.json`

| Stream & Delay | Frozen Base | **RMA (default `eta=0.15`)** | RMA + `DelayedSafetyEnvelope` | Online LoRA (`2e-4`) |
|---|---|---|---|---|
| CivilComments P2 `D=0` | NLL 0.4722 (AUC 0.7010) | **0.2678 (0.7507)** | 0.2685 (0.7490) | 0.2952 (0.7475) |
| CivilComments P2 `D=5` | NLL 0.4722 (AUC 0.7010) | **0.2714 (0.7476)** | 0.2727 (0.7442) | 0.3039 (0.7359) |
| CivilComments P2 `D=20` (640 rows) | NLL 0.4722 (AUC 0.7010) | **0.2853 (0.7208)** | 0.2905 (0.7127) | 0.3365 (0.7003) |
| FinTwit `D=0` | Acc 0.7238 / NLL 0.6929 | **0.7985 / 0.5210** | 0.7967 / 0.5223 | 0.7802 / 0.5619 |
| FinTwit `D=5` | Acc 0.7238 / NLL 0.6929 | **0.7940 / 0.5273** | 0.7927 / 0.5294 | 0.7750 / 0.5680 |
| FinTwit `D=20` (640 rows) | Acc 0.7238 / NLL 0.6929 | **0.7825 / 0.5444** | 0.7765 / 0.5516 | 0.7655 / 0.5878 |

Zero destabilization even at 20-batch (640-example) feedback delay — RMA degrades far more gracefully than Online LoRA (`+0.0175` vs `+0.0413` NLL on CivilComments).

---

## 3. Unified Cross-Track Discovery: Representation Geometry & Decision-Axis Collapse

Measuring the unified cross-track invariants (`eff_rank_pr`, `eff_rank_entropy`, and `R²(phi -> m0)`) across all three LLM architectures directly confirms the **Decision-Axis Collapse** law observed independently on TabPFN-v2 (Track 3):

| Backbone & Pooling | `dim` | `eff_rank_pr` | `eff_rank_entropy` | **`R²(phi -> m0)`** | Behavior |
|---|---:|---:|---:|---:|---|
| `ProsusAI/finbert` **`pooler`** | 768 | **2.83** | **4.68** | **0.8355** | **Collapsed**: RMA drops to `0.7742` (near Global-Only `0.7652`) |
| `ProsusAI/finbert` `cls` | 768 | 8.13 | 35.57 | 0.4680 | Healthy: RMA hits **`0.7985`** (+3.33 pp over Global-Only) |
| `ProsusAI/finbert` `mean` | 768 | 21.12 | 77.33 | 0.1899 | Healthy: RMA hits `0.7923` |
| `unitary/toxic-bert` **`pooler`** | 768 | **2.14** | **3.90** | **0.6525** | **Collapsed** (mirrors TabPFN-v2 `2.1 / 0.809`) |
| `unitary/toxic-bert` `mean` | 768 | 4.35 | 16.25 | 0.4384 | Healthy: +7.22 pp AUROC over Global-Only |
| `Qwen2.5-1.5B` `last_token` | 1536 | 11.32 | 38.22 | 0.3515 | Healthy: RMA hits **`0.8131` / `0.4617`** (+10.1 pp over Global-Only) |
| `Qwen2.5-1.5B` `mean_pool` | 1536 | 4.93 | 20.11 | 0.0449 | Prompt-prefix dominated (`cos_mean=0.968`); weaker (`0.7738`) |

**Rule of thumb for U-RMA users**: Always extract `phi(x)` **before** any classification bottleneck (`cls`/`mean` on BERT encoders, `last_token` on prompted decoder LLMs), never post-pooler (`R² > 0.65`), and avoid `mean_pool` when all prompts share a long static instruction prefix.

---

## 4. Two Concrete Surgical Code Findings in `src/residual_memory_adapter/universal.py`

1. **Multiclass Global Recalibrator (`_fit_global_recal_multiclass`) Bottleneck & `evict()` Precision Gap**:
   - The 20-iter alternating diagonal Newton solver across 4 global half-lives accounts for the sharp gap between binary update latency (`1.75 ms/b` on ToxicBERT) and multiclass update latency (`43.76 ms/b` on FinBERT — the exact same bottleneck Worker 1 profiled at `C=65`), **AND** causes the `1.65e-04` immediate-eviction discrepancy (`w_diff = 0.00e+00`, exact!) because `evict()` resets `(a=1, b=0)` for 20 iters while the clean oracle warm-started across 40 batches. Vectorized L-BFGS / damped full Newton with explicit tolerance fixes **both** speed and `< 1e-12` bit-exactness simultaneously.
2. **Anisotropic Pretrained Cosine Floor (`ood_cosine_floor = 0.20`)**:
   - Raw cross-domain top-1 cosine similarity on BERT (`p50 = 0.82`) and Qwen2.5 (`p50 = 0.98`) never approaches `0.20`, so `ood_env` remains `1.0`. Supporting optional causal source-mean centering or adaptive percentile-based OOD gating would further tighten source-domain retention (`0.3109 → 0.2902` NLL on FinBERT).

---

## 5. Reproducible Artifacts in `benchmarks/foundation/llm/`
- `baselines.py`: Modular `OnlineLoRARunner`, `ER-LoRA`, `OnlineHeadAdamWRunner`, `KNNLMRunner`, `GlobalRecalOnly`, and frozen feature extractors (`use_kernels=False`).
- `run_llm_killtest.py` → `results_llm_killtest.json` (Regimes A, B1, B2, C).
- `run_qwen_and_delay.py` + `run_delayed_and_geom.py` → `results_delayed_and_geom.json` (`D=0, 5, 20` + unified geometric invariants).
- `build_qwen_colab.py` + `run_qwen_colab.py` → `results_qwen25_1p5b.json` (`Qwen/Qwen2.5-1.5B-Instruct` Colab T4).
- `diag_pooling.py` → `diag_pooling_results.json` (pooling/anisotropy & Platt-vs-localized diagnostics).
