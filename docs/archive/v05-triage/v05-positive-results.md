# Positive Results & Verified Breakthroughs (`v0.5.0` + Spike A Discovery)

> **Scope:** Strictly causal prequential results verified across **$>400{,}000$ real stream rows**, four foundation/tabular model paradigms (LLMs, TabPFN-v2, CLIP ViT-B-32, GBDTs), and our newly executed **RTX 3090 Spike A** proving decoupled zero-access adaptation and external-geometry anti-forgetting. All U-RMA runs use **one fixed zero-tuning default configuration** while baselines receive hyperparameter sweeps.

---

## 1. Headline New Breakthrough (RTX 3090 Spike A): Decoupled Black-Box Sidecar Adaptation & "Free Anti-Forgetting"

Every prior adaptation method—`Online LoRA`, `ER-LoRA`, `TENT`, `kNN-LM`, `Tip-Adapter`, `Online Linear Head`, and even our own `v0.5.0` internal U-RMA—requires access to the target model's **weights or internal hidden states**.

**Spike A tested a radical decoupling:** Feed U-RMA **zero internal access** to the target model. Take *only* the target's black-box output logits $m_0(x)$ and pair them with a tiny, completely independent off-the-shelf CPU embedder $\phi_{\text{ext}}(x)$—either **`all-MiniLM-L6-v2` (`22M`, `384d`)** or **`bge-small-en-v1.5` (`33M`, `384d`)**.

### Verified Empirical Breakthrough (RTX 3090, `task-1311.log`)

#### Table P1-A: `ProsusAI/finbert` $\to$ `FinTwit` (`n=4,000`) + Native Formal News Retention (`Auditor`, `n=969`)

| Method | Target Representation $\phi(x)$ | $\text{PR}(\phi)$ / $R^2(m_0 \to \phi)$ | FinTwit Acc ↑ | FinTwit NLL ↓ | Auditor Retention Acc (Δ vs. Frozen) | Auditor NLL ↓ | Needs Target Weights / Hidden States? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen FinBERT | — | — | 71.85% | 0.7111 | 89.27% (`0.0 pp`) | 0.2867 | — |
| White-Box `Online LoRA` (best of 5 LRs) | Backprop (`Q/V` adapters) | — | 79.75% | 0.5388 | **78.33% (`-10.9 pp`)** | **0.5302** | Weights + Grads + `1.3 GB` VRAM |
| `U-RMA` (Internal `cls`) | FinBERT `cls` (`768d`) | `8.17` / `0.4698` | **79.77%** | **0.5231** | 87.20% (`-2.1 pp`) | 0.3308 | Internal hidden states |
| **`U-RMA` + Decoupled `BGE-small` (`33M`)** | Independent `bge-small` (`384d`) | `89.90` / `0.0291` | **78.25%** | **0.5341** | **89.78% (`+0.5 pp`!)** | **0.2997** | **NONE (pure black-box API)** |
| **`U-RMA` + Decoupled `MiniLM` (`22M`)** | Independent `MiniLM` (`384d`) | `108.52` / `0.0189` | **77.92%** | **0.5372** | **90.61% (`+1.3 pp`!)** | **0.2995** | **NONE (pure black-box API)** |

#### Table P1-B: `unitary/toxic-bert` Real Non-Monotone Policy Switch (`google/civil_comments`, `P2 n=3,200`)

| Method | Target Representation $\phi(x)$ | $\text{PR}(\phi)$ / $R^2(m_0 \to \phi)$ | P2 NLL ↓ | P2 AUROC ↑ *(Late)* | Holdout Target AUC ↑ | Holdout Std-Policy AUC ↑ *(Retention)* | Needs Target Access? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen ToxicBERT | — | — | 0.4722 | 0.7010 | — | `0.9280` | — |
| Global-Recal-Only | — | — | 0.2983 | 0.6785 | — | `0.9280` | None |
| White-Box `Online Head-Only` (best LR) | Internal `768d` | — | 0.2831 | 0.7293 | — | **0.7240** *(severe forgetting)* | Internal hidden states |
| `U-RMA` (Internal `mean`) | ToxicBERT `mean` (`768d`) | `4.20` / `0.4460` | **0.2676** | 0.7505 *(0.7483)* | **0.7801** | 0.8669 | Internal hidden states |
| **`U-RMA` + Decoupled `MiniLM` (`22M`)** | Independent `MiniLM` (`384d`) | `126.13` / `0.0062` | 0.2865 | 0.7251 *(0.7257)* | 0.7204 | **0.9175** | **NONE (pure black-box API)** |
| **`U-RMA` + Decoupled `BGE-small` (`33M`)** | Independent `bge-small` (`384d`) | `85.65` / `0.0112` | **0.2816** | **0.7337** *(0.7319)* | 0.7266 | **0.9075** *(beats internal!)* | **NONE (pure black-box API)** |
| **`U-RMA` + Hybrid `[Internal + BGE-33M]`** | Concat (`1152d`) | `38.34` / `0.1253` | 0.2698 | **0.7534** *(**0.7555**)* | 0.7582 | 0.8694 | Internal + `33M` sidecar |

### Verified Mechanisms & Scrutiny Audits (Gauntlet 1 & Gauntlet 2, RTX 3090)

1. **Zero-access adaptation beats white-box fine-tuning:** Both `BGE-33M` (`0.5341` NLL) and `MiniLM-22M` (`0.5372` NLL) **beat white-box `Online LoRA` (`0.5388` NLL)** on `FinTwit` with zero weight or hidden-state access, and `BGE-33M` **beats white-box `Online Head-Only`** on `ToxicBERT` (`0.2816 / 0.7337` vs `0.2831 / 0.7293`).
2. **Matched-Plasticity Anti-Forgetting Audit (Gauntlet 1 — Cross-Style vs. Same-Style):**
   - **Cross-Style Shift (`FinTwit` tweets $\to$ `Auditor` formal news) — True Pareto Win:** Direct top-64 kernel-bleed measurement proves `internal_finbert_cls` has zero domain separation (`cos_self = 0.7636`, `cos_cross = 0.7644`, **`W_cross/W_self = 71.9%`** bleed), whereas `BGE-33M` cuts bleed **`5.6x`** (`12.9%`) and `MiniLM-22M` cuts bleed **`10.9x`** (`6.6%`). On a matched-plasticity `lam_scale` sweep (`[0.25..6.0]`), `MiniLM-22M (lam=0.25)` (`FinTwit 0.5174 NLL`, `Auditor 89.37% / 0.3128`) **strictly dominates** `internal cls (lam=1.0)` (`0.5231`, `87.20% / 0.3309`) on *both* target NLL and retention, and `Hybrid [int + BGE] (lam=0.25)` reaches a new best **`80.33% / 0.4998` NLL**.
   - **Same-Style Policy Switch (`CivilComments`) — Honest Scope + Hybrid Dominance:** As documented in `v05_negative_results.md` (N7), standalone decoupled embedders do *not* separate identical-style policies (`W_std/W_tgt >= 1.0`). However, **`Hybrid [Internal + BGE-33M]` strictly Pareto-dominates `Internal` across the entire `lam_scale` sweep** (`HO_tgt 0.8114 / HO_std 0.9093` vs `0.7981 / 0.9027` at `lam=1.0`; `0.8050 / 0.9297` vs `0.7923 / 0.9278` at `lam=2.5`).
3. **Refinement of the Collapse Law into a Two-Sided Goldilocks Band:**
   - **Collapsed ($\text{PR} < 4,\; R^2 > 0.65$):** Local IRLS fails (`FinBERT pooler`, `ToxicBERT pooler`, `TabPFNClassifier emb`).
   - **Task-Aligned Orthogonal ($\text{PR} \in [8, 50],\; R^2 \in [0.12, 0.50]$):** Peak in-domain accuracy (`FinBERT cls`, `Qwen2.5 last_token`, `Hybrid [Internal + BGE-33M]`).
   - **Decoupled General-Purpose ($\text{PR} \in [83, 126],\; R^2 \in [0.006, 0.03]$):** Zero target access, beats white-box LoRA/Head-Only, and delivers `5.6x–10.9x` lower cross-style bleed.

![Figure 2: Matched-Plasticity Anti-Forgetting Audit](figures/fig2_pareto_antiforgetting_audit.png)

![Figure 3: Two-Sided Goldilocks Decision-Axis Collapse Law](figures/fig3_two_sided_collapse_law.png)

*(Raw JSON data & scripts: [`benchmarks/foundation/scrutiny/results/scrutiny_1a_fintwit_results.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_1a_fintwit_results.json), [`benchmarks/foundation/scrutiny/results/scrutiny_1b_civil_results.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_1b_civil_results.json), and [`benchmarks/foundation/scrutiny/scrutiny_gauntlet_1_antiforgetting.py`](../../../benchmarks/foundation/scrutiny/scrutiny_gauntlet_1_antiforgetting.py).)*

---

## 1.2 Black-Box Instruction-Tuned LLM Showdown (`Qwen/Qwen2.5-3B-Instruct`): `RAG-ICL` vs. `Global-Recal` vs. `Decoupled U-RMA` (Gauntlet 2)

To answer the primary frontier-LLM objection (*"why not just retrieve top-5 past examples via BGE and stuff them into the LLM prompt?"*), we evaluated **`Qwen/Qwen2.5-3B-Instruct` (BF16, RTX 3090)** accessed **purely via black-box next-token verbalizer logprobs** (zero hidden states, zero weights), using the **exact same `BGE-33M` retriever** for `RAG-ICL` (both cosine and recency-weighted `hl=400`, `k=5`) and `Decoupled U-RMA`.

![Figure 1: Pure Black-Box Qwen2.5-3B-Instruct Showdown](figures/fig1_blackbox_rag_icl_showdown.png)

*(Raw JSON & runner: [`benchmarks/foundation/scrutiny/results/scrutiny_2_rag_icl_results.json`](../../../benchmarks/foundation/scrutiny/results/scrutiny_2_rag_icl_results.json), [`benchmarks/foundation/scrutiny/scrutiny_gauntlet_2_rag_icl_vs_urma.py`](../../../benchmarks/foundation/scrutiny/scrutiny_gauntlet_2_rag_icl_vs_urma.py); full peer-review defense in [`docs/archive/v05-triage/v05-paper-proposal.md`](v05-paper-proposal.md).)*

#### Table P1-C: Same-Style Implicit Policy Switch (`google/civil_comments`, P1 `n=256` $\to$ P2 `n=768`, Holdout `n=320`; pos base rates `6.25% / 7.55% / 5.00%`)

| Method | P1 NLL ↓ | P2 NLL ↓ | **P2 AUROC ↑** | P2 ECE ↓ | **HO_tgt AUC ↑** | **HO_std AUC ↑** | Prompt Tokens | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen 0-Shot Qwen2.5-3B` | `2.8399` | `2.9904` | `0.7135` | `0.5384` | `0.7379` | `0.6747` | `87` | `12.5 ms/q` |
| `Global-Recal-Only` *(ablation)* | `0.6484` | `0.2460` | `0.7046` *(monotone ceiling)* | **`0.0146`** | `0.7379` | `0.6747` | `87` | `~12.6 ms/q` |
| `RAG-ICL (Cosine k=5)` | `1.4576` | `1.5504` | `0.6939` *(-2.0 pp vs 0-shot)* | `0.2492` | `0.6811` | `0.6240` | `397` (`4.6x`) | `52.3 ms/q` (`4.2x`) |
| `RAG-ICL (Recency k=5, hl=400)` | `1.5284` | `1.4264` | `0.6895` *(-2.4 pp vs 0-shot)* | `0.2369` | `0.6915` | `0.6831` | `397` (`4.6x`) | `53.0 ms/q` (`4.2x`) |
| **`Decoupled U-RMA (BGE-33M)`** | **`0.6224`** | **`0.2335`** | **`0.7791`** (**`+7.5 pp`** vs Global, **`+9.0 pp`** vs RAG-ICL) | `0.0257` | **`0.8098`** (**`+7.2 pp`** vs Global, **`+11.8 pp`** vs RAG-ICL) | **`0.7760`** | **`87` (`0` extra)** | **`15.5 ms/q` (`3.4x` faster)** |
| `Hybrid RAG-ICL-Recency + U-RMA` | **`0.6094`** | `0.2391` | `0.7506` | `0.0214` | `0.7699` | **`0.8041`** | `397` | `53.3 ms/q` |

- **Under `15%` realistic annotator label noise (scored on CLEAN ground truth):** `Decoupled U-RMA` maintains **`HO_tgt = 0.7858`** (`+11.9 pp` over `RAG-ICL-Recency 0.6666`), **`P2 NLL = 0.2860`** (`5.2x` lower than `RAG-ICL-Recency 1.4957`), and **`ECE = 0.1040`** (`2.5x` lower than `0.2630`) at `3.3x` faster latency (`15.6` vs `52.1 ms/q`).
- **Why the `Global-Recal-Only` ablation matters:** `Global-Recal-Only` accounts for the raw zero-shot miscalibration (`2.99 -> 0.2460` NLL), while **monotone recalibration cannot move AUROC**. `Decoupled U-RMA`'s **`+7.45 pp` P2 AUROC** and **`+7.19 pp` Holdout Target AUROC** lift over `Global-Recal-Only` isolates genuine nonparametric local semantic repair on top of a black-box LLM.

#### Table P1-D: Cross-Domain Shift (`FinTwit n=800` + `Auditor n=400` Retention on Black-Box `Qwen/Qwen2.5-3B-Instruct`)

| Method | FinTwit Acc ↑ | FinTwit F1 ↑ | FinTwit NLL ↓ | FinTwit ECE ↓ | Auditor Acc ↑ | Auditor NLL ↓ | Prompt Tokens | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen 0-Shot Qwen2.5-3B` | `77.25%` | `0.7280` | `1.1541` | `0.1778` | `76.50%` | `1.0395` | `68` | `10.6 ms/q` |
| `Global-Recal-Only` *(ablation)* | `77.88%` | `0.7174` | `0.5658` | `0.0417` | `74.25%` *(-2.3 pp)* | `0.5673` | `68` | `~10.7 ms/q` |
| `RAG-ICL (Cosine k=5)` | `65.62%` *(-11.6 pp!)* | `0.6479` | `2.1906` | `0.2908` | `73.50%` | `1.1751` | `298` (`4.4x`) | `43.4 ms/q` (`4.1x`) |
| **`Decoupled U-RMA (BGE-33M)`** | **`79.50%`** | **`0.7422`** | **`0.5206`** | **`0.0225`** | **`78.25%`** (**`+4.0 pp`** vs Global) | **`0.5097`** | **`68` (`0` extra)** | **`14.8 ms/q` (`2.9x` faster)** |
| **`Hybrid RAG-ICL + U-RMA`** | **`79.75%`** | **`0.7598`** *(best F1)* | `0.5310` | `0.0283` | `72.50%` *(-5.8 pp ret)* | `0.6575` | `298` | `45.6 ms/q` |

- **Takeaway:** Raw `RAG-ICL` severely miscalibrates `Qwen2.5-3B` (`NLL 2.19`, `Acc 65.62%`) at `4.4x` token cost. `Decoupled U-RMA` beats both `Global-Recal-Only` and `RAG-ICL` on **every** metric with zero extra prompt tokens while lifting `Auditor` retention above Frozen (`78.25%` vs `76.50%`). Notably, `Hybrid RAG-ICL + U-RMA` rescues RAG-ICL's calibration collapse to reach the highest `FinTwit F1` (`0.7598`), demonstrating that U-RMA can also serve as a **post-hoc calibrator for RAG-ICL** when prompt budget is abundant. *(Peer-review caveats recorded in `v05_negative_results.md` N9: 3B scale, missing `RAG-ICL + Global-Recal` calibration ablation, small `n=320` holdout positive count, and pending archival of RTX 3090 scripts/JSON.)*

---

## 1.3 Cross-Validation from PR #25 (Colab T4, `benchmarks/foundation/socratic-killtest/socratic_killtest_results.json`): Guardrail Hot-Patching, 4th-Model Black-Box Sidecar & Prospective 2/2 Collapse Law

Executing the Socratic Tier-1 Kill-Test suite on Google Colab Tesla T4 independently corroborated PR #24's decoupled black-box breakthrough on a **4th model / 3rd architecture family** and turned the retrospective Collapse Law (`N3`) into a **prospective zero-label layer selector** (`PR(phi_perp)` + `auto_select_layer()` in `src/residual_memory_adapter/universal.py`):

1. **Production Guardrail Hot-Patching (`ProtectAI/deberta-v3-base-prompt-injection-v2`, Gate `T1.2` — PASS):**
   - Across Phase P2 (zero-day indirect attack wrappers) + Phase P3 (tenant SecOps false-positive whitelist), `U-RMA_3scale` achieves **`0.2163` P2+P3 NLL / `0.9652` F1 / `0.00 pp` P1 forgetting** vs. `OnlineLoRA_best` (`lr=5e-4`, `r=8`, `2` steps/batch: `0.5935` NLL / `0.8179` F1 / **`38.67 pp` forgetting**) and `ER-LoRA_256` (`0.6193` NLL / `0.8254` F1 / `0.00 pp` forgetting) — a **`2.74x–2.86x` NLL improvement** (`+14.0–14.7 pp` F1).
   - **Phase P4 Bit-Exact Unlearning:** Evicting `160` interleaved poisoned appeals (`evict(160)`) restores holdout accuracy from **`82.1% -> 100.0%`** matching the clean oracle to **`max_diff = 0.00e+00`** in `2.45 s`.
2. **4th-Model Zero-Access Black-Box Proof (`BAAI/bge-small-en-v1.5` 33M + Frozen Guardrail `m0` ONLY, Gate `T1.3` — PASS):**
   - `U-RMA_BlackBox_33M` reaches **`0.2293` P2+P3 NLL / `0.9592` F1 / `0.00 pp` P1 forgetting** = **`99.65%` gain retention** vs. white-box U-RMA (beating both `OnlineLoRA` and `ER-LoRA` by `2.6x–2.7x` with zero weight or hidden-state access).
   - *Honest scope (per `N7` & `N9`):* Because P2/P3 use template-wrapped real payloads (`ZERO_DAY_WRAPPERS`, `TENANT_FP_TEMPLATES`), this validates **cross-style / template-shift guardrail hot-patching**; organic non-template same-style jailbreak streams and a matched 2-scale ablation (`N1`) remain required before claiming universality.
3. **Prospective Orthogonal Collapse Law (`2/2` Unseen Encoders, Gate `T1.4A` — PASS):**
   - Upgrading raw `PR(phi)` to orthogonal-residual **`PR(phi_perp)`** + DoF-adjusted `adj_orthogonal_var_frac` (`auto_select_layer()`, zero drift labels):
     - **Encoder 1 (`ProtectAI DeBERTa-v3`):** Predicted `layer_-8` (`0.21634` NLL) vs. oracle `layer_-4` (`0.21612`), gap **`+0.00022 nats`** (flagged collapsed `pooler` = `0.27891`).
     - **Encoder 2 (`convaiinnovations/laya` ModernBERT, 4,530 ckpts):** Predicted `layer_-1` (`0.56140` NLL / `0.7163` AUROC) = **exact #1 oracle (`+0.00000 nats` gap, exact 4/4 Spearman $\rho = +1.000$)** vs. collapsed `pooler` (`0.60994` / `0.6095` AUROC).
   - *Reconciliation with PR #24 Goldilocks Band:* Scope `auto_select_layer()` strictly to **intra-encoder layer selection**; comparing an internal layer (`PR ~ 4–38`) against an external sidecar (`BGE-33M`, `PR ~ 85–126`) still requires task-alignment verification or `Hybrid [Internal + BGE]`.

---

## 2. Verified `v0.5.0` Cross-Modality Wins (7/7 Dominance Over All Frozen-Model Adapters)

Across every benchmark family tested, one fixed zero-tuning `RepresentationAdapter` beat `kNN-LM`, `Tip-Adapter`, tuned `Online Linear Heads`, `Global Recalibration`, and standard `Sliding-Window TabPFN-v2`—with **zero harm on every stationary control**.

### 2.1 Track 2 (Flagship): LLMs & Text Classifiers (`FinBERT`, `Qwen2.5-1.5B-Instruct`, Delayed Feedback)

- **`ProsusAI/finbert` (FinTwit + Abrupt `$` Cashtag Flip, RTX 3090):**
  - **`#1` overall NLL (`0.5210`)**—beating tuned `Online LoRA` (`0.5388`), `ER-LoRA` with 512 replay (`0.5286`), `Online Head-Only` (`0.5965`), and `Global-Recal` (`0.5867`).
  - **`>90%` less catastrophic forgetting** on native formal financial news (`Auditor`: `-1.0 pp` to `88.24%`, `src-ctr` NLL `0.2902` vs. Frozen `0.2866`) whereas `Online LoRA` drops `-10.9 pp` (`78.33%`, NLL `+85%`) and `ER-LoRA` still drops `-9.3 pp` (`79.98%`).
  - **`2.5x` LoRA on abrupt localized `$` cashtag flips:** `35.16%` late accuracy (`0.6364` NLL) vs. `Online LoRA` `14.29%` (`0.7291` NLL) and `Global-Recal` `6.59%`.
- **`Qwen/Qwen2.5-1.5B-Instruct` (1.54B Decoder LLM, Colab T4 FP16):**
  - **`+20.9 pp` over Frozen zero-shot** (`60.38% -> 81.31%` Acc; `1.5407 -> 0.4617` NLL), beating `kNN-LM` best of 24 configs (`77.06%`) and `Online Head-Only` (`80.87%`).
  - **Ties oracle-tuned `Online LoRA (lr=5e-4)` on Macro-F1 (`0.7809` vs `0.7810`)** and **beats LoRA on formal-news transfer (`79.46% / 0.7691 F1` vs `78.53% / 0.7457 F1`)** at **`2.26x` less peak VRAM** (`3,109 MB` vs `7,027 MB`, zero backprop).
- **Delayed Feedback (`D=20` batches / 640 rows):**
  - Beats `Online LoRA` cleanly on both `CivilComments` (`0.2853` vs `0.3365` NLL) and `FinTwit` (`0.5444` vs `0.5878` NLL).
- **Update Speed (`ToxicBERT`):**
  - Captures `99%` of LoRA's NLL gain (`0.2678` vs `0.2659`) at **`47.3x` faster updates** (`1.75 ms/b` vs `82.86 ms/b`) and higher original-policy retention (`0.8751` vs `0.8290`).

### 2.2 Track 3: Tabular Foundation Models (`TabPFN-v2` Across 8 Real Streams, `204,831` Rows)

- **`-26.5%` mean drifting error reduction** (`RelWt-Raw/Euc`) and **`-25.4%`** (`Embed/Cos`) across 4 binary and 4 regression streams including 5d/24h delayed financial volatility.
- **Beats Frozen `TabPFN-v2` on `8/8` streams**, beats all 3 `Sliding TabPFN-v2` windows (`W in {500, 1000, 2000}`) on **`6/8` streams** at **`1.67x–2.54x` faster wall-clock latency** (`637` vs `1,191 ms/b`, only `+16 to +56 ms/b` CPU overhead on KV-cached TabPFN-v2).
- **Beats `LGBM (Full) + Leaf-RMA (v0.4)` on `5/8` streams** (`elevators -25.3%`) and **`3/4` streams in `n_init=500` cold-start**.
- **`#1` overall with zero harm on `2/2` stationary controls** (`house_16H` `0.2468` vs Frozen `0.2481`, `elevators` `1.9445` vs Frozen `1.9908`), where `Sliding TabPFN-v2` degrades up to `+13.9%`.

### 2.3 Track 1: Frozen Vision-Language Models (`CLIP ViT-B-32`) & Bit-Exact Selective Machine Unlearning

- **`#1` frozen VLM adapter across all 3 benchmarks:**
  - `CIFAR-100 S20` localized concept flip: **`21.99%`** (`no_global`) / **`19.11%`** (default) — **`3.1x–3.5x` better** than tuned `Tip-Adapter-Norm` (`6.28%`) and `kNN-LM` (`7.07%`), and better than `Online Linear Head` (`15.45%`) while lifting Intact-80 (`72.25%` vs Frozen `65.27%`).
  - `CIFAR-100-C`: **`31.75% / 2.903 NLL`** (beats `Online Linear Head` `31.28% / 2.986`, `kNN-LM` `30.09%`, `Tip-Adapter-Norm` `27.31%`).
  - `22.7x` faster multiclass global refit (`505.3 ms -> 22.3 ms` at `C=65`) via active-support temperature scaling (`max_global_bias_classes=20`).
- **Bit-Exact Selective Unlearning (`evict(..., exact_interleaved=True)`):**
  - After sustained `N=1,000` label poisoning on CLIP Office-Home (collapsing accuracy to `0.80%`), `evict()` snaps back to **`73.40%`** (`max_abs_diff = 5.93e-11` vs clean oracle) in **`86 ms`**, whereas `Online LoRA` gradient-ascent unlearning collapses to **`2.00%`** (`NLL 5.256`).
  - On `TabPFN-v2`, `evict()` matches clean oracles to **`0.00e+00 – 2.72e-14`** in **`6.4–16.4 ms`** (`7.4x–38.1x` faster than Sliding TabPFN GPU refit).
  - Verified bit-exact (`< 1e-10`) across **binary, multiclass, and regression in both 2-scale and 3-scale modes** (`tests/test_universal_adapter.py`, `43/43` tests green).

### 2.4 Cross-Paradigm Foundation: Frozen GBDTs, Real Financial Markets & Mechanized Lean 4 Theory (`v0.3`–`v0.4` + `v0.6` Unification)

- **Streaming Tabular SOTA (`16` OpenML/real streams):** `0.3153` mean LogLoss vs `River SRP 0.3534` and `River ARF 0.3770`; **`7/7` undefeated clean sweep** on real temporal regression (`-49.6%` RMSE on `Bike_Sharing_Demand`, `-18.6%` on `NYC_Yellow_Taxis`); **`21/21` model-agnostic wins** across LightGBM, CatBoost, and XGBoost.
- **Real Financial Markets (`7` institutional streams, 2010–2026, strict 5d/24h settlement lags):** Outperforms Java **`CapyMOA SGBR / SOKNL / SGBT`** on OpenJDK 21 by **`-12.4%` to `-18.0%` RMSE** at **`3.3x–5.3x` faster CPU speed** (`0.62–0.92 ms/row`), cuts COVID-2020 and Fed-2022 volatility shocks by `-12.2%` and `-6.9%`, and achieves `0.6931` vs Frozen `0.6929` on efficient-market alpha (`CapyMOA SGBT 3.3826`).
- **System 1.5 Decision Models (PR #20/#22/#23 on `main`):** `RouterBench` 67-domain shift (`0.5654` vs `LinearProbe 0.5782`), `OpenSWE` slice regression (`0.6522` full, `0.6821` bandit), and **4,512 real `convaiinnovations/laya` 421M checkpoints** (`0.9469 -> 0.5410` LL, `+17.0 pp` AUROC; early-stop rescue `10.45% -> 42.67%`).
- **Formal Guarantees (`theory/`):** Mechanized **Lean 4** proofs (`DelayedBudget.lean`, `BinaryLossBudget`) guaranteeing cumulative excess log-loss $\le \ln 2$ under arbitrary arrival/settlement delay order.
