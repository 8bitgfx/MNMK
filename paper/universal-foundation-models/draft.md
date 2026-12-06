# Universal Residual Memory Adapters: Zero-Backpropagation Online Drift Repair, Exact Unlearning, and the Decision-Axis Collapse Law Across Frozen Foundation Models

> [!WARNING]
> **Draft Status: Do Not Submit As-Is — Major Revision Required.**  
> Preserved below as the original `v0.5.0` working draft. An independent technical audit identified blocking contradictions between the abstract/claims below and the repository's own benchmark tables and logs (full details and raised standards in [`docs/standards-and-gaps.md`](../../docs/standards-and-gaps.md)):
> - **"Universal dominance (7/7)" is contradicted by the tables:** On CLIP Office-Home, `OnlineLin_lr3e-2` (`81.36% / 0.683`, `21 ms/b`) and `kNN-LM` (`81.71%`) beat `U_RMA_default` (`81.24% / 0.694`, `580 ms/b`). On TabPFN-v2, `Anchored-SW (1k+1k)` wins 5/8 streams (`-28.9%` vs `-26.5%`) and sliding-window TabPFN was capped at 2,000 rows while RMA held 5,000.
> - **Qwen2.5-1.5B abstract attributions & sweep truncation:** The abstract attributes FinBERT/ToxicBERT delay results (run at non-best LoRA `lr=2e-4`) and CLIP poisoning results to Qwen. The Qwen LoRA log (`benchmarks/foundation/llm/qwen_colab_stdout.txt`) truncates mid-sweep while loss is still dropping (`0.6534 -> 0.5157 -> 0.4417`), and zero-shot Qwen starts worse than uniform guessing (`1.54` vs `1.10`).
> - **Baseline asymmetry & ablations:** On FinBERT, `Online Head-Only` was given the collapsed `pooler` output while RMA got pre-pooler `cls`. On CLIP S20, "3.1×–3.5× Tip-Adapter" compared an ablation variant against the weakest Tip-Adapter setting, while 1-step IRLS (`58.94%`) outperformed 5-step Pseudo-Huber IRLS (`58.66%`) overall.
> - **"Decision-Axis Collapse Law":** Post-hoc summary of 7 rows from 4 models with overlapping ranges, mixed rank definitions, and zero preregistered out-of-sample test; treat as an unverified hypothesis, not a law.
> - **Missing baselines, uncertainty, & prior work:** Every GPU run is single-seed with no confidence intervals; standalone frozen-anchored Ridge on equal features and **TDA (CVPR 2024)** are missing; **Wang et al. (arXiv:2609.12136)** anticipates the TabPFN track; fixed $\eta=0.15$ is tempered Fixed-Share (not SafeBayes); and `evict(..., exact_interleaved=True)` (added later in PR #23) is $O(B_{\text{post}} \cdot W)$ worst-case rather than $O(W)$.

**Authors:** aviadr1, 8bitgfx  
**Status:** Historical Working Draft (`v0.5.0` — Superseded by Audit in [`docs/standards-and-gaps.md`](../../docs/standards-and-gaps.md))  
**Code & Reproducible Benchmarks:** `https://github.com/aviadr1/residual-memory-adapter` (`src/residual_memory_adapter/universal.py`, `benchmarks/foundation/{llm,tfm,vlm}/`, `benchmarks/tabular/finance/`, `benchmarks/tabular/streaming/`)

---

## Abstract

Deployed machine learning systems—spanning Gradient Boosted Decision Trees (GBDTs), Tabular Foundation Models (TabPFN-v2), Large Language Models (LLMs), and Vision-Language Models (VLMs)—are overwhelmingly served as **frozen, audited, or quantized artifacts**. When real-world distributions shift, practitioners face an acute operational dilemma: **online backpropagation** (e.g., Online LoRA, continual fine-tuning) consumes $2\text{--}3\times$ GPU VRAM, destabilizes under learning-rate misconfiguration or delayed feedback, suffers catastrophic forgetting on the original domain, and cannot cleanly unlearn poisoned or legally revoked data; conversely, existing **frozen-model adapters** (`kNN-LM`, `Tip-Adapter`, online linear heads, global Platt/temperature scaling) fail to override confident model mistakes, degrade stationary performance unless hand-tuned per stream, or collapse under non-monotone localized shifts.

We introduce **Universal Residual Memory Adapters (U-RMA)** (`RepresentationAdapter`), a unified, **zero-backpropagation, zero-hyperparameter-tuning** online adaptation engine requiring only a black-box interface to any frozen model's penultimate representation and raw outputs, $x \mapsto (\phi(x), m_0(x))$. U-RMA combines four mathematically grounded mechanisms: (1) **exact local Pseudo-Huber Iteratively Reweighted Least Squares (IRLS)** in logit/margin space to override confident base-model errors without L2 ridge-anchor stalling; (2) a **hierarchical multi-horizon expert bank** spanning the untouched frozen model, global recalibrators, raw-anchored local repair, and unanchored escape experts; (3) **SafeBayes-tempered continuous-time Fixed-Share aggregation** with **MacKay predictive lag tempering** for delayed feedback; and (4) **$O(W)$ bit-exact selective unlearning** (`evict(sample_ids)`) and instant rollback (`disable()`).

Across **strictly causal prequential benchmarks totaling $>400{,}000$ real stream rows** across four model paradigms—**LLMs** (`Qwen2.5-1.5B-Instruct`, `FinBERT`, `ToxicBERT`), **Tabular Foundation Models** (`TabPFN-v2` on 8 datasets, `204,831` rows), **Vision-Language Models** (`CLIP ViT-B-32` on Office-Home and CIFAR-100-C/S20), and **GBDTs** (LightGBM/CatBoost/XGBoost across 23 tabular and real financial streams including Java CapyMOA)—we obtain three central findings:

1. **Universal dominance over all frozen-model adapters (7/7 benchmark families):** With one fixed default configuration, U-RMA outperforms `kNN-LM`, `Tip-Adapter`, tuned `Online Linear Heads`, `Global Recalibration`, and standard `Sliding-Window TabPFN-v2` across every modality, while guaranteeing zero harm on stationary zero-drift controls.
2. **Competitive with or superior to Online LoRA in production-critical LLM regimes:** On `FinBERT → FinTwit`, U-RMA achieves `#1` overall NLL (`0.5210` vs. tuned `Online LoRA 0.5388` and `ER-LoRA 0.5286`), cuts source-domain forgetting by **$>90\%$** (`-1.0` pp vs. `-10.9` pp), and outperforms LoRA **$2.5\times$** on abrupt localized cashtag flips. On `Qwen2.5-1.5B-Instruct`, zero-tuning U-RMA lifts accuracy by **$+20.9$ pp** (`60.4% → 81.3%`), ties oracle-tuned LoRA Macro-F1 (`0.7809` vs. `0.7810`), beats LoRA on formal-news transfer (`79.5%` vs. `78.5%`), uses **$2.26\times$ less VRAM** (`3.1` vs. `7.0` GB), beats LoRA under 20-batch feedback delay, and recovers bit-exactly (`73.4%`, `<1e-10` diff in `86 ms`) from 1,000-sample label poisoning where LoRA unlearning collapses to `2.0%`.
3. **Honest falsification and the Cross-Modality Decision-Axis Collapse Law:** We transparently establish where frozen adaptation *loses* to white-box backpropagation—specifically on severe CLIP pixel corruptions (`Online LoRA + Replay` wins by $+12.1$ pp) and fine-grained attention shifts (`ToxicBERT` $+3.5$ pp AUROC)—and unify all three foundation-model tracks under a single predictive geometric law: **localized residual memory succeeds if and only if $\phi(x)$ preserves variance orthogonal to the frozen decision axis $m_0(x)$** (high effective rank $\text{PR}(\phi)$, low $R^2(m_0 \to \phi)$).

---

## 1. Introduction: Why Frozen Models Need a Different Adaptation Primitive

Most research on continual and online adaptation assumes a **white-box training loop**: full model weights sit on training GPUs, labels arrive immediately and cleanly, hyperparameters can be swept per shift, and overwriting weights is acceptable. Real production deployments violate nearly every one of these assumptions:

- **Models are frozen for governance, cost, or access reasons.** Banks and insurers deploy audited GBDTs that cannot be mutated between validation cycles; enterprise AI stacks serve quantized 4-bit/8-bit LLMs, vLLM/TensorRT engines, or closed API endpoints that do not expose a backward pass.
- **Feedback is delayed, noisy, and legally revocable.** Credit defaults settle in 30–90 days; equity/crypto volatility targets settle in 24 hours to 5 trading days; user labels contain adversarial spam or GDPR/CCPA deletion requests ("forget these 1,000 rows without retraining").
- **Most production days are stationary, until a localized slice breaks.** An online adapter that constantly perturbs weights degrades steady-state accuracy (catastrophic forgetting and noise chasing) whenever drift is absent or localized to a small subpopulation (e.g., a new fraud ring, a new ticker slang convention, or a subset of product categories).

Existing approaches split cleanly into two flawed families:

| Paradigm | Representative Methods | Core Structural Failure Mode |
| :--- | :--- | :--- |
| **Parametric Weight Mutation** | `Online LoRA`, `ER-LoRA`, `TENT`, `LGBM.refit`, `River ARF/SRP`, `CapyMOA SGBT/SGBR` | Requires backprop/tree mutation ($2\text{--}5\times$ VRAM or latency), cliff-like LR sensitivity (e.g., LoRA collapses to `1%–4%` at $3\times$ LR), catastrophic forgetting on intact domains, destabilization under delayed/low-SNR feedback, and **no exact unlearning**. |
| **Nonparametric / Frozen-Feature Adapters** | `kNN-LM` (Khandelwal et al., 2020), `Tip-Adapter` (Zhang et al., 2022), `Online Linear Head`, `Platt/Temp Scaling`, `Sliding TabPFN-v2` | Probability-space mixing $(1-\lambda)p_0 + \lambda p_{\text{kNN}}$ **cannot flip confident errors** ($m_0 = -6$ caps $p \le \lambda$) without breaking intact regions; global recalibration collapses on non-monotone shifts; linear heads lack localized capacity and cannot unlearn; sliding-window TFMs pay $2\times$ GPU latency and degrade stationary streams by up to `+14%`. |

**Our thesis:** Any frozen model—whether a tree ensemble, tabular foundation model, encoder/decoder LLM, or vision-language model—exposes the exact same minimal contract:
$$x \;\longmapsto\; \big(\phi(x) \in \mathbb{R}^d,\; m_0(x) \in \mathbb{R}^C\big)$$
where $\phi(x)$ is a frozen representation (penultimate hidden state, image embedding, leaf projection, or raw features) and $m_0(x)$ is the frozen model's raw pre-activation margin (logits or scalar prediction). By performing **exact local Pseudo-Huber Newton optimization in residual logit space** over a bounded sliding memory of $(\phi(x_i), m_0(x_i), y_i)$ and hedging every expert against the untouched frozen model via SafeBayes Fixed-Share aggregation, **U-RMA achieves the best of both worlds**: overriding confident local mistakes like parametric fine-tuning while preserving zero backpropagation, zero-harm stationary safety, instant rollback, and millisecond exact machine unlearning.

---

## 2. Method: Universal Residual Memory Adapters (`RepresentationAdapter`)

### 2.1 Breaking the Two Failure Modes of Residual Retrieval

Why do naive retrieval adapters (`kNN-LM`, `Tip-Adapter`, 1-step local Newton) fail when a frozen model is **confidently wrong** on a shifted slice?

1. **Probability-Mixture Ceiling (`kNN-LM` / `Tip-Adapter`):** Convex probability interpolation $\hat{p}(x) = (1-\lambda)p_0(x) + \lambda p_{\text{kNN}}(x)$ cannot exceed $\lambda$ when $p_0(x) \approx 0$. Fixing a flipped slice requires pushing $\lambda \to 1$, which destroys the frozen prior everywhere else.
2. **Hessian Collapse & Ridge-Anchor Trap (1-Step & L2 Local Newton):** In logit space $m(x) = m_{\text{base}}(x) + r$, a single Newton step $r = \frac{\sum W_i(y_i - p_{0,i})}{\sum W_i p_{0,i}(1-p_{0,i}) + \lambda}$ stalls when $m_0 = -5$ because $p_0(1-p_0) \approx 0.0067$ collapses the curvature. Even multi-step L2-regularized IRLS stalls on large flips ($+5 \to -5$ requires $|r|=10$), because the linear L2 restoring gradient $\lambda |r|$ overwhelms finite local kernel mass $\sum W_i$.

### 2.2 Strictly Convex Local Pseudo-Huber IRLS (Binary, $C$-Class Softmax, Regression)

For a query representation $\phi(x)$ and top-$M$ neighbors $\mathcal{N}_M(x)$ in a bounded sliding window of size $W$ (default $W=5{,}000$), each expert $e$ assigns causal time-decayed similarity weights:
$$W_i^{(e)}(x, t) = \exp\!\left(-\frac{\ln 2}{h_e}\,\Delta t_i\right)\cdot k_e\!\big(\phi(x), \phi(x_i)\big), \qquad \Delta t_i = \max(t - t_i, 0)$$
using cosine similarity (with optional source centering) for neural embeddings or standardized/gain-weighted Euclidean distance for tabular inputs.

Given an anchor margin $m_{\text{base}}(x_i) \in \mathbb{R}^C$, U-RMA solves the **strictly convex Pseudo-Huber regularized local log-likelihood** in closed-form vectorized Newton steps (5 iterations):
$$\min_{r \in \mathbb{R}^C} \; \sum_{i \in \mathcal{N}_M(x)} W_i^{(e)}(x, t)\,\ell\!\left(y_i,\; m_{\text{base}}(x_i) + r\right) \;+\; \sum_{c=1}^{C} \lambda\,\tau^2\!\left(\sqrt{1 + (r_c/\tau)^2} - 1\right)$$

- **Dual-regime geometry:** For small shifts ($|r_c| \ll \tau$), the penalty gradient behaves as $\lambda r_c + O(r_c^3)$, preserving strong L2 zero-harm shrinkage on stationary slices. For abrupt confident flips ($|r_c| \gg \tau$), the penalty gradient saturates at $|\nabla P(r_c)| \le \lambda \tau$, breaking the Ridge-Anchor Trap so a handful of shifted neighbors completely flips a confident $m_0 = \pm 5$ error.
- **Exact multiclass block-diagonal Newton:** For $C$-class softmax, `exact_multiclass_irls_step` uses exact per-class diagonal curvature $H_{cc} = \sum_i W_i p_{ic}(1-p_{ic}) + P''(r_c)$ with BLAS `matmul` vectorization and zero-mean gauge centering ($r \leftarrow r - \bar{r}$), converging in 5 iterations with zero backpropagation. For scalar regression, Huber-weighted residual shrinkage provides the direct continuous analogue.

### 2.3 Hierarchical Multi-Horizon Expert Bank & SafeBayes Aggregation

No single anchor or forgetting rate dominates every drift regime: purely global recalibration breaks under surgical slice flips; purely local raw-anchored experts adapt more slowly to population-wide base-rate shifts; and purely frozen-anchored experts struggle under full boundary rotation. U-RMA evaluates a lightweight bank of **10 complementary experts** in one shared retrieval pass:

1. **Frozen Base Vertex (`frozen`):** $r \equiv 0$. Guarantees the untouched foundation model always competes explicitly in the mixture.
2. **Global Recalibrators (`global_fast`, `global_med`):** Causal temperature + bias scaling $m_{\text{glob}}(x) = a m_0(x) + b$ (auto-switching to fast 1D temperature scaling above `max_global_bias_classes=20`, cutting $C=65$ refit time by **$22.7\times$**, from `505.3 ms` to `22.3 ms`).
3. **Raw-Anchored Local IRLS (`local_raw_fast`, `local_raw_med`):** Anchored directly to $m_0(x)$ so localized slice flips never pollute intact regions via global slope shrinkage.
4. **Hierarchical Global+Local IRLS (`hier_fast`, `hier_med`, `hier_slow`):** Anchored to $m_{\text{glob}}(x)$ to combine population calibration with local repair across multiple half-lives.
5. **Unanchored Escape Experts (`escape_fast`, `escape_med`):** $m_{\text{base}} \equiv 0$, rescuing severe boundary rotations where $m_0(x)$ becomes actively misleading.

Experts are aggregated via **SafeBayes-tempered** ($\eta = 0.15$; Grünwald & van Ommen, 2017) exponentially discounted **continuous-time Fixed-Share** ($\varepsilon_m = 1 - (1-\alpha)^m$, batch-size invariant). Under delayed feedback ($\Delta t_{\text{stale}} > 0$), **MacKay (1992) predictive lag tempering** scales predictive logits by $(1 + \frac{\pi}{8}\sigma_{\text{blind}}^2)^{-1/2}$ using the causal disagreement variance between fast and medium global recalibrators—an exact no-op when feedback is immediate ($\Delta t_{\text{stale}} = 0$) or the stream is stationary.

### 2.4 Instant Rollback & Bit-Exact Selective Machine Unlearning

Because the base model weights are never touched:
- **`disable()`** reverts to the exact audited frozen model in $O(1)$ (`max_abs_diff = 0.0`).
- **`evict(sample_ids, exact_interleaved=True)`** deletes specified rows from the sliding window, refits global recalibrators with tight post-clip convergence (`1e-11`), and causally replays surviving post-eviction batch scores—achieving **bit-exact (`< 1e-10`) equivalence to a clean oracle** for *both* immediate tail poisoning and delayed/interleaved poisoning (`clean1 → poison → clean2 → evict`).

---

## 3. Experimental Protocol & Empirical Results

All experiments follow a **strictly causal prequential protocol**: at batch $t$, every method predicts $\hat{y}_t$ *before* observing labels $y_t$ (or after an explicit settlement lag $D$); zero test-time peeking is permitted, and U-RMA uses **one fixed zero-tuning default configuration** throughout while baselines (`Online LoRA`, `ER-LoRA`, `Online Linear Head`, `kNN-LM`, `Tip-Adapter`, `TENT`) are given generous hyperparameter sweeps.

### 3.1 Summary Verdict Across All Four Paradigms

| Benchmark Family & Model | U-RMA vs. All Frozen-Model Baselines | U-RMA vs. Best Tuned Backprop / Re-Run Baseline | Key Quantitative Result |
| :--- | :---: | :---: | :--- |
| **LLM 1 — `FinBERT`** (Formal News $\to$ FinTwit + Abrupt `$` Flip) | **WINS (#1)** | **WINS (#1)** | `#1` NLL (`0.5210` vs. LoRA `0.5388`, ER-LoRA `0.5286`); **`>90%` less forgetting** (`-1.0` pp vs. `-10.9` pp); **$2.5\times$** LoRA on abrupt `$` flip (`35.2%` vs. `14.3%`). |
| **LLM 2 — `Qwen2.5-1.5B-Instruct`** (1.54B Decoder LLM, Colab T4) | **WINS (#1)** | **TIES F1 ($2.3\times$ cheaper)** | **`+20.9` pp** over Frozen (`60.4% → 81.3%`); ties tuned LoRA F1 (`0.7809` vs. `0.7810`); beats LoRA transfer (`79.5%` vs. `78.5%`); **`3.1` vs. `7.0` GB VRAM** (0 backprop). |
| **LLM 3 — Delayed Feedback (`D=20`)** (CivilComments & FinTwit) | **WINS (#1)** | **WINS (#1)** | Beats Online LoRA on both streams (`0.2853` vs. `0.3365` and `0.5444` vs. `0.5878` NLL). |
| **Poisoning & Unlearning (`N=200`–`1,000`)** (FinBERT, TabPFN, CLIP) | **WINS (#1)** | **CRUSHES** | `evict()` snaps back bit-exactly (`73.4%`, `5.93e-11`, `86 ms`); LoRA Approx-GA collapses to `2.0%`. |
| **TFM — `TabPFN-v2`** (8 Real Streams, `204,831` Rows) | **WINS (8/8 Frozen, 6/8 SW)** | **2nd ($1.9\times$ faster)** | `-26.5%` mean drifting error; beats Sliding TabPFN `6/8` at **$1.7\text{--}2.5\times$ speed**; beats `LGBM+Leaf-RMA` `5/8`; **0 harm** on `2/2` stationary controls. Anchored-SW hits `-28.9%` at `1.89×` GPU latency. |
| **LLM 4 — `ToxicBERT`** (Real CivilComments Policy Switch) | **WINS (#1)** | **LOSES AUROC (`-3.5` pp)** | Captures 99% of LoRA NLL (`0.2678` vs. `0.2659`) at **$47.3\times$ faster updates** (`1.75` vs. `82.9 ms/b`) & better retention (`0.875` vs. `0.829`), but LoRA wins AUROC (`0.786` vs. `0.751`) via attention reshaping. |
| **VLM — `CLIP ViT-B-32`** (Office-Home, CIFAR-100-C, S20 Flip) | **WINS (#1, $3\times$ on S20)** | **LOSES (`-1.7` to `-12.1` pp)** | `#1` frozen VLM adapter (`22.0%` vs. Tip-Adapter `6.3%` / kNN-LM `7.1%` on S20), but white-box `OnlineLoRA+Replay` wins pixel corruptions (`43.9%` vs. `31.8%`). |
| **GBDTs — LightGBM/CatBoost/XGBoost** (23 Tabular & Real Finance Streams, `v0.3`–`v0.4`) | **WINS (23/23 vs. Frozen)** | **WINS vs. River & CapyMOA** | Beats `River ARF/SRP/AMF` (`0.315` vs. `0.353` mean LL; `7/7` clean regression sweep) and Java `CapyMOA SGBR/SOKNL/SGBT` by **`-12%` to `-18%` RMSE** at **`3.3\text{--}5.3\times$ faster CPU speed**. |

---

### 3.2 Track 2 (Flagship): Large Language Models & Text Classifiers

We evaluated three production Transformers on real non-stationary streams: (1) **`ProsusAI/finbert`** shifting from formal financial news (`auditor_sentiment`, native clean retention domain) to deterministically shuffled `FinTwit` (`n=4,000`) plus an abrupt localized `$` cashtag slice flip; (2) **`unitary/toxic-bert`** under a 100% real non-monotone moderation policy switch on `google/civil_comments` (Phase 1: `toxicity >= 0.5` $\to$ Phase 2: `identity_attack >= 0.15 | threat >= 0.15`); and (3) **`Qwen/Qwen2.5-1.5B-Instruct`** (1.54B, 28 layers, Colab T4 FP16) using zero-shot prompted next-token verbalizer logits.

#### Table 1: `Qwen/Qwen2.5-1.5B-Instruct` (Colab T4 FP16, FinTwit `n=1,600` + Formal Auditor Transfer `n=969`)

| Method | FinTwit Acc ↑ | FinTwit F1 ↑ | FinTwit NLL ↓ | Auditor Acc ↑ | Auditor F1 ↑ | Update / Total (ms/b) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen Zero-Shot Base | 60.38% | 0.6070 | 1.5407 | 69.97% | 0.7191 | 0.0 / 174.3 | **3,109 MB** |
| Global-Recal-Only | 71.19% | 0.6288 | 0.6165 | 67.60% | 0.5109 | — | 3,109 MB |
| kNN-LM (best of 24 configs) | 77.06% | 0.7487 | 0.5274 | 76.88% | 0.7624 | — | 3,109 MB |
| Online Head-Only (best `lr=5e-4`) | 80.87% | 0.7690 | 0.5359 | 79.26% | 0.7651 | — | 3,109 MB |
| Online LoRA (`lr=5e-5`) | 73.50% | 0.6746 | 0.6534 | 77.81% | 0.7472 | 426.7 / 613.2 | 7,027 MB |
| Online LoRA (`lr=2e-4`) | 79.50% | 0.7395 | 0.5157 | 78.84% | 0.7557 | 470.8 / 680.4 | 7,027 MB |
| Online LoRA (`lr=5e-4`, oracle best) | **82.44%** | **0.7810** | **0.4417** | 78.53% | 0.7457 | 472.8 / 682.6 | 7,027 MB |
| **U-RMA (`last_token`, zero-tuning)** | **81.31%** | **0.7809** | **0.4617** | **79.46%** | **0.7691** | **CPU / ~210** | **3,109 MB** |

#### Table 2: `ProsusAI/finbert` Adaptation vs. Catastrophic Forgetting & Abrupt `$` Cashtag Flip (RTX 3090)

| Method | FinTwit Acc ↑ | FinTwit NLL ↓ | Auditor Ret. Acc (Δ vs. Frozen) | Auditor Ret. NLL | Abrupt `$` Flip Late Acc ↑ | Abrupt P2 NLL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen FinBERT | 72.38% | 0.6929 | 89.27% (0.0 pp) | 0.2866 | 10.99% | 0.9631 |
| Global-Recal-Only | 76.52% | 0.5867 | 91.12% (+1.9 pp) | 0.2988 | 6.59% | 0.7529 |
| Online Head-Only (best) | 76.60% | 0.5965 | 90.61% (+1.3 pp) | 0.3173 | 13.19% | 0.7418 |
| kNN-LM (best of 12) | 79.40% | 0.5211 | 89.27% (0.0 pp) | 0.2789 | 34.07% | 0.6928 |
| Online LoRA (best of 5: `5e-4`) | 79.75% | 0.5388 | **78.33% (-10.9 pp)** | **0.5302 (+85%)** | 14.29% | 0.7291 |
| ER-LoRA (best of 3, 512 replay) | 79.97% | 0.5286 | **79.98% (-9.3 pp)** | **0.4480 (+56%)** | — | — |
| **U-RMA (default)** | **79.85%** | **0.5210** | **88.24% (-1.0 pp)** | **0.3109** *(src-ctr: **0.2902**)* | **35.16%** | **0.6364** |

- **Delayed feedback (`D=20` batches / 640 rows):** U-RMA degrades far more gracefully than Online LoRA (`CivilComments`: `0.2853` vs. `0.3365` NLL; `FinTwit`: `0.5444` vs. `0.5878` NLL).
- **Honest white-box trade-off (`ToxicBERT`):** On the non-monotone CivilComments policy switch, `Global-Recal-Only` collapses (`AUROC 0.6785`, `F1 0.000`). U-RMA reaches `NLL 0.2678 / AUROC 0.7507` at **`47.3×` faster updates** (`1.75` vs. `82.86 ms/b`) and stronger original-policy retention (`0.8751` vs. `0.8290`), whereas tuned `Online LoRA (1e-3)` extracts `+3.5` pp higher AUROC (`0.7859`) by modifying attention patterns.

---

### 3.3 Track 3: Tabular Foundation Models (`TabPFN-v2` on 8 Real Streams, `204,831` Rows)

TabPFN-v2 performs in-context tabular inference via a frozen context window (`n_ctx=2,000`, KV-cached). Re-fitting TabPFN-v2 on a sliding window every batch (`Sliding TabPFN-v2`) doubles GPU latency and forgets earlier regimes on stationary streams. We benchmarked zero-tuning U-RMA against `Frozen TabPFN-v2`, `Global-Recal`, `Online Linear Head` (4-LR sweep), three `Sliding TabPFN-v2` windows (`W ∈ {500, 1000, 2000}`), `Anchored-SW (1k old + 1k new)`, and `LGBM + Leaf-RMA (v0.4)` across 4 binary and 4 regression streams (including 2 real financial streams with strict 5d/24h settlement lags and 2 zero-drift controls):

#### Table 3: `TabPFN-v2` Across 8 Real Tabular & Financial Streams (LogLoss ↓ Binary / RMSE ↓ Regression)

| Method | `electricity` (LL) | `bank_mkt` (LL) | `eq_tail_risk` (LL, 5d) | `house_16H` *(0-drift)* | `bike_share` (RMSE) | `us_eq_vol` (RMSE, 5d) | `crypto_vol` (RMSE, 24h) | `elevators` *(0-drift)* | Mean Drift Δ | Latency (ms/b) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen TabPFN-v2 (KV) | 0.5549 | 0.6973 | 0.5829 | 0.2481 | 108.86 | 0.5750 | 0.5843 | 1.9908 | 0.0% | 587 |
| Global-Recal-Only | 0.5240 | 0.2629 | 0.5487 | 0.2483 | 67.59 | 0.5663 | 0.5029 | 1.9847 | -21.2% | 602 |
| Online Linear Head (best) | 0.5349 | 0.2935 | 0.5483 | 0.2481 | 70.46 | 0.5587 | 0.4910 | 1.9533 | -19.0% | 595 |
| **U-RMA (Embed/Cos)** | 0.4764 | 0.2546 | 0.5323 | 0.2476 | **59.50** | 0.5262 | **0.4788** | **1.9445** | -25.4% | 1,180 |
| **U-RMA (RelWt-Raw/Euc)** | **0.4597** | 0.2548 | **0.5300** | **0.2468** | 64.73 | **0.5074** | 0.4819 | 1.9730 | **-26.5%** | **637** |
| Sliding TabPFN (`W=2000`) | 0.5285 | **0.2314** | 0.5501 | 0.2527 *(+1.9%)* | 55.77 | 0.5538 | 0.5343 | 1.9791 | -23.1% | 1,191 |
| Anchored-SW (`1k+1k`) | 0.5270 | 0.2342 | **0.5228** | 0.2487 | **52.68** | **0.4852** | **0.4393** | 1.9933 | **-28.9%** | 1,202 |
| `LGBM (Full) + Leaf-RMA` | 0.4639 | 0.2597 | 0.5109 | 0.2554 | 61.40 | 0.4649 | 0.4440 | 2.6016 | — | CPU |

- **Pareto efficiency & zero-drift safety:** `TabPFN-v2 + U-RMA (RelWt-Raw/Euc)` adds only **`+16 to +56 ms/b`** CPU overhead onto KV-cached TabPFN-v2 (`1.67×–2.54×` faster than `Sliding W=2000` / `Anchored-SW`), beats all 3 `Sliding TabPFN-v2` windows on `6/8` datasets, beats `LGBM (Full) + Leaf-RMA` on `5/8` datasets (`elevators` by `-25.3%`!), beats `LGBM + Leaf-RMA` on `3/4` streams in a `n_init=500` cold-start crossover, and achieves **`#1` overall with zero harm on both stationary controls** (where Sliding TabPFN degrades up to `+13.9%`).
- **Exact unlearning:** `evict()` matches clean oracles to `0.00e+00 – 2.72e-14` in `6.4–16.4 ms` (**`7.4×–38.1×` faster** than Sliding TabPFN GPU refit), while Online Linear Heads retain permanent poison contamination.

---

### 3.4 Track 1: Vision-Language Models (`CLIP ViT-B-32`) — Honest White-Box Falsification & Frozen SOTA

We tested frozen `CLIP ViT-B-32` on **Office-Home** (15.6k images, 65 classes, 4 domains), **CIFAR-100-C** (severe Gaussian noise / defocus blur / sensor tint), **CIFAR-100 Localized Concept Shift** (20/100 fine-grained classes swapped, 80/100 intact), and **sustained label poisoning (`N=1,000`)**.

#### Table 4: `CLIP ViT-B-32` Across Domain Shift, Pixel Corruptions, Localized Concept Flips, and Sustained Poisoning

| Method | Office-Home Shifted Acc / NLL | CIFAR-100-C Mean Acc / NLL | S20 Concept Flip (Shifted-20 / Intact-80) | Sustained Poison `N=1,000` (During $\to$ Unlearned) |
| :--- | :---: | :---: | :---: | :---: |
| Frozen CLIP | 77.57% / 0.828 | 27.20% / 3.281 | 5.76% / 65.27% | 73.40% (clean ref) |
| Tip-Adapter-Norm (best of 6) | 80.00% / 0.736 | 27.31% / 3.272 | 6.28% / 66.81% | — |
| kNN-LM (`l=0.5`, best of 3) | 81.71% / 0.830 | 30.09% / 3.211 | 7.07% / 69.41% | — |
| Online Linear Head (best `3e-2`) | 81.36% / 0.683 | 31.28% / 2.986 | 15.45% / 71.82% | — |
| **U-RMA (default / `no_global`)** | **81.24% / 0.694** | **31.75% / 2.903** | **19.11% (`21.99%`) / 72.25%** | **0.80% $\to$ 73.40% (`5.93e-11`, `86 ms`)** |
| Online LoRA (`lr=3e-4`, +Replay) | **82.78% / 0.621** | **43.89% / 2.213** | **25.13% (`lr=1e-3`: 34.03%) / 79.36%** | **3.00% $\to$ 2.00% (`NLL 5.256`, GA fails)** |
| Online LoRA (`lr=3e-3`, 3× LR cliff) | **58.03% / 1.591** | **1.44% / 4.664** | **3.66% / 4.14%** | Collapsed |

**Honest scientific takeaway:** When full white-box ViT backpropagation, GPU training memory (`2.8–3.7 GB`), replay storage, and oracle LR tuning are available, **`Online LoRA + Replay` decisively outperforms every frozen-feature method on pixel-level corruptions (`+12.1` pp)** because frozen CLIP loses visual signal before $\phi(x)$ is extracted. However, when the VLM backbone is frozen/black-box, when LR cliffs cannot be tolerated (`3×` LR crashes LoRA to `1%–4%`), or when poisoned data must be unlearned (`73.4%` vs. `2.0%`), **U-RMA is the #1 frozen VLM adapter**—beating `Tip-Adapter-Norm` and `kNN-LM` by **`3.1×–3.5×`** on localized concept flips (`21.99%` vs. `6.28% / 7.07%`).

---

### 3.5 Cross-Paradigm Baseline: Frozen GBDTs & Real Financial Markets (`v0.3`–`v0.4`)

For completeness, on tabular GBDTs (LightGBM, CatBoost, XGBoost), the same residual-memory mechanism (operating over leaf co-occurrence + gain-weighted continuous kernels) achieves:
- **Streaming tabular SOTA (`16` OpenML/real streams):** `0.3153` mean LogLoss vs. `River SRP 0.3534` and `River ARF 0.3770`; **`7/7` undefeated clean sweep** on real temporal regression (`-49.6%` RMSE on `Bike_Sharing_Demand`, `-18.6%` on `NYC_Yellow_Taxis`); **`21/21` model-agnostic wins** across LightGBM, CatBoost, and XGBoost.
- **Real financial markets (`7` institutional streams, 2010–2026, strict 5d/24h settlement lags):** Outperforms Java **`CapyMOA SGBR / SOKNL / SGBT`** on Colab OpenJDK 21 by **`-12.4%` to `-18.0%` RMSE** at **`3.3×–5.3×` faster CPU speed** (`0.62–0.92 ms/row`), cuts COVID-2020 and Fed-2022 volatility shocks by `-12.2%` and `-6.9%`, and—paired with `DelayedSafetyEnvelope`—eliminates `97%` of efficient-market noise harm on low-SNR equity alpha (`0.6931` vs. Frozen `0.6929`, highest AUC `0.5086`, vs. `CapyMOA SGBT 3.3826`).

---

## 4. Unifying Scientific Discovery: The Cross-Modality Decision-Axis Collapse Law

Auditing our three foundation-model tracks side by side revealed a **single quantitative geometric law** governing when *any* frozen representation $\phi(x)$ can support localized residual repair:

> **The Decision-Axis Collapse Law.** A frozen representation $\phi(x)$ unlocks localized Pseudo-Huber IRLS if and only if $\phi(x)$ preserves meaningful variance **orthogonal to the frozen decision axis $m_0(x)$**—quantified jointly by high participation-ratio effective rank $\text{PR}(\phi) = \frac{(\sum \lambda_k)^2}{\sum \lambda_k^2}$ and low linear predictability $R^2(m_0 \to \phi)$ (plus non-degenerate pairwise cosine spread). Supervised low-rank classification bottlenecks collapse $\phi(x)$ onto $m_0(x)$, restricting memory to global recalibration; tapping one layer upstream—or using multi-bin/contrastive/input geometry—restores orthogonal coordinates and unlocks full localized drift repair.

| Foundation Model | Tapped Layer $\phi(x)$ | $\text{PR}(\phi)$ | $R^2(m_0 \to \phi)$ | Regime & Verified Empirical Consequence |
| :--- | :--- | :---: | :---: | :--- |
| `TabPFNClassifier` (1D logit head) | Penultimate emb | `1.87–3.78` | `0.583–0.798` | **Collapsed** $\to$ global recal only; raw tabular features (`R²=0.011–0.115`) unlock `87.5%` local IRLS weight at `2×` speed |
| `FinBERT` / `ToxicBERT` | `pooler` (`tanh`) | `2.14–2.83` | `0.653–0.836` | **Collapsed** $\to$ FinBERT drops to `77.4%` (near Global-Only `76.5%`) |
| `Qwen2.5-1.5B-Instruct` | `mean_pool` (static prompt) | `4.93` | `0.045` *(cos=0.968)* | **Prompt-dominated** $\to$ drops `-3.9` pp vs. `last_token` |
| **`TabPFNRegressor`** (multi-bin Riemann) | Penultimate emb | **`3.64–14.40`** | **`0.185–0.419`** | **Uncollapsed** (same backbone, wider head!) $\to$ `Embed/Cos` wins `3/4` (`bike_sharing -7.7%`, `elevators -1.4%`) |
| **`FinBERT` / `ToxicBERT`** | Pre-pooler `cls` / `mean` | **`4.35–21.12`** | **`0.190–0.468`** | **Uncollapsed** $\to$ `#1` NLL (`0.5210`), beats LoRA & ER-LoRA, `>90%` less forgetting |
| **`Qwen2.5-1.5B-Instruct`** | `last_token` hidden | **`11.32`** | **`0.352`** | **Uncollapsed** $\to$ `+20.9` pp Acc, ties LoRA F1 at `2.26×` less VRAM |
| **`CLIP ViT-B-32`** | Contrastive image emb | **`49.8–52.1`** | **`0.534–0.649`** | **Uncollapsed** $\to$ `92–99%` local IRLS weight, `3.1×–3.5×` Tip-Adapter/kNN-LM on S20 |

**Practical significance for researchers:** Before deploying any frozen-model adapter, computing $\text{PR}(\phi)$ and $R^2(m_0 \to \phi)$ on a single unlabeled calibration batch immediately diagnoses whether the chosen tap point will support localized repair—turning representation selection from trial-and-error into a measurable diagnostic.

---

## 5. Significance & Where Drawbacks of Existing Methods Make U-RMA a Clear Winner

U-RMA is **not** a universal replacement for full backpropagation when pixel/attention feature extractors themselves break (e.g., severe camera blur on CLIP). Instead, it is a **decisive winner** in high-value real-world domains where the failure modes of `Online LoRA`, retraining, and `kNN-LM` are deal-breakers:

1. **Regulated Finance, Credit Risk, Insurance, and Healthcare Diagnostics:**
   - *Why competitors fail:* Model Risk Management (SR 11-7 / EU AI Act) forbids silent online weight mutation (`Online LoRA`, `LGBM.refit`, `CapyMOA`), and periodic full retraining re-triggers weeks-long validation cycles while chasing short-term market noise (`+5%` to `+39%` worse RMSE in our finance suite).
   - *Why U-RMA wins:* Base model weights stay cryptographically identical; every adjustment is bounded, auditable (top-$k$ historical cases + effective neighborhood size $N_{\text{eff}}$), reversible in $O(1)$ (`disable()`), and provably stable under multi-day settlement delays.
2. **Small "System 1" Decision Models, Gateways & Guardrails (`22M–2B` Encoders and Prefill-Only Deciders):**
   - *The 2026 production reality:* Real-world LLM routers, prompt-injection detectors, RAG faithfulness verifiers, and safety guardrails no longer run on 70B LLMs—they run on **15–40 ms frozen small models**: sub-400M encoders (`ModernBERT`, `DeBERTa-v3`, Meta `Llama Prompt Guard 2` `22M/86M`, `LettuceDetect` / `TinyLettuce` `17M–68M`), non-autoregressive System 1 deciders (`Laya` `322M–421M`, hosted `Jev`, `vLLM Semantic Router` `d3-lite` `0.85B` / `Vela`, Cloudflare `Clef-flash`), and sub-2B streaming guardrails (`Qwen3Guard-Stream 0.6B`, `Llama-Guard-3-1B`, `ShieldGemma 2B`).
   - *Why competitors still fail despite small model size:* The bottleneck is **not** 70B GPU VRAM—it is serving architecture, localization, and safety. These models execute inside **frozen Rust/ONNX gateways** (`vLLM Semantic Router`, `LiteLLM`, `AgentGateway`), **edge workers**, or **hosted APIs** (`Jev` cannot be fine-tuned at all; `Laya` omits continuous learning). Static routers degrade sharply on unseen repositories/tenants (`CodeRouterBench` 2026), standalone prompt-injection classifiers drop steeply on novel indirect agentic attacks (`7%–37%` in LODO evaluations), and **non-autoregressive encoders cannot be few-shot prompted** without breaking their `15–35 ms` latency budget. Maintaining thousands of per-repo or per-tenant fine-tuned/LoRA checkpoints is operationally infeasible and risks catastrophic forgetting (`-10.9` pp on FinBERT).
   - *Why U-RMA wins ("System 1.5 Episodic Memory"):* One shared frozen `Laya` / `ModernBERT` / `Prompt Guard 2` / `d3-lite` container serves **thousands of isolated `~5 MB` per-tenant or per-repo CPU memories** at `<0.5–2 ms` overhead, enabling sub-second hot-patching of zero-day jailbreaks, false positives, or silent upstream LLM regressions—with zero-harm guarantees on intact traffic and instant rollback.
3. **Adversarial, Crowdsourced, and Legally Revocable Streams (Fraud, Content Moderation, GDPR/CCPA):**
   - *Why competitors fail:* Parametric models (`Online LoRA`, online linear heads, streaming trees) permanently entangle poisoned labels or revoked user data into weights; gradient-ascent unlearning catastrophically degrades accuracy (`2.0%` on Office-Home).
   - *Why U-RMA wins:* `evict(sample_ids)` deletes offending records in milliseconds with mathematically verified bit-exactness (`< 1e-10`).
4. **High-Uptime Stationary-Majority Production Systems:**
   - *Why competitors fail:* Streaming ensembles (`River ARF/SRP`, `Sliding TabPFN-v2`) and uncalibrated `kNN-LM` pay a constant variance tax on calm days (`+1.9%` to `+13.9%` on `house_16H`, `+136%` on `elevators`).
   - *Why U-RMA wins:* The explicit frozen base vertex and Pseudo-Huber near-zero L2 regime guarantee **zero harm across every stationary control tested** (`house_16H`, `nomao`, `elevators`, `FinBERT P1`, `CLIP P1`).
5. **Delayed & Partial (Bandit) Feedback Decision Systems (Coding-Agent Harnesses, Ad-Tech, Macro Risk):**
   - *Why competitors fail:* In coding-agent routing or early-stopping (e.g., *"did the agent already produce a passing patch?"*), CI verification arrives minutes late, and direct routing only reveals the outcome of the *chosen* model (bandit feedback). Online SGD (`Online LoRA`, `Head-Only`) destabilizes under stale or selective labels.
   - *Why U-RMA wins:* Nonparametric time-decayed memory updates are order-invariant to arrival lag, and MacKay lag tempering explicitly widens uncertainty during blind windows (already lifting `OpenSWETraces` Solve@40%Cost from `57.8% → 67.3%` under localized slice regression and `57.8% → 66.3%` under bandit+lag feedback in preliminary Phase 1 tests; `docs/DECISION_MODEL_RMA_PROGRAM.md`).

---

## 6. Where Should We Test Next? Highest-Leverage Opportunities (2026-Accurate Roadmap)

Our falsification audits—grounded in the real 2026 production ecosystem of small System 1 decision models and frozen enterprise backbones—sharpen the roadmap into **five concrete next bets**, ranked by real-world utility and scientific uniqueness:

1. **"System 1.5" Episodic Memory for Small Decision Models & Guardrails (Highest Near-Term Impact):**
   - *Test next:* Benchmark U-RMA on frozen **`convaiinnovations/laya`** (`322M–421M`), **`vLLM-SR d3-lite` (`0.85B`)**, **`ModernBERT`** / **`Llama Prompt Guard 2` (`86M`)**, and **`Qwen3Guard-Stream` (`0.6B`)** across:
     1. **Coding-agent early-stopping** (`musacim/termination-lag-trajectories`, `2,400` runs across 3 LLMs & 2 harnesses with delayed CI test verification—measuring turns/tokens saved vs. solved tasks sacrificed);
     2. **Indirect prompt-injection & novel jailbreak shift** (LODO evaluation testing sub-second hot-patching + adversarial feedback `evict()`).
   - *Key algorithmic upgrade:* Preliminary Phase 1 tests on `768–1024D` encoder spaces (`RouterBench` organic shift) showed that 2-parameter Platt recalibration is too coarse for broad linear semantic drift. Adding a **frozen-anchored Ridge-Logistic Linear Residual Expert** ($m_0(x) + w_t^\top \phi(x) + b_t$) into U-RMA's SafeBayes bank—alongside **bandit-safe UCB / propensity residual weighting** for partial-feedback routing—captures both broad linear domain shifts and sharp local cluster exceptions while preserving zero-harm abstention.
2. **Decoupled Black-Box Hosted Decision APIs (e.g., `Jev` + Tiny Local CPU Embedder):**
   - *Test next:* Evaluate **decoupled $(\phi, m_0)$**, where $\phi(x)$ comes from a cheap local `22M–33M` CPU embedder (e.g., `bge-small` / `ModernBERT-embed`) and $m_0(x)$ comes from a completely closed hosted System 1 or LLM API (`Jev`, commercial guardrails, or closed logprob endpoints) where hidden states and gradients are physically inaccessible.
   - *Real-world utility:* Proving decoupled $(\phi, m_0)$ works turns U-RMA into a drop-in adaptation sidecar for *any* SaaS AI endpoint without vendor lock-in or hidden-state access.
3. **Hybrid Fast-Loop / Slow-Loop Continual Architecture (`U-RMA` + Triggered Offline `LoRA` / Retraining):**
   - *Insight from Track 1 (CLIP) & `insects_gradual`:* U-RMA dominates **fast, safe, reversible local repair**, while white-box `LoRA` / retraining dominates **slow representation repair** when input features themselves break (e.g., camera optics corruption or permanent boundary rotation).
   - *Opportunity:* Deploy U-RMA as the real-time shock absorber inside an inference gateway (`vLLM Semantic Router` / ONNX) and use persistent weight on U-RMA's `escape` expert as a principled trigger for offline, audited LoRA/GBDT retraining—resetting the memory upon validated promotion (`Wt-Retrain + RMA` already achieved `9/9` wins on streaming tabular).
4. **Sub-Millisecond Gateway Serving (`HNSW`/`FAISS`) & Automated Layer Selection (`auto_select_layer()`):**
   - *Engineering opportunity:* Wrap our **Decision-Axis Collapse Law** ($\text{PR}(\phi)$, $R^2(m_0 \to \phi)$) into an automatic `auto_select_layer(model, X_calib)` diagnostic (plus causal source-mean centering for anisotropic cosine spaces) so engineers never accidentally tap a collapsed pooler layer, and add optional `HNSW`/`FAISS` indexing so U-RMA adds `< 0.5 ms` CPU latency next to `15–35 ms` small decision models and `< 0.05 ms` for high-QPS tabular/ad-tech serving.
5. **Formal Theory & Cross-Sectional Ranking / Structured-Action Extensions:**
   - *Theory:* Extend our mechanized Lean 4 `FrozenAdaptiveMixture` / `BinaryLossBudget` ($\le \ln 2$ regret) proofs (`theory/`) to batched, $D$-delayed `DelayedSafetyEnvelope` streams and asymmetric decision-utility regret bounds for `Choice`/`Noul` routing.
   - *New tasks:* Extend `RepresentationAdapter` from classification/regression to **cross-sectional learning-to-rank** (quant portfolio sorting, RAG document rerankers like `bge-reranker` / `ModernBERT-reranker`) and **agentic tool-selection logits** (reversible procedural memory for tool-calling harnesses without prompt bloat).


---

## 7. Reproducibility & Artifacts

Every figure and table in this draft corresponds directly to committed scripts and JSON logs in this repository (`pytest -v`: **35/35 passing**):
- **Core engine:** `src/residual_memory_adapter/universal.py` (`RepresentationAdapter`, `exact_multiclass_irls_step`), `src/residual_memory_adapter/online.py`, `src/residual_memory_adapter/mixture.py`.
- **Track 2 (LLM):** `benchmarks/foundation/llm/{README.md, results_llm_killtest.json, results_qwen25_1p5b.json, results_delayed_and_geom.json}`.
- **Track 3 (TFM / TabPFN-v2):** `benchmarks/foundation/tfm/{README.md, results_tfm_killtest.json, results_coldstart_crossover.json, fig_tfm_killtest.png}`.
- **Track 1 (VLM / CLIP):** `benchmarks/foundation/vlm/{README.md, results_officehome.json, results_cifar100.json, results_ablations.json, sustained_poison_results.json}`.
- **GBDT & Finance (v0.3–v0.4):** `benchmarks/tabular/streaming/`, `benchmarks/tabular/finance/`, `theory/` (Lean 4 proofs).
