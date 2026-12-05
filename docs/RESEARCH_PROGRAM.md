# MNMK Research Program, Technical Audit & Falsification Roadmap

**Date:** December 2026  
**Baseline Codebase:** `mnmk v0.1.0` (`src/tree_kernel_newton/core.py`, `src/tree_kernel_newton/multiscale.py`)  
**Compute Envelope Constraint:** All primary development, ablation, and benchmark experiments must run comfortably on a single CPU workstation or a single Google Colab / Gemini AI Pro instance (zero multi-node pretraining).

---

## 1. Current State of the Code (`v0.1.0` Audit)

### 1.1 Architecture Separation
The repository ships two distinct components that must be evaluated separately:

1. **`MNMKernel` / `TreeKernelNewton` (`src/tree_kernel_newton/core.py`)** — the core closed-form post-processor for any fitted $K$-fold binary GBDT ensemble (LightGBM, CatBoost, XGBoost):
   - Extracts a supervised product kernel combining leaf co-occurrence $K_{\text{tree}}(x, x_i) = \frac{1}{T}\sum_t \mathbb{I}[\ell_t(x) = \ell_t(x_i)]$ and gain-weighted anisotropic continuous distance $D_a^2(x, x_i)$.
   - Uses a 96-dim Rademacher Johnson–Lindenstrauss (JL) projection (`_jl_leaf_embed`) to shortlist top-$k_{\text{tree}} \cup k_{\text{cont}}$ candidates ($M \le 192$), then evaluates exact $K_{\text{tree}}$ and $D_a^2$ on the shortlist.
   - Applies a single damped local Newton–Raphson step on out-of-fold residuals $g_i = y_i - p_{0,i}$ and Hessians $h_i = \max(p_{0,i}(1-p_{0,i}), 10^{-4})$.
   - Selects $(\text{isig}, \kappa, \lambda)$ via fold-$k$-masked nested OOF CV and gates activation with a one-sided paired Diebold–Mariano (DM) test ($p < 0.05$).
2. **`TKRClassifier` (`src/tree_kernel_newton/multiscale.py`)** — a full multi-model stack combining 4-fold LightGBM, `TreeKernelNewton`, and a pure-NumPy Periodic-Embedding SwiGLU MLP (`_PLRSwiGLUExpert`) via cross-fitted non-negative affine log-odds stacking (`fit_convex_fusion`).

### 1.2 What the `v0.1.0` Benchmark Proves — and Does Not Prove
- **Proves:**
  - Across 8 unseen OpenML-CC18 / Grinsztajn binary datasets (`0.00%` exact duplicates), standalone `TreeKernelNewton` achieves **3 wins / 5 exact ties / 0 losses** on both LightGBM and CatBoost, and `0/5` false positives on pure Gaussian noise.
  - The supervised tree-leaf kernel (`TreeOnly`, $\text{isig}=0$) adds real non-calibration ranking and probability signal beyond Euclidean $k$-NN (`kNNOnly`) on noisy-subspace tasks — most strongly on `sylvine` (`CatBoost + TKN`: `0.1502 → 0.1351`, $-10.0\%$ LogLoss, ROC-AUC `0.9843 → 0.9871`, active `5/5` folds).
  - Unit tests (`tests/test_tkn.py`) pass cleanly (`4 passed in 8.17s`).
- **Does Not Prove:**
  - Cross-dataset significance for standalone TKN over $D=8$ (Wilcoxon $p = 0.125$; 5/8 datasets are dormant `0/5`).
  - On `kin8nm`, gains are predominantly continuous $k$-NN (`kNNOnly == TKN-Hyb == 0.2548` vs `TreeOnly 0.2696`), and a simple PLR-MLP blend (`0.2192`) dominates both.
  - On `churn`, 2-parameter Platt scaling (`TempCal`, `0.1563`) beats `LGBM + TKN` (`0.1568`) on LogLoss (though TKN improves ROC-AUC slightly).
  - Headline `TKR-GBDT` gains on the 5 dormant datasets come entirely from the PLR-SwiGLU MLP + unconstrained affine stacking (`LogStack == TKR-GBDT == 0.2320` on `elevators`).
  - Base GBDTs in v0.1 were untuned defaults; regression, multiclass, large $n \ge 100\text{k}$, and non-IID temporal/grouped regimes were untested.

### 1.3 Known Code & Engineering Issues in `v0.1.0`
1. **Inference latency bug (`core.py:538`):** `predict_residual()` calls `_jl_leaf_embed([self.lf_ref_all_, lf_te], ...)` on **every prediction call**, rebuilding the sparse CSR matrix and re-projecting the entire training reference set from scratch instead of caching `R` and `P_ref` during `fit()`.
2. **OOD decay blind spot (`core.py:312-315`):** The smooth OOD safety envelope $\exp(-\max(\min_i D_a^2 - 4, 0))$ only triggers when `isig > 0`. In `TreeOnly` mode (`isig == 0`), extreme OOD points fall into boundary leaves and inherit unattenuated boundary residuals.
3. **Raw margin extraction (`core.py:132-157`):** CatBoost and XGBoost raw margins are reconstructed via clipped `predict_proba` (`[1e-6, 1 - 1e-6]`) instead of native `prediction_type="RawFormulaVal"` / `output_margin=True`.
4. **Hardcoded i.i.d. DM test (`core.py:507`):** `block_dm_pval` already implements HAC block standard errors (`is_timeseries=True`), but `fit()` hardcodes `is_timeseries=False` and does not accept group-aware CV / cluster-robust SEs.
5. **Memory & retrieval scaling (`core.py:244, 517`):** Exact $O(N_q N_{\text{ref}} d)$ dense BLAS products and storing `int32` leaf matrices of shape $(N, K \cdot T)$ do not scale past $N \approx 50\text{k}$ without cached projections and ANN / inverted-leaf retrieval.

---

## 2. December 2026 SOTA Positioning

To avoid investing in a red ocean, MNMK must be positioned against two 2026 frontiers:

- **Tabular Foundation Models (TabArena-v0.1 & BeyondArena, 2025–2026):**
  - On small-to-medium IID tables ($n \le 50\text{k}$), pretrained TFMs (**TabPFN-3.5 / 3.5-Thinking**, **LimiX-2-1016**, **Causilo 1.5**, **TabICLv2**, **Kumo-Tabular**, and API-only **TabPFN-4** released Dec 1, 2026) lead tuned+ensembled GBDTs by 250–400+ Elo. Competing head-to-head on static small-IID accuracy is **not** a promising frontier for a CPU tree-kernel post-processor.
  - Conversely, **BeyondArena** (*arXiv:2606.30410*, NeurIPS 2026) and **Costa et al.** (*ESANN 2026*, *arXiv:2605.28554*) highlight where current SOTA remains unsatisfying:
    1. **Non-stationary production streams & localized drift** on frozen, audited LightGBM/CatBoost/XGBoost pipelines (where SGBT/CapyMOA requires replacing GBDTs with Hoeffding trees, `DyGB`/`LGBM.refit` mutates production model binaries, global recalibration misses slice drift, and KDD 2026 *In-Context Stream Mining* requires GPUs).
    2. **Conditional calibration & subgroup reliability** ("high AUC, low reliability" for both TFMs and GBDTs, which 1D Platt/temperature scaling cannot fix).
    3. **Open-source large-scale ($>100\text{k}$ rows), grouped, and CPU-constrained production environments.**
- **Direct Tree-Kernel / Streaming Sibling Literature to Cite & Benchmark Against:**
  - *Static tree kernels:* Local Linear Forests (Friedberg et al., 2020, `grf`), RF-GAP (Rhodes et al., TPAMI 2023), TREX/TreeSim (Brophy), **MoDeVa 2.0** (Sudjianto & Zhang, May–July 2026: `residual_gnw`, `DirectRS`, `FuseKernel`), LightGBM `linear_tree=True`.
  - *Online/streaming GBDTs:* SGBT / SGBR (`CapyMOA`, Gunasekara et al. 2024–2025; `Irithyll`), `DyGB` / `InplaceOnlineGBDT` (Lin et al., 2025–2026), Temporal Boosting (Mastercard, CODS 2025), In-Context Stream Mining (Lourenço, Gama et al., KDD 2026).

---

## 3. Three-Way Falsification Showdown (Dec 2026 Experiments)

Before committing engineering effort, we ran reproducible falsification experiments (`benchmarks/falsification/`) designed to **disprove** three candidate breakthrough directions on real OpenML datasets. All experiments ran on pure CPU in minutes.

### 3.1 Summary Verdict

| Candidate Direction | Falsification Test | Outcome | Verdict |
| :--- | :--- | :--- | :--- |
| **Option 1: Online Localized Drift-Repair Memory for Frozen GBDTs** | Tests A → A2 → A3 on `electricity` (0-delay & 24h lag), `airlines` (40k), `churn` (localized 20%-slice burst), and shuffled `house_16H` (0-drift control) | **Massive win** after diagnosing & fixing 1-step Hessian collapse with Global Recal + 4-step Exact Local IRLS + Online Prequential Shrinkage Gate | **PRIMARY FLAGSHIP** |
| **Option 2: Model-Agnostic Local Multicalibration (after Global Platt)** | Test C on `sylvine`, `kin8nm`, `churn`, `elevators` for both LightGBM and Neural MLP (auxiliary forest) | Dormant on 3/4 GBDTs after Global Platt (wins on `kin8nm`); strong **-9.6% to -11.6% LL** repair on Neural MLPs (`sylvine`/`churn`) | **SECONDARY / JUDO BET** |
| **Option 3: 1st-Order Local-Linear TKN to unlock dormant sloped sets** | Test B on `elevators`, `cpu_act`, `sylvine`, `kin8nm` vs. default LGBM, `linear_tree=True`, and Tuned LGBM | **Stayed `0/3` dormant** on sloped `elevators` & `cpu_act`, where `linear_tree=True` and tuning win cleanly | **FALSIFIED (DEPRIORITIZE)** |

### 3.2 Key Discovery in Option 1 (Tests A → A2 → A3)

**Why Naive Online MNMK Failed First (Test A):**
Operating single-step local Newton directly on uncalibrated frozen margins $m_0$ lost to 2-parameter `Online Global Recal` on all 4 streams (`electricity`: `0.5301` vs `0.4988`; `churn` localized burst: `0.5461` vs `0.4450`). Two algebraic mechanisms caused this:
1. **Global shift waste:** Without stripping global drift first, the local kernel spends its capacity learning a global intercept/scale shift.
2. **Confident-margin Hessian collapse:** When a frozen GBDT predicts $m_0 = -6$ ($p_0 \approx 0.0025 \implies h_0 = p_0(1-p_0) \approx 0.0025 \ll \lambda$) and a localized slice flips to $y=1$, a single Newton step $\frac{\sum w_i(y_i - p_{0,i})}{\sum w_i h_i + \lambda}$ is damped by $>100\times$ and cannot escape the flat Hessian region.

**The Fix (Hierarchical Global Recalibration + 4-Step Exact Damped Local IRLS + Online Prequential Shrinkage):**
$$\hat{m}(x, t) = a_t m_0(x) + b_t + \alpha_t \arg\min_{r} \left[\sum_{i \in \mathcal{N}(x)} w_{\text{tree}}(x, x_i)\,\gamma^{\Delta t_i}\,\ell\!\big(y_i,\, a_t m_0(x_i) + b_t + r\big) + \frac{\lambda}{2} r^2\right]$$
where $(a_t, b_t)$ tracks global recency-weighted Platt calibration, the inner minimization is solved via 4 vectorized IRLS iterations (re-evaluating $p$ and $h$ so overconfident flipped slices move freely), and $\alpha_t \in [0, 1.2]$ is selected online on recent out-of-sample prequential predictions.

**Test A3 Adversarial Streaming Results (Frozen Base LightGBM — Zero Tree Mutation):**

| Stream | Frozen LGBM | Online Global Recal | `LGBM.refit` (every batch) | Inc-Boost (`+8 trees/5b`) | Wt-Retrain (`every 5b`) | **Frozen + MNMK-IRLS (ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `electricity` (0-delay, 36k) | 0.6375 / 0.7828 | 0.4982 / 0.8310 | 0.4911 / 0.8327 | 0.5601 / 0.8166 | 0.6277 / 0.7768 | **0.4684 / 0.8579** |
| `electricity` (24h lag) | 0.6375 / 0.7828 | 0.4974 / 0.8313 | 0.5259 / 0.8054 | 0.5386 / 0.8450 | 0.5515 / 0.7951 | **0.4665 / 0.8596** |
| `airlines` (40k flights) | 0.6144 / 0.6915 | 0.5817 / 0.7116 | 0.5824 / 0.7065 | 0.5770 / **0.7276** | 0.5881 / 0.7014 | **0.5748** / 0.7213 |
| `churn` (20%-slice burst)* | 0.5747 / 0.7427 | 0.4443 / 0.7646 | 0.4492 / 0.7934 | — | **0.3882 / 0.8583** | **0.4047 / 0.8088** *(> 1-step `0.4107`)* |
| `house_16H` (**0-drift control**) | 0.2547 / 0.9510 | 0.2548 / 0.9508 | 0.2777 / 0.9432 | **0.2495 / 0.9529** | 0.2643 / 0.9473 | **0.2537 / 0.9512** *(0 harm!)* |

*(Format: `LogLoss / ROC-AUC`. `churn` burst row from Test A2 with periodic full retrain every 10 batches. On `house_16H` shuffled zero-drift control, both `LGBM.refit` and `Wt-Retrain` suffer severe forgetting while `Frozen + MNMK-IRLS` incurs zero harm.)*

### 3.3 Test B Results (Falsification of 1st-Order Local-Linear TKN, 3-Fold CV LogLoss)

| Dataset | Def LGBM | +TKN-0th | +LL-TKN-1st | `linear_tree=True` | Tuned LGBM | Tuned +TKN-0th | Tuned +LL-TKN-1st |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `elevators` *(dormant)* | 0.2593 | 0.2593 *(0/3)* | 0.2593 *(0/3)* | 0.2568 | **0.2552** | 0.2552 *(0/3)* | 0.2552 *(0/3)* |
| `cpu_act` *(dormant)* | 0.1477 | 0.1477 *(0/3)* | 0.1477 *(0/3)* | **0.1445** | 0.1466 | 0.1466 *(0/3)* | 0.1466 *(0/3)* |
| `sylvine` *(active)* | 0.1604 | 0.1604 *(0/3)* | 0.1545 *(2/3)* | 0.1572 | 0.1585 | **0.1561** *(1/3)* | 0.1585 *(0/3)* |
| `kin8nm` *(active)* | 0.2957 | **0.2635** *(3/3)* | 0.2646 *(3/3)* | 0.2932 | 0.2957 | **0.2635** *(3/3)* | 0.2646 *(3/3)* |

### 3.4 Test C Results (Local Multicalibration After Global Platt, 3-Fold CV)

| Dataset | Base Model | Global Platt (`LL / AUC / LocalCE / WorstSlice`) | + MNMK-Repair (`LL / AUC / LocalCE / WorstSlice`) |
| :--- | :--- | :---: | :---: |
| `sylvine` | LightGBM | `0.1585 / 0.9807 / 0.0169 / 0.0648` | `0.1585 / 0.9807 / 0.0169 / 0.0648` *(dormant)* |
| `sylvine` | Neural MLP | `0.1929 / 0.9734 / 0.0197 / 0.0603` | **`0.1706 / 0.9785 / 0.0189 / 0.0565`** *(-11.6% LL)* |
| `kin8nm` | LightGBM | `0.2962 / 0.9467 / 0.0253 / 0.0748` | **`0.2648 / 0.9585 / 0.0205 / 0.0632`** *(-10.6% LL)* |
| `kin8nm` | Neural MLP | `0.2201 / 0.9709 / 0.0198 / 0.0595` | `0.2201 / 0.9709 / 0.0198 / 0.0595` *(dormant)* |
| `churn` | LightGBM | `0.1649 / 0.9173 / 0.0220 / 0.0634` | `0.1649 / 0.9173 / 0.0220 / 0.0634` *(dormant)* |
| `churn` | Neural MLP | `0.2251 / 0.9016 / 0.0272 / 0.0733` | **`0.2034 / 0.9104 / 0.0261 / 0.0765`** *(-9.6% LL)* |
| `elevators` | Both | Identical (dormant `0/3`) | Zero harm |

---

## 4. Prioritized Research Programs & Directions

### Program 1 (Primary Flagship): *CPU In-Context Residual Memory for Frozen Production GBDTs*
- **Thesis:** Production GBDTs (LightGBM, CatBoost, XGBoost) do not need tree mutation, retraining, or GPUs to adapt surgically to localized, abrupt, or gradual concept drift. A bounded, time-decayed tree-kernel IRLS memory layered on top of a frozen base model delivers **CPU-native in-context residual adaptation** with instant rollback, trivial delayed-feedback ingestion, $O(1)$ selective unlearning, case-based auditability, and zero catastrophic forgetting on stationary segments.
- **Core Research Questions to Answer:**
  1. **Zero-hyperparameter online adaptation:** Replace fixed `half_life`, `kappa`, `isig`, `lam` with a **multi-horizon exponential-weights (Hedge / BOA) meta-aggregator** over a tiny bank of $(h_m, \kappa_m, \lambda_m)$ experts (fast abrupt horizon + medium gradual horizon + slow/stationary no-op expert), updated strictly prequentially.
  2. **Generalization across tasks & base models:** Extend from binary log-loss to **regression** (closed-form weighted ridge residual mean), **multiclass softmax** (block-diagonal / per-class IRLS), and **CatBoost & XGBoost** frozen base models.
  3. **Theoretical characterization:** Formalize the confident-margin Hessian collapse of 1-step local Newton under covariate/label shift, prove convergence of damped local IRLS, and establish an anytime-valid sequential regret/safety bound relative to the frozen base + global recalibrator.
  4. **Head-to-head SOTA streaming benchmark:** Compare against **SGBT / SGBR (`CapyMOA`)**, **Adaptive Random Forest (ARF)**, **`LGBM.refit`**, **Incremental Boosting**, **Sliding-Window Full Retrain**, **Online Global Recal**, and (on a single Colab GPU) **KDD 2026 In-Context Stream Mining (TabPFN + dual-FIFO)** across 10+ real streams (`electricity`, `airlines`, `covertype`, `insects` abrupt/gradual/incremental, `rialto`, `noaa`, `BeyondArena` temporal splits) + delayed-feedback sweeps + stationary zero-drift controls.
- **Target Venues & Potential Co-Author Communities:**
  - Venues: KDD, NeurIPS, ICML, ICLR, or ECML-PKDD / JMLR.
  - Potential collaborators working on closely aligned problems: CapyMOA / SGBT streaming GBDT group (Waikato / Lamarr), In-Context Stream Mining group (Porto / MBZUAI), and BeyondArena / TabArena temporal benchmark group (Freiburg / AutoGluon).

### Program 2 (Secondary / Follow-Up): *Model-Agnostic Local Multicalibration & Conformal Repair for TFMs*
- **Thesis:** Test whether an auxiliary residual-geometry forest + MNMK-IRLS repairs the documented 2026 conditional calibration and conditional conformal coverage gaps of **TabPFN / TabICLv2 / TabM** on single-GPU Colab benchmarks (TabArena-v0.1 & BeyondArena grouped splits) without degrading ROC-AUC.
- **When to run:** After Program 1 ships; reuses the exact same cached JL + IRLS + safety-gate core.

### Program 3 (Core Library Hardening — Supports Both Programs)
- Fix `predict_residual()` JL caching (`R` and `P_ref` cached in `fit()`).
- Add native raw-margin extraction for CatBoost (`prediction_type="RawFormulaVal"`) and XGBoost (`output_margin=True`).
- Fix OOD safety when `isig == 0` (e.g., gating on effective neighbor support $n_{\text{eff}}(x)$ and/or continuous minimum distance even in `tree_only` mode).
- Add fast inverted-leaf-bucket or ANN retrieval option for $N > 100\text{k}$ reference buffers.
- Update `paper/main.tex` and `paper/references.bib` with missing 2023–2026 literature (LLF, RF-GAP, MoDeVa 2.0, CapyMOA SGBT, DyGB, TabArena/BeyondArena, KDD 2026 In-Context Stream Mining).

---

## 5. Phased Execution Plan (Post-Merge)

1. **Phase 1 — Core Engine & `OnlineMNMK` Module (`src/tree_kernel_newton/`):**
   - Refactor cached `CachedLeafEmbedder` into `core.py` (fixing `TreeKernelNewton.predict_residual` latency as well) + native CatBoost/XGBoost raw margins + OOD support safeguard.
   - Implement `OnlineMNMK` (`src/tree_kernel_newton/online.py`) with:
     - Hierarchical Online Global Recalibration + 4-step vectorized Exact Local IRLS,
     - Multi-horizon Hedge/BOA expert aggregation (zero manual `half_life`/`kappa`/`lam` tuning),
     - Support for binary classification and regression, LightGBM / CatBoost / XGBoost, delayed labels, and $O(1)$ selective eviction/unlearning,
     - Comprehensive unit & integrity tests (`tests/test_online_mnmk.py`: zero-drift safety, abrupt localized flip, delayed feedback, unlearning, CatBoost/XGBoost parity).
2. **Phase 2 — Reproducible Streaming SOTA Benchmark (`benchmarks/streaming/`):**
   - Run full prequential benchmark across 8–10 real temporal datasets + delayed-feedback curves + stationary zero-drift controls against Frozen GBDT, Online Global Recal, `LGBM.refit`, Incremental Boosting, Sliding-Window Retrain, and `CapyMOA` SGBT/ARF.
   - Measure wall-clock latency per query (ms/row) and memory footprint.
3. **Phase 3 — Standalone Google Colab Notebook & Paper Draft:**
   - Publish a 1-click Colab notebook reproducing the full benchmark within Gemini AI Pro / free Colab limits (including optional single-GPU comparison vs. TabICLv2/TabPFN-FIFO).
   - Draft the full arXiv manuscript & outreach brief for potential co-authors.
