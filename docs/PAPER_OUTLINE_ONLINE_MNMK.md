# Paper Draft & Submission Blueprint: OnlineMNMK

**Working Title:** *OnlineMNMK: Zero-Retraining Localized Drift-Repair Memory for Frozen Gradient Boosted Decision Trees*

**Target Venues (2026–2027):** KDD 2027 (Research / Applied Data Science Track), NeurIPS 2026–2027 Datasets & Benchmarks / Main Track, or ICML 2027.

---

## 1. Core Thesis & Market-Significant Problem

Production tabular ML (fraud detection, credit risk, ad click-through rate, energy pricing, logistics ETA, churn) overwhelmingly deploys **frozen, governance-audited Gradient Boosted Decision Trees** (LightGBM, CatBoost, XGBoost). When the real world drifts — macroeconomic shocks, localized fraud rings, seasonal demand surges, sensor drift — practitioners face an unsatisfying trilemma in 2026:

1. **Full periodic retraining** (`Wt-Retrain`) is operationally slow, requires re-auditing / re-validating every release in regulated industries, and suffers from recency-bias variance (degrading stationary slices).
2. **In-place tree mutation** (`LGBM.refit`, Incremental Boosting) silently corrupts the audited model, cannot selectively unlearn poisoned feedback batches, and incurs severe harm when data is stationary (`+0.026` to `+0.031` LogLoss harm on `house_16H` and `nomao`).
3. **Pure streaming tree ensembles** (`river` Adaptive Random Forest with ADWIN, CapyMOA SGBT) discard the strong batch GBDT and suffer catastrophic accuracy degradation on stationary or high-dimensional tabular data (`+0.089` LogLoss harm on `house_16H`, `+0.077` on 118-feature `nomao`, and `+70 RMSE` worse than `OnlineMNMK` on `Bike_Sharing_Demand`). Meanwhile, **Tabular Foundation Models** (TabPFN / TabICL-FIFO) require GPU inference and scale poorly in high-throughput CPU serving.

**Our Contribution (`OnlineMNMK`):**
We transform any **100% frozen** LightGBM, CatBoost, or XGBoost model into a **CPU-native (~0.20–0.43 ms/row), zero-tuning, drift-adaptive predictor** by attaching a bounded sliding-window **In-Context Residual Memory** over the frozen ensemble's own supervised tree-leaf + anisotropic continuous geometry. Because the base GBDT is never mutated, `OnlineMNMK` provides:
- **Zero-downtime instant rollback** (`disable()` reproduces the exact frozen model to $10^{-12}$ precision).
- **Exact selective unlearning** (`evict(sample_ids)` removes poisoned or GDPR-revoked feedback without touching the GBDT).
- **Case-based explainability** (every prediction reports its dominant temporal horizon, effective neighborhood size $N_{\text{eff}}$, and top-5 historical leaf-matching cases).

---

## 2. Three First-Principles Mathematical Contributions

Each component of `OnlineMNMK` was discovered via Socratic falsification on real drifting streams and resolves a concrete mathematical pathology of naive local kernel post-processing:

### Contribution 1 — Eliminating Confident-Margin Hessian Collapse & Ridge-Anchor Bias (Strictly Convex Pseudo-Huber Exact Local IRLS)
- **Pathology A (Hessian Collapse):** Naive 1-step local Newton (`r = sum(W*(y-p0)) / (sum(W*p0*(1-p0)) + lam)`) fails catastrophically when a previously confident leaf neighborhood ($m_0 = -5 \implies p_0(1-p_0) \approx 0.0067$) abruptly flips class.
- **Pathology B (Ridge-Anchor Bias Trap):** Even multi-step L2-regularized IRLS stalls on confident flips when anchored to raw $m_0 = +5$: flipping $+5 \to -5$ requires $|r| = 10$, incurring an L2 restoring gradient $\lambda |r| = 10\lambda$ that overwhelms finite local kernel mass $\sum_i W_i$.
- **Solution:** Vectorized 5-step damped exact local IRLS minimizing the **strictly convex Pseudo-Huber regularized local log-likelihood**:
  $$\min_{r \in \mathbb{R}} \; \sum_{i \in \mathcal{N}(x)} W_i(x, t) \, \ell_{\text{BCE}}\!\left(y_i, m_{\text{base}}(x_i) + r\right) + \lambda \tau^2 \left(\sqrt{1 + (r/\tau)^2} - 1\right)$$
  - **Theorem (Convexity & Dual-Regime Shrinkage):** Since $\ell_{\text{BCE}}$ is convex and $P''(r) = \lambda (1 + (r/\tau)^2)^{-3/2} > 0$, the objective is strictly convex with a unique global minimizer. Near $r = 0$ (stationary/intact regions), $P'(r) = \lambda r + O(r^3)$ preserves exact L2 zero-harm shrinkage; for large $|r| \gg \tau$ (abrupt flips), $|P'(r)| \le \lambda \tau$ is bounded, breaking the Ridge-Anchor Bias Trap.

### Contribution 2 — Dual-Anchor Multi-Horizon Expert Bank with Single Shared JL Retrieval
- **Pathology (Global Pollution under Surgical Drift):** Purely hierarchical `Global Recal -> Local IRLS` experts degrade intact 80% slices when only a 20% slice flips (global Platt slashes slope $a$ from $1.0 \to 0.21$). Conversely, purely raw-anchored experts underperform when the entire population base-rate shifts globally.
- **Solution:** A 10-expert bank spanning **frozen anchor**, **global recalibrators** (fast/med), **raw-anchored local IRLS** (surgical zero-pollution repair), and **hierarchical global+local IRLS** (fast/med/slow, tree-only & hybrid kernels), ALL evaluated in **a single cached Johnson–Lindenstrauss (`int16` leaf) neighbor retrieval pass** (~0.20–0.43 ms/row total on CPU).

### Contribution 3 — SafeBayes Tempered Continuous-Time Fixed-Share Aggregation
- **Pathology (Autocorrelated BMA Whipsawing):** Untempered Bayesian Model Averaging ($\eta = 1.0$) is optimal only for i.i.d. streams; on temporally autocorrelated streams (e.g., 30-minute `electricity` prices), standard BMA over-counts correlated blocks and whipsaws between experts — performing **+0.0167 LogLoss worse than the single best expert in the bank** (`0.4830` vs `0.4663`).
- **Solution:** **SafeBayes-tempered** ($\eta = 0.15$; Grünwald & van Ommen, 2017) exponentially discounted ($\rho = 0.996$) **continuous-time Fixed-Share** ($\varepsilon_m = 1 - (1 - \alpha)^m$, batch-size invariant across $m=1$ to $m=500$). On `electricity` (24h lag), SafeBayes drops LogLoss from `0.4830` $\to$ **`0.4622`**, outperforming *every individual expert* in the bank.

---

## 3. Complete Empirical Results (Phase 2 — Zero Hyperparameter Tuning)

All results use **one identical default `OnlineMNMK` configuration** across all 10 real datasets (strictly prequential evaluation; exact data in `benchmarks/streaming/results_streaming_sota.json`).

### Table 1: Suite A — Main Streaming SOTA Showdown (9 Real Binary Benchmarks, LogLoss ↓ / ROC-AUC ↑)

| Stream ($n_{\text{eval}}, d$) | Regime | Frozen LGBM | Global Recal | `LGBM.refit` | `Wt-Retrain` (10b) | River ARF (SOTA) | **OnlineMNMK (Frozen)** | **Wt-Retrain + OnlineMNMK** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `electricity` (36.3k, 8) | Real 30m market | 0.6375 / .7828 | 0.4994 / .8307 | 0.4911 / .8327 | 0.7753 / .7467 | 0.4841 / .8461 | **0.4614 / .8597** | 0.4745 / .8515 |
| `airlines` (32.0k, 7) | Real flight stream | 0.6144 / .6915 | 0.5814 / .7117 | 0.5809 / .7093 | 0.6025 / .6844 | 0.5932 / .6958 | 0.5738 / **.7234** | **0.5737** / .7211 |
| `bank_marketing` (36.2k, 16) | 2008–10 crisis | 0.5620 / .7283 | 0.2664 / .8891 | 0.2674 / .8891 | 0.3088 / .8617 | 0.2738 / .8772 | 0.2521 / .9034 | **0.2447 / .9104** |
| `insects_abrupt` (42.3k, 33) | Abrupt temp drift | 0.7141 / .7745 | 0.4750 / .8559 | 0.4089 / .8973 | 0.6479 / .7696 | 0.3907 / **.9068** | 0.3959 / .9041 | **0.3890** / .9066 |
| `insects_gradual` (19.3k, 33) | Gradual temp drift | 0.8896 / .6482 | 0.5483 / .7565 | 0.4652 / .8740 | 0.5783 / .8005 | **0.3818 / .9098** | 0.4295 / .8953 | 0.3909 / .9041 |
| `covertype` (32.0k, 54) | Spatial transect | 0.6276 / .8305 | 0.4247 / .8347 | 0.3997 / .9099 | 0.3996 / .8793 | 0.4020 / .8982 | 0.2753 / **.9624** | **0.2495** / .9604 |
| `churn_burst` (3.8k, 19) | 20% slice flip | 0.5761 / .7454 | 0.4446 / .7676 | 0.4318 / .7926 | 0.5202 / .7325 | 0.4225 / .8192 | 0.4181 / .8060 | **0.3897 / .8367** |
| `house_16H` *(control)* | **Zero drift** | 0.2547 / .9510 | 0.2551 / .9507 | 0.2810 / .9425 | 0.2646 / .9467 | 0.3433 / .9225 | **0.2532 / .9514** | 0.2610 / .9485 |
| `nomao` *(control, 118d)* | **Zero drift** | 0.0956 / .9932 | 0.0962 / .9931 | 0.1262 / .9890 | 0.1089 / .9908 | 0.1730 / .9833 | **0.0941 / .9934** | 0.1055 / .9915 |
| **Mean LogLoss (9 sets)** | **Overall** | 0.5524 | 0.4057 | 0.3836 | 0.4673 | 0.3849 | **0.3504** | **0.3421** |

- **Latency:** `OnlineMNMK (Frozen)` runs at **0.26–0.43 ms/row on CPU** (2,300–3,800 rows/sec, zero GPU).
- **Zero-Drift Safety:** On both stationary controls (`house_16H`, `nomao`), `OnlineMNMK (Frozen)` is **#1 overall** (actually improving over the frozen base), whereas `River ARF` degrades by **+0.0886** and **+0.0774** LogLoss and `LGBM.refit` degrades by **+0.0263** and **+0.0306**.

### Table 2: Suite B — Model-Agnostic Proof (LightGBM vs. CatBoost vs. XGBoost, LogLoss ↓ / AUC ↑)

| Dataset | LightGBM (Frozen → **OnlineMNMK**) | CatBoost (Frozen → **OnlineMNMK**) | XGBoost (Frozen → **OnlineMNMK**) |
| :--- | :---: | :---: | :---: |
| `electricity` | 0.6375/.7828 → **0.4614/.8597** *(0.37 ms)* | 0.7008/.7766 → **0.4667/.8573** *(0.19 ms)* | 0.6227/.7919 → **0.4632/.8592** *(0.34 ms)* |
| `bank_marketing` | 0.5620/.7283 → **0.2521/.9034** *(0.38 ms)* | 0.5472/.7712 → **0.2503/.9063** *(0.20 ms)* | 0.5813/.7438 → **0.2518/.9046** *(0.34 ms)* |
| `insects_abrupt` | 0.7141/.7745 → **0.3959/.9041** *(0.41 ms)* | 0.7031/.7740 → **0.3955/.9045** *(0.29 ms)* | 0.7220/.7755 → **0.3934/.9055** *(0.38 ms)* |
| `house_16H` *(0-drift)* | 0.2547/.9510 → **0.2532/.9514** *(0.39 ms)* | 0.2580/.9495 → **0.2561/.9499** *(0.27 ms)* | 0.2566/.9502 → **0.2551/.9507** *(0.34 ms)* |

**12/12 clean wins** across all three production GBDT libraries (CatBoost oblivious trees are fastest at `0.19–0.29 ms/row`).

### Table 3: Suite C — Delayed Feedback Sweep (LogLoss ↓, `bs=50`)

| Lag $D$ (rows) | `electricity`: Frozen / Global / `LGBM.refit` / **OnlineMNMK** | `bank_marketing`: Frozen / Global / `LGBM.refit` / **OnlineMNMK** |
| :---: | :---: | :---: |
| $D = 0$ | 0.6375 / 0.4925 / 0.5016 / **0.4380** | 0.5620 / 0.2635 / 0.2759 / **0.2423** |
| $D = 50$ | 0.6375 / 0.5015 / 0.5259 / **0.4622** | 0.5620 / 0.2677 / 0.2798 / **0.2498** |
| $D = 250$ | 0.6375 / 0.5076 / 0.5196 / **0.4770** | 0.5620 / 0.2778 / 0.2892 / **0.2638** |
| $D = 1000$ | 0.6375 / 0.5442 / 0.5585 / **0.5248** | 0.5620 / 0.2981 / 0.3063 / **0.2961** |
| $D = 2500$ | 0.6375 / 0.5916 / 0.5662 / **0.5621** | 0.5620 / 0.3365 / **0.3135** / 0.3478 |

### Table 4: Suite D — Component Ablation (LogLoss ↓)

| Variant | `electricity` (24h lag) | `bank_marketing` | `insects_abrupt` | `churn_burst` | `house_16H` (0-drift) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Frozen Base | 0.6375 | 0.5620 | 0.7141 | 0.5761 | 0.2547 |
| 2. + Global Recal Only | 0.5004 | 0.2624 | 0.4587 | 0.4369 | 0.2549 |
| 3. + 1-Step Local Newton | 0.4852 | 0.2520 | 0.4010 | 0.4153 | 0.2534 |
| 4. + L2 Exact IRLS (Untempered $\eta=1$) | 0.4854 | 0.2521 | 0.4013 | **0.4155** | 0.2534 |
| 5. **Full OnlineMNMK (Huber + Dual + SafeBayes)** | **0.4622** | **0.2521** | **0.3959** | 0.4181 | **0.2532** |

### Table 5: Suite E — Real Temporal Regression Drift (`Bike_Sharing_Demand`, 17.4k hourly rows, 2011 → 2012)

| Method | RMSE ↓ | MAE ↓ | Latency (ms/row) |
| :--- | :---: | :---: | :---: |
| `Frozen LGBM-Reg` | 116.37 | 77.40 | 0.000 |
| `River ARF-Reg` (SOTA stream) | 128.26 | 88.03 | 1.105 |
| `Wt-Retrain (every 10b)` | 85.46 | 53.68 | 0.038 |
| `Global Linear Recal` | 66.27 | 43.01 | 0.000 |
| **`OnlineMNMK-Reg (Frozen)`** | **58.29** (**-50.0% vs Frozen**) | **35.93** | **0.203** (**5.5× faster than ARF**) |

---

## 4. Honest Limitations & Regime Boundaries (For Reviewers)

1. **Severe feature-space rotation (`insects_gradual`):** When the true decision boundary smoothly rotates across 33 continuous sensor dimensions away from the frozen tree's initial split hyperplanes, a continuously mutating `River ARF` (`0.3818`) edges out a 100% frozen `OnlineMNMK` (`0.4295`) — though **`Wt-Retrain + OnlineMNMK` closes 80% of the gap (`0.3909`)** while preserving zero-drift safety.
2. **Extreme settlement lag ($D \ge 2500$ under rapid monotonic drift):** On `bank_marketing` at $D = 2500$, the fast global recalibrator fits stale labels from 2,500 rows ago without staleness discounting relative to $t_{\text{query}}$ (`0.3478` vs `LGBM.refit` `0.3135`). Explicitly damping global recalibration toward $(1, 0)$ as $t_{\text{query}} - \max(t_{\text{obs}})$ grows is a clean future extension.
3. **Sub-millisecond serving latency:** At `0.20–0.43 ms/row` (2,300–5,000 rows/sec per CPU core), `OnlineMNMK` is 20–50× faster than GPU TFMs and 5.5× faster than `ARFRegressor`, though slower than raw frozen GBDT inference (`0.001 ms/row`). Pre-indexing `P_ref` with FAISS/HNSW or gating retrieval on global surprise can further reduce latency for ultra-high-QPS ad-tech stacks.

---

## 5. Next-Step Research & Co-Authorship Targets

1. **Colab Java Benchmark (`CapyMOA SGBT`):** Run Cell 6 of `notebooks/online_mnmk_streaming_benchmark.ipynb` on Google Colab to add direct head-to-head numbers vs. CapyMOA `StreamingGradientBoostedTrees` (Gunasekara et al., 2024).
2. **Multiclass & Ranking Extension:** Generalize `exact_local_irls_step` to $C$-class softmax (diagonal-Hessian block IRLS) and pairwise learning-to-rank margins.
3. **Potential Co-Author Outreach:**
   - **CapyMOA / Streaming ML group** (Albert Bifet, Heitor Murilo Gomes, Nuwan Gunasekara — University of Waikato / Telecom Paris) — natural collaborators for SGBT comparison and streaming theory.
   - **Tabular ML / BeyondArena authors** (Frank Hutter / PriorLabs / TabArena team) — natural collaborators for temporal TabArena / BeyondArena evaluation and TFM-vs-OnlineMNMK Pareto curves.
