<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/wordmark-dark.png">
    <img alt="residual-memory-adapter" src="assets/brand/wordmark-light.png" width="190">
  </picture>
</p>

<p align="center"><b>residual-memory-adapter.</b><br>Closed-form tree-kernel local-Newton post-processing for LightGBM, CatBoost and XGBoost</a>.</p>

<p align="center">
  <a href="https://github.com/8bitgfx/MNMK/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/8bitgfx/MNMK/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="v0.4.0" src="https://img.shields.io/badge/version-0.4.0-111214">
  <a href="https://colab.research.google.com/github/8bitgfx/MNMK/blob/main/notebooks/online_mnmk_streaming_benchmark.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="paper/main.tex"><img alt="arXiv draft" src="https://img.shields.io/badge/paper-arXiv%20draft-E03E1A"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-111214"></a>
</p>

<p align="center">
  <img alt="Smooth the tree leaves — Make No Mistake Kernel for LightGBM, CatBoost and XGBoost" src="assets/readme/hero.png" width="830">
</p>

```bash
pip install git+https://github.com/8bitgfx/MNMK.git
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/bento-dark.png">
    <img alt="MNMK benchmark summary: up to -10% LogLoss on CatBoost, 0 losses across 8 unseen OpenML sets, model-agnostic GBDT support, DM safety gate, and closed-form Newton step" src="assets/readme/bento-light.png" width="830">
  </picture>
</p>

## New in v0.4.0: `OnlineMNMK` + `DelayedSafetyEnvelope` — Zero-Retraining Drift-Repair Memory for Frozen GBDTs

Turn any **100% frozen** LightGBM, CatBoost, or XGBoost model into a CPU-native (**~0.20–0.62 ms/row**), zero-tuning streaming drift-adaptive predictor with **instant rollback** (`disable()`), **exact selective unlearning** (`evict(ids)`), and **provable / low-SNR safety envelopes** (`FrozenAdaptiveMixture` for immediate binary streams, `DelayedSafetyEnvelope` for delayed & regression streams):

- **Formal theory & Lean 4 bounds (`theory/`):** Exact $\ln 2$ cumulative log-loss budget via `FrozenAdaptiveMixture` (immediate 1-by-1 binary), plus checked Lean 4 regression bounds on local-correction noise vs. delay ([`theory/README.md`](theory/README.md)).
- **New in v0.4.0 (`DelayedSafetyEnvelope`):** Generalizes `FrozenAdaptiveMixture` to **batched, arbitrarily delayed binary & regression streams** via SafeBayes tempering (`eta=0.05`) + continuous-time Fixed-Share wake-up — cutting **97%** of efficient-market noise harm on US equity cross-sectional alpha and flipping 24h overlapping crypto volatility to a **#1 clean win**.

```python
from mnmk import OnlineMNMK, DelayedSafetyEnvelope

# Attach to any frozen, audited LightGBM / CatBoost / XGBoost model (binary or regression)
adapter = OnlineMNMK(frozen_model, X_init, task="binary", cat_features=cat_cols, window_size=5000)

# Optional low-SNR / delayed safety wrapper (handles arbitrary settlement lag via tickets)
env = DelayedSafetyEnvelope(adapter, eta=0.05, fixed_share_rate=1e-4)

# Strictly prequential streaming loop (works with 5-day / 24-hour settlement delay!)
probs, ticket = env.predict_batch(X_batch, t=t_batch)
# ... once physical settlement arrives:
env.observe_batch(ticket, y_settled)

# Production governance: selective unlearning & instant rollback
adapter.disable()         # instant rollback to exact frozen base model
```

Across **23 real streaming, temporal, and financial market benchmarks** (9 binary streams + 7 real temporal regression streams + **7 real financial market streams across US Equities, Macro Credit/Bonds, Binance Crypto, and Federal Reserve FRED**), a **single zero-tuning `OnlineMNMK` configuration** delivers:
- **Suite F (`v0.4.0`) — Real Financial Markets (2010–2026) Under Exact Physical Settlement Lag (5d / 24h) + Java CapyMOA Showdown:**
  - On real markets with zero look-ahead leakage, **every mutating/streaming tree SOTA collapses worse than doing nothing (`Frozen LGBM`) by +5% to +39%** (`Wt-Retrain`, `LGBM.refit`, `River ARF/SRP/AMF`, and Java `CapyMOA SGBR/SOKNL/SGBT`).
  - `OnlineMNMK` (100% frozen base) wins **US Equities 5d Vol** (**`-3.0%` RMSE overall**, **`-12.2%`** during 2020 COVID shock, **`-6.9%`** during 2022 Fed rate-hike shock; **`-12.4%` vs Java `CapyMOA SGBR`** at **5.3× faster** CPU speed), **Macro Credit/Bonds/Commodities Vol** (**`-2.4%` RMSE**, **`-14.5%` vs `CapyMOA SGBR`**), **FRED US High-Yield Credit Spreads** (**`-8.3%` RMSE**), **Equity Tail-Risk Alerts** (**`-2.3%` LL**, `0.774` AUC, `0.0135` ECE vs `LGBM.refit 0.0554` ECE and **`+7.7` AUC pts over Java `CapyMOA SGBT`**), and **6/6 Model-Agnostic Finance Parity** across LightGBM, CatBoost, and XGBoost.
  - On overlapping 24h Binance crypto bars (`lag=96`) and low-SNR efficient-market stock alpha (`AUC ~0.504`), **`DelayedSafetyEnvelope`** flips `crypto_hourly_vol` to a **#1 win (`-1.4%` vs Frozen)** and cuts **97%** of efficient-market noise harm (`+0.02%` vs Frozen, while `ARF/SRP` degrade by `+4.2% to +7.3%`).
- **7/7 Undefeated Clean Sweep on Real Temporal Regression Drift:** Cuts RMSE on `Bike_Sharing_Demand` (**-49.6%**, `58.31` vs `SRP-Reg 84.58` / `ARF-Reg 119.11`), `NYC_Yellow_Taxis` (**-18.6%**), `UK_Air_Quality_PM10` (**-18.2%**), `Toulouse_Bikes` (**-13.9%**), `Online_News_Popularity` (**-4.0%**, 32× faster than `SRP-Reg`), `King_County_Houses` (**-3.5%**, -34% vs `SRP-Reg`), and zero-drift `Elevators` (**-4.3%** while `ARF/SRP/AMF` collapse by **+136% to +158%**).
- **9-Stream Binary Showdown (`0.3379` Mean LogLoss, 100% Frozen):** Cuts mean LogLoss from **0.5524 → 0.3379** (beating `River ARF 0.3849`, `LGBM.refit 0.3836`, `Online Global 0.4057`, and `Wt-Retrain 0.4673`; stacked `Wt-Retrain + OnlineMNMK` hits **`0.3369`** and beats `River ARF` on **9/9 streams**). Unanchored isotropic escape-hatch experts close **92.7%** of the `insects_gradual` boundary-rotation gap (`0.4295 → 0.3853`) and cut `covertype` to `0.2322`.
- **MacKay (1992) Bayesian Drift-Diffusion Lag Tempering:** Automatically tempers stale logits during blind delayed-feedback windows without hurting `D=0` or stationary streams (`electricity D=2500`: `0.5621 → 0.5313`; `bank_marketing D=2500`: `0.3478 → 0.3235`).
- **27/27 Model-Agnostic Parity & Zero Stationary Harm:** Wins 12/12 binary + 9/9 temporal regression + 6/6 financial market benchmarks across LightGBM, CatBoost, and XGBoost while beating the frozen base on all 3 zero-drift controls (`house_16H`, `nomao`, `elevators`).

Full results & paper draft: [`docs/PAPER_OUTLINE_ONLINE_MNMK.md`](docs/PAPER_OUTLINE_ONLINE_MNMK.md) · Strategic audit: [`docs/RESEARCH_PROGRAM.md`](docs/RESEARCH_PROGRAM.md) · Colab notebook (with CapyMOA `SGBT`/`SGBR` cell): [`notebooks/online_mnmk_streaming_benchmark.ipynb`](notebooks/online_mnmk_streaming_benchmark.ipynb).

<p align="center">
  <img alt="OnlineMNMK v0.4.0 Suite F: Real Financial Markets Under Zero Look-Ahead Settlement Lag" src="assets/benchmarks/online_mnmk_finance_overview.png" width="860">
</p>
<p align="center">
  <img alt="OnlineMNMK v0.4.0 Suite F: Macro Crisis Timeline (2014–2026), Java CapyMOA Showdown, and 6/6 Model-Agnostic Finance Parity" src="assets/benchmarks/online_mnmk_finance_regimes.png" width="860">
</p>
<p align="center">
  <img alt="OnlineMNMK v0.3.0 Real Temporal Regression Drift: 7/7 Undefeated Clean Sweep and 9/9 Model-Agnostic Parity" src="assets/benchmarks/online_mnmk_regression_7datasets.png" width="860">
</p>
<p align="center">
  <img alt="OnlineMNMK v0.3.0 Suite A: 9 Real Streaming Benchmarks and Drift-Recovery vs Zero-Drift Safety Pareto Frontier" src="assets/benchmarks/online_mnmk_suite_a_overview.png" width="860">
</p>
<p align="center">
  <img alt="OnlineMNMK v0.3.0 Suite C: Dual Delayed Feedback Sweep with MacKay Bayesian Lag Tempering" src="assets/benchmarks/online_mnmk_regression_and_delay.png" width="860">
</p>
<p align="center">
  <img alt="OnlineMNMK v0.3.0 Suite B Binary Model-Agnostic Parity and Suite D Socratic Component Progression" src="assets/benchmarks/online_mnmk_model_agnostic_ablation.png" width="860">
</p>

## Static Post-Processing Usage

Plug `MNMKernel` onto any fitted $K$-fold **LightGBM**, **CatBoost**, or **XGBoost** ensemble:

```python
from mnmk import MNMKernel

kernel = MNMKernel(seed=42).fit(
    X_train,
    y_train,
    base_models=fold_models,    # K fitted GBDTs (each trained outside folds[k])
    folds=fold_val_indices,     # K validation index arrays
    oof_m0=oof_raw_margins,     # strictly out-of-fold raw log-odds
    cat_features=cat_cols,      # optional categorical indices
)

probs = kernel.predict_proba(X_test)  # exact no-op if DM gate rejects
```

Or fit the all-in-one multi-scale classifier (`LightGBM + MNMKernel + Periodic PLR-SwiGLU`):

```python
from mnmk import TKRClassifier

clf = TKRClassifier(n_folds=4, random_state=42).fit(X_train, y_train, cat_features=cat_cols)
probs = clf.predict_proba(X_test)
```

## How it works

```mermaid
flowchart TD
  A[Fitted K-fold GBDT] --> B[Leaf indices L]
  A --> C[Split gains g]
  A --> D[OOF margins m0]
  B --> E[96-d JL leaf retrieval]
  C --> F[Anisotropic distance Da2]
  E --> G[Exact K_tree + Da2 local Newton step]
  F --> G
  D --> G
  G --> H{Nested OOF DM gate p < 0.05}
  H -->|Pass| I[Return base + residual]
  H -->|Reject| J[No-op: return base GBDT]
```

MNMK extracts a supervised product kernel from the GBDT you already trained — combining leaf co-occurrence $K_{\text{tree}}(x, x_i)$ with gain-weighted continuous distance $D_a^2(x, x_i)$ — and takes one damped local Newton–Raphson step on out-of-fold residuals. Hyperparameters are selected via fold-masked nested OOF CV and gated by a single-hypothesis paired Diebold–Mariano test.

## Benchmarks

Pre-registered 5-fold CV binary LogLoss across **8 unseen OpenML-CC18 / Grinsztajn datasets** (all verified `0.00%` exact duplicates, identical $K=4$ inner folds, frozen code):

| Dataset ($n \times p$) | 4x LGBM | +TempCal | LGBM + MNMK | 4x CatBoost | CatBoost + MNMK | OptBlend(PLR) | TKR-GBDT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `house_16H` (22.8k × 16) | 0.2400 | 0.2400 | 0.2400 *(0/5)* | 0.2396 | 0.2396 *(0/5)* | 0.2381 | **0.2374** |
| `elevators` (16.6k × 18) | 0.2542 | 0.2525 | 0.2542 *(0/5)* | 0.2636 | 0.2636 *(0/5)* | 0.2378 | **0.2320** |
| `ailerons` (13.8k × 40) | 0.2532 | 0.2532 | 0.2532 *(0/5)* | 0.2549 | 0.2549 *(0/5)* | 0.2531 | **0.2527** |
| `cpu_act` (8.2k × 21) | 0.1427 | 0.1423 | 0.1427 *(0/5)* | **0.1396** | **0.1396** *(0/5)* | 0.1414 | 0.1414 |
| `kin8nm` (8.2k × 8) | 0.2824 | 0.2824 | **0.2548** *(5/5)* | 0.2586 | **0.2424** *(5/5)* | 0.2192 | **0.2105** |
| `sylvine` (5.1k × 20) | 0.1553 | 0.1526 | **0.1488** *(3/5)* | 0.1502 | **0.1351** *(5/5)* | 0.1549 | 0.1487 |
| `mozilla4` (15.5k × 5) | 0.1392 | **0.1386** | 0.1392 *(0/5)* | 0.1428 | 0.1428 *(0/5)* | 0.1393 | 0.1390 |
| `churn` (5.0k × 20, 4c) | 0.1612 | 0.1563 | **0.1568** *(3/5)* | 0.1499 | **0.1496** *(1/5)* | 0.1602 | 0.1520 |
| **Mean LogLoss (D=8)** | **0.2035** | **0.2022** | **0.1987** | **0.1999** | **0.1959** | **0.1930** | **0.1892** |
| **Mean ROC-AUC (D=8)** | 0.9603 | 0.9603 | 0.9618 | 0.9613 | 0.9623 | 0.9645 | **0.9647** |

<details>
<summary>Ablations: Tree-leaf kernel vs kNN-on-residuals and LogStack vs TKR-GBDT</summary>

| Dataset | 4x LGBM | OptBlend | LogStack `[m0, plr, 1]` | TKR-GBDT | TKN-Hyb | TreeOnly (`isig=0`) | kNNOnly (`κ=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phoneme` *(dev)* | 0.2589 | 0.2554 | 0.2553 | **0.2432** | 0.2439 | **0.2456** | 0.2493 |
| `sylvine` | 0.1553 | 0.1549 | 0.1521 | 0.1487 | 0.1445 | **0.1427** | 0.1516 |
| `churn` | 0.1612 | 0.1602 | 0.1527 | **0.1520** | 0.1551 | **0.1543** | 0.1574 |
| `kin8nm` | 0.2824 | 0.2192 | 0.2134 | **0.2105** | 0.2548 | 0.2696 | **0.2548** |
| `elevators` | 0.2542 | 0.2378 | **0.2320** | **0.2320** | 0.2542 | 0.2542 | 0.2542 |

- On `sylvine`, `churn`, and `Phoneme`, pure `TreeOnly` (`isig=0`) beats `kNNOnly` (`κ=0`) by `0.0089`, `0.0031`, and `0.0037` LogLoss.
- On `elevators` (where MNMK stays off `0/5`), `TKR-GBDT == LogStack` (`0.2320`), showing gains on dormant datasets come from unconstrained affine stacking of LightGBM + PLR-MLP rather than MNMK.

</details>

<details>
<summary>Honest limitations &amp; roadmap</summary>

- **Regime-specific activation (`3/8` unseen sets):** MNMK alone achieved `3 wins / 5 ties / 0 losses` (`Wilcoxon p = 0.125` across $D=8$) and `0/5` false positives on pure noise. It gives large gains on local manifolds, noisy subspaces, and mixed categoricals, and turns off safely on smooth high-dimensional slopes.
- **Interpolation, not OOD extrapolation:** As a 0th-order local average, MNMK smoothly corrects in-distribution staircase error and decays back to the base GBDT far out-of-distribution (`r(x) → 0`).
- **Next:** 1st-order local-linear MNMK to test sloped manifolds (`house_16H`, `elevators`, `ailerons`, `cpu_act`), and a 20–30 dataset multi-seed TabArena evaluation against tuned GBDTs, RealMLP, and TabM.

</details>

## Configuration

| Parameter | Default | Effect |
| :--- | :--- | :--- |
| `k_tree`, `k_cont` | `96`, `96` | Top tree-leaf and continuous neighbors shortlisted per query |
| `n_proj` | `96` | Johnson–Lindenstrauss projection width for fast CPU leaf retrieval |
| `dm_alpha` | `0.05` | One-sided Diebold–Mariano p-value threshold for activation |
| `kernel_mode` | `"hybrid"` | Search `"hybrid"`, `"tree_only"` (`isig=0`), or `"knn_only"` (`κ=0`) |

## Paper & Research Program

Working arXiv manuscript: [`paper/main.tex`](paper/main.tex) (LaTeX + [`paper/references.bib`](paper/references.bib)) and [`paper/article.md`](paper/article.md) (Markdown mirror).

Technical audit, 2026 SOTA positioning, 3-way falsification results, and next-step research programs: [`docs/RESEARCH_PROGRAM.md`](docs/RESEARCH_PROGRAM.md) (reproducible scripts in [`benchmarks/falsification/`](benchmarks/falsification/)).

---

<sub>MIT Licence · Created by <a href="https://github.com/8bitgfx/mnm">MnM</a> · Styled with <a href="https://github.com/8bitgfx/drip">Drip</a> · Contributors: <a href="https://github.com/8bitgfx">@8bitgfx</a> &amp; <a href="https://github.com/aviadr1">@aviadr1</a></sub>
