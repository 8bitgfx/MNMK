<p align="center">
  <img src="./assets/banner.svg" alt="MNMK: Make No Mistakes Kernel" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/8bitgfx/MNMK/actions/workflows/ci.yml"><img src="https://github.com/8bitgfx/MNMK/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/GBDTs-LightGBM%20%7C%20CatBoost%20%7C%20XGBoost-10b981" alt="LightGBM CatBoost XGBoost" />
  <img src="https://img.shields.io/badge/compute-CPU%20Closed--Form%20(Zero%20GPU)-0ea5e9" alt="CPU Closed-Form" />
  <a href="./paper/main.tex"><img src="https://img.shields.io/badge/paper-arXiv%20Draft-b31b1b" alt="arXiv Draft" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-64748b" alt="MIT License" /></a>
</p>

<p align="center">
  <b>MNMK (Make No Mistakes Kernel)</b> turns any fitted <b>LightGBM</b>, <b>CatBoost</b>, or <b>XGBoost</b> ensemble into a retrieval-augmented local-Newton model in closed form on CPU — with a statistical Diebold–Mariano gate that guarantees safe no-op fallback when local smoothing does not help.
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#ablations">Ablations</a> ·
  <a href="#honest-limitations">Limitations</a> ·
  <a href="./paper/main.tex">arXiv LaTeX Draft</a> ·
  <a href="./paper/article.md">Readable Paper</a>
</p>

---

## Why MNMK?

Standard GBDTs carve feature space into flat, axis-aligned hyperrectangles ("staircases"). Recent deep tabular methods (**TabR**, **ModernNCA**) overcome this by retrieving similar training points in a learned supervised metric space — but require GPU-heavy neural training.

**MNMK** extracts a supervised neighborhood kernel **directly from the GBDT you already trained**, with **zero gradient descent** and **zero GPU**:

1. **Supervised Tree-Leaf Kernel:** $K_{\text{tree}}(x, x_i) = \frac{1}{T}\sum_{t=1}^T \mathbb{I}[\ell_t(x) = \ell_t(x_i)]$ — naturally ignores noise dimensions and handles categoricals & missing values, accelerated to milliseconds on CPU via Johnson–Lindenstrauss random leaf projection.
2. **Gain-Weighted Anisotropic Metric:** $D_a^2(x, x_i)$ scales continuous dimensions by GBDT split gain with smooth log-tail compression ($\tilde{z} = 3\operatorname{arcsinh}(z/3)$).
3. **Closed-Form Local Newton–Raphson Step:** Instead of averaging raw labels, MNMK applies one damped second-order Newton step to out-of-fold log-odds residuals:

$$\hat{r}(x) = \operatorname{clip}\!\left(\frac{\sum_{i \in \mathcal{N}_M(x)} w_i(x)\,\big(y_i - p_{0,i}\big)}{\sum_{i \in \mathcal{N}_M(x)} w_i(x)\,p_{0,i}(1 - p_{0,i}) + \lambda},\; -3.5,\; 3.5\right)$$

4. **"Make No Mistakes" Statistical Gate:** Hyperparameters are selected via fold-masked nested OOF CV and activated **only** if a single-hypothesis paired Diebold–Mariano test passes ($p < 0.05$). Otherwise, MNMK becomes an exact no-op ($\hat{r}(x) \equiv 0$).

---

## Benchmarks

<p align="center">
  <img src="./assets/benchmark_overview.svg" alt="MNMK Pre-Registered 8-Unseen OpenML Benchmark" width="100%" />
</p>

Evaluated **once with frozen code** across **8 never-before-touched OpenML-CC18 / Grinsztajn datasets** (all verified **`0.00%` exact duplicate rows**, 5-fold stratified CV, identical $K=4$ inner folds):

| Dataset ($n \times p$) | 4x LGBM | +TempCal | **LGBM + MNMK** | 4x CatBoost | **CatBoost + MNMK** | OptBlend(PLR) | **TKR-GBDT** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `house_16H` (22.8k × 16) | 0.2400 | 0.2400 | 0.2400 *(0/5)* | 0.2396 | 0.2396 *(0/5)* | 0.2381 | **0.2374** |
| `elevators` (16.6k × 18) | 0.2542 | 0.2525 | 0.2542 *(0/5)* | 0.2636 | 0.2636 *(0/5)* | 0.2378 | **0.2320** |
| `ailerons` (13.8k × 40) | 0.2532 | 0.2532 | 0.2532 *(0/5)* | 0.2549 | 0.2549 *(0/5)* | 0.2531 | **0.2527** |
| `cpu_act` (8.2k × 21) | 0.1427 | 0.1423 | 0.1427 *(0/5)* | **0.1396** | **0.1396** *(0/5)* | 0.1414 | 0.1414 |
| `kin8nm` (8.2k × 8) | 0.2824 | 0.2824 | **0.2548** *(5/5)* | 0.2586 | **0.2424** *(5/5)* | 0.2192 | **0.2105** |
| `sylvine` (5.1k × 20) | 0.1553 | 0.1526 | **0.1488** *(3/5)* | 0.1502 | **0.1351** *(5/5)* | 0.1549 | 0.1487 |
| `mozilla4` (15.5k × 5) | 0.1392 | **0.1386** | 0.1392 *(0/5)* | 0.1428 | 0.1428 *(0/5)* | 0.1393 | 0.1390 |
| `churn` (5.0k × 20, 4c) | 0.1612 | 0.1563 | **0.1568** *(3/5)* | 0.1499 | **0.1496** *(1/5)* | 0.1602 | 0.1520 |
| **Mean LogLoss (D=8)** | **0.2035** | **0.2022** | **0.1987** *(3W/5T/0L)* | **0.1999** | **0.1959** *(3W/5T/0L)* | **0.1930** | **0.1892** *(8W/0L)* |
| **Mean ROC-AUC (D=8)** | 0.9603 | 0.9603 | 0.9618 | 0.9613 | 0.9623 | 0.9645 | **0.9647** |

> Also on dev set `Phoneme` (`5404 × 5`, `0.17%` exact dups): `4x LGBM` `0.2589 → 0.2458` (`−5.1%`), `4x CatBoost` `0.2520 → 0.2394` (`−5.0%`). On pure Gaussian noise (`3000 × 20`): `0/5` activations (**0 false positives**).

---

## Quickstart

```bash
git clone https://github.com/8bitgfx/MNMK.git
cd MNMK
pip install -e ".[dev]"
```

### 1. Drop-In Post-Processor for Any K-Fold LightGBM / CatBoost / XGBoost Ensemble
```python
from mnmk import MNMKernel

# Works identically with LightGBM, CatBoost, or XGBoost models!
kernel = MNMKernel(seed=42).fit(
    X_train,
    y_train,
    base_models=fold_models,    # K fitted GBDT models (each trained outside folds[k])
    folds=fold_val_indices,     # K validation index arrays
    oof_m0=oof_raw_margins,     # strictly out-of-fold raw log-odds
    cat_features=cat_cols,      # optional categorical column indices
)

probs = kernel.predict_proba(X_test)  # exact no-op if DM gate rejects
print(kernel.report_)
```

### 2. All-in-One Multi-Scale Classifier (`LightGBM + MNMK + Periodic PLR-SwiGLU`)
```python
from mnmk import TKRClassifier

clf = TKRClassifier(n_folds=4, random_state=42).fit(X_train, y_train, cat_features=cat_cols)
probs = clf.predict_proba(X_test)
```

---

## How It Works

```
  Fitted K-Fold GBDT (LightGBM / CatBoost / XGBoost)
        │
        ├──► Leaf indices L(x) ──► JL Projection (96-d BLAS) ──► Top-96 Tree Neighbors
        │                                                               │
        ├──► Split gains g_j   ──► Anisotropic log-tail D_a² ──► Top-96 Cont. Neighbors
        │                                                               │
        └──► OOF margins m₀    ──► Local Newton Step r(x) on exact K_tree + D_a² ──► DM Gate (p < 0.05)
                                                                                          │
                                                           ┌──────────────────────────────┴───────────────────────────┐
                                                           ▼                                                          ▼
                                                 Gate Passes: σ(m₀ + r)                                  Gate Rejects: σ(m₀) (0 harm)
```

---

## Ablations

We explicitly separate (1) **pure tree-leaf kernels (`TreeOnly`, `isig=0`)** from **Gaussian $k$-NN residual smoothing (`kNNOnly`, `κ=0`)**, and (2) **unconstrained OOF affine stacking (`LogStack [m0, plr, 1]`)** from **`TKR-GBDT`**:

| Dataset | 4x LGBM | OptBlend | LogStack `[m0, plr, 1]` | **TKR-GBDT** | TKN-Hyb | **TreeOnly (`isig=0`)** | kNNOnly (`κ=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phoneme` *(dev)* | 0.2589 | 0.2554 | 0.2553 | **0.2432** | 0.2439 | **0.2456** | 0.2493 |
| `sylvine` | 0.1553 | 0.1549 | 0.1521 | 0.1487 | 0.1445 | **0.1427** | 0.1516 |
| `churn` | 0.1612 | 0.1602 | 0.1527 | **0.1520** | 0.1551 | **0.1543** | 0.1574 |
| `kin8nm` | 0.2824 | 0.2192 | 0.2134 | **0.2105** | 0.2548 | 0.2696 | **0.2548** |
| `elevators` | 0.2542 | 0.2378 | **0.2320** | **0.2320** | 0.2542 | 0.2542 | 0.2542 |

**Takeaways:**
- On noisy-subspace (`sylvine`), mixed-categorical (`churn`), and harmonic (`Phoneme`) datasets, **`TreeOnly` (`isig=0`) beats `kNNOnly` (`κ=0`)** by `0.0089`, `0.0031`, and `0.0037` LogLoss.
- On `elevators` (where MNMK stays off `0/5`), `TKR-GBDT == LogStack` (`0.2320`), proving gains there come from unconstrained affine stacking of LightGBM + PLR-MLP rather than MNMK.

---

## Honest Limitations & Roadmap

We prefer brutal honesty over cherry-picked benchmarks:
- **Regime-specific activation (`3/8` unseen sets):** MNMK alone had `3 wins / 5 ties / 0 losses` (`Wilcoxon p = 0.125` across $D=8$) — strong gains on local manifolds, noisy subspaces, and mixed categoricals, and safe no-op on smooth high-dimensional slopes.
- **Interpolation, not OOD extrapolation:** As a 0th-order local weighted average, MNMK smoothly fixes in-distribution staircase error and safely decays back to the base GBDT far out-of-distribution (`r(x) → 0`). It does not extrapolate trends past leaf boundaries.
- **Next milestones:**
  - [ ] **1st-Order Local-Linear MNMK:** Fit regularized local linear slopes inside the tree-leaf neighborhood to test whether gains unlock on sloped datasets (`house_16H`, `elevators`, `ailerons`, `cpu_act`).
  - [ ] **20–30 Dataset Multi-Seed TabArena Benchmark:** Compare against tuned GBDTs, RealMLP, and TabM across balanced native classification tasks.
  - [ ] **arXiv Submission:** Compile and submit [`paper/main.tex`](./paper/main.tex).

---

## Repository Structure

```text
MNMK/
├── assets/                  # Hero banner & benchmark SVG figures
├── src/
│   ├── mnmk/                # Primary import (`from mnmk import MNMKernel, TKRClassifier`)
│   └── tree_kernel_newton/  # Core implementation & multi-scale classifier
├── tests/                   # Pytest suite (zero-false-positive, LGBM/CatBoost, OOD decay)
├── benchmarks/              # Reproducible 8-unseen OpenML benchmark + archived JSON results
└── paper/                   # arXiv LaTeX manuscript (`main.tex`, `references.bib`) + `article.md`
```

## Contributors

- **[@8bitgfx](https://github.com/8bitgfx)**
- **[@aviadr1](https://github.com/aviadr1)**
