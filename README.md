# MNM: ML — Tree-Kernel Local-Newton Post-Processing for GBDTs

**Closed-form, zero-training, model-agnostic Supervised Tree-Kernel Local-Newton post-processing for LightGBM, CatBoost, and XGBoost — plus our working arXiv manuscript.**

> **Paper draft:** See [`paper/main.tex`](./paper/main.tex) (arXiv-ready LaTeX) and [`paper/article.md`](./paper/article.md) (Markdown mirror for easy editing).

---

## What It Does

Standard GBDTs (LightGBM, CatBoost, XGBoost) partition feature space into boxy, piecewise-constant rectangles. **`TreeKernelNewton` (TKN)** extracts a supervised product kernel directly from any already-fitted $K$-fold GBDT ensemble — combining:

1. **GBDT Leaf Co-Occurrence Kernel:** $K_{\text{tree}}(x, x_i) = \frac{1}{T}\sum_{t=1}^T \mathbb{I}[\ell_t(x) = \ell_t(x_i)]$, accelerated on CPU via Johnson–Lindenstrauss random leaf projection.
2. **Gain-Weighted Anisotropic Continuous Metric:** $D_a^2(x, x_i)$ weighted by GBDT split gain with smooth log-tail scaling.

It then applies a single closed-form **local Newton–Raphson residual step** around the base GBDT's out-of-fold log-odds $m_0^{\text{oof}}(x)$:

$$\hat{r}(x) = \frac{\sum_{i \in \mathcal{N}_M(x)} w_i(x)\,\big(y_i - p_{0,i}\big)}{\sum_{i \in \mathcal{N}_M(x)} w_i(x)\,p_{0,i}(1 - p_{0,i}) + \lambda}$$

gated by a fold-masked nested OOF paired Diebold–Mariano test ($p < 0.05$). If local smoothing doesn't help on a dataset, TKN turns itself off cleanly (zero harm).

---

## Quickstart

```bash
pip install -e ".[dev]"
```

```python
import numpy as np
from tree_kernel_newton import TreeKernelNewton, TKRClassifier

# 1) Model-agnostic drop-in post-processor for ANY fitted K-fold LightGBM / CatBoost / XGBoost ensemble
tkn = TreeKernelNewton(seed=42).fit(
    X_train, y_train,
    base_models=fold_models,   # list of K fitted LightGBM, CatBoost, or XGBoost models
    folds=fold_val_indices,    # list of K validation index arrays
    oof_m0=oof_raw_margins,    # strictly out-of-fold raw log-odds from fold_models
    cat_features=cat_cols,
)
probs = tkn.predict_proba(X_test)  # safe no-op if gated off!
print(tkn.report_)

# 2) Multi-scale wrapper (LightGBM + TreeKernelNewton + Periodic PLR-SwiGLU)
clf = TKRClassifier(n_folds=4, random_state=42).fit(X_train, y_train, cat_features=cat_cols)
probs_tkr = clf.predict_proba(X_test)
```

---

## Honest Pre-Registered Results (8 Unseen OpenML Datasets, 0.00% Duplicates)

Evaluated once with frozen code across 8 never-before-touched OpenML-CC18 / Grinsztajn datasets (5-fold stratified CV, identical $K=4$ inner folds):

| Dataset | 4x LGBM | LGBM + TKN (ours) | 4x CatBoost | CatBoost + TKN (ours) | LogStack `[m0, plr, 1]` | TKR-GBDT (ours) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `house_16H` | 0.2400 | 0.2400 (0/5) | 0.2396 | 0.2396 (0/5) | — | **0.2374** |
| `elevators` | 0.2542 | 0.2542 (0/5) | 0.2636 | 0.2636 (0/5) | **0.2320** | **0.2320** |
| `ailerons` | 0.2532 | 0.2532 (0/5) | 0.2549 | 0.2549 (0/5) | — | **0.2527** |
| `cpu_act` | 0.1427 | 0.1427 (0/5) | **0.1396** | **0.1396** (0/5) | — | 0.1414 |
| `kin8nm` | 0.2824 | 0.2548 (5/5) | 0.2586 | 0.2424 (5/5) | 0.2134 | **0.2105** |
| `sylvine` | 0.1553 | 0.1488 (3/5) | 0.1502 | **0.1351** (5/5) | 0.1521 | 0.1487 |
| `mozilla4` | 0.1392 | 0.1392 (0/5) | 0.1428 | 0.1428 (0/5) | — | 0.1390 |
| `churn` | 0.1612 | 0.1568 (3/5) | 0.1499 | **0.1496** (1/5) | 0.1527 | 0.1520 |
| **Mean (D=8)** | **0.2035** | **0.1987** *(3W/5T/0L)* | **0.1999** | **0.1959** *(3W/5T/0L)* | — | **0.1892** *(8W/0L vs LGBM, p=0.0039)* |

### What Is Proven vs. Honest Limitations
- **Proven:** Pure closed-form `TreeKernelNewton` (zero neural net, zero GPU) delivers large gains on local-manifold, noisy-subspace, and mixed-categorical datasets — including **−10.0% LogLoss on top of CatBoost** on `sylvine` (`0.1502 → 0.1351`), **−6.3%** on `kin8nm` (`0.2586 → 0.2424`), and **−5.0%** on `Phoneme` (`0.2520 → 0.2394`) — with **0 losses** on any unseen dataset and **0 false positives** on pure noise. On `sylvine`, `churn`, and `Phoneme`, pure tree-leaf kernels (`isig=0`) decisively beat Gaussian $k$-NN residual smoothing (`κ=0`).
- **Honest limitations:**
  1. `TKN` alone stayed safely off (`0/5` folds) on 5/8 unseen datasets (`p = 0.125` across $D=8$); it is a **regime-specific, zero-harm booster**, not yet a universal SOTA replacement.
  2. On dormant smooth datasets like `elevators`, `TKR-GBDT`'s gain over LightGBM equals plain OOF affine logistic stacking (`LogStack = 0.2320 == TKR`).
  3. Because 0th-order local averaging interpolates inside support rather than fitting slopes, far OOD queries decay safely back to the base GBDT rather than extrapolating. Extending to **1st-order local-linear tree-kernel Newton** and scaling evaluation to 20+ multi-seed TabArena benchmarks are the next planned milestones.

---

## Repository Layout

- [`src/tree_kernel_newton/`](./src/tree_kernel_newton/) — Core `TreeKernelNewton` and `TKRClassifier` implementation
- [`tests/test_tkn.py`](./tests/test_tkn.py) — Unit & scientific-integrity tests (`pytest -v`)
- [`benchmarks/`](./benchmarks/) — Reproducible 8-unseen OpenML benchmark + archived JSON results
- [`paper/`](./paper/) — arXiv LaTeX draft (`main.tex`, `references.bib`) + Markdown mirror (`article.md`)

## Contributors

- **8bitgfx** ([@8bitgfx](https://github.com/8bitgfx))
- **aviadr1** ([@aviadr1](https://github.com/aviadr1))
