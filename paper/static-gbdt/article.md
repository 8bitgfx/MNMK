# RMA (Residual Memory Adapter): Supervised Tree-Kernel Local-Newton Post-Processing for GBDTs

> [!NOTE]
> **Historical Draft (`v0.1` Static Post-Processor) — Context & Gaps:**  
> Preserved below as the original offline post-processing draft (mirror of [`paper/static-gbdt/main.tex`](./main.tex)). Note three key audit findings (see [`docs/standards-and-gaps.md`](../../docs/standards-and-gaps.md)): (1) the protocol, code, and results arrived in the initial commit so "pre-registered" cannot be independently verified from git history; (2) standalone `StaticResidualAdapter` activates on 3/8 datasets (`Wilcoxon p = 0.125`) against untuned default base models, while `TKR-GBDT` gains on the 5 dormant datasets come entirely from MLP stacking; and (3) **MoDeVa 2.0's GBDT Leaf Kernel (`residual_gnw`, July 2026)** is nearly identical to this static head and must be cited and benchmarked before any submission.

**Authors:** 8bitgfx, aviadr1  
**Created with:** [MnM (`8bitgfx/mnm`)](https://github.com/8bitgfx/mnm)  
**Status:** Historical `v0.1` working draft (mirror of [`paper/static-gbdt/main.tex`](./main.tex))  
**Repository:** https://github.com/aviadr1/residual-memory-adapter

---

## Abstract

Gradient Boosted Decision Trees (GBDTs) such as LightGBM and CatBoost remain strong defaults on tabular data, yet their piecewise-constant axis-aligned partitions incur local staircase error on curved manifolds and noisy-subspace tasks. Recent retrieval-augmented tabular neural architectures (TabR, ModernNCA) reduce this error via GPU-trained supervised neighborhood metrics. We propose **Tree-Kernel Local-Newton Post-Processing (`StaticResidualAdapter`, TKN)** — a closed-form, zero-training, model-agnostic post-processor that extracts a supervised product kernel directly from any fitted $K$-fold GBDT ensemble using its leaf co-occurrence kernel and gain-weighted anisotropic continuous metric, accelerated on CPU via Johnson–Lindenstrauss leaf projection.

On top of out-of-fold base log-odds $m_0^{\text{oof}}(x)$, TKN applies a single damped local Newton–Raphson residual step gated by a nested out-of-fold paired Diebold–Mariano test. Across a frozen, zero-peeking 5-fold CV benchmark of **8 unseen OpenML-CC18 / Grinsztajn datasets** (all `0.00%` exact duplicates) plus `Phoneme`, TKN incurs **zero losses** on both LightGBM and CatBoost, reducing CatBoost log-loss by **−10.0%** on `sylvine` (`0.1502 → 0.1351`), **−6.3%** on `kin8nm` (`0.2586 → 0.2424`), and **−5.0%** on `Phoneme` (`0.2520 → 0.2394`). Ablations separate tree-leaf kernels (`isig=0`) from Gaussian kNN residual smoothing (`κ=0`) and affine logistic stacking (`LogStack`), and we transparently document all negative results and limitations.

---

## 1. Key Equation

Given a fitted $K$-fold GBDT ensemble with strictly out-of-fold margins $m_0^{\text{oof}}(x_i)$ and probabilities $p_{0,i} = \sigma(m_0^{\text{oof}}(x_i))$, define:

$$K_{\text{tree}}(x, x_i) = \frac{1}{T}\sum_{t=1}^T \mathbb{I}[\ell_t(x) = \ell_t(x_i)], \qquad D_a^2(x, x_i) = \frac{1}{|\mathcal{C}_{\text{num}}|}\sum_{j \in \mathcal{C}_{\text{num}}} a_j^2 (\tilde{z}_j(x) - \tilde{z}_j(x_i))^2$$

where $a_j \propto \sqrt{0.05 + 0.95 \bar{g}_j}$ scales continuous dimensions by normalized GBDT split gain and $\tilde{z} = 3\operatorname{arcsinh}(z/3)$. With product kernel weights $w_i(x) \propto \exp(-\text{isig}\cdot D_a^2(x,x_i) + \kappa \cdot K_{\text{tree}}(x,x_i))$ over the top-$M \le 192$ JL-retrieved neighbors, TKN outputs the closed-form local Newton–Raphson log-odds correction:

$$\hat{r}(x) = \operatorname{clip}\!\left(\frac{\sum_{i \in \mathcal{N}_M(x)} w_i(x)\,(y_i - p_{0,i})}{\sum_{i \in \mathcal{N}_M(x)} w_i(x)\,p_{0,i}(1 - p_{0,i}) + \lambda},\; -3.5,\; 3.5\right)$$

gated by a single-hypothesis nested OOF paired Diebold–Mariano test ($p < 0.05$).

---

## 2. Pre-Registered 8-Unseen OpenML Benchmark (5-Fold CV, 0.00% Duplicates)

| Dataset ($n \times p$) | 4x LGBM | +TempCal | +TKN (ours) | 4x CatBoost | CB+TKN (ours) | OptBlend | TKR-GBDT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `house_16H` (22.8k × 16) | 0.2400 | 0.2400 | 0.2400 (0/5) | 0.2396 | 0.2396 (0/5) | 0.2381 | **0.2374** |
| `elevators` (16.6k × 18) | 0.2542 | 0.2525 | 0.2542 (0/5) | 0.2636 | 0.2636 (0/5) | 0.2378 | **0.2320** |
| `ailerons` (13.8k × 40) | 0.2532 | 0.2532 | 0.2532 (0/5) | 0.2549 | 0.2549 (0/5) | 0.2531 | **0.2527** |
| `cpu_act` (8.2k × 21) | 0.1427 | 0.1423 | 0.1427 (0/5) | **0.1396** | **0.1396** (0/5) | 0.1414 | 0.1414 |
| `kin8nm` (8.2k × 8) | 0.2824 | 0.2824 | 0.2548 (5/5) | 0.2586 | 0.2424 (5/5) | 0.2192 | **0.2105** |
| `sylvine` (5.1k × 20) | 0.1553 | 0.1526 | 0.1488 (3/5) | 0.1502 | **0.1351** (5/5) | 0.1549 | 0.1487 |
| `mozilla4` (15.5k × 5) | 0.1392 | **0.1386** | 0.1392 (0/5) | 0.1428 | 0.1428 (0/5) | 0.1393 | 0.1390 |
| `churn` (5.0k × 20, 4c) | 0.1612 | 0.1563 | 0.1568 (3/5) | 0.1499 | **0.1496** (1/5) | 0.1602 | 0.1520 |
| **Mean LogLoss (D=8)** | **0.2035** | **0.2022** | **0.1987** | **0.1999** | **0.1959** | **0.1930** | **0.1892** |
| **Mean ROC-AUC (D=8)** | 0.9603 | 0.9603 | 0.9618 | 0.9613 | 0.9623 | 0.9645 | **0.9647** |

---

## 3. Diagnostic Ablations (`LogStack` vs `TKR`, `TreeOnly` vs `kNNOnly`)

| Dataset | 4x LGBM | OptBlend | LogStack `[m0, plr, 1]` | TKR-GBDT | TKN-Hyb | TreeOnly (`isig=0`) | kNNOnly (`κ=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phoneme` (dev) | 0.2589 | 0.2554 | 0.2553 | **0.2432** | 0.2439 | **0.2456** | 0.2493 |
| `sylvine` | 0.1553 | 0.1549 | 0.1521 | 0.1487 | 0.1445 | **0.1427** | 0.1516 |
| `churn` | 0.1612 | 0.1602 | 0.1527 | **0.1520** | 0.1551 | **0.1543** | 0.1574 |
| `kin8nm` | 0.2824 | 0.2192 | 0.2134 | **0.2105** | 0.2548 | 0.2696 | **0.2548** |
| `elevators` | 0.2542 | 0.2378 | **0.2320** | **0.2320** | 0.2542 | 0.2542 | 0.2542 |

---

## 4. Open Items Before arXiv Submission
- [ ] Run 20–30 dataset multi-seed TabArena benchmark (balanced native classification vs binarized regression) including tuned GBDTs, TabM, and RealMLP.
- [ ] Test 1st-order Local-Linear Tree-Kernel Newton to address smooth sloped manifolds (`house_16H`, `elevators`, `ailerons`, `cpu_act`).
- [ ] Compile `paper/static-gbdt/main.tex` to PDF via Overleaf / `pdflatex` + `bibtex` and finalize author affiliations.
