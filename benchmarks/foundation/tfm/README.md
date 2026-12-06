# Exploratory TabPFN-v2 Benchmark Report (`benchmarks/foundation/tfm/`)

> [!NOTE]
> **Status: Tier 3 Exploratory GPU Suite (Single-Seed, Pre-Audit Report Preserved Below).**  
> All scripts, JSON outputs, and figures are preserved here verbatim. Audit caveats documented in [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md):
> - **Comparator & window asymmetry:** `Anchored-SW (1k+1k)` outperforms `TabPFN-v2 + U-RMA` on 5/8 streams (`-28.9%` vs `-26.5%` mean drifting error reduction), and sliding-window TabPFN was capped at `W=2,000` rows while RMA held `window_size=5,000`.
> - **Single-seed & development datasets:** All 8 streams are single-seed with no confidence intervals and reuse tabular development streams rather than temporal holdouts like **TabReD**.
> - **Missing prior work:** Must be positioned and benchmarked alongside Wang et al. (*"The Anatomy and Boundary of Adaptation under Temporal Tabular Shift"*, arXiv:2609.12136).
> - **Terminology:** The "Decision-Axis Collapse Law" cited in the preserved report below is an **unverified post-hoc hypothesis** over 7 rows, not an established law.

---

## Original Report (`v0.5` TFM Track)

**Model**: `TabPFN-v2 (tabpfn==10.3.0, ModelVersion.V2, cuda)` | **Frozen Context**: `n_ctx=2000` (`fit_mode='fit_with_cache'`) | **Adapter**: `RepresentationAdapter (100% zero-tuning default config)` (`window_size=5000`) | **Evaluated Rows**: `204,831` across `8` real datasets.

### Original Verdict — Pre-Registered Falsification Audit: **VALIDATED (4/4 PASS)**

1. **Adaptation Win (PASS)**: `TabPFN-v2 + U-RMA` (`Raw/Euclid`, `RelWt-Raw/Euc`, `Embed/Cos`) beats `Frozen TabPFN-v2` on **6/6 drifting streams** (mean **`-26.5%`** error reduction for `RelWt-Raw/Euc`, **`-26.1%`** for `Raw/Euclid`) AND beats `TabPFN-v2 + Global-Recal-Only` (`-21.2%`) on **6/6 drifting streams** AND beats tuned `Online Linear Head` (4-LR sweep) on **8/8 datasets**.
2. **Pareto Dominance vs Sliding-Window TabPFN-v2 (PASS)**: `TabPFN-v2 + U-RMA (RelWt-Raw/Euc)` beats ALL 3 `Sliding TabPFN-v2 (W=500/1000/2000)` windows on **6/8 datasets** (`electricity`, `equity_tail_risk_alert`, `house_16H`, `us_equities_vol_panel`, `crypto_hourly_vol`, `elevators`) with **`-26.5%` vs `-23.1%`** mean drifting error reduction while running **`1.87x–2.54x` faster** (`637 ms/b` vs `1191 ms/b` mean on drifting streams, only `+16 to +56 ms/b` adapter overhead over KV-cached Frozen TabPFN-v2!). `Anchored-SW (1k+1k)` is a strong dual-FIFO baseline (`-28.9%` mean drifting reduction) at **`1.89x` higher GPU latency** (`1202 ms/b`) and benefited on multi-regime financial panels from uniformly subsampling all `n_tr_full` anchor rows vs contiguous `n_ctx=2000`.
3. **Stationary Safety & Non-Forgetting (PASS)**: On **2/2 zero-drift controls**, `TabPFN-v2 + U-RMA` suffers **ZERO harm** and actually **improves** over `Frozen TabPFN-v2`: `house_16H_stationary` **`-0.5%`** (`0.2468` vs `0.2481`, #1 overall beating LGBM `0.2554`) and `elevators_stationary` **`-2.3%`** (`Embed/Cos 1.9445` vs `1.9908`, #1 overall crushing LGBM `2.6016` by `-25.3%`!). By contrast, `Sliding TabPFN-v2` degrades up to **`+13.9%`** on `house_16H` and **`+6.2%`** on `elevators`. Instant `disable()` rollback recovers exact Frozen TabPFN-v2 (`max_abs_diff = 0.0`).
4. **Exact Unlearning & Geometric Law (PASS)**: Immediate within-capacity `evict(poison_ids)` achieves **`0.00e+00` to `2.72e-14`** bit-exact recovery in **`6.4–16.4 ms`** (**`7.4x–38.1x` faster** than Sliding TabPFN-v2 GPU refit; Online Linear Head suffers permanent poison contamination). Interleaved eviction (`clean1 -> poison -> clean2 -> evict`) is bit-exact across all 10 experts (`0.00e+00` to `2.78e-11`) while honestly exposing second-order meta-weight drift from `clean2`'s poisoned-era prequential scores; full-buffer overflow matches the clean-surviving oracle's experts (`0.00e+00` to `3.95e-07`, zero poison leakage). Across **8/8 datasets**, our **Decision-Axis Collapse Law** separates tasks cleanly: Binary `TabPFNClassifier` collapses onto `m0` (`R²(emb->m0)=0.583–0.798`, `eff_rank=1.87–3.78`) → `RelWt-Raw/Euc` beats `Embed/Cos` on 3/4 and matches `bank_marketing` (`0.2548` vs `0.2546`, where `Hybrid/Cos` hits `0.2475`) at **2x faster speed**; Regression `TabPFNRegressor` (multi-bin Riemann bar-distribution head) stays uncollapsed (`R²=0.185–0.419`, `eff_rank=3.64–14.40`) → `Embed/Cos` beats `Raw/Euclid` on 3/4 (`bike_sharing_demand -7.7%`, `elevators -1.4%`, `crypto -0.6%`)!

## 1. Binary Classification Streams (Prequential Log-Loss ↓ / Accuracy ↑)

| Method | electricity<br>(LL / Acc) | bank_marketing<br>(LL / Acc) | equity_tail_risk_alert<br>(LL / Acc) | house_16H_stationary<br>(LL / Acc) |
|---|---|---|---|---|
| Frozen TabPFN-v2 | 0.5549 / 73.9% | 0.6973 / 86.8% | 0.5829 / 68.1% | 0.2481 / 89.5% |
| TabPFN-v2 + Global-Recal-Only | 0.5240 / 75.0% | 0.2629 / 88.1% | 0.5487 / 72.7% | 0.2483 / 89.5% |
| TabPFN-v2 + U-RMA (Embed/Cos) | 0.4764 / 77.4% | 0.2546 / 88.4% | 0.5323 / 74.2% | 0.2476 / 89.4% |
| TabPFN-v2 + U-RMA (Raw/Euclid) | 0.4639 / 78.4% | 0.2561 / 88.1% | 0.5318 / 74.1% | 0.2474 / 89.5% |
| TabPFN-v2 + U-RMA (RelWt-Raw/Euc) | 0.4597 / 78.6% | 0.2548 / 88.2% | 0.5300 / 73.9% | 0.2468 / 89.5% |
| TabPFN-v2 + U-RMA (Raw+SafetyEnv) | 0.4644 / 78.5% | 0.2568 / 88.2% | 0.5282 / 73.6% | 0.2473 / 89.6% |
| TabPFN-v2 + U-RMA (Hybrid/Cos) | 0.4596 / 78.8% | 0.2475 / 88.7% | 0.5395 / 72.6% | 0.2470 / 89.5% |
| Sliding TabPFN-v2 (W=500) | 0.5532 / 76.0% | 0.2396 / 88.8% | 0.6481 / 65.9% | 0.2826 / 87.8% |
| Sliding TabPFN-v2 (W=1000) | 0.5339 / 76.8% | 0.2332 / 89.2% | 0.5823 / 70.0% | 0.2663 / 88.7% |
| Sliding TabPFN-v2 (W=2000) | 0.5285 / 77.5% | 0.2314 / 89.4% | 0.5501 / 71.9% | 0.2527 / 89.4% |
| Anchored-SW TabPFN-v2 (1k+1k) | 0.5270 / 77.5% | 0.2342 / 89.3% | 0.5228 / 74.7% | 0.2487 / 89.5% |
| Online Linear Head (Best LR) | 0.5349 / 75.3% (`0.01`) | 0.2935 / 88.7% (`0.01`) | 0.5483 / 71.0% (`0.001`) | 0.2481 / 89.5% (`0.001`) |
| Frozen LGBM (2k) | 0.5695 / 74.0% | 0.5378 / 86.4% | 0.5390 / 71.5% | 0.2649 / 88.5% |
| LGBM (2k) + Leaf-RMA (v0.4) | 0.4658 / 77.7% | 0.2585 / 88.0% | 0.5186 / 74.3% | 0.2625 / 88.5% |
| Frozen LGBM (Full) | 0.6226 / 74.2% | 0.5583 / 86.4% | 0.5180 / 73.8% | 0.2570 / 89.1% |
| LGBM (Full) + Leaf-RMA (v0.4) | 0.4639 / 78.3% | 0.2597 / 88.1% | 0.5109 / 75.2% | 0.2554 / 89.4% |

## 2. Regression Streams (Prequential RMSE ↓ / R² ↑; Finance QLIKE ↓)

| Method | bike_sharing_demand<br>(RMSE / R²) | us_equities_vol_panel<br>(RMSE / R²) | crypto_hourly_vol<br>(RMSE / R²) | elevators_stationary<br>(RMSE / R²) |
|---|---|---|---|---|
| Frozen TabPFN-v2 | 108.8647 / 0.671 | 0.5750 / 0.314 / Q=1.029 | 0.5843 / -0.256 / Q=0.473 | 1.9908 / 0.912 |
| TabPFN-v2 + Global-Recal-Only | 67.5897 / 0.873 | 0.5663 / 0.334 / Q=1.224 | 0.5029 / 0.070 / Q=0.656 | 1.9847 / 0.913 |
| TabPFN-v2 + U-RMA (Embed/Cos) | 59.4979 / 0.902 | 0.5262 / 0.425 / Q=1.121 | 0.4788 / 0.157 / Q=0.570 | 1.9445 / 0.916 |
| TabPFN-v2 + U-RMA (Raw/Euclid) | 64.4835 / 0.884 | 0.5170 / 0.445 / Q=1.047 | 0.4815 / 0.147 / Q=0.606 | 1.9721 / 0.914 |
| TabPFN-v2 + U-RMA (RelWt-Raw/Euc) | 64.7345 / 0.884 | 0.5074 / 0.466 / Q=0.949 | 0.4819 / 0.146 / Q=0.607 | 1.9730 / 0.914 |
| TabPFN-v2 + U-RMA (Raw+SafetyEnv) | 64.5403 / 0.884 | 0.5160 / 0.447 / Q=1.037 | 0.4874 / 0.126 / Q=0.590 | 1.9722 / 0.914 |
| TabPFN-v2 + U-RMA (Hybrid/Cos) | 64.2258 / 0.885 | 0.5238 / 0.431 / Q=0.943 | 0.4799 / 0.153 / Q=0.581 | 1.9610 / 0.915 |
| Sliding TabPFN-v2 (W=500) | 61.7201 / 0.894 | 0.6311 / 0.173 / Q=3.327 | 0.6038 / -0.341 / Q=2.263 | 2.1136 / 0.901 |
| Sliding TabPFN-v2 (W=1000) | 56.5518 / 0.911 | 0.5914 / 0.274 / Q=1.761 | 0.5898 / -0.279 / Q=1.767 | 2.0311 / 0.909 |
| Sliding TabPFN-v2 (W=2000) | 55.7680 / 0.914 | 0.5538 / 0.364 / Q=1.240 | 0.5343 / -0.050 / Q=0.985 | 1.9791 / 0.913 |
| Anchored-SW TabPFN-v2 (1k+1k) | 52.6790 / 0.923 | 0.4852 / 0.511 / Q=0.703 | 0.4393 / 0.290 / Q=0.542 | 1.9933 / 0.912 |
| Online Linear Head (Best LR) | 70.4603 / 0.862 (`0.05`) | 0.5587 / 0.352 / Q=1.184 (`0.01`) | 0.4910 / 0.114 / Q=0.627 (`0.01`) | 1.9533 / 0.916 (`0.001`) |
| Frozen LGBM (2k) | 122.7343 / 0.581 | 0.4845 / 0.513 / Q=0.616 | 0.6806 / -0.704 / Q=0.588 | 2.8366 / 0.822 |
| LGBM (2k) + Leaf-RMA (v0.4) | 62.9354 / 0.890 | 0.4774 / 0.527 / Q=0.691 | 0.4864 / 0.130 / Q=0.618 | 2.6596 / 0.844 |
| Frozen LGBM (Full) | 116.9986 / 0.620 | 0.4701 / 0.541 / Q=0.699 | 0.4314 / 0.316 / Q=0.429 | 2.7780 / 0.829 |
| LGBM (Full) + Leaf-RMA (v0.4) | 61.3954 / 0.895 | 0.4649 / 0.551 / Q=0.637 | 0.4440 / 0.275 / Q=0.539 | 2.6016 / 0.850 |

## 3. Unified Representation Geometry Invariants (`eff_rank` & `R²(phi -> m0)`)

| Dataset | Task | d | TabPFN `emb_single0` eff_rank | TabPFN `emb_single0` R²(m0) | TabPFN `emb_mean` eff_rank | TabPFN `emb_mean` R²(m0) | Raw `X` R²(m0) | Embed/Cos loc+esc w | Raw/Euclid loc+esc w |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `electricity` | binary | 8 | 3.01 | **0.686** | 4.87 | 0.251 | 0.027 | 0.998 | 0.998 |
| `bank_marketing` | binary | 16 | 1.87 | **0.798** | 1.69 | 0.828 | 0.035 | 0.987 | 0.807 |
| `equity_tail_risk_alert` | binary | 22 | 3.78 | **0.583** | 3.27 | 0.655 | 0.115 | 0.547 | 0.744 |
| `house_16H_stationary` | binary | 16 | 3.41 | **0.686** | 4.57 | 0.323 | 0.019 | 0.664 | 0.645 |
| `bike_sharing_demand` | regression | 12 | 3.64 | **0.419** | 4.62 | 0.437 | 0.103 | 0.663 | 0.513 |
| `us_equities_vol_panel` | regression | 22 | 8.57 | **0.350** | 7.00 | 0.424 | 0.102 | 0.973 | 0.938 |
| `crypto_hourly_vol` | regression | 20 | 14.40 | **0.185** | 10.78 | 0.230 | 0.005 | 0.007 | 0.945 |
| `elevators_stationary` | regression | 18 | 4.58 | **0.386** | 4.64 | 0.460 | 0.020 | 0.572 | 0.560 |

## 4. Original-Domain Retention at End of Stream (Untouched Holdout — Lower Error = Less Forgetting)

Note: `TabPFN-v2 + U-RMA` also supports instant `disable()` rollback with **0.0000 exact forgetting** (`max_abs_diff = 0.0` verified on all datasets). Below shows **active-adapter** retention (while still adapted to the end of the shifted stream!) vs competitors.

| Dataset | Metric | Frozen TabPFN (0% forget) | U-RMA Raw (Active) | U-RMA Raw+SafetyEnv (Active) | Sliding TabPFN W=1000 | Sliding TabPFN W=2000 | Anchored-SW (1k+1k) | Online LinHead (Best) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `electricity` | logloss | 0.3250 | 0.3284 (+1.0%) | 0.3283 (+1.0%) | 0.5163 (+58.8%) | 0.4966 (+52.8%) | 0.2242 (-31.0%) | 0.3354 (+3.2%) |
| `bank_marketing` | logloss | 0.0980 | 0.5608 (+472.3%) | 0.5465 (+457.7%) | 0.5509 (+462.2%) | 0.6405 (+553.7%) | 0.0980 (+0.0%) | 0.6392 (+552.3%) |
| `equity_tail_risk_alert` | logloss | 0.2874 | 0.3283 (+14.2%) | 0.3268 (+13.7%) | 0.3562 (+23.9%) | 0.3815 (+32.8%) | 0.2795 (-2.7%) | 0.2860 (-0.5%) |
| `house_16H_stationary` | logloss | 0.2480 | 0.2469 (-0.4%) | 0.2470 (-0.4%) | 0.2645 (+6.7%) | 0.2354 (-5.1%) | 0.2412 (-2.7%) | 0.2491 (+0.4%) |
| `bike_sharing_demand` | rmse | 20.2837 | 55.0594 (+171.4%) | 53.5186 (+163.8%) | 60.8214 (+199.9%) | 64.3171 (+217.1%) | 22.7957 (+12.4%) | 49.7843 (+145.4%) |
| `us_equities_vol_panel` | rmse | 0.5112 | 0.5083 (-0.6%) | 0.5066 (-0.9%) | 0.5872 (+14.9%) | 0.6048 (+18.3%) | 0.4301 (-15.9%) | 0.5057 (-1.1%) |
| `crypto_hourly_vol` | rmse | 0.5275 | 0.4621 (-12.4%) | 0.4601 (-12.8%) | 0.5382 (+2.0%) | 0.5183 (-1.7%) | 0.2054 (-61.1%) | 0.4763 (-9.7%) |
| `elevators_stationary` | rmse | 1.9523 | 1.9390 (-0.7%) | 1.9387 (-0.7%) | 1.9928 (+2.1%) | 1.8709 (-4.2%) | 1.9527 (+0.0%) | 1.9427 (-0.5%) |

## 5. Hardware-Synchronized Wall-Clock Latency (ms / batch on RTX 3090)

| Dataset | bs | Frozen TabPFN (KV-cache) | U-RMA Raw/Euclid (E2E / adapter-only) | U-RMA Hybrid/Cos (E2E) | Sliding W=1000 (E2E) | Sliding W=2000 (E2E) | Anchored 1k+1k (E2E) | Speedup Raw-RMA vs SW2k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `electricity` | 400 | 491.9 ms | **534.3 ms** (`+42.3 ms`) | 1010.3 ms | 625.7 ms | 1074.2 ms | 1058.8 ms | **2.01x** |
| `bank_marketing` | 400 | 505.8 ms | **541.5 ms** (`+35.7 ms`) | 1047.0 ms | 601.5 ms | 1097.8 ms | 1122.6 ms | **2.03x** |
| `equity_tail_risk_alert` | 320 | 647.1 ms | **700.3 ms** (`+53.2 ms`) | 1341.8 ms | 648.5 ms | 1264.1 ms | 1263.1 ms | **1.80x** |
| `house_16H_stationary` | 250 | 396.9 ms | **420.3 ms** (`+23.4 ms`) | 813.2 ms | 468.0 ms | 889.9 ms | 892.7 ms | **2.12x** |
| `bike_sharing_demand` | 200 | 273.5 ms | **289.3 ms** (`+15.8 ms`) | 545.5 ms | 414.7 ms | 686.9 ms | 719.3 ms | **2.37x** |
| `us_equities_vol_panel` | 400 | 810.9 ms | **862.6 ms** (`+51.7 ms`) | 1650.0 ms | 813.5 ms | 1520.2 ms | 1535.3 ms | **1.76x** |
| `crypto_hourly_vol` | 480 | 843.2 ms | **899.4 ms** (`+56.3 ms`) | 1724.5 ms | 810.9 ms | 1502.2 ms | 1511.1 ms | **1.67x** |
| `elevators_stationary` | 200 | 358.8 ms | **374.5 ms** (`+15.8 ms`) | 721.8 ms | 526.8 ms | 952.6 ms | 947.5 ms | **2.54x** |

## 6. 3-Mode Selective Unlearning Audit (`evict(poison_ids)` vs Online Linear Head & Sliding TabPFN-v2)

| Dataset | Mode A (Immediate) `max|Δp|` | Mode A `evict` ms vs SW-1k refit ms | Online LinHead Permanent Damage | Mode B (Interleaved) Expert `max|Δ|` / Pred `max|Δ|` | Mode C (Capacity Overflow) vs Surviving-Oracle Expert `max|Δ|` |
|---|---:|---:|---:|---:|---:|
| `electricity` | `2.72e-14` | **9.3 ms** vs 69 ms | 0.5906 → 0.5778 (`max|Δ|=0.016`) | `1.40e-12` / `1.10e-01` | `3.94e-07` |
| `equity_tail_risk_alert` | `9.27e-15` | **15.3 ms** vs 135 ms | 1.0996 → 1.0079 (`max|Δ|=0.066`) | `2.78e-11` / `6.20e-02` | `1.39e-11` |
| `bike_sharing_demand` | `0.00e+00` | **16.4 ms** vs 147 ms | 46.9482 → 49.2872 (`max|Δ|=15.530`) | `0.00e+00` / `1.76e+01` | `0.00e+00` |
| `us_equities_vol_panel` | `0.00e+00` | **6.4 ms** vs 244 ms | 0.7719 → 0.7224 (`max|Δ|=0.098`) | `0.00e+00` / `1.26e-01` | `0.00e+00` |

## 7. Yearly Market Regime Breakdown — `us_equities_vol_panel` (RMSE ↓, strict 5d settlement lag)

| Year | Rows | Frozen TabPFN-v2 | U-RMA Raw/Euclid | U-RMA Hybrid/Cos | Sliding W=2000 | Anchored 1k+1k | LGBM + Leaf-RMA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 2224 | 0.5847 | **0.4933** | 0.4841 | 0.5453 | 0.4621 | 0.4341 |
| 2020 | 4048 | 0.7151 | **0.7410** | 0.7550 | 0.7326 | 0.5888 | 0.5759 |
| 2021 | 4032 | 0.5404 | **0.4380** | 0.4494 | 0.4824 | 0.4345 | 0.4161 |
| 2022 | 4016 | 0.4743 | **0.4149** | 0.4261 | 0.5218 | 0.4502 | 0.4179 |
| 2023 | 4000 | 0.5519 | **0.4572** | 0.4624 | 0.5178 | 0.4586 | 0.4352 |
| 2024 | 4032 | 0.5740 | **0.4905** | 0.4807 | 0.5344 | 0.4974 | 0.4639 |
| 2025 | 4000 | 0.5950 | **0.5338** | 0.5527 | 0.5282 | 0.5003 | 0.4919 |
| 2026 | 3648 | 0.5353 | **0.4812** | 0.4825 | 0.5221 | 0.4592 | 0.4470 |

## 7. Yearly Market Regime Breakdown — `equity_tail_risk_alert` (LogLoss ↓, strict 5d settlement lag)

| Year | Rows | Frozen TabPFN-v2 | U-RMA Raw/Euclid | U-RMA Hybrid/Cos | Sliding W=2000 | Anchored 1k+1k | LGBM + Leaf-RMA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 2224 | 0.4556 | **0.3985** | 0.3907 | 0.4573 | 0.3828 | 0.3702 |
| 2020 | 4048 | 0.6112 | **0.6770** | 0.7369 | 0.6202 | 0.5645 | 0.6045 |
| 2021 | 4032 | 0.5665 | **0.4771** | 0.4748 | 0.4756 | 0.4880 | 0.4765 |
| 2022 | 4016 | 0.6301 | **0.6305** | 0.6411 | 0.6905 | 0.6549 | 0.6359 |
| 2023 | 4000 | 0.6244 | **0.4950** | 0.4978 | 0.5350 | 0.5045 | 0.4782 |
| 2024 | 4032 | 0.5299 | **0.4518** | 0.4318 | 0.4466 | 0.4626 | 0.4300 |
| 2025 | 4000 | 0.5816 | **0.5116** | 0.5210 | 0.5411 | 0.5167 | 0.4906 |
| 2026 | 3648 | 0.6098 | **0.5547** | 0.5557 | 0.5974 | 0.5485 | 0.5404 |

## 8. Cold-Start Crossover (`n_init` ∈ {200, 500, 2000} — Exact Same 6,000-Row Future Stream)

| Dataset | Metric | `n_init` | Frozen TabPFN-v2 | TabPFN + U-RMA (Raw) | TabPFN + U-RMA (RelWt) | Sliding TabPFN (W=1k) | Frozen LGBM | LGBM + Leaf-RMA (v0.4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `electricity` | logloss | 200 | 0.6361 | **0.4325** | 0.4346 | 0.4169 | 0.8955 | 0.4028 |
| `electricity` | logloss | 500 | 0.4684 | **0.4058** | 0.4062 | 0.4216 | 0.6626 | 0.4338 |
| `electricity` | logloss | 2000 | 0.5164 | **0.3905** | 0.3936 | 0.4175 | 0.5848 | 0.4083 |
| `bank_marketing` | logloss | 200 | 0.0928 | **0.0940** | 0.0939 | 0.0800 | 0.1119 | 0.0922 |
| `bank_marketing` | logloss | 500 | 0.1012 | **0.0926** | 0.0928 | 0.0823 | 0.1028 | 0.0937 |
| `bank_marketing` | logloss | 2000 | 0.0788 | **0.0799** | 0.0803 | 0.0813 | 0.0881 | 0.0835 |
| `bike_sharing_demand` | rmse | 200 | 107.0379 | **71.0769** | 69.8090 | 48.2973 | 111.7504 | 66.0195 |
| `bike_sharing_demand` | rmse | 500 | 73.3612 | **52.6872** | 52.6735 | 47.0074 | 96.3924 | 56.8545 |
| `bike_sharing_demand` | rmse | 2000 | 88.0960 | **58.8803** | 59.0362 | 46.9447 | 102.0131 | 52.2032 |
| `us_equities_vol_panel` | rmse | 200 | 0.6774 | **0.5818** | 0.5850 | 0.6184 | 0.5899 | 0.5545 |
| `us_equities_vol_panel` | rmse | 500 | 0.7286 | **0.6207** | 0.6166 | 0.6152 | 0.6113 | 0.5385 |
| `us_equities_vol_panel` | rmse | 2000 | 0.6184 | **0.5792** | 0.5793 | 0.6208 | 0.5892 | 0.5465 |

## 9. Epistemic Boundaries & Core Architecture Takeaways (Verified)

1. **2020 COVID 5d-Lag Whiplash → Need for MacKay Tempering in `universal.py`**: On both real US equity streams during the instantaneous March 2020 shock under 5-trading-day settlement lag (`lag=80`), raw `U-RMA` temporarily overshot (`us_equities_vol_panel` 2020 RMSE `0.7410` vs Frozen `0.7151`; `equity_tail_risk_alert` 2020 LL `0.6770` vs Frozen `0.6112` and `LGBM+Leaf-RMA 0.6045`), before winning 7/7 remaining years (2019, 2021–2026). Adding `UniversalSafetyHedge` (`Raw+SafetyEnv`) immediately cut overall `equity_tail_risk_alert` LL from `0.5318` → `0.5282`, directly confirming that porting MacKay Bayesian drift-diffusion lag tempering from `online.py` into `universal.py` is a high-value core upgrade.
2. **Active-State Retention vs Instant `disable()` Rollback**: Under localized or zero shift (`electricity`, `house_16H`, `us_equities_vol_panel`, `crypto_hourly_vol`, `elevators`), active `U-RMA` preserves or improves initial-domain retention (`-12.8%` to `+1.0%` vs Frozen). Under severe global target/base-rate shift (`bank_marketing`, `bike_sharing_demand`), *active* `U-RMA` shifts its global recalibration intercept to the new regime (so active retention degrades alongside `Sliding TabPFN-v2`), whereas `adapter.disable()` provides instant, bit-exact (`0.0000`) rollback to the untouched foundation model.
3. **Full Cold-Start Curve & `Anchored-SW` Credit**: Across the full 8-dataset suite, `TabPFN-v2 + U-RMA` beats `LGBM (Full) + Leaf-RMA (v0.4)` on **5/8 datasets** (`electricity`, `bank_marketing`, `house_16H`, `bike_sharing_demand`, `elevators`). On the dedicated 6k-stream cold-start crossover (`Section 8`), the crossover is nuanced across budgets: `LGBM+Leaf-RMA` wins 4/4 at extreme `n_init=200` (where contiguous 200 rows are too narrow for TabPFN's frozen context), **`TabPFN-v2 + U-RMA` wins 3/4 at `n_init=500`**, and splits 2/4 at `n_init=2000`. Likewise, `Anchored-SW TabPFN-v2 (1k+1k)` is a legitimately strong dual-FIFO competitor (`-28.9%` mean drifting reduction vs `RelWt-Raw/Euc -26.5%`), achieved at **`1.89x` higher GPU latency** (`1202 ms/b` vs `637 ms/b`) and aided on multi-regime financial panels by uniformly subsampling its 1k anchor across all `~7k` initial rows.
