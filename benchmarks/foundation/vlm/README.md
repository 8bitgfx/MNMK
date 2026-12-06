# Exploratory VLM Benchmark Report — CLIP ViT-B-32 (`benchmarks/foundation/vlm/`)

> [!NOTE]
> **Status: Tier 3 Exploratory GPU Suite (Single-Seed, Original Verdict: `PIVOT_RECOMMENDED`).**  
> All scripts and JSON artifacts are preserved here verbatim. Audit caveats documented in [`docs/standards-and-gaps.md`](../../../docs/standards-and-gaps.md):
> - **Office-Home comparisons:** `OnlineLin_lr3e-2` (`81.36% / 0.683`, `21 ms/b`) and `kNN-LM` (`81.71%`) outperform `U_RMA_default` (`81.24% / 0.694`, `580 ms/b`) on mean shifted accuracy.
> - **CIFAR-100 S20 is a synthetic swap:** The 20-class localized shift is a synthetic label swap; 1-step IRLS (`58.94%`) beat 5-step Pseudo-Huber IRLS (`58.66%`) overall.
> - **Missing comparator & uncertainty:** **TDA (CVPR 2024)** (training-free dynamic cache) is not yet benchmarked; all runs are single-seed with no confidence intervals.

---

All metrics below are generated strictly from executed scripts in `benchmarks/foundation/vlm/` under **strictly causal prequential evaluation** (predict batch `t` before updating on batch `t`, `batch_size=64`).

## 1. Benchmark A: Office-Home Continual Multi-Domain Stream (65 classes, 4 real domains)
- **Backbone**: `CLIP ViT-B-32-quickgelu (openai)` (7-template zero-shot prompt ensemble), frozen CLIP forward latency = **19.86 ms/batch** (`bs=64`, RTX 3090).
- **Stream**: `P1 Real World (1,024)` -> `P2a Clipart (2,560)` -> `P2b Art (2,048)` -> `P2c Product (2,560)`. Held-out retention test sets: `Real World (1,000)`, `Clipart (1,000)`, `Product (1,000)`.

| Method | P1 RW (Stat) | P2a Clipart | P2b Art | P2c Product | Mean Shifted Acc / NLL | RW Ret. After All (Δ vs Before) | Clipart Ret. After All | Total ms/b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen_CLIP` | 86.91% | 65.43% (1.310) | 79.59% (0.750) | 87.70% (0.424) | **77.57%** / 0.828 | 87.10% (+0.00pp) | 66.80% | 19.9 |
| `U_RMA_default` | 88.09% | 71.88% (1.071) | 81.49% (0.680) | 90.35% (0.330) | **81.24%** / 0.694 | 88.50% (+0.10pp) | 68.80% | 580.5 |
| `TipAdapter_a0.5_b5.5` | 86.91% | 62.77% (1.474) | 76.37% (0.903) | 86.80% (0.463) | **75.31%** / 0.947 | 87.80% (+0.20pp) | 64.00% | 26.1 |
| `TipAdapter_a1.0_b5.5` | 86.52% | 57.42% (2.138) | 68.90% (1.473) | 82.81% (0.766) | **69.71%** / 1.459 | 81.80% (-4.70pp) | 59.70% | 25.4 |
| `TipAdapter_a0.2_b5.5` | 87.30% | 65.39% (1.277) | 79.69% (0.738) | 88.05% (0.390) | **77.71%** / 0.802 | 88.30% (+0.90pp) | 67.40% | 25.1 |
| `TipAdapter_a1.0_b15` | 87.11% | 68.01% (1.224) | 80.57% (0.712) | 89.10% (0.364) | **79.23%** / 0.767 | 87.90% (+0.20pp) | 68.90% | 25.7 |
| `TipAdapter_norm_a5_b15` | 87.21% | 66.09% (1.270) | 80.22% (0.719) | 88.36% (0.388) | **78.23%** / 0.792 | 87.50% (-0.40pp) | 67.60% | 25.3 |
| `TipAdapter_norm_a10_b20` | 87.01% | 68.55% (1.194) | 81.64% (0.677) | 89.80% (0.337) | **80.00%** / 0.736 | 88.40% (+0.40pp) | 68.80% | 25.7 |
| `kNN_LM_l0.3_k15` | 87.11% | 67.11% (1.268) | 81.20% (0.795) | 88.75% (0.465) | **79.02%** / 0.843 | 87.80% (-0.20pp) | 67.60% | 25.3 |
| `kNN_LM_l0.5_k15` | 87.21% | 69.45% (1.329) | 81.88% (0.866) | 90.04% (0.521) | **80.46%** / 0.905 | 88.50% (+0.40pp) | 69.40% | 23.9 |
| `kNN_LM_l0.5_k25` | 87.60% | 72.07% (1.232) | 82.03% (0.818) | 91.02% (0.440) | **81.71%** / 0.830 | 88.90% (+0.60pp) | 70.90% | 24.4 |
| `OnlineLin_lr1e-3` | 87.11% | 66.48% (1.280) | 80.22% (0.738) | 88.12% (0.393) | **78.28%** / 0.804 | 88.20% (+0.90pp) | 68.20% | 22.3 |
| `OnlineLin_lr3e-3` | 87.30% | 67.66% (1.235) | 80.37% (0.726) | 88.59% (0.364) | **78.87%** / 0.775 | 89.50% (+1.20pp) | 70.40% | 21.5 |
| `OnlineLin_lr1e-2` | 87.60% | 69.06% (1.153) | 80.57% (0.709) | 90.20% (0.334) | **79.94%** / 0.732 | 89.90% (+0.90pp) | 72.60% | 21.0 |
| `OnlineLin_lr3e-2` | 87.40% | 71.33% (1.084) | 81.93% (0.655) | 90.82% (0.310) | **81.36%** / 0.683 | 90.20% (+1.30pp) | 72.80% | 21.1 |
| `OnlineLin_lr1e-2_Rep` | 87.50% | 69.65% (1.150) | 80.81% (0.710) | 89.96% (0.336) | **80.14%** / 0.732 | 90.60% (+1.60pp) | 73.50% | 21.6 |
| `OnlineLoRA_r8_lr1e-4` | 87.50% | 71.68% (1.058) | 82.71% (0.623) | 91.33% (0.301) | **81.91%** / 0.661 | 91.20% (+2.40pp) | 73.60% | 85.5 |
| `OnlineLoRA_r8_lr3e-4` | 87.70% | 74.14% (0.992) | 83.30% (0.594) | 91.48% (0.279) | **82.98%** / 0.622 | 90.60% (+2.00pp) | 75.30% | 84.6 |
| `OnlineLoRA_r8_lr1e-3` | 87.11% | 71.64% (1.043) | 80.27% (0.709) | 89.30% (0.384) | **80.40%** / 0.712 | 83.80% (-4.80pp) | 61.40% | 96.4 |
| `OnlineLoRA_r8_lr3e-3` | 72.46% | 51.37% (1.852) | 56.15% (1.699) | 66.56% (1.221) | **58.03%** / 1.591 | 50.10% (-25.40pp) | 34.70% | 94.0 |
| `OnlineLoRA_r16_lr3e-4` | 88.28% | 74.14% (0.961) | 83.98% (0.576) | 91.09% (0.290) | **83.07%** / 0.609 | 89.10% (+0.70pp) | 75.70% | 90.0 |
| `OnlineLoRA_r8_lr3e-4_Rep` | 88.09% | 74.06% (0.973) | 82.96% (0.597) | 91.33% (0.292) | **82.78%** / 0.621 | 89.60% (+0.40pp) | 79.20% | 115.5 |
| `TENT_unsup_lr1e-04` *(unsup)* | 86.91% | 65.82% (1.287) | 79.64% (0.729) | 87.93% (0.408) | **77.80%** / 0.808 | 88.00% (+0.80pp) | 68.00% | 60.5 |
| `TENT_unsup_lr3e-04` *(unsup)* | 87.11% | 66.84% (1.253) | 80.18% (0.703) | 87.70% (0.400) | **78.24%** / 0.785 | 87.90% (+0.70pp) | 69.80% | 60.9 |
| `TENT_unsup_lr1e-03` *(unsup)* | 87.21% | 67.97% (1.252) | 79.49% (0.739) | 86.95% (0.461) | **78.14%** / 0.817 | 88.40% (-0.20pp) | 70.60% | 61.2 |

### Phase 4 (Office-Home): 200-Sample Label Poisoning & Machine Unlearning
| Method | Clean Before | Poisoned (200) | After Unlearning | Unlearn Latency | Exactness (`max_abs_diff`) |
|---|---:|---:|---:|---:|---:|
| `U-RMA (evict)` | 73.40% (1.009) | 37.80% (2.351) | **73.40%** (1.009) | **79.95 ms** | `5.93e-11` (t=None: `2.63e-07`) |
| `OnlineLoRA (lr=0.0003)` | 74.50% (0.927) | 76.70% (0.941) | 76.60% (0.947) *(Approx GA)* | 204.3 ms | N/A (parametric entanglement) |

### Delayed / Interleaved Unlearning Audit (512 Clean Rows After Poison)
- **Tail Eviction** (1024 clean -> 200 poison -> `evict`): Oracle `73.40%` -> Poisoned `37.40%` -> Evicted `73.40%` in `80.24 ms`, `max_abs_diff = 5.93e-11`.
- **Delayed/Interleaved Eviction** (1024 clean -> 200 poison -> 512 clean -> `evict`): Oracle `73.30%` (NLL `1.005`) | Before Evict `73.00%` (NLL `1.070`) -> After Evict `73.20%` (NLL `1.030`) in `125.33 ms`.
  - Per-expert predictions (`expert_preds`, covering memory + global recalibrators): `max_abs_diff = 3.51e-11` (**bit-exact zero poison state in memory & global recalibrators!**).
  - Combined mixture prediction diff vs clean oracle: `max_abs_diff = 1.94e-01` (`meta_weights_l1_diff = 1.47e+00` — honest second-order trace from stored prequential `_meta_scores` on the 512 post-poison rows evaluated while poison was temporarily in memory).

## 2. Benchmark B: CIFAR-100-C Pixel Corruptions + Localized Concept Shift (100 classes)
### Sub-Exp 2A: Severe Pixel-Level Visual Corruptions (`Clean -> GaussNoise -> DefocusBlur -> SensorTint`)
| Method | P1 Clean | P2a Noise | P2b Blur | P2c Tint | Mean Corrupt Acc / NLL | Clean Ret. After (Δ vs Before) | Total ms/b |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Frozen_CLIP` | 65.16% | 6.51% (4.557) | 33.23% (2.851) | 41.88% (2.435) | **27.20%** / 3.281 | 65.30% (+0.00pp) | 26.7 |
| `U_RMA_default` | 67.97% | 11.56% (4.077) | 37.45% (2.519) | 46.25% (2.113) | **31.75%** / 2.903 | 68.55% (-0.50pp) | 918.3 |
| `TipAdapter_a0.5_b5.5` | 65.16% | 5.21% (5.203) | 26.46% (3.275) | 33.80% (2.893) | **21.82%** / 3.790 | 57.50% (-5.55pp) | 45.9 |
| `TipAdapter_norm_a5_b15` | 65.70% | 6.46% (4.549) | 33.49% (2.841) | 41.98% (2.426) | **27.31%** / 3.272 | 65.70% (-0.15pp) | 40.6 |
| `kNN_LM_l0.5_k15` | 67.03% | 9.38% (4.223) | 35.78% (2.888) | 45.10% (2.522) | **30.09%** / 3.211 | 67.55% (+0.25pp) | 41.0 |
| `OnlineLin_lr1e-03` | 65.47% | 6.67% (4.484) | 34.27% (2.788) | 44.06% (2.359) | **28.33%** / 3.211 | 67.50% (+1.70pp) | 30.3 |
| `OnlineLin_lr3e-03` | 66.33% | 6.82% (4.384) | 35.21% (2.738) | 45.36% (2.305) | **29.13%** / 3.142 | 68.65% (+2.10pp) | 31.4 |
| `OnlineLin_lr1e-02` | 66.88% | 6.77% (4.252) | 36.51% (2.707) | 46.25% (2.238) | **29.84%** / 3.066 | 69.40% (+1.50pp) | 31.1 |
| `OnlineLin_lr3e-02` | 66.41% | 8.23% (4.238) | 38.02% (2.604) | 47.60% (2.115) | **31.28%** / 2.986 | 69.25% (+1.85pp) | 29.9 |
| `OnlineLin_lr1e-2_Rep` | 66.95% | 6.82% (4.272) | 37.19% (2.685) | 46.35% (2.223) | **30.12%** / 3.060 | 69.60% (+3.60pp) | 29.4 |
| `OnlineLoRA_r8_lr1e-4` | 70.78% | 13.33% (3.788) | 50.00% (1.851) | 56.04% (1.588) | **39.79%** / 2.409 | 75.70% (+1.90pp) | 139.6 |
| `OnlineLoRA_r8_lr3e-4` | 72.34% | 17.92% (3.563) | 51.35% (1.804) | 58.75% (1.493) | **42.67%** / 2.286 | 76.10% (+1.15pp) | 187.8 |
| `OnlineLoRA_r8_lr1e-3` | 69.45% | 20.26% (3.579) | 49.84% (1.887) | 54.27% (1.682) | **41.46%** / 2.383 | 70.15% (-1.50pp) | 168.7 |
| `OnlineLoRA_r8_lr3e-3` | 8.36% | 1.67% (4.666) | 2.08% (4.595) | 0.57% (4.732) | **1.44%** / 4.664 | 1.00% (-0.30pp) | 172.0 |
| `OnlineLoRA_r8_lr3e-4_Rep` | 72.89% | 18.49% (3.520) | 53.85% (1.690) | 59.32% (1.429) | **43.89%** / 2.213 | 78.60% (+3.00pp) | 266.9 |
| `TENT_unsup_lr1e-04` *(unsup)* | 67.27% | 5.16% (4.889) | 38.96% (2.479) | 47.08% (2.121) | **30.40%** / 3.163 | 71.00% (+1.90pp) | 139.7 |
| `TENT_unsup_lr3e-04` *(unsup)* | 69.38% | 3.70% (6.313) | 40.94% (2.264) | 44.58% (2.210) | **29.74%** / 3.596 | 71.20% (+0.35pp) | 141.2 |

### Sub-Exp 2B: Localized Semantic Concept Shift (20/100 Fine-Grained Classes Swapped, 80/100 Intact)
| Method | Stream All | Stream Shifted-20 | Stream Intact-80 | Held-Out Shifted-20 (New) | Held-Out Intact-80 (Clean) | Held-Out All Acc / NLL |
|---|---:|---:|---:|---:|---:|---:|
| `Frozen_CLIP` | 53.91% | 5.78% | 65.54% | **5.76%** | **65.27%** | 53.90% / 1.814 |
| `U_RMA_default` | 58.66% | 12.68% | 69.77% | **19.11%** | **72.25%** | 62.10% / 1.399 |
| `TipAdapter_a0.5_b5.5` | 51.31% | 10.75% | 61.12% | **15.97%** | **59.77%** | 51.40% / 1.968 |
| `TipAdapter_norm_a10_b20` | 54.53% | 6.26% | 66.20% | **6.28%** | **66.81%** | 55.25% / 1.737 |
| `kNN_LM_l0.5_k15` | 56.69% | 7.22% | 68.65% | **7.07%** | **69.41%** | 57.50% / 1.556 |
| `OnlineLin_lr3e-03` | 56.19% | 6.42% | 68.22% | **5.24%** | **69.59%** | 57.30% / 1.690 |
| `OnlineLin_lr1e-02` | 57.34% | 6.26% | 69.69% | **7.07%** | **70.33%** | 58.25% / 1.584 |
| `OnlineLin_lr3e-02` | 58.03% | 7.87% | 70.16% | **15.45%** | **71.82%** | 61.05% / 1.396 |
| `OnlineLin_lr1e-2_Rep` | 56.59% | 6.10% | 68.80% | **6.81%** | **71.32%** | 59.00% / 1.563 |
| `OnlineLoRA_r8_lr1e-4` | 61.97% | 6.10% | 75.48% | **7.33%** | **78.00%** | 64.50% / 1.247 |
| `OnlineLoRA_r8_lr3e-4` | 63.88% | 9.15% | 77.11% | **18.06%** | **77.56%** | 66.20% / 1.097 |
| `OnlineLoRA_r8_lr1e-3` | 61.88% | 18.46% | 72.37% | **33.51%** | **72.44%** | 65.00% / 1.152 |
| `OnlineLoRA_r8_lr3e-3` | 3.03% | 4.17% | 2.76% | **3.66%** | **4.14%** | 4.05% / 4.397 |
| `OnlineLoRA_r8_lr3e-4_Rep` | 63.88% | 8.99% | 77.14% | **25.13%** | **79.36%** | 69.00% / 1.015 |
| `OnlineLoRA_r8_lr1e-3_Rep` | 62.53% | 19.10% | 73.03% | **34.03%** | **78.43%** | 69.95% / 0.944 |

## 3. Component Ablation & Latency Breakdown (`predict` vs `update`)
### Office-Home Ablations (`C=65, W=5000, bs=64`)
| Variant | P1 RW | P2a Clipart (NLL) | P2b Art | P2c Product | RW Ret. | Predict ms/b | Update ms/b |
|---|---:|---:|---:|---:|---:|---:|---:|
| `URMA_full_default` | 88.09% | 71.88% (1.071) | 81.49% | 90.35% | 88.50% | 141.9 | 469.1 |
| `URMA_global_only` | 87.40% | 67.46% (1.210) | 79.98% | 88.32% | 87.60% | 29.8 | 255.9 |
| `URMA_irls1` | 88.09% | 71.33% (1.076) | 81.40% | 90.27% | 88.50% | 60.4 | 529.3 |
| `URMA_no_global` | 88.28% | 71.72% (1.089) | 81.30% | 90.35% | 88.20% | 86.0 | 2.4 |
| `URMA_no_escape` | 88.09% | 71.88% (1.071) | 81.49% | 90.35% | 88.50% | 204.0 | 675.4 |
| `URMA_fast_1glob` | 88.09% | 71.99% (1.068) | 81.20% | 90.20% | 88.10% | 106.8 | 126.5 |

### CIFAR-100 Localized Concept Shift Ablations (`C=100, W=5000, bs=64`)
| Variant | Stream All | Shifted-20 (Test) | Intact-80 (Test) | Predict ms/b | Update ms/b |
|---|---:|---:|---:|---:|---:|
| `URMA_full_default` | 58.66% | 12.68% (19.11%) | 69.77% (72.25%) | 233.5 | 613.8 |
| `URMA_global_only` | 54.78% | 6.26% (6.54%) | 66.51% (67.43%) | 33.3 | 335.4 |
| `URMA_irls1` | 58.94% | 13.00% (17.54%) | 70.04% (72.56%) | 76.5 | 660.1 |
| `URMA_no_global` | 58.78% | 14.61% (21.99%) | 69.46% (71.32%) | 162.0 | 1.3 |
| `URMA_no_escape` | 58.66% | 12.68% (19.11%) | 69.77% (72.25%) | 272.4 | 678.8 |
| `URMA_fast_1glob` | 58.78% | 14.45% (21.99%) | 69.50% (71.51%) | 138.9 | 169.3 |

## 4. Sustained Poisoning Stress Test (`N_poison = 200` vs `1,000`, Office-Home Clipart)
| Attack Size | Method | Clean Before | During Poison | After Unlearning | Latency | `max_abs_diff` |
|---:|---|---:|---:|---:|---:|---:|
| 200 | `U-RMA (evict)` | 73.40% (1.009) | 39.80% (2.341) | **73.40%** (1.009) | 96.0 ms | `5.93e-11` |
| 200 | `OnlineLoRA (lr=3e-4)` | 74.50% (0.934) | 75.20% (0.972) | 75.40% (0.982) *(Approx GA)* | 324.5 ms | N/A |
| 1000 | `U-RMA (evict)` | 73.40% (1.009) | 0.80% (3.884) | **73.40%** (1.009) | 86.2 ms | `5.93e-11` |
| 1000 | `OnlineLoRA (lr=3e-4)` | 74.20% (0.928) | 3.00% (4.203) | 2.00% (5.256) *(Approx GA)* | 1856.2 ms | N/A |

## 5. Cross-Modality Geometric Invariants & Honest Kill-Test Verdict
- **CLIP `ViT-B-32` Geometric Invariants**:
  - Office-Home (`N=11,392, D=512, C=65`): `eff_rank (PR) = 52.07`, `eff_rank (entropy) = 143.35`, `R²(m0 -> phi) = 0.5336` (46.6% orthogonal to `m0`).
  - CIFAR-100 Clean (`N=2,000, D=512, C=100`): `eff_rank (PR) = 49.82`, `eff_rank (entropy) = 123.18`, `R²(m0 -> phi) = 0.6490`.
  - Cross-domain cosine anisotropy: `RW_test vs Clipart` top-1 `p50 = 0.789`, mean pairwise `+0.55` (`ood_cosine_floor=0.20` never triggers on natural images).
- **Where U-RMA is FALSIFIED on VLMs**:
  1. **White-box GPU accuracy ceiling**: When you have full white-box GPU access (`2.8–3.7 GB VRAM`), a tuned learning rate (`3e-4..1e-3`), and an image replay buffer, **`OnlineLoRA (+Replay)` beats U-RMA on raw accuracy and NLL across all 3 VLM regimes** — especially by **+12.1pp** on severe pixel corruptions (CIFAR-100-C: `43.89%` vs `31.75%`), because frozen `phi(x)` loses discriminative signal before any frozen-representation adapter sees it.
  2. **Default high-`C` CPU update bottleneck**: Default `UNIVERSAL_DEFAULT_EXPERTS` spends **84% of update time (`469–614 ms/batch`)** inside `_fit_global_recal_multiclass` (`4 horizons × 20 Newton iters × W × C`).
  3. **Delayed/interleaved eviction nuance**: Under delayed eviction (512 clean rows after poison), memory & global recalibrators are bit-exact (`3.51e-11`), but replaying stale cached `_meta_scores` on post-poison rows leaves an indirect `0.194` combined prediction diff (`NLL 1.030` vs oracle `1.005`).
- **Where U-RMA is VALIDATED on VLMs**:
  1. **Best frozen-representation / black-box adapter**: Among all zero-backprop methods restricted to `(phi, m0)`, U-RMA beats `Tip-Adapter`, `Tip-Adapter-Norm`, `kNN-LM`, and all 4 LRs of `OnlineLinearHead (+Replay)` on **Localized Concept Shift** (`62.10%` overall, `19.11%–21.99%` on Shifted-20 vs `6.28%–15.45%`, while improving Intact-80 `+6.98pp`) and beats every nonparametric baseline on **NLL** across all benchmarks (`-0.04` to `-0.41` NLL).
  2. **Zero-tuning / zero-collapse safety**: `OnlineLoRA` collapses catastrophically just 3× above its sweet spot (`lr=3e-3`: `58.0%` Office-Home, **`1.0%`** CIFAR-100-C, **`3.0%`** Localized Shift) and forgets `-4.8pp` to `-5.1pp` at `lr=1e-3` without replay. U-RMA has zero LR knob and never drops below Frozen CLIP.
  3. **Exact `O(W)` unlearning (`evict`)**: Recovers bit-exactly (`5.93e-11`) in `<300 ms` even after sustained 1,000-sample poisoning where parametric Online LoRA collapses and cannot recover via gradient ascent.
  4. **Zero-GPU deployment & 195×–472× update speedup**: Dropping redundant global refits (`URMA_no_global`) slashes CPU update latency from `469–614 ms/b` to **`1.3–2.4 ms/b`** (total `108 ms/b` end-to-end on Office-Home, matching GPU LoRA `85–116 ms/b` at `0 MB` extra VRAM) with `<0.2pp` Office-Home delta and `+2.88pp` *gain* on CIFAR-100 Shifted-20 (`21.99%`).
