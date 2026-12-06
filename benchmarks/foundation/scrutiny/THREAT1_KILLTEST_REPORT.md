# Gauntlet 3: Threat 1 Missing-Baseline Kill-Test (`Qwen2.5-3B` & `FinBERT`)

**Script:** [`scrutiny_gauntlet_3_threat1_killtest.py`](scrutiny_gauntlet_3_threat1_killtest.py)  
**Complete Artifact:** [`results/scrutiny_3_threat1_killtest.json`](results/scrutiny_3_threat1_killtest.json)  
**Figure Generator:** [`generate_threat1_figure.py`](generate_threat1_figure.py) → [`fig_threat1_killtest.png`](fig_threat1_killtest.png)  
**Uncertainty Protocol:** Paired block-bootstrap 95% CIs (`B = 1,000`, block size `32`), strictly causal online evaluation, identical `(phi, m0, y_obs)` across all frozen-feature methods.

![Gauntlet 3 Threat 1 Kill-Test Summary](fig_threat1_killtest.png)

---

## Executive Verdict (Zero Spin)

This kill-test directly answers **Threat 1** from [`docs/opportunities.md`](../../../docs/opportunities.md) and **Section 5 / Section 6** of the independent audit in [`review/reviewer-reply.md`](../../../review/reviewer-reply.md): *once simple frozen-feature baselines are given identical features and proper online temperature calibration, does the 11-expert `RepresentationAdapter` (`U_RMA_Default`) survive?*

The empirical answer has **three sharp parts**:

1. **Threat 1 FIRED `6/6` on Target NLL — Retracting Spike B2's "KILLED 5/5" Claim.**  
   Spike B2 (`spike_b2_clean.py`, archived in PR #24) tested an anchored ridge head with a **frozen unit slope** ($z = 1.0 \cdot m_0 + W\phi + b$) and strong L2/recency shrinkage, which forced it to inherit the uncalibrated logit scale of zero-shot LLMs and underfit stationary targets. Once that misspecification is fixed with a **15-line strictly convex calibrated linear head** (`CalLin_m0phi`: $z = a \cdot m_0 + W\phi + b$ with unpenalized temperature $a$ and bias $b$, selected causally over 6 `(half_life, l2)` settings), **`CalLin_m0phi_CausalSel` statistically significantly beats `U_RMA_Default` on target NLL on ALL `6/6` streams** (paired block-bootstrap 95% CIs strictly excluding zero on all 6), runs **`1.1×–3.6×` faster** on CPU, and supports **true $O(W)$ stateless window unlearning** without Fixed-Share prefix replay. Furthermore, on matched FinBERT `cls768` features, even **`PlainKNN_k32_nodecay`** (`0.5127` NLL, `79.87%` Acc, `0.156 ms/q` — `28×` faster) beats `U_RMA_Default` (`0.5231` NLL, `79.77%` Acc, `4.426 ms/q`) on target NLL and accuracy.

2. **The Decoupled Black-Box Sidecar Paradigm (`m0 + phi_ext`) SURVIVED `RAG_ICL_Recal`, `GlobalRecal`, `PhiOnly`, and `Blend(Recal+kNN)`.**  
   - **Recalibrating `RAG-ICL` does NOT save it:** Giving `RAG-ICL` the exact same online Platt/temperature recalibration layer (`RAG_ICL_Recal`) removes its raw logit miscalibration (`1.425 -> 0.2544` on CivilComments; `2.191 -> 0.5651` on FinTwit), yet **`RAG_ICL_Recal` still loses significantly** to both `CalLin_m0phi` and `U_RMA_Default` on all 3 Qwen2.5-3B streams (`-0.0205` to `-0.0429` NLL; `+8.8` to `+10.3` AUROC points on CivilComments; `+11.25 pp` Auditor accuracy on FinTwit).
   - **Black-box `m0` + external `phi_ext` are genuinely synergistic:** Both `GlobalRecal` (`m0` alone) and `CalLin_PhiOnly` / `PlainKNN` (`phi_ext` alone) lose decisively to `CalLin_m0phi` on every stream (`0.4840` vs `0.5659` / `0.7379` / `0.7245` on Qwen FinTwit; `0.4897` vs `0.5920` / `0.6066` / `0.6063` on FinBERT BGE-33M). Remarkably, on FinBERT FinTwit, decoupled **`BGE-33M` (`0.4897` NLL, `80.55%` Acc)** matches white-box internal **`cls768` (`0.4904` NLL, `80.47%` Acc)** to four decimal places, and both outperform white-box Online LoRA (`0.5388` NLL, `79.75%` Acc from Gauntlet 1A) with zero target-model gradient access.

3. **The ONE Axis Where Localized Kernel Memory (`U_RMA_Default`) Beats `CalLin_m0phi` Is Cross-Style Source Retention.**  
   On `FinBERT (FinTwit -> Auditor formal news)`, global linear weights $W\phi$ leak globally onto formal news even when $\phi$ comes from a decoupled embedder (`BGE-33M` or `MiniLM-22M`):
   - `CalLin_m0phi_CausalSel` drops Auditor accuracy by **`-9.5 pp`** (`89.27% -> 79.77%`, `0.4632` NLL) on `BGE-33M`, **`-8.2 pp`** (`81.11%`) on `MiniLM-22M`, and **`-9.0 pp`** (`80.29%`) on `cls768` — nearly matching Online LoRA's forgetting (`78.33%`).
   - `U_RMA_Default` holds Auditor at **`89.78%`** (`+0.51 pp`, `0.2997` NLL) on `BGE-33M` (**`+10.01 pp [+5.37, +14.76]`** over `CalLin_CausalSel`), **`90.61%`** (`+1.34 pp`, `0.2995` NLL) on `MiniLM-22M` (**`+9.49 pp [+5.06, +14.04]`**), and **`87.20%`** (`-2.07 pp`, `0.3308` NLL) on `cls768` (**`+6.91 pp [+3.72, +9.94]`**).
   - **Not merely regularization strength:** On both decoupled embedders, `U_RMA_Default` **strictly Pareto-dominates matched-regularization `CalLin_m0phi_hl400_l2_2` and `CalLin_m0phi_nodecay_l2_10` on BOTH axes** (lower FinTwit NLL, higher Auditor accuracy, and lower Auditor NLL simultaneously).

> **Scope Caveat (Per PR #29 Audit):** All 6 streams in Gauntlet 3 remain **development, shuffled-stationary, or constructed-policy streams** — none is a real chronological timestamped drift benchmark. Therefore these results settle **Threat 1** on the existing streams, retract Spike B2, and establish the `CalLin` vs. `Local Kernel` retention trade-off, but **do not** yet satisfy the untouched chronological-drift gate (`WildTime`, `JailbreaksOverTime`, `Amazon Reviews 2023`) required before drafting a main-track paper.

---

## 1. Qwen2.5-3B-Instruct (Pure Black-Box Verbalizer Logprobs + External `BGE-33M`)

### 1.1 CivilComments Policy Switch — Clean (`P1=256`, `P2=768`, `HO=320`)

| Method | P2 NLL ↓ | P2 AUROC ↑ | P2 ECE ↓ | HO_tgt AUC ↑ | HO_std AUC ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `2.8389` | `0.7118` | `0.5067` | `0.7332` | `0.6749` | `0.000` |
| `LabelOnly_hl400` / `cum` | `0.2704` / `0.2643` | `0.4835` / `0.4910` | `0.0108` / `0.0145` | `0.5000` | `0.5000` | `0.000` |
| `GlobalRecal_hl400` | `0.2460` | `0.7048` | `0.0099` | `0.7332` | `0.6749` | `0.016` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.2492` | `0.7645` | `0.0242` | `0.7504` | `0.8642` | `0.081` |
| `PlainKNN_k32_hl400` / `nodecay` | `0.2312` / `0.2283` | `0.7649` / `0.7726` | `0.0140` / `0.0188` | `0.6996` / `0.6906` | `0.8530` | `0.072` |
| `Blend_Recal_Plus_KNN` | `0.2312` | `0.7649` | `0.0140` | `0.6996` | `0.8530` | `0.095` |
| `RAG_ICL_Raw` | `1.4248` | `0.6898` | `0.2385` | `0.6921` | `0.6833` | `0.000` |
| `RAG_ICL_Recal` | `0.2544` | `0.6746` | `0.0109` | `0.6921` | `0.6833` | `0.042` |
| `U_RMA_Default` | `0.2339` | `0.7771` | `0.0266` | **`0.8086`** | `0.7768` | `0.255` |
| **`CalLin_m0phi_CausalSel`** | **`0.2231`** | **`0.7896`** | `0.0183` | `0.8053` | `0.8129` | `0.246` |

- `U_RMA - CalLin_CausalSel`: P2 NLL **`+0.0108 [+0.0033, +0.0186]`** (`CalLin` wins significantly); P2 AUC `-0.0125 [-0.0373, +0.0119]`; HO_tgt AUC `+0.0033 [-0.0442, +0.0777]`.
- `U_RMA - RAG_ICL_Recal`: P2 NLL **`-0.0205 [-0.0354, -0.0073]`**; P2 AUC **`+0.1026 [+0.0400, +0.1690]`**; HO_tgt AUC **`+0.1165 [+0.0029, +0.2993]`**.

### 1.2 CivilComments Policy Switch — 15% Label Noise (`P1=256`, `P2=768`, `HO=320`)

| Method | P2 NLL ↓ | P2 AUROC ↑ | P2 ECE ↓ | HO_tgt AUC ↑ | HO_std AUC ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `2.9961` | `0.7118` | `0.5385` | `0.7332` | `0.6749` | `0.000` |
| `LabelOnly_hl400` / `cum` | `0.3066` / `0.2946` | `0.4860` / `0.4977` | `0.0869` / `0.0685` | `0.5000` | `0.5000` | `0.000` |
| `GlobalRecal_hl400` | `0.2938` | `0.6322` | `0.0871` | `0.7332` | `0.6749` | `0.019` |
| `PlainKNN_k32_hl400` / `nodecay` | `0.2740` / `0.2630` | `0.7062` / `0.7267` | `0.0774` / `0.0661` | `0.6951` / `0.6674` | `0.8157` | `0.085` |
| `Blend_Recal_Plus_KNN` | `0.2762` | `0.7164` | `0.0855` | `0.7276` | `0.8377` | `0.104` |
| `RAG_ICL_Recal` | `0.2955` | `0.6270` | `0.0893` | `0.6674` | `0.6567` | `0.030` |
| `U_RMA_Default` | `0.2861` | `0.7149` | `0.1032` | `0.7845` | `0.8409` | `0.272` |
| `CalLin_m0phi_CausalSel` | `0.2779` | `0.7150` | `0.0919` | `0.7926` | `0.7925` | `0.254` |
| **`CalLin_m0phi_nodecay_l2_0.5`** | **`0.2593`** | **`0.7427`** | `0.0761` | `0.7913` | `0.9111` | `0.401` |

- `U_RMA - CalLin_CausalSel`: P2 NLL **`+0.0082 [+0.0034, +0.0148]`** (`CalLin` wins significantly).
- `U_RMA - PlainKNN_k32_hl400`: P2 NLL **`+0.0121 [+0.0063, +0.0176]`** (under 15% label noise, plain kNN also beats `U_RMA` on P2 NLL, though `U_RMA` leads on HO_tgt AUC `0.7845` vs `0.6951`).
- `U_RMA - RAG_ICL_Recal`: P2 NLL **`-0.0094 [-0.0154, -0.0040]`**, P2 AUC **`+0.0879 [+0.0277, +0.1387]`**.

### 1.3 Qwen2.5-3B FinTwit (`n=800`) + Auditor (`n=400`)

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `1.1569` | `77.12%` | `0.7248` | `1.0455` | `76.50%` | `0.000` |
| `LabelOnly_hl400` | `0.9065` | `62.88%` | `0.2852` | `0.9318` | `60.25%` | `0.001` |
| `GlobalRecal_hl400` | `0.5659` | `77.75%` | `0.7151` | `0.5683` | `74.75%` | `0.051` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.7379` | `67.00%` | `0.4149` | `0.6900` | `72.50%` | `0.324` |
| `PlainKNN_k32_hl400` | `0.7271` | `68.63%` | `0.4923` | `0.6832` | `70.50%` | `0.061` |
| `Blend_Recal_Plus_KNN` | `0.5630` | `78.12%` | `0.7142` | `0.5608` | `74.00%` | `0.112` |
| `RAG_ICL_Raw` | `2.1906` | `65.62%` | `0.6479` | `1.1751` | `73.50%` | `0.000` |
| `RAG_ICL_Recal` | `0.5651` | `76.50%` | `0.7163` | `0.7714` | `67.75%` | `0.138` |
| `U_RMA_Default` | `0.5222` | `79.50%` | `0.7414` | **`0.5094`** | **`79.00%`** | `2.375` |
| **`CalLin_m0phi_CausalSel`** | **`0.4840`** | **`81.13%`** | **`0.7597`** | `0.5497` | **`79.00%`** | `0.656` |

- `U_RMA - CalLin_CausalSel`: FT NLL **`+0.0383 [+0.0209, +0.0559]`** (`CalLin` wins decisively and runs `3.6×` faster); AU Acc `+0.00 pp [-1.75, +1.75]`.
- `U_RMA - RAG_ICL_Recal`: FT NLL **`-0.0429 [-0.0778, -0.0116]`**, AU Acc **`+11.25 pp [+7.10, +16.00]`**.

---

## 2. `ProsusAI/finbert` (`FinTwit n=4,000` + `Auditor n=969`) — Matched Features Test

*(Fixing PR #29's collapsed-pooler confound: every frozen-feature method receives identical `BGE-33M`, `MiniLM-22M`, or pre-pooler `cls768` embeddings. Reference from Gauntlet 1A on the exact same split: Frozen Base `0.7111 / 71.85%` FT, `0.2867 / 89.27%` AU; White-Box Online LoRA `0.5388 / 79.75%` FT, `0.5302 / 78.33%` AU.)*

### 2.1 Decoupled `BGE-33M` (`d=384`, zero FinBERT weight/hidden-state access)

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Frozen_Base` | `0.7111` | `71.85%` | `0.6668` | `0.2867` | `89.27%` | `0.000` |
| `GlobalRecal_hl400` | `0.5920` | `75.72%` | `0.6829` | `0.3026` | **`91.33%`** | `0.170` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.6066` | `75.65%` | `0.6140` | `0.6716` | `72.96%` | `1.447` |
| `PlainKNN_k32_nodecay` | `0.6063` | `77.38%` | `0.6602` | `0.6751` | `69.76%` | `0.091` |
| `Blend_Recal_Plus_KNN` | `0.5688` | `77.25%` | `0.6918` | `0.3810` | `90.71%` | `0.273` |
| `CalLin_m0phi_CausalSel` (`nodecay, l2=0.5`) | **`0.4897`** | **`80.55%`** | **`0.7369`** | `0.4632` | `79.77%` | `2.140` |
| `CalLin_m0phi_hl400_l2_2` *(matched reg)* | `0.5414` | `78.10%` | `0.7069` | `0.3188` | `89.16%` | `1.554` |
| `CalLin_m0phi_nodecay_l2_10` *(high reg)* | `0.5485` | `78.17%` | `0.7079` | `0.3230` | `87.62%` | `1.603` |
| **`U_RMA_Default`** | `0.5341` | `78.25%` | `0.7224` | **`0.2997`** | `89.78%` | `3.721` |

- `U_RMA - CalLin_CausalSel`: FT NLL **`+0.0444 [+0.0351, +0.0545]`** (`CalLin` wins target), **BUT** AU Acc **`+10.01 pp [+5.37, +14.76]`** (`U_RMA` wins retention!).
- `U_RMA_Default` (`0.5341` FT NLL, `89.78%` AU Acc, `0.2997` AU NLL) **strictly Pareto-dominates** `CalLin_m0phi_hl400_l2_2` (`0.5414`, `89.16%`, `0.3188`) and `CalLin_m0phi_nodecay_l2_10` (`0.5485`, `87.62%`, `0.3230`).

### 2.2 Decoupled `MiniLM-22M` (`d=384`)

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GlobalRecal_hl400` | `0.5920` | `75.72%` | `0.6829` | `0.3026` | **`91.33%`** | `0.122` |
| `Blend_Recal_Plus_KNN` | `0.5817` | `76.75%` | `0.6832` | `0.3875` | `89.99%` | `0.449` |
| `CalLin_m0phi_CausalSel` | **`0.5203`** | **`78.95%`** | **`0.7161`** | `0.4057` | `81.11%` | `1.643` |
| `CalLin_m0phi_hl400_l2_2` *(matched reg)* | `0.5399` | `78.35%` | `0.7085` | `0.3239` | `87.93%` | `1.152` |
| **`U_RMA_Default`** | `0.5372` | `77.92%` | `0.7132` | **`0.2995`** | `90.61%` | `5.012` |

- `U_RMA - CalLin_CausalSel`: FT NLL **`+0.0168 [+0.0079, +0.0249]`** (`CalLin` wins target), **BUT** AU Acc **`+9.49 pp [+5.06, +14.04]`** (`U_RMA` wins retention!).

### 2.3 White-Box Matched Pre-Pooler `cls768` (`d=768`)

| Method | FT NLL ↓ | FT Acc ↑ | FT F1 ↑ | AU NLL ↓ | AU Acc ↑ | CPU ms/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GlobalRecal_hl400` | `0.5920` | `75.72%` | `0.6829` | `0.3026` | **`91.33%`** | `0.103` |
| `CalLin_PhiOnly_nodecay_l2_2` | `0.5181` | `79.55%` | `0.7180` | `0.3986` | `83.08%` | `2.070` |
| `PlainKNN_k32_nodecay` | `0.5127` | `79.87%` | `0.7289` | `0.3573` | `86.38%` | **`0.156`** |
| `CalLin_m0phi_CausalSel` | **`0.4904`** | **`80.47%`** | **`0.7335`** | `0.4445` | `80.29%` | `2.389` |
| `CalLin_m0phi_hl400_l2_2` | `0.5419` | `78.40%` | `0.7095` | `0.3408` | `88.13%` | `2.566` |
| `U_RMA_Default` | `0.5231` | `79.77%` | `0.7285` | `0.3308` | `87.20%` | `4.426` |

- `U_RMA - CalLin_CausalSel`: FT NLL **`+0.0326 [+0.0246, +0.0401]`** (`CalLin` wins target), **BUT** AU Acc **`+6.91 pp [+3.72, +9.94]`** (`U_RMA` wins retention!).
- `PlainKNN_k32_nodecay` on `cls768` achieves `0.5127` FT NLL / `79.87%` FT Acc in `0.156 ms/q` (`28×` faster than `U_RMA_Default`), confirming that on stationary single-domain transfer with good internal features, simple baselines match or beat the 11-expert mixer.

---

## 3. Concrete Scientific & Engineering Implications

1. **Retire the 11-expert default for pure target adaptation; promote `CalLin_m0phi` (`a*m0 + W*phi + b`) as the primary fast baseline.**  
   Per [`docs/opportunities.md`](../../../docs/opportunities.md) Gate ("PIVOT TO SIMPLICITY"), a 15-line strictly convex calibrated linear residual head beats the 11-expert `U_RMA_Default` on `6/6` streams on target NLL, supports true $O(W)$ stateless unlearning (matching Quan et al., ECML-PKDD 2026), and is closely connected to `RAIL` (Xu et al., NeurIPS 2024), `RanPAC` (McDonnell et al., NeurIPS 2023), and `F-OAL` (Zhuang et al., NeurIPS 2024).
2. **Keep localized kernel memory ONLY for the dual-domain / high-retention regime (or test a minimal local-gating mechanism).**  
   Because global linear hyperplanes $W\phi$ extrapolate globally into out-of-slice / formal-news regions (`-9.5 pp` Auditor forgetting), localized kernel support (`U_RMA`) retains a genuine Pareto advantage on the **high-retention frontier** (`89.8%–90.6%` vs `79.8%–81.1%`). A clean next question is whether a **1-line Mahalanobis/cosine density gate** on `CalLin_m0phi` (`a * m0 + g(x) * (W phi + b)`) captures `CalLin`'s `0.490` target NLL *and* `U-RMA`'s `90%` retention without an 11-expert bank.
3. **Mandatory Next Experiment (Untouched Real Chronological Drift):**  
   Per [`review/reviewer-reply.md`](../../../review/reviewer-reply.md) Section 7, **do not write a paper draft** until `CalLin_m0phi`, `Density-Gated CalLin`, `PlainKNN`, `RAG_ICL_Recal`, `U_RMA_Default`, and causally tuned `Online LoRA / ER-LoRA` are tested on **untouched, real-timestamped drift streams** (`WildTime`, `JailbreaksOverTime`, `Amazon Reviews 2023`) alongside a `LabelOnly` baseline and realistic label delay.
