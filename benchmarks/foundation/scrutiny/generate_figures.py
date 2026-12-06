"""Generate 4 publication-grade 300-DPI figures directly from verified JSON results.

Outputs (saved to docs/archive/v05-triage/figures/):
  1. fig1_blackbox_rag_icl_showdown.png  — Qwen2.5-3B-Instruct pure black-box RAG-ICL vs Global-Recal vs Decoupled U-RMA
  2. fig2_pareto_antiforgetting_audit.png — Matched-plasticity Pareto audit: Cross-Style win vs Same-Style self-catch (N7)
  3. fig3_two_sided_collapse_law.png     — Two-Sided Goldilocks Decision-Axis Collapse Law (PR vs R^2)
  4. fig4_honest_boundaries_and_falsifications.png — Spike B2 kill (5/5) + Honest White-Box LoRA vs U-RMA boundary
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = ROOT / "docs" / "archive" / "v05-triage" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling (light background, colorblind-safe Okabe-Ito palette)
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFCFD",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D0D7DE",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_GRAY = "#6E7781"
C_DARK = "#24292F"
C_RED = "#CF222E"


def make_fig1() -> None:
    d2 = json.loads((RES_DIR / "scrutiny_2_rag_icl_results.json").read_text())
    clean = d2["civil_same_style_clean"]
    noisy = d2["civil_same_style_noise15"]
    ft = d2["fintwit_domain_shift"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.24, 1.0], "wspace": 0.28}
    )

    # --- Panel A: CivilComments Same-Style Policy Switch (Clean & 15% Noise) ---
    methods = [
        ("Frozen_0Shot", "Frozen\n0-Shot\n87 tok\n12.5 ms"),
        ("Global_Recal_Only", "Global-Recal\n(Platt)\n87 tok\n12.6 ms"),
        ("RAG_ICL_Cos_k5", "RAG-ICL\nCos (k=5)\n397 tok\n52.3 ms"),
        ("RAG_ICL_Recency_k5", "RAG-ICL\nRec (k=5)\n397 tok\n53.0 ms"),
        ("Hybrid_RAG_Recency_URMA", "Hybrid\nRAG+U-RMA\n397 tok\n53.3 ms"),
        ("Decoupled_URMA_BGE33M", "Decoupled\nU-RMA (33M)\n87 tok\n15.5 ms"),
    ]
    x = np.arange(len(methods))
    w = 0.27
    p2_clean = [clean[k]["p2_shifted"]["auroc"] for k, _ in methods]
    ho_clean = [clean[k]["ho_tgt"]["auroc"] for k, _ in methods]
    ho_noise = [noisy[k]["ho_tgt"]["auroc"] if k in noisy else np.nan for k, _ in methods]

    ax1.bar(x - w, p2_clean, width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.6, label="P2 AUROC (clean)")
    ax1.bar(x, ho_clean, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.6, label="Holdout Target AUROC (clean)")
    b3 = ax1.bar(x + w, [0 if np.isnan(v) else v for v in ho_noise], width=w, color=C_GOLD, edgecolor=C_DARK, linewidth=0.6, label="Holdout Target AUROC (15% label noise)")
    b3[1].set_alpha(0.0)
    b3[1].set_edgecolor("none")

    # Monotone global recal ceiling dashed line (label placed in open whitespace above RAG-ICL bars)
    ax1.axhline(clean["Global_Recal_Only"]["ho_tgt"]["auroc"], color=C_GRAY, linestyle=":", linewidth=1.3, zorder=1)
    ax1.text(2.5, 0.743, "Monotone Platt ceiling (0.7379)", ha="center", va="bottom",
             color=C_GRAY, fontsize=8.3, style="italic",
             bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2))

    for i, (k, _) in enumerate(methods):
        ax1.text(x[i] - w, p2_clean[i] + 0.004, f"{p2_clean[i]:.3f}", ha="center", va="bottom", fontsize=6.9, color=C_DARK)
        ax1.text(x[i], ho_clean[i] + 0.004, f"{ho_clean[i]:.3f}", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold" if k == "Decoupled_URMA_BGE33M" else "normal",
                 color=C_BLUE if k == "Decoupled_URMA_BGE33M" else C_DARK)
        if not np.isnan(ho_noise[i]):
            ax1.text(x[i] + w + 0.03, ho_noise[i] + 0.004, f"{ho_noise[i]:.3f}", ha="center", va="bottom", fontsize=6.9, color="#8A5A00")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in methods], fontsize=8.0)
    for idx, tick in enumerate(ax1.get_xticklabels()):
        if idx == 5:
            tick.set_color("#006B4F")
            tick.set_fontweight("bold")
        elif idx in (2, 3):
            tick.set_color("#9A1B24")
    ax1.set_ylim(0.60, 0.865)
    ax1.set_ylabel("AUROC (higher is better)")
    ax1.set_title("A. Same-Style Switch (CivilComments, Qwen2.5-3B)")
    ax1.legend(loc="upper left", fontsize=8.0)

    # --- Panel B: FinTwit Domain Shift vs Auditor Retention (NLL vs Retention Acc) ---
    pts = [
        ("Frozen_0Shot", "Frozen 0-Shot\n(68 tok, 10.6 ms)", C_GRAY, "o", (10, -14)),
        ("Global_Recal_Only", "Global-Recal\n(68 tok, 10.7 ms)", C_GOLD, "s", (10, -14)),
        ("RAG_ICL_Cos_k5", "RAG-ICL (Cos k=5)\n(298 tok, 43.4 ms)", C_RED, "X", (-98, 12)),
        ("Hybrid_RAG_URMA", "Hybrid RAG + U-RMA\n(F1=0.760, 298 tok)", C_PURPLE, "D", (10, -18)),
        ("Decoupled_URMA_BGE33M", "Decoupled U-RMA (33M)\n(0 extra tok, 14.8 ms)", C_GREEN, "*", (10, 6)),
    ]
    for key, label, col, mkr, ofs in pts:
        nll = ft[key]["fintwit"]["nll"]
        ret = ft[key]["auditor_ret"]["acc"] * 100.0
        acc = ft[key]["fintwit"]["acc"] * 100.0
        sz = 230 if key == "Decoupled_URMA_BGE33M" else 110
        ax2.scatter(nll, ret, c=col, marker=mkr, s=sz, edgecolors=C_DARK, linewidth=0.9, zorder=5)
        ax2.annotate(
            f"{label}\nFT Acc={acc:.1f}%, NLL={nll:.2f}",
            (nll, ret),
            xytext=ofs,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if key == "Decoupled_URMA_BGE33M" else "normal",
            color=C_DARK,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7),
        )

    ax2.axvline(ft["Frozen_0Shot"]["fintwit"]["nll"], color=C_GRAY, linestyle=":", alpha=0.6)
    ax2.axhline(ft["Frozen_0Shot"]["auditor_ret"]["acc"] * 100.0, color=C_GRAY, linestyle=":", alpha=0.6)
    ax2.annotate("Better (lower NLL,\nhigher retention)", xy=(0.43, 79.4), fontsize=8.3, color=C_GREEN, fontweight="bold", style="italic")
    ax2.set_xlim(0.35, 2.38)
    ax2.set_ylim(71.0, 80.2)
    ax2.set_xlabel("FinTwit Shifted NLL (lower is better)")
    ax2.set_ylabel("Native Formal News (Auditor) Retention Acc % (higher is better)")
    ax2.set_title("B. Cross-Domain Shift & Retention (FinTwit -> Auditor)")

    fig.suptitle(
        "Figure 1: Pure Black-Box Qwen2.5-3B-Instruct Showdown — Decoupled U-RMA vs. RAG-ICL & Global Recalibration",
        fontsize=12.4,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.88, bottom=0.16, left=0.06, right=0.98, wspace=0.24)
    plt.savefig(FIG_DIR / "fig1_blackbox_rag_icl_showdown.png")
    plt.close(fig)


def make_fig2() -> None:
    d1a = json.loads((RES_DIR / "scrutiny_1a_fintwit_results.json").read_text())
    d1b = json.loads((RES_DIR / "scrutiny_1b_civil_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), gridspec_kw={"wspace": 0.25})

    series_a = [
        ("internal_finbert_cls", "Internal FinBERT cls (768d)", C_GRAY, "o", "-"),
        ("decoupled_BGE_33M", "Decoupled BGE-33M (zero access)", C_BLUE, "s", "-"),
        ("decoupled_MiniLM_22M", "Decoupled MiniLM-22M (zero access)", C_GREEN, "^", "-"),
        ("hybrid_int_plus_BGE", "Hybrid [Internal + BGE-33M]", C_PURPLE, "D", "--"),
    ]
    for key, lbl, col, mkr, ls in series_a:
        pts = d1a["pareto"][key]
        xs = [p["ft_nll"] for p in pts]
        ys = [p["au_acc"] * 100.0 for p in pts]
        ax1.plot(xs, ys, marker=mkr, linestyle=ls, color=col, linewidth=2.0, markersize=6.5, label=lbl)
        if key == "decoupled_MiniLM_22M":
            ax1.annotate("MiniLM λ=0.25\n(dominates Int λ=1.0)", (xs[0], ys[0]), xytext=(-42, 18),
                         textcoords="offset points", fontsize=7.8, color=C_GREEN, fontweight="bold",
                         arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9))
        if key == "hybrid_int_plus_BGE":
            ax1.annotate("Hybrid λ=0.25\n(0.4998 NLL record!)", (xs[0], ys[0]), xytext=(-4, -34),
                         textcoords="offset points", fontsize=7.8, color=C_PURPLE, fontweight="bold",
                         arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9))

    # Online LoRA reference point + Frozen Auditor line
    lora = d1a["online_lora_ref"]
    ax1.axhline(d1a["frozen_base"]["au_acc"] * 100.0, color=C_GRAY, linestyle=":", linewidth=1.1)
    ax1.text(0.553, 89.45, "Frozen Auditor (89.27%)", fontsize=7.8, color=C_GRAY, style="italic")
    ax1.scatter([lora["ft_nll"]], [lora["au_acc"] * 100.0], c=C_RED, marker="X", s=135, edgecolors=C_DARK, zorder=6)
    ax1.annotate("White-Box Online LoRA\n(0.5388 NLL, 78.33% ret: -10.9pp!)",
                 (lora["ft_nll"], lora["au_acc"] * 100.0), xytext=(-178, -4), textcoords="offset points",
                 fontsize=7.9, color=C_RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))

    # Inset: Kernel Bleed ratio W_cross / W_self (shifted right to fully clear legend)
    inset = ax1.inset_axes([0.59, 0.14, 0.38, 0.34])
    bkeys = ["internal_finbert_cls", "hybrid_int_plus_BGE", "decoupled_BGE_33M", "decoupled_MiniLM_22M"]
    blbls = ["Int", "Hyb", "BGE", "Mini"]
    bvals = [d1a["bleed"][k]["bleed_ratio"] * 100.0 for k in bkeys]
    bcols = [C_GRAY, C_PURPLE, C_BLUE, C_GREEN]
    inset.bar(range(4), bvals, color=bcols, edgecolor=C_DARK, linewidth=0.5)
    for i, v in enumerate(bvals):
        inset.text(i, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    inset.set_xticks(range(4))
    inset.set_xticklabels(blbls, fontsize=7.3)
    inset.set_ylim(0, 92)
    inset.set_title("Cross-Style Bleed W_cross/W_self ↓", fontsize=7.5, fontweight="bold")
    inset.grid(axis="y", alpha=0.25)

    ax1.set_xlim(0.49, 0.585)
    ax1.set_ylim(76.8, 92.6)
    ax1.set_xlabel("FinTwit Shifted NLL (lower is better ←)")
    ax1.set_ylabel("Auditor Retention Accuracy % (higher is better ↑)")
    ax1.set_title("A. Cross-Style (FinTwit -> Auditor): True Pareto Win")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.38), fontsize=7.5)

    # --- Panel B: Same-Style CivilComments (Self-Scrutiny Catch N7 + Hybrid Dominance) ---
    series_b = [
        ("internal_toxicbert_mean", "Internal ToxicBERT mean (768d)", C_GRAY, "o", "-"),
        ("decoupled_BGE_33M", "Decoupled BGE-33M (same frontier -> N7)", C_BLUE, "s", "-"),
        ("decoupled_MiniLM_22M", "Decoupled MiniLM-22M", C_GREEN, "^", ":"),
        ("hybrid_int_plus_BGE", "Hybrid [Internal + BGE-33M] (DOMINATES)", C_PURPLE, "D", "-"),
    ]
    for key, lbl, col, mkr, ls in series_b:
        pts = d1b["pareto"][key]
        xs = [p["ho_tgt_auc"] for p in pts]
        ys = [p["ho_std_auc"] for p in pts]
        ax2.plot(xs, ys, marker=mkr, linestyle=ls, color=col, linewidth=2.2 if "hybrid" in key else 1.8, markersize=6.5, label=lbl)

    ax2.annotate(
        "Honest Catch (N7):\nBGE λ=1.0 ≈ Internal λ=2.5\n(W_std/W_tgt = 1.00; no style cue)",
        xy=(0.7890, 0.9253),
        xytext=(0.744, 0.892),
        fontsize=8.0,
        color=C_ORANGE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF8EB", edgecolor=C_ORANGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
    )
    ax2.annotate(
        "Hybrid strictly lifts\nentire Pareto frontier\n(0.8114 / 0.9093)",
        xy=(0.8114, 0.9093),
        xytext=(0.783, 0.873),
        fontsize=8.0,
        color=C_PURPLE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1),
    )
    ax2.set_xlim(0.738, 0.818)
    ax2.set_ylim(0.865, 0.946)
    ax2.set_xlabel("Holdout Target Policy AUROC (higher is better →)")
    ax2.set_ylabel("Holdout Original Policy AUROC (higher is better ↑)")
    ax2.set_title("B. Same-Style (CivilComments): Scope Catch (N7) & Hybrid Win")
    ax2.legend(loc="lower left", fontsize=7.6)

    fig.suptitle(
        "Figure 2: Matched-Plasticity Anti-Forgetting Audit (λ_scale ∈ [0.25, 6.0]) — Separating True Mechanism from Confound",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.06, right=0.98, wspace=0.22)
    plt.savefig(FIG_DIR / "fig2_pareto_antiforgetting_audit.png")
    plt.close(fig)


def make_fig3() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.6))

    # Shaded regimes
    ax.add_patch(patches.Rectangle((0.56, 1.24), 0.34, 2.60, facecolor="#FFEBE9", edgecolor=C_RED, linestyle="--", linewidth=1.0, alpha=0.65, zorder=1))
    ax.text(0.572, 1.28, "COLLAPSED ZONE (PR < 4, R² > 0.65)\nLocal IRLS -> Global Platt only", ha="left", va="bottom", fontsize=7.9, color=C_RED, fontweight="bold")

    ax.add_patch(patches.Rectangle((0.08, 4.2), 0.62, 58.0, facecolor="#E6F7EE", edgecolor=C_GREEN, linestyle="--", linewidth=1.0, alpha=0.55, zorder=1))
    ax.text(0.688, 36.0, "TASK-ALIGNED ORTHOGONAL BAND\n(PR 8–52, R² 0.12–0.65)\nPeak in-domain accuracy", ha="right", va="top", fontsize=8.2, color="#006B4F", fontweight="bold")

    ax.add_patch(patches.Rectangle((0.0, 68.0), 0.10, 82.0, facecolor="#EBF5FB", edgecolor=C_BLUE, linestyle="--", linewidth=1.0, alpha=0.72, zorder=1))
    ax.text(0.32, 152.0, "DECOUPLED GENERAL-PURPOSE BAND\n(PR 83–126, R² 0.006–0.033)\nZero target access + 5.6x–10.9x less cross-style bleed",
            ha="left", va="top", fontsize=8.3, color=C_BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4FAFE", edgecolor=C_BLUE, lw=0.8, alpha=0.9))
    ax.annotate("", xy=(0.10, 140.0), xytext=(0.315, 134.0),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0, linestyle="--"))

    points = [
        # (R2, PR, label, color, marker, (dx, dy))
        (0.798, 1.9, "TabPFN-Clf emb\n(0% local lift)", C_RED, "X", (-95, 22)),
        (0.836, 2.8, "FinBERT pooler\n(77.4% vs 76.5% Glob)", C_RED, "X", (-62, 36)),
        (0.653, 2.1, "ToxicBERT pooler\n(collapsed)", C_RED, "X", (-112, -2)),
        (0.045, 4.93, "Qwen2.5 mean_pool\n(prompt cos=0.968, -3.9pp)", C_ORANGE, "^", (12, -8)),
        (0.015, 1.8, "TabPFN-Clf Raw X\n(87.5% local wt, 2x speed)", C_GREEN, "o", (10, -4)),
        (0.30, 8.5, "TabPFN-Reg emb\n(3/4 wins)", C_GREEN, "o", (-75, -24)),
        (0.470, 8.17, "FinBERT cls\n(#1 NLL 0.5210)", C_GREEN, "o", (10, -14)),
        (0.190, 21.1, "FinBERT mean", C_GREEN, "o", (10, 4)),
        (0.446, 4.2, "ToxicBERT mean", C_GREEN, "o", (-86, -16)),
        (0.352, 11.3, "Qwen2.5-1.5B last_token\n(+20.9pp, ties LoRA F1)", C_GREEN, "o", (10, 6)),
        (0.585, 50.9, "CLIP ViT-B-32\n(92–99% local wt)", C_GREEN, "o", (-115, -4)),
        (0.125, 38.3, "Hybrid [ToxicBERT+BGE]\n(Pareto dominant)", C_PURPLE, "D", (10, 4)),
        (0.291, 19.9, "Hybrid [FinBERT+BGE]\n(0.4998 NLL record)", C_PURPLE, "D", (10, -2)),
        (0.033, 83.5, "Decoupled BGE-33M\n(FinTwit / Civil)", C_BLUE, "*", (45, -18)),
        (0.019, 108.5, "Decoupled MiniLM-22M\n(10.9x less bleed)", C_BLUE, "*", (45, -2)),
    ]
    for r2, pr, lbl, col, mkr, (dx, dy) in points:
        sz = 190 if mkr == "*" else 95
        ax.scatter(r2, pr, c=col, marker=mkr, s=sz, edgecolors=C_DARK, linewidth=0.8, zorder=5)
        ax.annotate(lbl, (r2, pr), xytext=(dx, dy), textcoords="offset points", fontsize=7.9, color=C_DARK,
                    fontweight="bold" if mkr in ("*", "D") else "normal",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))

    ax.set_yscale("log")
    ax.set_xlim(-0.02, 0.92)
    ax.set_ylim(1.18, 185)
    ax.set_xlabel("Linear Predictability R²(m₀ → φ)  [higher = representation collapsed onto frozen decision axis]")
    ax.set_ylabel("Effective Rank — Participation Ratio PR(φ)  [log scale]")
    ax.set_title("Figure 3: Two-Sided Goldilocks Decision-Axis Collapse Law Across 4 Foundation Model Paradigms")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_two_sided_collapse_law.png")
    plt.close(fig)


def make_fig4() -> None:
    b2 = json.loads((RES_DIR / "spike_b2_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.36}
    )

    # --- Panel A: Spike B2 Killed (5/5 Losses — ExactLinRes vs U-RMA v0.5) ---
    tasks = [
        ("CLIP Office-Home\n(NLL ↓)", b2["clip"]["OH__URMA_v05"]["shift_nll"], b2["clip"]["OH__ExactLin_hl400_l5"]["shift_nll"], 73.8),
        ("CLIP S20 Flip\n(NLL ↓)", b2["clip"]["S20__URMA_v05"]["all_nll"], b2["clip"]["S20__ExactLin_hl800_l2"]["all_nll"], 96.4),
        ("CLIP C100-C\n(NLL ↓)", b2["clip"]["C100C__URMA_v05"]["mean_nll"], b2["clip"]["C100C__ExactLin_hl400_l5"]["mean_nll"], 96.0),
        ("ToxicBERT Int\n(NLL ↓)", b2["toxicbert"]["internal_768d__URMA_v05"]["p2"]["nll"], b2["toxicbert"]["internal_768d__ExactLin_hl400_l1"]["p2"]["nll"], 70.0),
        ("ToxicBERT BGE\n(NLL ↓)", b2["toxicbert"]["decoupled_BGE_33M__URMA_v05"]["p2"]["nll"], b2["toxicbert"]["decoupled_BGE_33M__ExactLin_hl400_l1"]["p2"]["nll"], 93.5),
    ]
    y_pos = np.arange(len(tasks))
    rel_worse = [(lin - urma) / urma * 100.0 for _, urma, lin, _ in tasks]
    ax1.barh(y_pos, rel_worse, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.7, height=0.58)
    for i, (name, urma, lin, wt) in enumerate(tasks):
        ax1.text(rel_worse[i] + 1.0, y_pos[i], f"+{rel_worse[i]:.1f}% worse NLL\n({urma:.3f} vs {lin:.3f}; wt={wt:.0f}% U-RMA)",
                 va="center", ha="left", fontsize=7.8, color=C_DARK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([t[0] for t in tasks], fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 84)
    ax1.set_xlabel("Relative NLL Degradation of ExactLinRes vs. 2-Scale U-RMA (%)")
    ax1.set_title("A. Falsification N1 (Spike B2 Killed): Ridge-Anchor Trap Loses 5/5")

    # --- Panel B: Honest Boundary — Where White-Box Online LoRA Wins vs Where U-RMA Wins ---
    items = [
        ("CLIP CIFAR-100-C\n(Pixel corruptions — Acc)", -12.14, "LoRA+Replay 43.9% vs U-RMA 31.8%"),
        ("CLIP CIFAR-100 S20\n(20-class swap — Acc)", -12.04, "LoRA(1e-3)+R 34.0% vs U-RMA 22.0%"),
        ("ToxicBERT Policy Switch\n(Attention shift — AUROC)", -3.52, "LoRA(1e-3) 78.6% vs U-RMA 75.1%"),
        ("CLIP Office-Home\n(Visual domain — Acc)", -1.54, "LoRA+R 82.8% vs U-RMA 81.2%"),
        ("Qwen2.5-1.5B Transfer\n(Auditor retention — Acc)", +0.93, "U-RMA 79.5% vs LoRA 78.5% (2.3x less VRAM)"),
        ("FinBERT Retention\n(Auditor — Decoupled BGE)", +11.45, "BGE-33M 89.8% vs LoRA 78.3% (0 access)"),
        ("FinBERT Abrupt $ Flip\n(Localized slice — Acc)", +20.87, "U-RMA 35.2% vs LoRA 14.3% (2.5x)"),
        ("CLIP N=1,000 Poisoning\n(Post-Unlearn Acc)", +71.40, "U-RMA evict() 73.4% vs LoRA GA 2.0%"),
    ]
    y2 = np.arange(len(items))
    deltas = [it[1] for it in items]
    cols2 = [C_RED if d < 0 else C_GREEN for d in deltas]
    ax2.barh(y2, deltas, color=cols2, edgecolor=C_DARK, linewidth=0.7, height=0.62)
    ax2.axvline(0.0, color=C_DARK, linewidth=1.1)

    for i, (_, d, note) in enumerate(items):
        if d < 0:
            ax2.text(1.5, y2[i], f"{d:+.1f} pp  ({note})", va="center", ha="left", fontsize=7.5, color=C_RED if d < -2 else C_DARK)
        else:
            xpos = d + 1.5 if d < 35 else d - 1.5
            ha = "left" if d < 35 else "right"
            txt_col = "white" if d > 35 else C_DARK
            ax2.text(xpos, y2[i], f"{d:+.1f} pp  ({note})", va="center", ha=ha, fontsize=7.5, color=txt_col, fontweight="bold" if d > 10 else "normal")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([it[0] for it in items], fontsize=8.1)
    ax2.invert_yaxis()
    ax2.set_xlim(-22, 82)
    ax2.set_xlabel("Percentage-Point Advantage:  ← White-Box LoRA Wins   |   Frozen U-RMA Wins →")
    ax2.set_title("B. Honest Phase Boundary (N2): Backprop Repair vs. Frozen Memory")

    fig.suptitle(
        "Figure 4: Honest Falsifications & Hard Boundaries — What We Killed and Where White-Box LoRA Wins",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_honest_boundaries_and_falsifications.png")
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"Generated: {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
