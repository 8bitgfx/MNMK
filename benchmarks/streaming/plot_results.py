"""Generate publication-grade benchmark figures for OnlineMNMK v0.2.0 from results_streaming_sota.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(__file__).resolve().parent / "results_streaming_sota.json"
OUT_DIR = ROOT / "assets" / "benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication dark-slate palette (high contrast on both GitHub light & dark themes)
BG = "#0f1117"
CARD = "#161a23"
GRID = "#262c3a"
FG = "#edf0f7"
MUTED = "#9aa3b2"

C_FROZEN = "#6b7280"
C_GLOBAL = "#38bdf8"
C_REFIT = "#a855f7"
C_ARF = "#f59e0b"
C_MNMK = "#3b82f6"
C_HYB = "#22c55e"
C_BAD = "#ef4444"


def _style_ax(ax):
    ax.set_facecolor(CARD)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_suite_a(data: dict) -> Path:
    sa = data["suite_a_main_streams"]
    keys = [
        "electricity", "airlines", "bank_marketing", "insects_abrupt",
        "insects_gradual", "covertype", "churn_burst",
        "house_16H_stationary", "nomao_stationary",
    ]
    labels = [
        "elec", "airlines", "bank\ncrisis", "insects\nabrupt",
        "insects\ngradual", "covertype", "churn\nburst",
        "house_16H\n(0-drift)", "nomao\n(0-drift)",
    ]
    methods = [
        ("Frozen LGBM", C_FROZEN, 0.72),
        ("LGBM.refit (every b)", C_REFIT, 0.92),
        ("River ARF (SOTA stream)", C_ARF, 0.95),
        ("OnlineMNMK (Frozen)", C_MNMK, 1.0),
        ("Wt-Retrain + OnlineMNMK", C_HYB, 1.0),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor(BG)

    # --- Left Panel: Raw LogLoss across 9 real streams ---
    _style_ax(ax1)
    x = np.arange(len(keys))
    w = 0.155
    offsets = (np.arange(len(methods)) - 2) * w

    # Shade Zero-Drift controls
    ax1.axvspan(6.5, 8.55, color="#1f2937", alpha=0.55, zorder=0)
    ax1.text(7.52, 0.87, "Zero-Drift Controls\n(Must Incur 0 Harm)", ha="center", va="top",
             color=MUTED, fontsize=8.5, fontweight="bold")

    for (mname, col, alpha), off in zip(methods, offsets):
        vals = [sa[k]["methods"][mname]["ll"] for k in keys]
        ax1.bar(x + off, vals, width=w * 0.92, color=col, alpha=alpha, label=mname, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=FG, fontsize=8.5)
    ax1.set_ylabel("Binary LogLoss (Lower is Better)", color=FG, fontsize=9.5)
    ax1.set_ylim(0, 0.94)
    ax1.set_title("Suite A: 9 Real Streaming Benchmarks (LogLoss ↓)", color=FG, fontsize=11.5, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.76, 0.99), frameon=True, facecolor=BG,
               edgecolor=GRID, labelcolor=FG, fontsize=8, ncol=2)

    # --- Right Panel: Drift Recovery vs Zero-Drift Safety Quadrant ---
    _style_ax(ax2)
    ax2.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
    drift_keys = keys[:7]
    stat_keys = keys[7:]

    quad_methods = [
        ("Frozen LGBM", C_FROZEN, "s"),
        ("Online Global Recal", C_GLOBAL, "D"),
        ("Wt-Retrain (every 10b)", "#94a3b8", "^"),
        ("LGBM.refit (every b)", C_REFIT, "v"),
        ("River ARF (SOTA stream)", C_ARF, "P"),
        ("OnlineMNMK (Frozen)", C_MNMK, "o"),
        ("Wt-Retrain + OnlineMNMK", C_HYB, "*"),
    ]

    ax2.axhline(0.0, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.axvline(0.0, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.axhspan(0.0, 22.0, xmin=0.45, xmax=1.0, color=C_HYB, alpha=0.07, zorder=0)
    ax2.text(50.5, 20.0, "IDEAL ZONE: High Drift Recovery + Zero Stationary Harm",
             color=C_HYB, fontsize=8.0, ha="right", va="top", fontweight="bold")

    # Explicit non-overlapping callout text positions (in data coordinates)
    callout_xy = {
        "Frozen LGBM": (2.5, -14.0, "left"),
        "Online Global Recal": (19.5, 11.5, "center"),
        "Wt-Retrain (every 10b)": (12.0, -25.0, "center"),
        "LGBM.refit (every b)": (31.5, -34.0, "center"),
        "River ARF (SOTA stream)": (25.5, -56.0, "right"),
        "OnlineMNMK (Frozen)": (39.5, 12.0, "center"),
        "Wt-Retrain + OnlineMNMK": (42.5, -18.5, "center"),
    }

    for mname, col, mk in quad_methods:
        drift_gain = np.mean([
            100.0 * (sa[k]["methods"]["Frozen LGBM"]["ll"] - sa[k]["methods"][mname]["ll"])
            / sa[k]["methods"]["Frozen LGBM"]["ll"]
            for k in drift_keys
        ])
        stat_gain = np.mean([
            100.0 * (sa[k]["methods"]["Frozen LGBM"]["ll"] - sa[k]["methods"][mname]["ll"])
            / sa[k]["methods"]["Frozen LGBM"]["ll"]
            for k in stat_keys
        ])
        sz = 200 if "OnlineMNMK" in mname else 95
        ax2.scatter(drift_gain, stat_gain, s=sz, color=col, marker=mk, edgecolors="#ffffff", linewidths=0.9, zorder=5)
        tx, ty, ha = callout_xy[mname]
        short = mname.replace(" (SOTA stream)", "").replace(" (every b)", "").replace(" (every 10b)", "")
        ax2.annotate(
            f"{short}\n({drift_gain:+.1f}% drift, {stat_gain:+.1f}% stat)",
            xy=(drift_gain, stat_gain),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha, va="center",
            color=col if ("OnlineMNMK" in mname or "ARF" in mname or "Global" in mname) else FG,
            fontsize=7.9,
            fontweight="bold" if ("OnlineMNMK" in mname or "ARF" in mname) else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=1.0, alpha=0.75, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    ax2.set_xlabel("Mean % LogLoss Reduction on 7 Drifting Streams (↑ Better)", color=FG, fontsize=9)
    ax2.set_ylabel("Mean % Change on 2 Zero-Drift Controls (↑ Better, <0 = Harm)", color=FG, fontsize=9)
    ax2.set_xlim(-4, 53)
    ax2.set_ylim(-66, 22)
    ax2.set_title("Drift Recovery vs. Stationary Safety Pareto Frontier", color=FG, fontsize=11.5, fontweight="bold", pad=12)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_suite_a_overview.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_regression_and_delay(data: dict) -> Path:
    se = data["suite_e_regression_drift"]["methods"]
    sc = data["suite_c_delayed_feedback"]["electricity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))
    fig.patch.set_facecolor(BG)

    # --- Left Panel: Suite E Real Regression Drift ---
    _style_ax(ax1)
    ax1.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
    ax1.grid(axis="y", visible=False)
    order = [
        ("River ARF-Reg", C_ARF, "1.10 ms/r"),
        ("Frozen LGBM-Reg", C_FROZEN, "0.00 ms/r"),
        ("Wt-Retrain (every 10b)", C_REFIT, "0.04 ms/r"),
        ("Global Linear Recal", C_MNMK, "0.00 ms/r"),
        ("OnlineMNMK-Reg (Frozen)", C_HYB, "0.20 ms/r"),
    ]
    y_pos = np.arange(len(order))
    rmses = [se[k]["rmse"] for k, _, _ in order]
    cols = [c for _, c, _ in order]
    bars = ax1.barh(y_pos, rmses, height=0.56, color=cols, alpha=0.92, zorder=3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([k.replace(" (Frozen)", "\n(100% Frozen)") for k, _, _ in order], color=FG, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 174)
    ax1.set_xlabel("RMSE (bikes / hour, Lower is Better)", color=FG, fontsize=9.5)
    ax1.set_title("Suite E: Real Regression Drift (Bike Sharing 2011→2012)", color=FG, fontsize=11, fontweight="bold", pad=10)

    for bar, (k, col, lat), v in zip(bars, order, rmses):
        is_best = "OnlineMNMK" in k
        tag = f" {v:.1f}  (-50.0% vs Frozen!)" if is_best else f" {v:.1f}  ({lat})"
        ax1.text(v + 2.0, bar.get_y() + bar.get_height() / 2, tag,
                 va="center", ha="left", color=C_HYB if is_best else MUTED,
                 fontsize=8.8, fontweight="bold" if is_best else "normal")

    # --- Right Panel: Suite C Delayed Feedback Curve ---
    _style_ax(ax2)
    delays = ["0", "50", "250", "1000", "2500"]
    xpos = np.arange(len(delays))
    frz = [sc[d]["frozen_ll"] for d in delays]
    glb = [sc[d]["global_ll"] for d in delays]
    ref = [sc[d]["refit_ll"] for d in delays]
    mnm = [sc[d]["online_mnmk_ll"] for d in delays]

    ax2.plot(xpos, frz, "--o", color=C_FROZEN, linewidth=1.8, markersize=5, label="Frozen LGBM")
    ax2.plot(xpos, ref, "-s", color=C_REFIT, linewidth=2.0, markersize=5.5, label="LGBM.refit (every b)")
    ax2.plot(xpos, glb, "-^", color=C_ARF, linewidth=2.0, markersize=5.5, label="Online Global Recal")
    ax2.plot(xpos, mnm, "-o", color=C_HYB, linewidth=2.8, markersize=6.5, label="OnlineMNMK (Frozen)")
    ax2.fill_between(xpos, mnm, np.minimum(glb, ref), color=C_HYB, alpha=0.14)

    for i, (m_v, g_v) in enumerate(zip(mnm, np.minimum(glb, ref))):
        ax2.text(i, m_v - 0.015, f"{m_v:.3f}", ha="center", va="top", color=C_HYB, fontsize=8.2, fontweight="bold")

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(["0\n(instant)", "50\n(24h lag)", "250\n(5d lag)", "1,000\n(21d lag)", "2,500\n(52d lag)"], color=FG, fontsize=8.5)
    ax2.set_ylabel("Binary LogLoss (Lower is Better)", color=FG, fontsize=9.5)
    ax2.set_ylim(0.40, 0.67)
    ax2.set_title("Suite C: Delayed Feedback Sweep (electricity, bs=50)", color=FG, fontsize=11, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.2)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_regression_and_delay.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_model_agnostic_and_ablation(data: dict) -> Path:
    sb = data["suite_b_model_agnostic"]
    sd = data["suite_d_ablation"]["electricity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor(BG)

    # --- Left Panel: Suite B Model-Agnostic Dumbbell Chart ---
    _style_ax(ax1)
    ax1.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
    ax1.grid(axis="y", visible=False)
    ds_list = ["electricity", "bank_marketing", "insects_abrupt", "house_16H_stationary"]
    ds_short = ["electricity", "bank_mkt", "insects_abr", "house (0-drift)"]
    bases = [("LightGBM", "LGBM", C_MNMK), ("CatBoost", "CatBoost", C_HYB), ("XGBoost", "XGBoost", C_ARF)]

    y_idx = 0
    yticks, ylabels = [], []
    for ds, dlabel in zip(ds_list, ds_short):
        for bname, bshort, col in bases:
            f_ll = sb[ds][bname]["frozen_ll"]
            o_ll = sb[ds][bname]["online_mnmk_ll"]
            ax1.plot([o_ll, f_ll], [y_idx, y_idx], color=col, linewidth=2.2, alpha=0.75, zorder=2)
            ax1.scatter(f_ll, y_idx, color=C_FROZEN, s=45, zorder=3, label="Frozen Base" if y_idx == 0 else "")
            ax1.scatter(o_ll, y_idx, color=col, s=60, zorder=4, label=f"{bname} + OnlineMNMK" if ds == "electricity" else "")
            yticks.append(y_idx)
            ylabels.append(f"{dlabel} · {bshort}")
            y_idx += 1
        y_idx += 0.6

    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, color=FG, fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Binary LogLoss (Frozen Gray Dot → OnlineMNMK Colored Dot)", color=FG, fontsize=9)
    ax1.set_xlim(0.20, 0.77)
    ax1.set_title("Suite B: Model-Agnostic Parity (12/12 Wins)", color=FG, fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # --- Right Panel: Suite D Ablation Progression on electricity (24h lag) ---
    _style_ax(ax2)
    steps = [
        ("1. Frozen Base", "Frozen\nBase", C_FROZEN),
        ("2. Global Recal Only", "+ Global\nRecal", C_GLOBAL),
        ("3. 1-Step Local Newton (naive)", "+ 1-Step\nNewton", C_REFIT),
        ("4. L2 Exact IRLS + Untempered BMA", "+ L2 IRLS\n(Untemp η=1)", C_ARF),
        ("5. Full OnlineMNMK (Huber+Dual+SafeBayes)", "Full\nOnlineMNMK\n(SafeBayes)", C_HYB),
    ]
    x = np.arange(len(steps))
    vals = [sd[k]["ll"] for k, _, _ in steps]
    cols = [c for _, _, c in steps]
    bars = ax2.bar(x, vals, width=0.56, color=cols, alpha=0.92, zorder=3)
    for bar, v, (_, _, c) in zip(bars, vals, steps):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.4f}",
                 ha="center", va="bottom", color=C_HYB if c == C_HYB else FG,
                 fontsize=8.8, fontweight="bold")
    ax2.annotate("-0.0232 LL\nSafeBayes +\nPseudo-Huber", xy=(4, 0.463), xytext=(2.85, 0.565),
                 arrowprops=dict(arrowstyle="->", color=C_HYB, lw=1.6),
                 color=C_HYB, fontsize=8.5, fontweight="bold", ha="center")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in steps], color=FG, fontsize=8.2)
    ax2.set_ylabel("Binary LogLoss (Lower is Better)", color=FG, fontsize=9.5)
    ax2.set_ylim(0.40, 0.69)
    ax2.set_title("Suite D: Component Ablation (electricity, 24h lag)", color=FG, fontsize=11, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_model_agnostic_ablation.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    for fn in (plot_suite_a, plot_regression_and_delay, plot_model_agnostic_and_ablation):
        p = fn(data)
        print("Wrote:", p)


if __name__ == "__main__":
    main()
