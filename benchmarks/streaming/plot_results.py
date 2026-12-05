"""Generate publication-grade benchmark figures for OnlineMNMK v0.3.0."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(__file__).resolve().parent / "results_streaming_sota.json"
REG_PATH = Path(__file__).resolve().parent / "results_regression_sota.json"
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
C_SRP = "#f97316"
C_AMF = "#ec4899"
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.3), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor(BG)

    # --- Left Panel: Raw LogLoss across 9 real streams ---
    _style_ax(ax1)
    x = np.arange(len(keys))
    w = 0.155
    offsets = (np.arange(len(methods)) - 2) * w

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
    ax1.set_title("Suite A (v0.3.0): 9 Real Streaming Benchmarks — Mean LL: 0.3379 vs ARF 0.3849",
                  color=FG, fontsize=11.0, fontweight="bold", pad=12)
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
    ax2.axhspan(0.0, 22.0, xmin=0.45, xmax=1.0, color=C_HYB, alpha=0.08, zorder=0)
    ax2.text(55.0, 20.0, "IDEAL ZONE: High Drift Recovery + Zero Stationary Harm",
             color=C_HYB, fontsize=8.0, ha="right", va="top", fontweight="bold")

    callout_xy = {
        "Frozen LGBM": (3.0, -14.0, "left"),
        "Online Global Recal": (19.0, 12.0, "center"),
        "Wt-Retrain (every 10b)": (12.0, -25.0, "center"),
        "LGBM.refit (every b)": (32.0, -35.0, "center"),
        "River ARF (SOTA stream)": (25.5, -56.0, "right"),
        "OnlineMNMK (Frozen)": (41.0, 11.5, "center"),
        "Wt-Retrain + OnlineMNMK": (42.5, -21.0, "center"),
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
        sz = 210 if "OnlineMNMK" in mname else 95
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
    ax2.set_xlim(-4, 59)
    ax2.set_ylim(-66, 22)
    ax2.set_title("Drift Recovery vs. Stationary Safety Pareto Frontier", color=FG, fontsize=11.0, fontweight="bold", pad=12)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_suite_a_overview.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_regression_7datasets(reg_data: dict) -> Path:
    streams = reg_data["streams"]
    order = [
        ("bike_sharing_demand", "Bike Sharing\n(DC 2011→12)"),
        ("uk_air_quality_pm10", "UK Air PM10\n(2017 hourly)"),
        ("nyc_yellow_taxis", "NYC Taxis\n(Jan 2016 ETA)"),
        ("toulouse_bikes_live", "Toulouse Bikes\n(Live docks)"),
        ("online_news_popularity", "Online News\n(58d virality)"),
        ("king_county_house_sales", "King County\n(2014→15 $k)"),
        ("elevators_stationary", "Elevators\n(0-drift ctrl)"),
    ]
    methods = [
        ("OnlineMNMK-Reg (Frozen)", C_HYB, "OnlineMNMK-Reg (100% Frozen)"),
        ("Global Linear Recal", C_GLOBAL, "Global Linear Recal"),
        ("Wt-Retrain (every 10b)", C_REFIT, "Wt-Retrain (every 10b)"),
        ("River SRP-Reg", C_SRP, "River SRP-Reg (1.7–11.8 ms/r)"),
        ("River ARF-Reg", C_ARF, "River ARF-Reg (1.0–2.7 ms/r)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.62, 1.0]})
    fig.patch.set_facecolor(BG)

    # --- Left Panel: % RMSE Reduction vs Frozen Base across 7 real datasets ---
    _style_ax(ax1)
    x = np.arange(len(order))
    w = 0.155
    offsets = (np.arange(len(methods)) - 2) * w

    ax1.axvspan(5.5, 6.55, color="#1f2937", alpha=0.55, zorder=0)
    ax1.axhline(0.0, color=FG, linewidth=1.0, alpha=0.75, zorder=2)

    for (mkey, col, lbl), off in zip(methods, offsets):
        vals = []
        for dkey, _ in order:
            r_frz = streams[dkey]["methods"]["Frozen LGBM-Reg"]["rmse"]
            r_m = streams[dkey]["methods"][mkey]["rmse"]
            # Positive = better than frozen (% RMSE reduction), clipped at -65% for visual clarity
            pct_red = 100.0 * (r_frz - r_m) / r_frz
            vals.append(max(pct_red, -65.0))
        bars = ax1.bar(x + off, vals, width=w * 0.90, color=col, alpha=0.94, label=lbl, zorder=3)
        if mkey == "OnlineMNMK-Reg (Frozen)":
            for bar, v in zip(bars, vals):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"+{v:.1f}%",
                         ha="center", va="bottom", color=C_HYB, fontsize=7.6, fontweight="bold")

    ax1.text(6.0, 52.0, "0-Drift\nControl", ha="center", va="top", color=MUTED, fontsize=8.0, fontweight="bold")
    ax1.text(
        5.88, -50.0, "ARF/SRP:\n-136% to -139%\n(clipped)",
        ha="center", va="center", color=C_ARF, fontsize=7.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=C_ARF, alpha=0.92, lw=0.8),
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], color=FG, fontsize=8.2)
    ax1.set_ylabel("% RMSE Reduction vs. Frozen LGBM (↑ Better, <0 = Worse)", color=FG, fontsize=9.2)
    ax1.set_ylim(-68, 58)
    ax1.set_title("Real Temporal Regression Drift: 7/7 Undefeated #1 Clean Sweep (0.24–0.62 ms/row)",
                  color=FG, fontsize=11.0, fontweight="bold", pad=12)
    ax1.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=7.8, ncol=2)

    # --- Right Panel: Model-Agnostic Regression Parity (9/9 Wins) ---
    _style_ax(ax2)
    ax2.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
    ax2.grid(axis="y", visible=False)
    ma = reg_data["model_agnostic_regression"]
    ds_ma = [
        ("bike_sharing_demand", "Bike Sharing"),
        ("toulouse_bikes_live", "Toulouse Bikes"),
        ("elevators_stationary", "Elevators (0-drift)"),
    ]
    bases = [("LightGBM", C_MNMK), ("CatBoost", C_HYB), ("XGBoost", C_ARF)]
    y_pos, y_lbls, pcts, cols, lat_tags = [], [], [], [], []
    yi = 0
    for dk, dname in ds_ma:
        for bname, col in bases:
            rec = ma[dk][bname]
            y_pos.append(yi)
            y_lbls.append(f"{dname} · {bname}")
            pcts.append(-rec["pct_change"])  # positive = RMSE reduction
            cols.append(col)
            lat_tags.append(f"-{-rec['pct_change']:.1f}% ({rec['ms_per_row']:.2f}ms)")
            yi += 1
        yi += 0.55

    bars = ax2.barh(y_pos, pcts, height=0.62, color=cols, alpha=0.92, zorder=3)
    for bar, tag, col in zip(bars, lat_tags, cols):
        ax2.text(bar.get_width() + 0.9, bar.get_y() + bar.get_height() / 2, tag,
                 va="center", ha="left", color=FG, fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_lbls, color=FG, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 68)
    ax2.set_xlabel("% RMSE Reduction vs. Own Frozen Base (↑ Better)", color=FG, fontsize=9.0)
    ax2.set_title("Model-Agnostic Regression Parity (9/9 Wins)", color=FG, fontsize=11.0, fontweight="bold", pad=12)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_regression_7datasets.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_delayed_feedback_dual(data: dict) -> Path:
    sc_el = data["suite_c_delayed_feedback"]["electricity"]
    sc_bk = data["suite_c_delayed_feedback"]["bank_marketing"]
    delays = ["0", "50", "250", "1000", "2500"]
    xpos = np.arange(len(delays))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))
    fig.patch.set_facecolor(BG)

    panels = [
        (ax1, sc_el, "Suite C (v0.3.0): Delayed Feedback — electricity (bs=50)",
         ["0\n(instant)", "50\n(24h lag)", "250\n(5d lag)", "1,000\n(21d lag)", "2,500\n(52d lag)"],
         (0.40, 0.67), "MacKay lag tempering:\n0.5621 → 0.5313 (-0.031 LL!)", "lower right"),
        (ax2, sc_bk, "Suite C (v0.3.0): Delayed Feedback — bank_marketing (bs=50)",
         ["0\n(instant)", "50\n(lag)", "250\n(lag)", "1,000\n(lag)", "2,500\n(extreme lag)"],
         (0.21, 0.60), "MacKay lag tempering:\n0.3478 → 0.3235 (-0.024 LL!)", "center left"),
    ]
    for ax, sc, title, xtl, ylim, note, leg_loc in panels:
        _style_ax(ax)
        frz = [sc[d]["frozen_ll"] for d in delays]
        glb = [sc[d]["global_ll"] for d in delays]
        ref = [sc[d]["refit_ll"] for d in delays]
        mnm = [sc[d]["online_mnmk_ll"] for d in delays]

        ax.plot(xpos, frz, "--o", color=C_FROZEN, linewidth=1.8, markersize=5, label="Frozen LGBM")
        ax.plot(xpos, ref, "-s", color=C_REFIT, linewidth=2.0, markersize=5.5, label="LGBM.refit (every b)")
        ax.plot(xpos, glb, "-^", color=C_ARF, linewidth=2.0, markersize=5.5, label="Online Global Recal")
        ax.plot(xpos, mnm, "-o", color=C_HYB, linewidth=2.8, markersize=6.5, label="OnlineMNMK v0.3 (Frozen)")
        ax.fill_between(xpos, mnm, glb, color=C_HYB, alpha=0.12)

        for i, m_v in enumerate(mnm):
            ax.text(i, m_v - (ylim[1] - ylim[0]) * 0.042, f"{m_v:.3f}",
                    ha="center", va="top", color=C_HYB, fontsize=8.2, fontweight="bold")

        ax.annotate(note, xy=(4, mnm[4]), xytext=(2.5, (ylim[0] + ylim[1]) * 0.5 + (ylim[1] - ylim[0]) * 0.20),
                    arrowprops=dict(arrowstyle="->", color=C_HYB, lw=1.4),
                    color=C_HYB, fontsize=8.0, fontweight="bold", ha="center")
        ax.set_xticks(xpos)
        ax.set_xticklabels(xtl, color=FG, fontsize=8.3)
        ax.set_ylabel("Binary LogLoss (Lower is Better)", color=FG, fontsize=9.2)
        ax.set_ylim(*ylim)
        ax.set_title(title, color=FG, fontsize=10.6, fontweight="bold", pad=10)
        ax.legend(loc=leg_loc, frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.0)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_regression_and_delay.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_model_agnostic_and_ablation(data: dict) -> Path:
    sb = data["suite_b_model_agnostic"]
    sd = data["suite_d_ablation"]["electricity"]
    sa = data["suite_a_main_streams"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), gridspec_kw={"width_ratios": [1.15, 1.05]})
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
    ax1.set_title("Suite B: Binary Model-Agnostic Parity (12/12 Wins)", color=FG, fontsize=11, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8)

    # --- Right Panel: Full v0.1 -> v0.3 Component Ablation Progression ---
    _style_ax(ax2)
    steps = [
        ("Frozen\nBase", sd["1. Frozen Base"]["ll"], C_FROZEN),
        ("+ Global\nRecal", sd["2. Global Recal Only"]["ll"], C_GLOBAL),
        ("+ 1-Step\nNewton", sd["3. 1-Step Local Newton (naive)"]["ll"], C_REFIT),
        ("+ L2 IRLS\n(η=1)", sd["4. L2 Exact IRLS + Untempered BMA"]["ll"], C_ARF),
        ("+ Huber &\nSafeBayes\n(v0.2)", sd["5. Full OnlineMNMK (Huber+Dual+SafeBayes)"]["ll"], C_MNMK),
        ("+ Escape &\nMacKay\n(v0.3)", sa["electricity"]["methods"]["OnlineMNMK (Frozen)"]["ll"], C_HYB),
    ]
    x = np.arange(len(steps))
    vals = [v for _, v, _ in steps]
    cols = [c for _, _, c in steps]
    bars = ax2.bar(x, vals, width=0.58, color=cols, alpha=0.92, zorder=3)
    for bar, v, (_, _, c) in zip(bars, vals, steps):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.007, f"{v:.4f}",
                 ha="center", va="bottom", color=C_HYB if c == C_HYB else FG,
                 fontsize=8.3, fontweight="bold")
    ax2.annotate("v0.3.0 leap:\n-0.044 LL on insects_gradual\n-0.043 LL on covertype\n-0.031 LL on elec D=2500",
                 xy=(5, vals[-1] + 0.01), xytext=(3.1, 0.595),
                 arrowprops=dict(arrowstyle="->", color=C_HYB, lw=1.5),
                 color=C_HYB, fontsize=7.8, fontweight="bold", ha="center")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _, _ in steps], color=FG, fontsize=7.9)
    ax2.set_ylabel("Binary LogLoss on electricity (Lower is Better)", color=FG, fontsize=9.2)
    ax2.set_ylim(0.40, 0.69)
    ax2.set_title("Suite D: Socratic Component Progression (v0.1 → v0.3)", color=FG, fontsize=11, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_model_agnostic_ablation.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    reg_data = json.loads(REG_PATH.read_text(encoding="utf-8"))
    for p in (
        plot_suite_a(data),
        plot_regression_7datasets(reg_data),
        plot_delayed_feedback_dual(data),
        plot_model_agnostic_and_ablation(data),
    ):
        print("Wrote:", p)


if __name__ == "__main__":
    main()
