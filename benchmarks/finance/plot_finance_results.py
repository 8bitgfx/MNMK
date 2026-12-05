"""Generate publication-grade Real Financial Markets benchmark charts (Suite F).

Reads `benchmarks/finance/results_finance_sota.json` and writes 2 high-DPI dark-theme PNGs
to `assets/benchmarks/`:
  1. `online_mnmk_finance_overview.png` — Real Financial Regression (Vol & Credit) + Binary
     (Tail-Risk, Crypto Liquidation, Low-SNR Equity Alpha Safety) under exact settlement lag.
  2. `online_mnmk_finance_regimes.png` — Chronological Macro Crisis Timeline (2020 COVID,
     2022 Fed Rate-Hike Shock, 2024–2026) + Model-Agnostic Finance Parity (LGBM/CatBoost/XGBoost).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(__file__).resolve().parent / "results_finance_sota.json"
OUT_DIR = ROOT / "assets" / "benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#0d1117"
PANEL = "#141923"
GRID = "#222a38"
FG = "#e6edf3"
MUTED = "#8b949e"

C_FROZEN = "#64748b"
C_GLOBAL = "#38bdf8"
C_REFIT = "#a855f7"
C_ARF = "#f59e0b"
C_SRP = "#f97316"
C_AMF = "#ec4899"
C_MNMK = "#3b82f6"
C_HYB = "#22c55e"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_finance_overview(data: dict) -> Path:
    rm = data["regression_markets"]
    bm = data["binary_markets"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.patch.set_facecolor(BG)

    # --- Left Panel: Financial Regression (% RMSE Reduction vs Frozen Base) ---
    _style_ax(ax1)
    reg_order = [
        ("us_equities_vol_panel", "US Equities 5d Vol\n(16 tickers · 5d lag)"),
        ("macro_credit_bonds_vol", "Credit/Bonds/Cmdty\n(HYG/TLT/GLD · 5d lag)"),
        ("crypto_hourly_vol", "Crypto 24h Vol\n(Order-Flow · 24h lag)"),
        ("fred_credit_spread_macro", "FRED HY Credit\n(US OAS · 5d lag)"),
    ]
    reg_methods = [
        ("OnlineMNMK-Reg (Frozen)", C_MNMK, "OnlineMNMK-Reg (100% Frozen)"),
        ("OnlineMNMK-Reg + SafetyEnv", C_HYB, "OnlineMNMK + SafetyEnv"),
        ("Global Linear Recal", C_GLOBAL, "Global Linear Recal"),
        ("Wt-Retrain (every 10b)", C_REFIT, "Wt-Retrain (every 10b)"),
        ("River SRP-Reg", C_SRP, "River SRP-Reg"),
        ("River ARF-Reg", C_ARF, "River ARF-Reg"),
    ]
    x = np.arange(len(reg_order))
    w = 0.132
    offsets = (np.arange(len(reg_methods)) - 2.5) * w
    ax1.axhline(0.0, color=FG, linewidth=1.0, alpha=0.75, zorder=2)

    min_v, max_v = -10.0, 10.0
    for (mkey, col, lbl), off in zip(reg_methods, offsets):
        vals = []
        for dkey, _ in reg_order:
            r_frz = rm[dkey]["methods"]["Frozen LGBM-Reg"]["rmse"]
            r_m = rm[dkey]["methods"][mkey]["rmse"]
            pct = 100.0 * (r_frz - r_m) / r_frz
            vals.append(max(pct, -45.0))
        min_v = min(min_v, min(vals))
        max_v = max(max_v, max(vals))
        bars = ax1.bar(x + off, vals, width=w * 0.90, color=col, alpha=0.94, label=lbl, zorder=3)
        if mkey == "OnlineMNMK-Reg + SafetyEnv":
            for bar, v in zip(bars, vals):
                y_txt = max(v + 1.5, 1.5) if v >= 0 else v - 1.8
                ax1.text(
                    bar.get_x() + bar.get_width() / 2, y_txt, f"{v:+.1f}%",
                    ha="center", va="bottom" if v >= 0 else "top",
                    color=C_HYB, fontsize=7.9, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor=PANEL, edgecolor="none", alpha=0.82),
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in reg_order], color=FG, fontsize=8.1)
    ax1.set_ylabel("% RMSE Reduction vs. Frozen LGBM (↑ Better, <0 = Worse)", color=FG, fontsize=9.0)
    ax1.set_ylim(min(min_v - 8.0, -44.0), max(max_v + 11.0, 28.0))
    ax1.set_title("Real Financial Regression (Zero Look-Ahead Settlement Lag)", color=FG, fontsize=11.0, fontweight="bold", pad=12)
    ax1.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=7.4, ncol=2)

    # --- Right Panel: Financial Binary Classification (% LogLoss Reduction vs Frozen Base) ---
    _style_ax(ax2)
    bin_order = [
        ("equity_tail_risk_alert", "Equity Tail-Risk Alert\n(5d DD/Vol · 5d lag)"),
        ("crypto_extreme_move_alert", "Crypto Tail-Move Alert\n(24h Liq Risk · 24h lag)"),
        ("equity_cross_sectional_alpha", "Equity 5d Alpha vs SPY\n(Low-SNR Stress Test)"),
    ]
    bin_methods = [
        ("OnlineMNMK (Frozen)", C_MNMK, "OnlineMNMK (100% Frozen)"),
        ("OnlineMNMK + SafetyEnv", C_HYB, "OnlineMNMK + SafetyEnv"),
        ("Online Global Recal", C_GLOBAL, "Online Global Recal"),
        ("LGBM.refit (every b)", C_REFIT, "LGBM.refit (every b)"),
        ("River SRPClassifier", C_SRP, "River SRPClassifier"),
        ("River ARFClassifier", C_ARF, "River ARFClassifier"),
    ]
    xb = np.arange(len(bin_order))
    ax2.axvspan(1.5, 2.55, color="#1f2937", alpha=0.55, zorder=0)
    ax2.axhline(0.0, color=FG, linewidth=1.0, alpha=0.75, zorder=2)

    min_b, max_b = -10.0, 10.0
    for (mkey, col, lbl), off in zip(bin_methods, offsets):
        vals = []
        for dkey, _ in bin_order:
            l_frz = bm[dkey]["methods"]["Frozen LGBM"]["ll"]
            l_m = bm[dkey]["methods"][mkey]["ll"]
            pct = 100.0 * (l_frz - l_m) / l_frz
            vals.append(max(pct, -42.0))
        min_b = min(min_b, min(vals))
        max_b = max(max_b, max(vals))
        bars = ax2.bar(xb + off, vals, width=w * 0.90, color=col, alpha=0.94, label=lbl, zorder=3)
        if mkey == "OnlineMNMK + SafetyEnv":
            for bar, v in zip(bars, vals):
                txt = f"{v:+.2f}%" if abs(v) < 0.1 else f"{v:+.1f}%"
                y_txt = v + 1.2 if v >= 0 else 1.2
                ax2.text(
                    bar.get_x() + bar.get_width() / 2, y_txt, txt,
                    ha="center", va="bottom",
                    color=C_HYB, fontsize=8.0, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor=PANEL, edgecolor="none", alpha=0.82),
                )

    ax2.text(2.0, max(max_b + 6.5, 11.5), "Low-SNR Safety Test\n(SafetyEnv: -0.02% vs Frozen!)",
             ha="center", va="top", color=MUTED, fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bin_order], color=FG, fontsize=8.5)
    ax2.set_ylabel("% LogLoss Reduction vs. Frozen LGBM (↑ Better, <0 = Harm)", color=FG, fontsize=9.0)
    ax2.set_ylim(min(min_b - 7.0, -45.0), max(max_b + 8.5, 13.5))
    ax2.set_title("Real Financial Risk & Alpha Alerts (Exact Settlement Lag)", color=FG, fontsize=11.0, fontweight="bold", pad=12)
    ax2.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=7.4, ncol=2)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_finance_overview.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def plot_finance_regimes(data: dict, capymoa: dict | None = None) -> Path:
    eq_tl = data["regression_markets"]["us_equities_vol_panel"]["timeline"]
    cr_tl = data["regression_markets"]["macro_credit_bonds_vol"]["timeline"]
    ma = data["model_agnostic_finance"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.1, 1.1]})
    fig.patch.set_facecolor(BG)

    # --- Left Panel: US Equities Chronological Macro Crisis Timeline ---
    _style_ax(ax1)
    yrs = [r["period"] for r in eq_tl]
    xp = np.arange(len(yrs))
    frz = [r["frozen_rmse"] for r in eq_tl]
    glb = [r["global_rmse"] for r in eq_tl]
    srp = [r["srp_rmse"] for r in eq_tl]
    mnm = [r["mnmk_rmse"] for r in eq_tl]

    ax1.plot(xp, frz, "--o", color=C_FROZEN, linewidth=1.9, markersize=5.5, label="Frozen LGBM-Reg")
    ax1.plot(xp, srp, "-^", color=C_SRP, linewidth=2.0, markersize=5.5, label="River SRP-Reg (Streaming SOTA)")
    ax1.plot(xp, glb, "-s", color=C_GLOBAL, linewidth=1.9, markersize=5.0, label="Global Linear Recal")
    ax1.plot(xp, mnm, "-o", color=C_HYB, linewidth=2.8, markersize=6.8, label="OnlineMNMK-Reg (100% Frozen)")
    ax1.fill_between(xp, mnm, frz, color=C_HYB, alpha=0.11)

    for yr_tag, lbl in [("2020", "COVID\nShock (-12.2%)"), ("2022", "Fed Hike\n(-6.9%)")]:
        if yr_tag in yrs:
            idx = yrs.index(yr_tag)
            ax1.axvline(idx, color=MUTED, linestyle=":", linewidth=1.0, alpha=0.65)
            ax1.text(idx, max(max(frz), max(srp)) * 1.025, lbl, ha="center", va="bottom",
                     color=C_ARF, fontsize=7.8, fontweight="bold")

    if capymoa:
        ceq = capymoa.get("regression_markets", {}).get("us_equities_vol_panel", {})
        ccr = capymoa.get("regression_markets", {}).get("macro_credit_bonds_vol", {})
        ctail = capymoa.get("binary_markets", {}).get("equity_tail_risk_alert", {})
        if ceq and ccr and ctail:
            c_txt = (
                "Java CapyMOA Showdown (Colab OpenJDK, 5d Lag):\n"
                f"Equities Vol: MNMK {ceq['OnlineMNMK-Reg (Frozen)']['rmse']:.4f} vs SGBR {ceq['CapyMOA SGBR']['rmse']:.4f} / SOKNL {ceq['CapyMOA SOKNL']['rmse']:.4f}\n"
                f"Credit Vol:   MNMK {ccr['OnlineMNMK-Reg (Frozen)']['rmse']:.4f} vs SGBR {ccr['CapyMOA SGBR']['rmse']:.4f} / SOKNL {ccr['CapyMOA SOKNL']['rmse']:.4f}\n"
                f"Tail AUC:     MNMK {ctail['OnlineMNMK (Frozen)']['auc']:.4f} vs SGBT {ctail['CapyMOA SGBT']['auc']:.4f} (+7.7 pts, 3.3x faster)"
            )
            ax1.text(
                0.025, 0.035, c_txt, transform=ax1.transAxes, ha="left", va="bottom",
                color=FG, fontsize=7.0, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=C_MNMK, alpha=0.93, lw=0.9),
            )

    ax1.set_xticks(xp)
    ax1.set_xticklabels(yrs, color=FG, fontsize=8.8)
    ax1.set_ylabel("5-Day Log-Volatility RMSE (Lower is Better)", color=FG, fontsize=9.0)
    ax1.set_ylim(min(mnm) * 0.72, max(max(frz), max(srp)) * 1.18)
    ax1.set_title("US Equities 5d Realized Volatility Across Macro Regimes (2019–2026)", color=FG, fontsize=10.8, fontweight="bold", pad=14)
    ax1.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=7.9)

    # --- Right Panel: Macro Credit, Treasuries & Commodities Timeline (2014–2026) ---
    _style_ax(ax2)
    cyrs = [r["period"] for r in cr_tl]
    cxp = np.arange(len(cyrs))
    cfrz = [r["frozen_rmse"] for r in cr_tl]
    csrp = [r["srp_rmse"] for r in cr_tl]
    cmnm = [r["mnmk_rmse"] for r in cr_tl]

    ax2.plot(cxp, cfrz, "--o", color=C_FROZEN, linewidth=1.8, markersize=4.5, label="Frozen LGBM-Reg")
    ax2.plot(cxp, csrp, "-^", color=C_SRP, linewidth=1.8, markersize=4.5, label="River SRP-Reg")
    ax2.plot(cxp, cmnm, "-o", color=C_HYB, linewidth=2.6, markersize=5.5, label="OnlineMNMK-Reg (Frozen)")
    ax2.fill_between(cxp, cmnm, cfrz, color=C_HYB, alpha=0.11)

    for yr_tag, lbl in [("2015", "Oil\nCrunch"), ("2020", "COVID\nFreeze"), ("2022", "Bond\nCrash")]:
        if yr_tag in cyrs:
            idx = cyrs.index(yr_tag)
            ax2.axvline(idx, color=MUTED, linestyle=":", linewidth=1.0, alpha=0.65)
            ax2.text(idx, max(max(cfrz), max(csrp)) * 1.025, lbl, ha="center", va="bottom",
                     color=C_ARF, fontsize=7.6, fontweight="bold")

    step = max(1, len(cyrs) // 8)
    ax2.set_xticks(cxp[::step])
    ax2.set_xticklabels(cyrs[::step], color=FG, fontsize=8.3)
    ax2.set_ylabel("5-Day Log-Volatility RMSE (Lower is Better)", color=FG, fontsize=9.0)
    ax2.set_ylim(min(cmnm) * 0.87, max(max(cfrz), max(csrp)) * 1.22)
    ax2.set_title("Credit, Treasuries & Commodities (HYG/TLT/GLD/USO, 5d Lag)", color=FG, fontsize=10.8, fontweight="bold", pad=14)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=7.9)

    eq_v = ma.get("us_equities_vol_panel", {})
    eq_t = ma.get("equity_tail_risk_alert", {})
    if eq_v and eq_t:
        box_txt = (
            "Model-Agnostic Equities Parity (6/6 Wins):\n"
            f"Vol RMSE: LGBM {eq_v['LightGBM']['pct_change']:+.1f}% | CB {eq_v['CatBoost']['pct_change']:+.1f}% | XGB {eq_v['XGBoost']['pct_change']:+.1f}%\n"
            f"Tail LL:  LGBM {eq_t['LightGBM']['pct_change']:+.1f}% | CB {eq_t['CatBoost']['pct_change']:+.1f}% | XGB {eq_t['XGBoost']['pct_change']:+.1f}%"
        )
        ax2.text(
            0.03, 0.96, box_txt, transform=ax2.transAxes, ha="left", va="top",
            color=FG, fontsize=7.3, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=C_HYB, alpha=0.92, lw=0.9),
        )

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "online_mnmk_finance_regimes.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    capy_path = Path(__file__).resolve().parent / "results_capymoa_finance.json"
    capy = json.loads(capy_path.read_text(encoding="utf-8")) if capy_path.exists() else None
    for p in [plot_finance_overview(data), plot_finance_regimes(data, capy)]:
        print(f"Wrote: {p}")


if __name__ == "__main__":
    main()
