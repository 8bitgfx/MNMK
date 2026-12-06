"""Generate publication-grade 3-panel figure from results_tfm_killtest.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = OUT_DIR / "results_tfm_killtest.json"
FIG_PATH = OUT_DIR / "fig_tfm_killtest.png"


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    ds_map = data["datasets"]
    names = list(ds_map.keys())
    short = [
        n.replace("_stationary", "\n(stat)")
        .replace("equity_tail_risk_alert", "eq_tail\n(5d lag)")
        .replace("us_equities_vol_panel", "us_eq_vol\n(5d lag)")
        .replace("crypto_hourly_vol", "crypto_vol\n(24h lag)")
        .replace("bike_sharing_demand", "bike_share")
        .replace("bank_marketing", "bank_mkt")
        for n in names
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), dpi=160)

    # Panel A: % Error Change vs Frozen TabPFN-v2 (negative = better!)
    ax = axes[0]
    plot_methods = [
        ("TabPFN-v2 + Global-Recal-Only", "Global-Recal", "#94a3b8"),
        ("TabPFN-v2 + U-RMA (Embed/Cos)", "U-RMA (Emb)", "#f59e0b"),
        ("TabPFN-v2 + U-RMA (Raw/Euclid)", "U-RMA (Raw)", "#2563eb"),
        ("TabPFN-v2 + U-RMA (RelWt-Raw/Euc)", "U-RMA (RelWt)", "#0891b2"),
        ("Sliding TabPFN-v2 (W=2000)", "Sliding W=2k", "#ef4444"),
        ("Anchored-SW TabPFN-v2 (1k+1k)", "Anchored 1k+1k", "#a855f7"),
    ]
    x = np.arange(len(names))
    w = 0.13
    for idx, (mkey, lbl, col) in enumerate(plot_methods):
        vals = []
        for nm in names:
            dv = ds_map[nm]
            mk = "logloss" if dv["meta"]["task"] == "binary" else "rmse"
            base = dv["methods"]["Frozen TabPFN-v2"]["stream"][mk]
            val = dv["methods"][mkey]["stream"][mk]
            vals.append(100.0 * (val - base) / abs(base))
        ax.bar(x + (idx - 2.5) * w, vals, width=w, label=lbl, color=col, alpha=0.92)
    ax.axhline(0.0, color="#111827", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.5)
    ax.set_ylabel("% Error Change vs Frozen TabPFN-v2 (lower = better)")
    ax.set_title("A. Stream Error Reduction & Stationary Safety (8 Real Datasets)")
    ax.legend(fontsize=7.0, ncol=2, loc="lower right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Mean Speedup vs Mean Error Reduction (Drifting Streams Only)
    ax = axes[1]
    drift_names = [n for n in names if "stationary" not in n]
    pareto_methods = [
        ("Frozen TabPFN-v2", "Frozen TabPFN", "#374151", "o"),
        ("TabPFN-v2 + Global-Recal-Only", "Global-Recal", "#94a3b8", "s"),
        ("TabPFN-v2 + U-RMA (Embed/Cos)", "U-RMA (Emb)", "#f59e0b", "^"),
        ("TabPFN-v2 + U-RMA (Raw/Euclid)", "U-RMA (Raw)", "#2563eb", "D"),
        ("TabPFN-v2 + U-RMA (RelWt-Raw/Euc)", "U-RMA (RelWt)", "#0891b2", "P"),
        ("TabPFN-v2 + U-RMA (Hybrid/Cos)", "U-RMA (Hybrid)", "#10b981", "*"),
        ("Sliding TabPFN-v2 (W=500)", "SW (W=500)", "#fca5a5", "v"),
        ("Sliding TabPFN-v2 (W=1000)", "SW (W=1000)", "#f87171", "v"),
        ("Sliding TabPFN-v2 (W=2000)", "SW (W=2000)", "#dc2626", "v"),
        ("Anchored-SW TabPFN-v2 (1k+1k)", "Anchored 1k+1k", "#9333ea", "X"),
    ]
    for mkey, lbl, col, mk_s in pareto_methods:
        lats, deltas = [], []
        for nm in drift_names:
            dv = ds_map[nm]
            mk = "logloss" if dv["meta"]["task"] == "binary" else "rmse"
            base = dv["methods"]["Frozen TabPFN-v2"]["stream"][mk]
            val = dv["methods"][mkey]["stream"][mk]
            deltas.append(100.0 * (val - base) / abs(base))
            lats.append(dv["methods"][mkey]["latency"]["e2e_ms_per_batch"])
        mx, my = float(np.mean(lats)), float(np.mean(deltas))
        ax.scatter(mx, my, s=110, color=col, marker=mk_s, label=lbl, zorder=4, edgecolors="black", linewidths=0.5)
        ox, oy = (6, -10) if lbl == "U-RMA (RelWt)" else (6, 4)
        ax.annotate(lbl, (mx, my), textcoords="offset points", xytext=(ox, oy), fontsize=7.2)
    ax.axhline(0.0, color="#6b7280", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean End-to-End Latency (ms / batch, RTX 3090)")
    ax.set_ylabel("Mean % Error Change on 6 Drifting Streams (lower = better)")
    ax.set_title("B. Accuracy vs Latency Pareto Frontier (Drifting Streams)")
    ax.grid(alpha=0.25)

    # Panel C: Decision-Axis Collapse Law — R^2(emb -> m0) vs % Advantage of Embed/Cos over Raw/Euclid
    ax = axes[2]
    for nm in names:
        dv = ds_map[nm]
        task = dv["meta"]["task"]
        mk = "logloss" if task == "binary" else "rmse"
        r2 = dv["representation_geometry"]["emb_single0_192"]["r2_explained_by_m0"]
        err_emb = dv["methods"]["TabPFN-v2 + U-RMA (Embed/Cos)"]["stream"][mk]
        err_raw = dv["methods"]["TabPFN-v2 + U-RMA (Raw/Euclid)"]["stream"][mk]
        # Positive = Raw/Euclid beats Embed/Cos; Negative = Embed/Cos beats Raw/Euclid
        pct_emb_vs_raw = 100.0 * (err_emb - err_raw) / abs(err_raw)
        col = "#dc2626" if task == "binary" else "#2563eb"
        mkr = "^" if task == "binary" else "o"
        ax.scatter(r2, pct_emb_vs_raw, color=col, s=95, marker=mkr, edgecolors="black", linewidths=0.6, zorder=4)
        tag = nm.replace("_stationary", "(s)").replace("_alert", "").replace("_panel", "").replace("_demand", "")
        ax.annotate(tag, (r2, pct_emb_vs_raw), textcoords="offset points", xytext=(5, 4), fontsize=7.2, color=col)
    ax.scatter([], [], color="#dc2626", marker="^", s=80, label="Binary TabPFNClassifier (Collapsed)")
    ax.scatter([], [], color="#2563eb", marker="o", s=80, label="Regression TabPFNRegressor (Riemann)")
    ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1.0)
    ax.axvline(0.50, color="#6b7280", linestyle=":", linewidth=1.0)
    ax.text(0.52, 2.2, "Collapsed regime:\nRaw/Euclid wins", fontsize=7.5, color="#991b1b")
    ax.text(0.14, -7.2, "Uncollapsed regime:\nEmbed/Cos wins", fontsize=7.5, color="#1e40af")
    ax.set_xlabel("TabPFN-v2 Embedding Decision-Axis Collapse: R²(emb → m0)")
    ax.set_ylabel("% Error(Embed/Cos) − Error(Raw/Euclid)  [>0: Raw wins, <0: Embed wins]")
    ax.set_title("C. Decision-Axis Collapse Law (8/8 Datasets)")
    ax.set_xlim(0.10, 0.90)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_PATH, bbox_inches="tight")
    print(f"Saved figure to {FIG_PATH}")


if __name__ == "__main__":
    main()
