"""Component ablation & latency breakdown for U-RMA on cached VLM benchmarks (Office-Home + CIFAR-100).

Tests:
  1. Full U-RMA (UNIVERSAL_DEFAULT_EXPERTS, n_irls=5)
  2. U-RMA (n_irls=1 — single-step Newton ablation)
  3. U-RMA (no_global — only frozen + raw local + escape; ablates hierarchical global recal)
  4. U-RMA (no_escape — removes unanchored escape-hatch experts)
  5. U-RMA (fast_1glob — single shared global_hl=500 instead of 4 global_hls; latency vs accuracy test!)
  6. Exact predict_ms vs update_ms breakdown per batch (bs=64).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from residual_memory_adapter import (
    UNIVERSAL_DEFAULT_EXPERTS,
    RepresentationAdapter,
    UniversalExpertSpec,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baselines import acc_from_probs, ece_from_probs, nll_from_probs  # noqa: E402

CACHE_DIR = ROOT / "cache"


def make_expert_variants() -> dict[str, tuple[tuple[UniversalExpertSpec, ...], int]]:
    no_global = tuple(
        e for e in UNIVERSAL_DEFAULT_EXPERTS if e.kind in ("frozen", "escape") or (e.kind == "local" and e.global_hl == 0.0)
    )
    no_escape = tuple(e for e in UNIVERSAL_DEFAULT_EXPERTS if e.kind != "escape")
    fast_1glob = (
        UniversalExpertSpec("frozen_base", "frozen", global_hl=0.0),
        UniversalExpertSpec("global_med", "global", global_hl=500.0),
        UniversalExpertSpec("local_raw_sharp_fast", "local", global_hl=0.0, local_hl=200.0, kappa=25.0, lam=0.8),
        UniversalExpertSpec("local_hier_sharp_fast", "local", global_hl=500.0, local_hl=150.0, kappa=25.0, lam=0.8),
        UniversalExpertSpec("local_hier_mid_med", "local", global_hl=500.0, local_hl=500.0, kappa=15.0, lam=1.2),
        UniversalExpertSpec("escape_fast", "escape", global_hl=0.0, local_hl=250.0, kappa=20.0, lam=1.0),
    )
    global_only = tuple(e for e in UNIVERSAL_DEFAULT_EXPERTS if e.kind in ("frozen", "global"))
    return {
        "URMA_full_default": (UNIVERSAL_DEFAULT_EXPERTS, 5),
        "URMA_global_only": (global_only, 5),
        "URMA_irls1": (UNIVERSAL_DEFAULT_EXPERTS, 1),
        "URMA_no_global": (no_global, 5),
        "URMA_no_escape": (no_escape, 5),
        "URMA_fast_1glob": (fast_1glob, 5),
    }


def eval_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "acc": acc_from_probs(probs, y),
        "nll": nll_from_probs(probs, y),
        "ece": ece_from_probs(probs, y),
    }


def run_officehome_ablations() -> dict[str, Any]:
    meta_file = CACHE_DIR / "officehome_killtest_v1_meta.npz"
    if not meta_file.exists():
        raise FileNotFoundError(meta_file)
    d = np.load(meta_file, allow_pickle=True)
    phi, m0, y = d["phi"], d["m0"], d["y"]
    n_classes = int(m0.shape[1])
    bs = 64

    def sl(name: str) -> slice:
        a, b = d[f"slice_{name}"]
        return slice(int(a), int(b))

    phases = [
        ("P1_RealWorld_Stat", sl("p1_rw_stream")),
        ("P2a_Clipart", sl("p2a_cl_stream")),
        ("P2b_Art", sl("p2b_art_stream")),
        ("P2c_Product", sl("p2c_prod_stream")),
    ]
    s_test_rw = sl("test_rw")
    s_test_cl = sl("test_cl")

    out: dict[str, Any] = {}
    for vname, (experts, n_irls) in make_expert_variants().items():
        ad = RepresentationAdapter(
            task="multiclass",
            n_classes=n_classes,
            metric="cosine",
            window_size=5000,
            n_irls=n_irls,
            experts=experts,
        )
        t_pred, t_upd, nb = 0.0, 0.0, 0
        res: dict[str, Any] = {"phases": {}, "retention": {}}
        for pn, sp in phases:
            p_all, y_all = [], []
            idx_arr = np.arange(sp.start, sp.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                t0 = time.perf_counter()
                pr, diag = ad.predict_with_diagnostics(phi[b], m0[b])
                t1 = time.perf_counter()
                ad.update(phi[b], m0[b], y[b], expert_preds=diag.get("expert_preds"))
                t2 = time.perf_counter()
                t_pred += t1 - t0
                t_upd += t2 - t1
                nb += 1
                p_all.append(pr)
                y_all.append(y[b])
            res["phases"][pn] = eval_metrics(np.concatenate(p_all), np.concatenate(y_all))
        res["retention"]["rw_after_all"] = eval_metrics(ad.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw])
        res["retention"]["cl_after_all"] = eval_metrics(ad.predict_proba(phi[s_test_cl], m0[s_test_cl]), y[s_test_cl])
        res["predict_ms_per_batch"] = (t_pred / nb) * 1000.0
        res["update_ms_per_batch"] = (t_upd / nb) * 1000.0
        res["total_adapter_ms_per_batch"] = res["predict_ms_per_batch"] + res["update_ms_per_batch"]
        res["final_weights"] = ad.report_weights()
        out[vname] = res
        print(
            f"[OH {vname:18s}] P1={res['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
            f"Cl={res['phases']['P2a_Clipart']['acc']*100:.2f}% ({res['phases']['P2a_Clipart']['nll']:.3f}) | "
            f"Art={res['phases']['P2b_Art']['acc']*100:.2f}% | "
            f"Prod={res['phases']['P2c_Product']['acc']*100:.2f}% | "
            f"RW_ret={res['retention']['rw_after_all']['acc']*100:.2f}% | "
            f"pred={res['predict_ms_per_batch']:.1f}ms upd={res['update_ms_per_batch']:.1f}ms",
            flush=True,
        )
    return out


def run_cifar100_loc_ablations() -> dict[str, Any]:
    meta_file = CACHE_DIR / "cifar100_killtest_v1_meta.npz"
    if not meta_file.exists():
        return {}
    d = np.load(meta_file, allow_pickle=True)
    phi, m0, y, y_orig = d["phi"], d["m0"], d["y"], d["y_orig"]
    remap, shifted_mask = d["remap"], d["shifted_mask"]
    n_classes = int(m0.shape[1])
    bs = 64

    def sl(name: str) -> slice:
        a, b = d[f"slice_{name}"]
        return slice(int(a), int(b))

    s_p1 = sl("p1_clean")
    s_loc = sl("p2d_locshift")
    s_test_clean = sl("test_clean")
    loc_is_shifted = shifted_mask[y_orig[s_loc]]
    loc_is_intact = ~loc_is_shifted
    y_te_clean = y[s_test_clean]
    y_te_remapped = remap[y_te_clean]
    te_is_shifted = shifted_mask[y_te_clean]
    te_is_intact = ~te_is_shifted

    out: dict[str, Any] = {}
    for vname, (experts, n_irls) in make_expert_variants().items():
        ad = RepresentationAdapter(
            task="multiclass",
            n_classes=n_classes,
            metric="cosine",
            window_size=5000,
            n_irls=n_irls,
            experts=experts,
        )
        t_pred, t_upd, nb = 0.0, 0.0, 0
        for sp_cur, store in [(s_p1, False), (s_loc, True)]:
            p_all = []
            idx_arr = np.arange(sp_cur.start, sp_cur.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                t0 = time.perf_counter()
                pr, diag = ad.predict_with_diagnostics(phi[b], m0[b])
                t1 = time.perf_counter()
                ad.update(phi[b], m0[b], y[b], expert_preds=diag.get("expert_preds"))
                t2 = time.perf_counter()
                if store:
                    t_pred += t1 - t0
                    t_upd += t2 - t1
                    nb += 1
                    p_all.append(pr)
        p_stream = np.concatenate(p_all)
        p_te = ad.predict_proba(phi[s_test_clean], m0[s_test_clean])
        res = {
            "stream_all": eval_metrics(p_stream, y[s_loc]),
            "stream_shifted20": eval_metrics(p_stream[loc_is_shifted], y[s_loc][loc_is_shifted]),
            "stream_intact80": eval_metrics(p_stream[loc_is_intact], y[s_loc][loc_is_intact]),
            "test_shifted20_new": eval_metrics(p_te[te_is_shifted], y_te_remapped[te_is_shifted]),
            "test_intact80_clean": eval_metrics(p_te[te_is_intact], y_te_clean[te_is_intact]),
            "predict_ms_per_batch": (t_pred / nb) * 1000.0,
            "update_ms_per_batch": (t_upd / nb) * 1000.0,
            "final_weights": ad.report_weights(),
        }
        out[vname] = res
        print(
            f"[C100-Loc {vname:18s}] All={res['stream_all']['acc']*100:.2f}% | "
            f"Shift20={res['stream_shifted20']['acc']*100:.2f}% (Te={res['test_shifted20_new']['acc']*100:.2f}%) | "
            f"Intact80={res['stream_intact80']['acc']*100:.2f}% (Te={res['test_intact80_clean']['acc']*100:.2f}%) | "
            f"pred={res['predict_ms_per_batch']:.1f}ms upd={res['update_ms_per_batch']:.1f}ms",
            flush=True,
        )
    return out


def main():
    res = {
        "officehome_ablations": run_officehome_ablations(),
        "cifar100_localized_ablations": run_cifar100_loc_ablations(),
    }
    out_path = ROOT / "results_ablations.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved ablations -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
