"""Additional Streaming SOTA Baselines: River SRPClassifier & AMFClassifier vs. RMA v0.3.0.

Evaluates Streaming Random Patches (`SRPClassifier`) and Aggregated Mondrian Forest
(`AMFClassifier`) on 5 flagship binary streams (4 drifting + 1 stationary control)
using identical prequential splits and warm-starting as Suite A.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from river.ensemble import SRPClassifier
from river.forest import AMFClassifier
from sklearn.metrics import roc_auc_score

import run_streaming_benchmark as bench
from residual_memory_adapter import binary_logloss

OUT_PATH = Path(__file__).resolve().parent / "results_sota_extras.json"


def main():
    base_res = json.loads((Path(__file__).resolve().parent / "results_streaming_sota.json").read_text(encoding="utf-8"))
    sa = base_res["suite_a_main_streams"]
    out: dict[str, Any] = {}

    for name in ["electricity", "bank_marketing", "insects_gradual", "covertype", "house_16H_stationary"]:
        X, y, cats, meta = bench.load_binary_stream(name)
        n = len(y)
        n_init = int(n * 0.20)
        fnames = [f"f{j}" for j in range(X.shape[1])]

        srp = SRPClassifier(n_models=10, seed=42)
        amf = AMFClassifier(n_estimators=10, seed=42)
        ws_start = max(0, n_init - 5000)
        for i in range(ws_start, n_init):
            xd = dict(zip(fnames, X[i].tolist()))
            yi = int(y[i])
            srp.learn_one(xd, yi)
            amf.learn_one(xd, yi)

        res_ds: dict[str, Any] = {
            "Frozen LGBM": sa[name]["methods"]["Frozen LGBM"],
            "River ARF (SOTA stream)": sa[name]["methods"]["River ARF (SOTA stream)"],
            "RMA (Frozen)": sa[name]["methods"]["RMA (Frozen)"],
        }
        ye = y[n_init:]
        batch_size = 250
        for mname, model in [("River SRPClassifier", srp), ("River AMFClassifier", amf)]:
            t0 = time.perf_counter()
            preds_chunks = []
            for s in range(n_init, n, batch_size):
                e = min(s + batch_size, n)
                X_list = X[s:e].tolist()
                yb = y[s:e]
                pb = np.empty(len(yb), dtype=np.float64)
                for idx, row in enumerate(X_list):
                    pr = model.predict_proba_one(dict(zip(fnames, row)))
                    pb[idx] = pr.get(1, 0.5)
                preds_chunks.append(pb)
                for row, yi in zip(X_list, yb):
                    model.learn_one(dict(zip(fnames, row)), int(yi))
            dt = time.perf_counter() - t0
            preds = np.clip(np.concatenate(preds_chunks), 1e-6, 1.0 - 1e-6)
            res_ds[mname] = {
                "ll": round(float(binary_logloss(ye, preds)), 5),
                "auc": round(float(roc_auc_score(ye, preds)), 5),
                "ms_per_row": round(1000.0 * dt / len(ye), 4),
            }
        out[name] = res_ds
        print(
            f"{name:22s} | ARF={res_ds['River ARF (SOTA stream)']['ll']:.4f} | "
            f"SRP={res_ds['River SRPClassifier']['ll']:.4f} ({res_ds['River SRPClassifier']['ms_per_row']:.2f}ms) | "
            f"AMF={res_ds['River AMFClassifier']['ll']:.4f} ({res_ds['River AMFClassifier']['ms_per_row']:.2f}ms) | "
            f"ResidualMemoryAdapter={res_ds['RMA (Frozen)']['ll']:.4f}"
        )
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Saved extra streaming SOTA comparison to {OUT_PATH}")


if __name__ == "__main__":
    main()
