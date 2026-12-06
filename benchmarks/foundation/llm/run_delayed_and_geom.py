"""Local offline runner for Delayed Feedback Stress Test (D=0, 5, 20) + Unified
Geometric Invariants (eff_rank_pr, eff_rank_entropy, R^2(phi -> m0)) on FinBERT & ToxicBERT.
Uses zero network and zero extra disk (reads cached models & civil_comments_5800.json).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_qwen_and_delay import DEVICE, OUT_DIR, run_delayed_feedback_suite


def main() -> None:
    t0 = time.perf_counter()
    res = run_delayed_feedback_suite()
    out = {
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        **res,
    }
    path = OUT_DIR / "results_delayed_and_geom.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved delayed-feedback + geometry results in {out['total_wall_sec']:.1f}s -> {path}")


if __name__ == "__main__":
    main()
