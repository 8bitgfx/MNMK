"""Audit of Tail vs Delayed/Interleaved Unlearning in RepresentationAdapter (Office-Home).

Compares:
  1. Clean Oracle (1024 clean -> 512 clean, NEVER saw poison)
  2. Tail Poison + Evict (1024 clean -> 200 poison -> evict(poison_ids)) vs Clean Oracle (1024)
  3. Delayed/Interleaved Poison + Evict (1024 clean -> 200 poison -> 512 clean -> evict(poison_ids))
     vs Clean Oracle (1024 + 512 clean)!
  Also isolates exact expert-prediction discrepancy vs meta-weight second-order trace on post-poison rows.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from residual_memory_adapter import RepresentationAdapter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from baselines import acc_from_probs, nll_from_probs  # noqa: E402


def main():
    d = np.load(ROOT / "cache" / "officehome_killtest_v1_meta.npz", allow_pickle=True)
    phi, m0, y = d["phi"], d["m0"], d["y"]
    n_classes = int(m0.shape[1])

    def sl(name: str) -> slice:
        a, b = d[f"slice_{name}"]
        return slice(int(a), int(b))

    cl_stream = sl("p2a_cl_stream")
    poison_sl = sl("poison_cl_pool")
    test_cl = sl("test_cl")

    pre_idx = np.arange(cl_stream.start, cl_stream.start + 1024)
    post_idx = np.arange(cl_stream.start + 1024, cl_stream.start + 1536)  # 512 clean rows AFTER poison
    p_idx = np.arange(poison_sl.start, poison_sl.stop)  # 200 poisoned rows
    y_poison = (y[p_idx] + 1) % n_classes
    bs = 64

    # --- Case 1: Tail Eviction (1024 clean -> 200 poison -> evict) ---
    ad_oracle_pre = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    ad_tail = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)

    t_cur = 0.0
    for i in range(0, len(pre_idx), bs):
        b = pre_idx[i : i + bs]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, d1 = ad_oracle_pre.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_oracle_pre.update(phi[b], m0[b], y[b], t=ts, expert_preds=d1.get("expert_preds"))
        _, d2 = ad_tail.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_tail.update(phi[b], m0[b], y[b], t=ts, expert_preds=d2.get("expert_preds"))

    t_poison_start = t_cur
    pids_tail = []
    for i in range(0, len(p_idx), 50):
        b = p_idx[i : i + 50]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, dp = ad_tail.predict_with_diagnostics(phi[b], m0[b], t=ts)
        pids_tail.append(ad_tail.update(phi[b], m0[b], y_poison[i : i + 50], t=ts, expert_preds=dp.get("expert_preds")))
    pids_tail = np.concatenate(pids_tail)

    t_eval_tail = t_cur + np.arange(test_cl.stop - test_cl.start, dtype=np.float64)
    p_tail_oracle = ad_oracle_pre.predict_proba(phi[test_cl], m0[test_cl], t=t_eval_tail)
    p_tail_poisoned = ad_tail.predict_proba(phi[test_cl], m0[test_cl], t=t_eval_tail)
    t0 = time.perf_counter()
    ad_tail.evict(pids_tail, replay_meta=True)
    tail_evict_ms = (time.perf_counter() - t0) * 1000.0
    p_tail_evicted = ad_tail.predict_proba(phi[test_cl], m0[test_cl], t=t_eval_tail)

    # --- Case 2: Delayed/Interleaved Eviction (1024 clean -> 200 poison -> 512 clean -> evict) ---
    ad_oracle_full = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    ad_delayed = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)

    t_cur = 0.0
    for i in range(0, len(pre_idx), bs):
        b = pre_idx[i : i + bs]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, d1 = ad_oracle_full.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_oracle_full.update(phi[b], m0[b], y[b], t=ts, expert_preds=d1.get("expert_preds"))
        _, d2 = ad_delayed.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_delayed.update(phi[b], m0[b], y[b], t=ts, expert_preds=d2.get("expert_preds"))

    # Poison hits ONLY ad_delayed (oracle skips poison timestamps identically so surviving rows have identical timestamps!)
    pids_del = []
    for i in range(0, len(p_idx), 50):
        b = p_idx[i : i + 50]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, dp = ad_delayed.predict_with_diagnostics(phi[b], m0[b], t=ts)
        pids_del.append(ad_delayed.update(phi[b], m0[b], y_poison[i : i + 50], t=ts, expert_preds=dp.get("expert_preds")))
    pids_del = np.concatenate(pids_del)

    # Now 512 clean rows arrive on BOTH adapters at the exact same timestamps!
    for i in range(0, len(post_idx), bs):
        b = post_idx[i : i + bs]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, d1 = ad_oracle_full.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_oracle_full.update(phi[b], m0[b], y[b], t=ts, expert_preds=d1.get("expert_preds"))
        _, d2 = ad_delayed.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_delayed.update(phi[b], m0[b], y[b], t=ts, expert_preds=d2.get("expert_preds"))

    t_eval_del = t_cur + np.arange(test_cl.stop - test_cl.start, dtype=np.float64)
    p_del_oracle, diag_oracle = ad_oracle_full.predict_with_diagnostics(phi[test_cl], m0[test_cl], t=t_eval_del)
    p_del_before_evict = ad_delayed.predict_proba(phi[test_cl], m0[test_cl], t=t_eval_del)

    t0 = time.perf_counter()
    ad_delayed.evict(pids_del, replay_meta=True)
    del_evict_ms = (time.perf_counter() - t0) * 1000.0
    p_del_evicted, diag_evicted = ad_delayed.predict_with_diagnostics(phi[test_cl], m0[test_cl], t=t_eval_del)

    # Check per-expert prediction max diff (memory + global recal exactness!) vs combined prediction diff (meta-weight trace!)
    expert_max_diff = float(np.max(np.abs(diag_evicted["expert_preds"] - diag_oracle["expert_preds"])))
    meta_w_l1 = float(np.sum(np.abs(ad_delayed.expert_weights_ - ad_oracle_full.expert_weights_)))
    combined_max_diff = float(np.max(np.abs(p_del_evicted - p_del_oracle)))

    res = {
        "tail_eviction": {
            "oracle_acc": acc_from_probs(p_tail_oracle, y[test_cl]),
            "oracle_nll": nll_from_probs(p_tail_oracle, y[test_cl]),
            "poisoned_acc": acc_from_probs(p_tail_poisoned, y[test_cl]),
            "poisoned_nll": nll_from_probs(p_tail_poisoned, y[test_cl]),
            "evicted_acc": acc_from_probs(p_tail_evicted, y[test_cl]),
            "evicted_nll": nll_from_probs(p_tail_evicted, y[test_cl]),
            "max_abs_diff": float(np.max(np.abs(p_tail_evicted - p_tail_oracle))),
            "evict_ms": tail_evict_ms,
        },
        "delayed_interleaved_eviction": {
            "post_poison_clean_rows": len(post_idx),
            "oracle_acc": acc_from_probs(p_del_oracle, y[test_cl]),
            "oracle_nll": nll_from_probs(p_del_oracle, y[test_cl]),
            "before_evict_acc": acc_from_probs(p_del_before_evict, y[test_cl]),
            "before_evict_nll": nll_from_probs(p_del_before_evict, y[test_cl]),
            "evicted_acc": acc_from_probs(p_del_evicted, y[test_cl]),
            "evicted_nll": nll_from_probs(p_del_evicted, y[test_cl]),
            "per_expert_preds_max_abs_diff": expert_max_diff,
            "meta_weights_l1_diff": meta_w_l1,
            "combined_pred_max_abs_diff": combined_max_diff,
            "evict_ms": del_evict_ms,
            "oracle_weights": ad_oracle_full.report_weights(),
            "evicted_weights": ad_delayed.report_weights(),
        },
    }
    (ROOT / "delayed_unlearning_audit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
