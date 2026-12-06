"""Reviewer's check of the PR #23 fix: RepresentationAdapter.evict(exact_interleaved=True).

Reference for "exact": a second adapter fed the identical stream minus the poisoned batch.
Each scenario runs the usual prequential loop (predict, then update with the cached expert
predictions), poisons one batch by cyclically shifting its labels, keeps streaming clean
batches, then evicts the poisoned batch and compares against the reference on held-out rows.

Scenarios (fixed before running, all reported):
  A  multiclass C=4,  default experts, W=5000, poison at batch 20 of 30   (within capacity)
  B  multiclass C=4,  3-scale experts, W=5000, poison at batch 20 of 30   (within capacity)
  C  binary,          default experts, W=5000, poison at batch 20 of 30   (within capacity)
  D  multiclass C=4,  default experts, W=1000, poison at batch 30 of 40   (window has wrapped)
  E  multiclass C=65, D=512, default experts, W=5000, poison at batch 1 of 76
     (the author's stated worst case for replay cost; Office-Home-sized head)
"""
import sys
import time

import numpy as np

from residual_memory_adapter import RepresentationAdapter

B = 64


def stream(seed, n, C, D):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(C, D)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    y = rng.integers(0, C, size=n)
    phi = centers[y] + (0.9 / np.sqrt(D)) * rng.normal(size=(n, D)).astype(np.float32) * np.sqrt(D) * 0.25
    phi /= np.linalg.norm(phi, axis=1, keepdims=True)
    # imperfect frozen head: noisy class centres
    head = centers + 0.6 * rng.normal(size=centers.shape).astype(np.float32) / np.sqrt(D) * 4
    m0 = (phi @ head.T).astype(np.float64) * 5.0
    return phi, m0, y


def step(ad, phi, m0, y, lo, hi, labels=None):
    t = np.arange(lo, hi, dtype=float)
    _, diag = ad.predict_with_diagnostics(phi[lo:hi], m0[lo:hi], t=t)
    return ad.update(phi[lo:hi], m0[lo:hi], y[lo:hi] if labels is None else labels, t=t,
                     expert_preds=diag.get("expert_preds"))


def run(name, task, C, D, W, n_batches, poison_batch, three_scale=False, seed=0):
    n = (n_batches + 4) * B
    phi, m0, y = stream(seed, n, C if task == "multiclass" else 2, D)
    if task == "binary":
        m0 = m0[:, 1] - m0[:, 0]
        y = y.astype(float)
    kw = dict(task=task, metric="cosine", window_size=W, include_linear_residual=three_scale)
    if task == "multiclass":
        kw["n_classes"] = C
    a, ref = RepresentationAdapter(**kw), RepresentationAdapter(**kw)
    upd_secs = []
    poison_ids = None
    for b in range(n_batches):
        lo, hi = b * B, (b + 1) * B
        if b == poison_batch:
            bad = (y[lo:hi] + 1) % C if task == "multiclass" else 1.0 - y[lo:hi]
            poison_ids = step(a, phi, m0, y, lo, hi, labels=bad)  # poisoned run only
            continue
        t0 = time.perf_counter()
        step(a, phi, m0, y, lo, hi)
        upd_secs.append(time.perf_counter() - t0)
        step(ref, phi, m0, y, lo, hi)
    q = slice(n_batches * B, n_batches * B + 256)
    tq = np.arange(q.start, q.stop, dtype=float)
    p_before, _ = a.predict_with_diagnostics(phi[q], m0[q], t=tq)
    p_ref, d_ref = ref.predict_with_diagnostics(phi[q], m0[q], t=tq)
    t0 = time.perf_counter()
    removed = a.evict(poison_ids)
    evict_s = time.perf_counter() - t0
    p_after, d_a = a.predict_with_diagnostics(phi[q], m0[q], t=tq)
    print(f"[{name}] task={task} C={C} D={D} W={W} batches={n_batches} poison_at={poison_batch} "
          f"3scale={three_scale} | stored A/ref={a.n_stored}/{ref.n_stored} removed={removed}")
    print(f"    max|p - ref| before evict : {np.max(np.abs(p_before - p_ref)):.3e}")
    print(f"    max|p - ref| after evict  : {np.max(np.abs(p_after - p_ref)):.3e}")
    print(f"    max|expert_preds diff|    : {np.max(np.abs(d_a['expert_preds'] - d_ref['expert_preds'])):.3e}")
    print(f"    max|mixer weight diff|    : {np.max(np.abs(a.expert_weights_ - ref.expert_weights_)):.3e}")
    print(f"    drift_var_ema A / ref     : {a._drift_var_ema:.6g} / {ref._drift_var_ema:.6g}")
    print(f"    evict time {evict_s * 1e3:.0f} ms | median predict+update per batch {np.median(upd_secs) * 1e3:.0f} ms "
          f"| ratio {evict_s / np.median(upd_secs):.1f}x", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ABCDE"
    if "A" in which:
        run("A", "multiclass", 4, 32, 5000, 30, 20)
    if "B" in which:
        run("B", "multiclass", 4, 32, 5000, 30, 20, three_scale=True)
    if "C" in which:
        run("C", "binary", 2, 32, 5000, 30, 20)
    if "D" in which:
        run("D", "multiclass", 4, 32, 1000, 40, 30)
    if "E" in which:
        run("E", "multiclass", 65, 512, 5000, 76, 1)
