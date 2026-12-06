"""Reviewer's check of the "exact unlearning" claim for evict(ids).

Run A: ingest clean batches, then one batch with flipped labels, evict that batch.
Run B: identical, but the flipped batch is never ingested.
If evict() were exact unlearning, A and B would then give identical predictions.
"""
import lightgbm as lgb
import numpy as np

from residual_memory_adapter import ResidualMemoryAdapter

rng = np.random.default_rng(0)
n, d = 6000, 8
X = rng.normal(size=(n, d)).astype(np.float32)
logit = 1.5 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3]
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)

base = lgb.train(dict(objective="binary", verbose=-1, num_leaves=15, seed=0),
                 lgb.Dataset(X[:2000], label=y[:2000]), num_boost_round=60)


def make():
    return ResidualMemoryAdapter(base, X[:2000], task="binary", window_size=5000, seed=42)


def feed(rma, lo, hi, labels=None):
    t = np.arange(lo, hi, dtype=float)
    p, diag = rma.predict_with_diagnostics(X[lo:hi], t=t)
    return rma.update(X[lo:hi], y[lo:hi] if labels is None else labels, t=t, expert_preds=diag["expert_preds"])


a, b = make(), make()
for lo in range(2000, 4000, 250):
    feed(a, lo, lo + 250)
    feed(b, lo, lo + 250)

poison_ids = feed(a, 4000, 4250, labels=1.0 - y[4000:4250])  # flipped labels, run A only
removed = a.evict(poison_ids)

tq = np.arange(4250, 4500, dtype=float)
pa, da = a.predict_with_diagnostics(X[4250:4500], t=tq)
pb, db = b.predict_with_diagnostics(X[4250:4500], t=tq)

print("rows evicted:", removed, "| stored A/B:", a.n_stored, b.n_stored)
print("max |p_A - p_B| after evict:        %.6f" % np.max(np.abs(pa - pb)))
print("mean |p_A - p_B| after evict:       %.6f" % np.mean(np.abs(pa - pb)))
print("max |expert weight diff|:           %.6f" % np.max(np.abs(a.expert_weights_ - b.expert_weights_)))
print("drift_var_ema A / B:                %.6g / %.6g" % (a._drift_var_ema, b._drift_var_ema))
print("max |per-expert pred diff| (memory): %.6g" % np.max(np.abs(da["expert_preds"] - db["expert_preds"])))
print("weights A:", {k: v for k, v in a.report_weights().items() if v > 0.02})
print("weights B:", {k: v for k, v in b.report_weights().items() if v > 0.02})

a.disable()
off = a.predict_proba(X[4250:4500])[:, 1]
print("disable() max diff vs frozen model: %.3g" % np.max(np.abs(off - 1 / (1 + np.exp(-base.predict(X[4250:4500], raw_score=True))))))
