"""Build self-contained Colab notebook for Decision-Model RMA experiments."""
from __future__ import annotations

import ast
import json
import pathlib
import numpy as np


def get_defs(src: str, names: set[str]) -> str:
    tree = ast.parse(src)
    lines = src.splitlines()
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            out.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    return "\n\n".join(out)


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent.parent
    core_src = (root / "src/residual_memory_adapter/core.py").read_text(encoding="utf-8")
    online_src = (root / "src/residual_memory_adapter/online.py").read_text(encoding="utf-8")
    univ_src = (root / "src/residual_memory_adapter/universal.py").read_text(encoding="utf-8")

    rma_bundle = (
        "# Self-contained exact RepresentationAdapter (from residual-memory-adapter feat/universal-rma-v05)\n"
        "from __future__ import annotations\n"
        "import math\n"
        "from dataclasses import dataclass\n"
        "from typing import Any\n"
        "import numpy as np\n\n"
        + get_defs(core_src, {"sigmoid"})
        + "\n\n"
        + get_defs(
            online_src,
            {"_fit_global_recal_binary", "_fit_global_recal_regression", "exact_local_irls_step"},
        )
        + "\n\n"
    )

    u_lines = []
    skip = False
    for ln in univ_src.splitlines():
        if ln.startswith("from .core import") or ln.startswith("from .online import"):
            if "(" in ln and ")" not in ln:
                skip = True
            continue
        if skip:
            if ")" in ln:
                skip = False
            continue
        if ln.startswith(
            (
                "from __future__",
                "import math",
                "from dataclasses",
                "from typing",
                "import numpy",
            )
        ):
            continue
        u_lines.append(ln)

    rma_bundle += "\n".join(u_lines)

    # Local CPU smoke test on 10 synthetic rows (zero GPU usage)
    ns: dict = {}
    exec(compile(rma_bundle, "rma_bundle.py", "exec"), ns)
    ad = ns["RepresentationAdapter"](task="binary", window_size=200)
    rng = np.random.default_rng(0)
    p_test = ad.predict_proba(rng.normal(size=(10, 16)).astype(np.float32), rng.normal(size=10))
    assert p_test.shape == (10, 2)
    print("rma_bundle verified cleanly! Lines:", len(rma_bundle.splitlines()))

    cell1_setup = """#@title 1. Setup & Environment Check
!pip install -q datasets pyarrow scikit-learn safetensors transformers huggingface_hub matplotlib
import os, sys, json, time, math, collections
import numpy as np
import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
"""

    cell2_rma = (
        "#@title 2. Exact RepresentationAdapter + Online Baselines & Decision Utility Metrics\n"
        + rma_bundle
        + '''

# --- Metrics & Decision Utility Helpers ---
def log_loss_binary(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

def brier_binary(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.mean((y - p) ** 2))

def ece_binary(y, p, n_bins=10):
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(m):
            ece += np.mean(m) * abs(np.mean(y[m]) - np.mean(p[m]))
    return float(ece)

def pareto_solve_at_cheap_frac(p_hat, y_cheap, y_exp, target_cheap_frac=0.35):
    """Apples-to-apples decision quality: route top target_cheap_frac queries to cheap; measure solve rate."""
    p = np.asarray(p_hat, dtype=np.float64)
    yc = np.asarray(y_cheap, dtype=np.float64)
    ye = np.asarray(y_exp, dtype=np.float64)
    k = int(round(target_cheap_frac * len(p)))
    if k <= 0:
        return float(np.mean(ye))
    order = np.argsort(-p, kind="mergesort")
    pick_cheap = np.zeros(len(p), dtype=bool)
    pick_cheap[order[:k]] = True
    return float(np.mean(np.where(pick_cheap, yc, ye)))

def pareto_auc_cost_acc(p_hat, y_cheap, y_exp):
    """Mean solve rate across cheap-routing budgets [10%, 20%, ..., 90%]."""
    return float(np.mean([pareto_solve_at_cheap_frac(p_hat, y_cheap, y_exp, f) for f in np.linspace(0.1, 0.9, 9)]))

def routing_utility(p_cheap_hat, y_cheap, y_exp, cost_cheap, cost_exp, lam_cost=None):
    """Bayes decision rule: route cheap iff p_cheap_hat >= E[y_exp] - lam_cost * (cost_exp - cost_cheap)."""
    p_hat = np.asarray(p_cheap_hat, dtype=np.float64)
    yc = np.asarray(y_cheap, dtype=np.float64)
    ye = np.asarray(y_exp, dtype=np.float64)
    cc = np.asarray(cost_cheap, dtype=np.float64)
    ce = np.asarray(cost_exp, dtype=np.float64)
    if lam_cost is None:
        gap = max(float(np.mean(ye) - np.mean(yc)), 0.05)
        dc = max(float(np.median(np.maximum(ce - cc, 1e-9))), 1e-9)
        lam_cost = 0.5 * gap / dc
    base_ye = float(np.mean(ye))
    thresh = np.clip(base_ye - lam_cost * (ce - cc), 0.02, 0.98)
    pick_cheap = p_hat >= thresh
    solved = np.where(pick_cheap, yc, ye)
    cost = np.where(pick_cheap, cc, ce)
    util = float(np.mean(solved - lam_cost * cost))
    return {
        "utility": util,
        "solve_rate": float(np.mean(solved)),
        "mean_cost": float(np.mean(cost)),
        "cheap_frac": float(np.mean(pick_cheap)),
        "lam_cost": float(lam_cost),
    }

class OnlineGlobalRecalOnly:
    def __init__(self, half_life=300.0, window_size=4000):
        self.hl = half_life
        self.ws = window_size
        self.m0s, self.ys, self.ts = [], [], []
        self.ab = np.array([1.0, 0.0], dtype=np.float64)
    def predict_p(self, m0):
        return sigmoid(self.ab[0] * np.asarray(m0, dtype=np.float64) + self.ab[1])
    def update(self, m0, y, t):
        self.m0s.extend(np.asarray(m0, dtype=np.float64).ravel().tolist())
        self.ys.extend(np.asarray(y, dtype=np.float64).ravel().tolist())
        self.ts.extend(np.asarray(t, dtype=np.float64).ravel().tolist())
        if len(self.ys) > self.ws:
            self.m0s = self.m0s[-self.ws:]
            self.ys = self.ys[-self.ws:]
            self.ts = self.ts[-self.ws:]
        if len(self.ys) >= 20:
            self.ab = _fit_global_recal_binary(
                np.asarray(self.m0s), np.asarray(self.ys), np.asarray(self.ts), self.hl, self.ab
            )

class OnlineLinearProbe:
    """Online SGD logistic regression on [phi, m0] (no frozen SafeBayes anchor)."""
    def __init__(self, lr=0.08, l2=1e-3):
        self.lr, self.l2 = lr, l2
        self.w = None
        self.b = 0.0
    def _feat(self, phi, m0):
        z = _normalize_rows(phi)
        return np.hstack([z, np.asarray(m0, dtype=np.float32).reshape(-1, 1) * 0.1])
    def predict_p(self, phi, m0):
        X = self._feat(phi, m0)
        if self.w is None:
            return sigmoid(m0)
        return sigmoid(X @ self.w + self.b)
    def update(self, phi, m0, y):
        X = self._feat(phi, m0)
        y = np.asarray(y, dtype=np.float64).ravel()
        if self.w is None:
            self.w = np.zeros(X.shape[1], dtype=np.float64)
            self.w[-1] = 10.0
        for i in range(len(y)):
            p = float(sigmoid(float(X[i] @ self.w + self.b)))
            err = y[i] - p
            self.w = (1.0 - self.lr * self.l2) * self.w + self.lr * err * X[i]
            self.b += self.lr * err

class OnlinePlainKNN:
    """Unanchored recency-weighted cosine kNN (no frozen prior m0, no SafeBayes abstention)."""
    def __init__(self, k=32, kappa=15.0, half_life=300.0, window_size=4000, lam=1.0):
        self.k, self.kappa, self.hl, self.ws, self.lam = k, kappa, half_life, window_size, lam
        self.phis, self.ys, self.ts = [], [], []
    def predict_p(self, phi, m0, t):
        if len(self.ys) < 20:
            return sigmoid(m0)
        Q = _normalize_rows(phi)
        Ref = np.asarray(self.phis, dtype=np.float32)
        y_ref = np.asarray(self.ys, dtype=np.float64)
        t_ref = np.asarray(self.ts, dtype=np.float64)
        idx, sim = _exact_topk_cosine(Q, Ref, k=self.k)
        dt = np.maximum(np.asarray(t, dtype=np.float64)[:, None] - t_ref[idx], 0.0)
        decay = math.log(2.0) / max(self.hl, 1.0)
        S = self.kappa * sim - decay * dt
        W = np.exp(np.clip(S - np.max(S, axis=1, keepdims=True), -30.0, 0.0))
        return (np.sum(W * y_ref[idx], axis=1) + 0.5 * self.lam) / (np.sum(W, axis=1) + self.lam)
    def update(self, phi, y, t):
        Q = _normalize_rows(phi)
        for i in range(len(y)):
            self.phis.append(Q[i])
            self.ys.append(float(y[i]))
            self.ts.append(float(t[i]))
        if len(self.ys) > self.ws:
            self.phis = self.phis[-self.ws:]
            self.ys = self.ys[-self.ws:]
            self.ts = self.ts[-self.ws:]

class BinaryLossBudgetLedger:
    """Exact ln(2) excess log-loss budget wrapper vs frozen base (supports delayed batches)."""
    def __init__(self, budget=math.log(2.0), p_floor=1e-4):
        self.credit = float(budget)
        self.p_floor = float(p_floor)
        self.reserved = 0.0
    def serve_batch(self, p_frozen, p_cand):
        pf = np.clip(np.asarray(p_frozen, dtype=np.float64), self.p_floor, 1.0 - self.p_floor)
        pc = np.clip(np.asarray(p_cand, dtype=np.float64), self.p_floor, 1.0 - self.p_floor)
        n = len(pf)
        avail = max(self.credit - self.reserved, 0.0)
        per_row_cap = avail / max(n, 1)
        out = np.empty(n, dtype=np.float64)
        batch_res = 0.0
        for i in range(n):
            if per_row_cap <= 1e-12:
                out[i] = pf[i]
                continue
            lo, hi = 0.0, 1.0
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                q = (1.0 - mid) * pf[i] + mid * pc[i]
                wc = max(math.log(pf[i] / q), math.log((1.0 - pf[i]) / (1.0 - q)))
                if wc <= per_row_cap:
                    lo = mid
                else:
                    hi = mid
            q = (1.0 - lo) * pf[i] + lo * pc[i]
            out[i] = q
            batch_res += max(math.log(pf[i] / q), math.log((1.0 - pf[i]) / (1.0 - q)))
        self.reserved += batch_res
        return out, batch_res
    def settle(self, p_frozen, p_served, y, batch_res):
        pf = np.clip(np.asarray(p_frozen, dtype=np.float64), self.p_floor, 1.0 - self.p_floor)
        ps = np.clip(np.asarray(p_served, dtype=np.float64), self.p_floor, 1.0 - self.p_floor)
        y = np.asarray(y, dtype=np.float64)
        loss_f = -(y * np.log(pf) + (1.0 - y) * np.log(1.0 - pf))
        loss_s = -(y * np.log(ps) + (1.0 - y) * np.log(1.0 - ps))
        self.reserved = max(self.reserved - batch_res, 0.0)
        self.credit += float(np.sum(loss_f - loss_s))

def run_prequential_suite(phi, m0, y_cheap, y_exp, cost_cheap, cost_exp, batch_size=32, delay_batches=0, bandit=False, seed=42):
    N = len(y_cheap)
    t_all = np.arange(N, dtype=np.float64)
    p_frozen_all = sigmoid(m0)

    u_ref = routing_utility(p_frozen_all, y_cheap, y_exp, cost_cheap, cost_exp)
    lam_cost = u_ref["lam_cost"]
    base_ye = float(np.mean(y_exp))
    thresh_all = np.clip(base_ye - lam_cost * (cost_exp - cost_cheap), 0.02, 0.98)

    gl = OnlineGlobalRecalOnly(half_life=300.0, window_size=4000)
    lp = OnlineLinearProbe(lr=0.08, l2=1e-3)
    knn = OnlinePlainKNN(k=32, kappa=15.0, half_life=300.0, window_size=4000)
    rma = RepresentationAdapter(task="binary", window_size=4000, k_neighbors=48, metric="cosine")
    rma_b = RepresentationAdapter(task="binary", window_size=4000, k_neighbors=48, metric="cosine")
    ledger = BinaryLossBudgetLedger(budget=math.log(2.0))

    preds = {k: np.empty(N, dtype=np.float64) for k in ["Frozen", "GlobalRecal", "LinearProbe", "PlainKNN", "RMA", "RMA_Budget"]}
    queues = {k: collections.deque() for k in ["GlobalRecal", "LinearProbe", "PlainKNN", "RMA", "RMA_Budget"]}

    t0 = time.perf_counter()
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        pb, mb, yb, tb = phi[s:e], m0[s:e], y_cheap[s:e], t_all[s:e]
        th = thresh_all[s:e]
        pf = p_frozen_all[s:e]

        preds["Frozen"][s:e] = pf
        p_gl = gl.predict_p(mb)
        p_lp = lp.predict_p(pb, mb)
        p_kn = knn.predict_p(pb, mb, tb)
        p_rm, diag_rm = rma.predict_with_diagnostics(pb, mb, t=tb)
        p_rb_raw, diag_rb = rma_b.predict_with_diagnostics(pb, mb, t=tb)
        p_rb, b_res = ledger.serve_batch(pf, p_rb_raw)

        preds["GlobalRecal"][s:e] = p_gl
        preds["LinearProbe"][s:e] = p_lp
        preds["PlainKNN"][s:e] = p_kn
        preds["RMA"][s:e] = p_rm
        preds["RMA_Budget"][s:e] = p_rb

        def mask_of(p_dec):
            if not bandit:
                return np.ones(len(p_dec), dtype=bool)
            rng_b = np.random.default_rng(seed + s)
            return (p_dec >= th) | (rng_b.random(len(p_dec)) < 0.05)

        queues["GlobalRecal"].append((mb, yb, tb, mask_of(p_gl)))
        queues["LinearProbe"].append((pb, mb, yb, mask_of(p_lp)))
        queues["PlainKNN"].append((pb, yb, tb, mask_of(p_kn)))
        queues["RMA"].append((pb, mb, yb, tb, diag_rm.get("expert_preds"), mask_of(p_rm)))
        queues["RMA_Budget"].append((pb, mb, yb, tb, pf, p_rb, b_res, diag_rb.get("expert_preds"), mask_of(p_rb)))

        if len(queues["RMA"]) > delay_batches:
            m_q, y_q, t_q, mk = queues["GlobalRecal"].popleft()
            if np.any(mk): gl.update(m_q[mk], y_q[mk], t_q[mk])
            p_q, m_q, y_q, mk = queues["LinearProbe"].popleft()
            if np.any(mk): lp.update(p_q[mk], m_q[mk], y_q[mk])
            p_q, y_q, t_q, mk = queues["PlainKNN"].popleft()
            if np.any(mk): knn.update(p_q[mk], y_q[mk], t_q[mk])
            p_q, m_q, y_q, t_q, ep_q, mk = queues["RMA"].popleft()
            if np.any(mk):
                rma.update(p_q[mk], m_q[mk], y_q[mk], t=t_q[mk], expert_preds=ep_q[:, mk] if ep_q is not None else None)
            p_q, m_q, y_q, t_q, pf_q, ps_q, res_q, ep_q, mk = queues["RMA_Budget"].popleft()
            if np.any(mk):
                ledger.settle(pf_q[mk], ps_q[mk], y_q[mk], res_q)
                rma_b.update(p_q[mk], m_q[mk], y_q[mk], t=t_q[mk], expert_preds=ep_q[:, mk] if ep_q is not None else None)
            else:
                ledger.reserved = max(ledger.reserved - res_q, 0.0)

    elapsed = time.perf_counter() - t0
    results = {}
    for name, p_hat in preds.items():
        u = routing_utility(p_hat, y_cheap, y_exp, cost_cheap, cost_exp, lam_cost=lam_cost)
        results[name] = {
            "logloss": round(log_loss_binary(y_cheap, p_hat), 5),
            "brier": round(brier_binary(y_cheap, p_hat), 5),
            "ece": round(ece_binary(y_cheap, p_hat), 5),
            "utility": round(u["utility"], 5),
            "solve_rate": round(u["solve_rate"], 4),
            "mean_cost": round(u["mean_cost"], 6),
            "cheap_frac": round(u["cheap_frac"], 4),
            "solve_at_40pct_cheap": round(pareto_solve_at_cheap_frac(p_hat, y_cheap, y_exp, 0.40), 4),
            "pareto_auc": round(pareto_auc_cost_acc(p_hat, y_cheap, y_exp), 5),
        }
    results["_meta"] = {
        "n_rows": N,
        "elapsed_s": round(elapsed, 2),
        "rma_final_weights": rma.report_weights(),
        "budget_final_credit_nats": round(ledger.credit, 3),
        "oracle_utility": round(routing_utility(y_cheap, y_cheap, y_exp, cost_cheap, cost_exp, lam_cost=lam_cost)["utility"], 5),
        "always_cheap_solve": round(float(np.mean(y_cheap)), 4),
        "always_exp_solve": round(float(np.mean(y_exp)), 4),
    }
    return results

def print_scorecard(title, res):
    print(f"\\n{'='*90}\\n{title} (N={res['_meta']['n_rows']}, {res['_meta']['elapsed_s']}s | cheap_acc={res['_meta']['always_cheap_solve']:.3f}, exp_acc={res['_meta']['always_exp_solve']:.3f})\\n{'='*90}")
    print(f"{'Method':14s} | {'LogLoss ↓':>10s} | {'Brier ↓':>8s} | {'ECE ↓':>7s} | {'ParetoAUC↑':>10s} | {'Solv@40%C↑':>10s} | {'Utility ↑':>9s}")
    print("-"*90)
    for k in ["Frozen", "GlobalRecal", "LinearProbe", "PlainKNN", "RMA", "RMA_Budget"]:
        r = res[k]
        print(f"{k:14s} | {r['logloss']:10.5f} | {r['brier']:8.5f} | {r['ece']:7.5f} | {r['pareto_auc']:10.5f} | {r['solve_at_40pct_cheap']:10.4f} | {r['utility']:9.5f}")
    print("RMA final weights:", res["_meta"]["rma_final_weights"])
    print("Budget final credit (nats, start=0.693):", res["_meta"]["budget_final_credit_nats"])
'''
    )

    cell3_exp1 = '''#@title 3. Experiment 1 — Online Routing on Wikit/RoutingCompendium (RouterBench + OpenSWETraces_3di, $0 LLM calls)
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import MiniBatchKMeans

ALL_RESULTS = {}

def load_compendium_pair(split_name):
    ds_p = load_dataset("Wikit/RoutingCompendium-perf", split=split_name)
    models = ds_p[0]["models_name"]
    perf = np.asarray(ds_p["models_performance"], dtype=np.float64)
    try:
        ds_c = load_dataset("Wikit/RoutingCompendium-cost", split=split_name)
        cost_map = {r["model"]: float(r["cost"]) for r in ds_c}
    except ValueError:
        cost_map = {m: (1.0 if any(k in m.lower() for k in ["flash", "mini", "9b", "27b", "nothink", "nano"]) else 10.0) for m in models}
    emb_raw = ds_p["embeddings"]
    phi = np.asarray([e[0] if isinstance(e[0], (list, np.ndarray)) else e for e in emb_raw], dtype=np.float32)
    domains = np.asarray(ds_p["dataset"])
    mean_p = np.nanmean(perf, axis=0)
    mean_c = np.array([cost_map.get(m, 1.0) for m in models], dtype=np.float64)
    exp_idx = int(np.argmax(mean_p))
    cand = [i for i in range(len(models)) if i != exp_idx and mean_c[i] <= 0.35 * mean_c[exp_idx] and mean_p[i] >= 0.15]
    if not cand:
        cand = [i for i in range(len(models)) if i != exp_idx and mean_c[i] < mean_c[exp_idx]]
    if cand:
        cheap_idx = max(cand, key=lambda i: mean_p[i])
    else:
        order_p = np.argsort(mean_p)
        cheap_idx = int(order_p[len(order_p) // 2])
        if cheap_idx == exp_idx:
            cheap_idx = int(order_p[0])
        mean_c[cheap_idx] = 1.0
        mean_c[exp_idx] = 10.0
    print(f"[{split_name}] N={len(phi)}, dim={phi.shape[1]}, domains={len(set(domains))}")
    print(f"  Cheap:    {models[cheap_idx]} (acc={mean_p[cheap_idx]:.3f}, cost={mean_c[cheap_idx]:.5f})")
    print(f"  Frontier: {models[exp_idx]} (acc={mean_p[exp_idx]:.3f}, cost={mean_c[exp_idx]:.5f})")
    yc = (np.nan_to_num(perf[:, cheap_idx], nan=0.0) >= 0.5).astype(np.float64)
    ye = (np.nan_to_num(perf[:, exp_idx], nan=0.0) >= 0.5).astype(np.float64)
    cc = np.full(len(yc), float(mean_c[cheap_idx]), dtype=np.float64)
    ce = np.full(len(ye), float(mean_c[exp_idx]), dtype=np.float64)
    return phi, yc, ye, cc, ce, domains, models[cheap_idx], models[exp_idx]

# --- 1A. RouterBench (35,712 queries): 100% ORGANIC DOMAIN/TOPIC SHIFT + ZERO-DRIFT CONTROL ---
phi_rb, yc_rb, ye_rb, cc_rb, ce_rb, dom_rb, mc_rb, me_rb = load_compendium_pair("RouterBench")
dom_counts = collections.Counter(dom_rb)
print("RouterBench domains:", dom_counts.most_common())
dom_order = [d for d, _ in dom_counts.most_common()]
train_doms = set(dom_order[:3])
train_mask = np.array([d in train_doms for d in dom_rb])
clf_rb = LogisticRegression(C=1.0, max_iter=500).fit(_normalize_rows(phi_rb[train_mask]), yc_rb[train_mask])

test_idx = np.where(~train_mask)[0]
dom_to_rank = {d: i for i, d in enumerate(dom_order)}
test_idx = test_idx[np.argsort([dom_to_rank[dom_rb[i]] for i in test_idx], kind="stable")]
if len(test_idx) > 8000:
    step = len(test_idx) // 8000
    test_idx = test_idx[::step][:8000]
m0_rb = clf_rb.decision_function(_normalize_rows(phi_rb[test_idx]))

res_rb_shift = run_prequential_suite(phi_rb[test_idx], m0_rb, yc_rb[test_idx], ye_rb[test_idx], cc_rb[test_idx], ce_rb[test_idx], batch_size=32, delay_batches=0, bandit=False)
print_scorecard("Exp 1A-1: RouterBench ORGANIC Domain Shift (Full Feedback)", res_rb_shift)
ALL_RESULTS["routerbench_organic_domain_shift"] = res_rb_shift

res_rb_bandit = run_prequential_suite(phi_rb[test_idx], m0_rb, yc_rb[test_idx], ye_rb[test_idx], cc_rb[test_idx], ce_rb[test_idx], batch_size=32, delay_batches=2, bandit=True)
print_scorecard("Exp 1A-2: RouterBench ORGANIC Domain Shift (Delayed + Selective Bandit Feedback)", res_rb_bandit)
ALL_RESULTS["routerbench_organic_bandit_delayed"] = res_rb_bandit

# Zero-drift stationary control
rng = np.random.default_rng(42)
perm = rng.permutation(len(phi_rb))
tr_s, te_s = perm[:8000], perm[8000:15000]
clf_stat = LogisticRegression(C=1.0, max_iter=500).fit(_normalize_rows(phi_rb[tr_s]), yc_rb[tr_s])
m0_stat = clf_stat.decision_function(_normalize_rows(phi_rb[te_s]))
res_rb_stat = run_prequential_suite(phi_rb[te_s], m0_stat, yc_rb[te_s], ye_rb[te_s], cc_rb[te_s], ce_rb[te_s], batch_size=32)
print_scorecard("Exp 1A-3: RouterBench ZERO-DRIFT Stationary Control", res_rb_stat)
ALL_RESULTS["routerbench_zero_drift_control"] = res_rb_stat

# --- 1B. OpenSWETraces_3di (6,833 real coding-agent SWE tasks across 19 agent/harness configs) ---
phi_sw, yc_sw, ye_sw, cc_sw, ce_sw, dom_sw, mc_sw, me_sw = load_compendium_pair("OpenSWETraces_3di")
clf_sw = LogisticRegression(C=0.5, max_iter=500).fit(_normalize_rows(phi_sw[:1500]), yc_sw[:1500])
phi_sw_te = phi_sw[1500:]
m0_sw_te = clf_sw.decision_function(_normalize_rows(phi_sw_te))
yc_sw_te, ye_sw_te, cc_sw_te, ce_sw_te = yc_sw[1500:], ye_sw[1500:], cc_sw[1500:], ce_sw[1500:]

res_sw_nat = run_prequential_suite(phi_sw_te, m0_sw_te, yc_sw_te, ye_sw_te, cc_sw_te, ce_sw_te, batch_size=32)
print_scorecard("Exp 1B-1: OpenSWETraces_3di Natural Coding-Agent Stream", res_sw_nat)
ALL_RESULTS["openswe_natural"] = res_sw_nat

km = MiniBatchKMeans(n_clusters=4, random_state=42, n_init=3).fit(_normalize_rows(phi_sw_te))
cl = km.labels_
cl_rates = [float(np.mean(yc_sw_te[cl == c])) for c in range(4)]
target_cl = int(np.argmax(cl_rates))
yc_sw_reg = yc_sw_te.copy()
drift_slice = (np.arange(len(yc_sw_te)) >= 1000) & (cl == target_cl)
flip_mask = drift_slice & (yc_sw_reg == 1.0) & (np.random.default_rng(7).random(len(yc_sw_te)) < 0.85)
yc_sw_reg[flip_mask] = 0.0
print(f"OpenSWE localized slice regression: cluster {target_cl} ({np.mean(cl==target_cl)*100:.1f}% of tasks), flipped {int(np.sum(flip_mask))} passes -> failures after t=1000")

res_sw_reg = run_prequential_suite(phi_sw_te, m0_sw_te, yc_sw_reg, ye_sw_te, cc_sw_te, ce_sw_te, batch_size=32, delay_batches=1, bandit=False)
print_scorecard("Exp 1B-2: OpenSWETraces_3di Localized Slice Regression (Full Feedback, 1-Batch Delay)", res_sw_reg)
ALL_RESULTS["openswe_slice_regression"] = res_sw_reg

res_sw_reg_b = run_prequential_suite(phi_sw_te, m0_sw_te, yc_sw_reg, ye_sw_te, cc_sw_te, ce_sw_te, batch_size=32, delay_batches=1, bandit=True)
print_scorecard("Exp 1B-3: OpenSWETraces_3di Localized Slice Regression (Selective Bandit Feedback)", res_sw_reg_b)
ALL_RESULTS["openswe_slice_regression_bandit"] = res_sw_reg_b
'''

    cell4_exp2 = '''#@title 4. Experiment 2 (Flagship) — Real Frozen System 1 Encoder (convaiinnovations/laya) + RMA on SWE-bench Multi-Agent Routing
import requests
from huggingface_hub import snapshot_download

def fetch_jsonl(url):
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return [json.loads(l) for l in r.text.splitlines() if l.strip()]

print("Fetching jerryyan/routerbench-trajectories records...")
ver_rows = fetch_jsonl("https://huggingface.co/datasets/jerryyan/routerbench-trajectories/resolve/main/records/swebench-verified.jsonl")
mul_rows = fetch_jsonl("https://huggingface.co/datasets/jerryyan/routerbench-trajectories/resolve/main/records/swebench-multilingual.jsonl")
print(f"Loaded swebench-verified ({len(ver_rows)} rows) and swebench-multilingual ({len(mul_rows)} rows)")

def build_paired_tasks(rows, label):
    by_model = collections.Counter(x["model"] for x in rows)
    by_task = collections.defaultdict(dict)
    task_text = {}
    for x in rows:
        tid = x["task_id"]
        by_task[tid][x["model"]] = x
        if x.get("task_text"):
            task_text[tid] = x["task_text"]
    n_tasks = len(by_task)
    common_models = [m for m, c in by_model.items() if c >= 0.7 * n_tasks]
    stats = {}
    for m in common_models:
        xs = [by_task[t][m] for t in by_task if m in by_task[t]]
        stats[m] = (np.mean([bool(x.get("resolved")) for x in xs]), np.mean([float(x.get("cost_usd") or 0.0) for x in xs]))
    exp_m = max(common_models, key=lambda m: stats[m][0])
    cheap_cands = [m for m in common_models if m != exp_m and stats[m][1] <= 0.35 * stats[exp_m][1] and stats[m][0] >= 0.25]
    if not cheap_cands:
        cheap_cands = [m for m in common_models if m != exp_m and stats[m][1] < stats[exp_m][1]]
    cheap_m = max(cheap_cands, key=lambda m: stats[m][0])
    print(f"[{label}] tasks={n_tasks} | Cheap={cheap_m} (acc={stats[cheap_m][0]:.3f}, ${stats[cheap_m][1]:.3f}) | Exp={exp_m} (acc={stats[exp_m][0]:.3f}, ${stats[exp_m][1]:.3f})")
    paired = []
    for tid in sorted(by_task.keys()):
        if cheap_m in by_task[tid] and exp_m in by_task[tid] and tid in task_text:
            repo = tid.split("__")[0]
            paired.append({
                "task_id": tid, "repo": repo, "split": label, "text": task_text[tid][:2500],
                "y_cheap": 1.0 if by_task[tid][cheap_m].get("resolved") else 0.0,
                "y_exp": 1.0 if by_task[tid][exp_m].get("resolved") else 0.0,
                "c_cheap": float(by_task[tid][cheap_m].get("cost_usd") or 0.0),
                "c_exp": float(by_task[tid][exp_m].get("cost_usd") or 0.0),
            })
    return paired

paired_ver = build_paired_tasks(ver_rows, "swebench-verified")
paired_mul = build_paired_tasks(mul_rows, "swebench-multilingual")
all_paired = paired_ver + paired_mul
print("Total paired SWE tasks (ordered by repo -> multilingual):", len(all_paired), "| unique repos:", len(set(x["repo"] for x in all_paired)))

print("\\nDownloading & loading frozen convaiinnovations/laya...")
laya_dir = snapshot_download(
    "convaiinnovations/laya",
    allow_patterns=["rl_common.py", "rl_agent_api.py", "rl_agent_config.json", "model.safetensors", "encoder/*", "tokenizer/*"],
)
if laya_dir not in sys.path:
    sys.path.insert(0, laya_dir)
import rl_common
from safetensors.torch import load_file
from transformers import AutoTokenizer

with open(os.path.join(laya_dir, "rl_agent_config.json")) as f:
    laya_cfg = json.load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(os.path.join(laya_dir, "tokenizer"))
laya_model = rl_common.build_model(laya_cfg, encoder_dir=os.path.join(laya_dir, "encoder"))
laya_model.load_state_dict(load_file(os.path.join(laya_dir, "model.safetensors")), strict=True)
laya_model.to(device).eval()
if hasattr(laya_model.encoder.config, "reference_compile"):
    laya_model.encoder.config.reference_compile = False
laya_temp = float(laya_cfg.get("temperature", [1.0, 1.0, 1.0])[2])
use_amp = device.type == "cuda"
amp_dt = torch.float16 if (use_amp and torch.cuda.get_device_capability(device)[0] < 8) else torch.bfloat16

qdef = {
    "t": "noul",
    "ins": "Is this software engineering GitHub issue straightforward and localized enough that a fast, cheap coding agent can resolve it without escalating to a frontier reasoning model?",
    "crit": {
        "false": "no, complex multi-file or deep architectural bug needing a frontier model",
        "true": "yes, localized and clear enough for a fast cheap coding agent to fix",
    },
}

phi_laya = []
m0_laya = []
t_start = time.perf_counter()
BS_LAYA = 16 if use_amp else 4
with torch.no_grad():
    for s in range(0, len(all_paired), BS_LAYA):
        chunk = all_paired[s : s + BS_LAYA]
        items = []
        for x in chunk:
            seq, markers = rl_common.build_sequence(tok, x["text"], qdef, laya_cfg["max_len"], laya_cfg["head_max_len"])
            items.append({
                "ids": seq, "markers": markers, "qtype": rl_common.QTYPES["noul"],
                "target": [0.0] * len(markers), "label": -1, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "api",
            })
        b = rl_common.collate_items([items], tok.pad_token_id)
        input_ids = b["input_ids"].to(device)
        attn_mask = b["attention_mask"].to(device)
        marker_pos = b["marker_pos"].to(device)
        marker_mask = b["marker_mask"].to(device)
        qtype = b["qtype"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            h_enc = laya_model.encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            m_f = attn_mask.unsqueeze(-1).float()
            h_pool = (h_enc.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            h = h_enc + laya_model.type_emb(qtype)[:, None, :]
            if laya_model.head is not None:
                pad = ~attn_mask.bool()
                for layer in laya_model.head.layers:
                    h = layer(h, src_key_padding_mask=pad)
            idx_m = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
            m_tok = torch.gather(h, 1, idx_m)
            logits = laya_model.scorer(m_tok).squeeze(-1).float()
            logits = logits.masked_fill(~marker_mask, -1e4)
        z_noul = (logits[:, 1] - logits[:, 0]) / laya_temp
        phi_laya.append(h_pool.cpu().numpy().astype(np.float32))
        m0_laya.append(z_noul.cpu().numpy().astype(np.float64))
        if (s // BS_LAYA) % 10 == 0:
            print(f"  Laya encoded {min(s + BS_LAYA, len(all_paired))}/{len(all_paired)} tasks ({time.perf_counter() - t_start:.1f}s)")

phi_laya = np.vstack(phi_laya)
m0_laya = np.concatenate(m0_laya)
yc_laya = np.array([x["y_cheap"] for x in all_paired], dtype=np.float64)
ye_laya = np.array([x["y_exp"] for x in all_paired], dtype=np.float64)
cc_laya = np.array([x["c_cheap"] for x in all_paired], dtype=np.float64)
ce_laya = np.array([x["c_exp"] for x in all_paired], dtype=np.float64)
print(f"Finished Laya forward pass in {time.perf_counter() - t_start:.1f}s | phi={phi_laya.shape}, mean(p0)={np.mean(sigmoid(m0_laya)):.3f}, true_rate={np.mean(yc_laya):.3f}")

res_laya_repo = run_prequential_suite(phi_laya, m0_laya, yc_laya, ye_laya, cc_laya, ce_laya, batch_size=16, delay_batches=0, bandit=False)
print_scorecard("Exp 2A: REAL Frozen Laya + RMA on SWE-bench Cross-Repo -> Multilingual Stream", res_laya_repo)
ALL_RESULTS["laya_swebench_cross_repo"] = res_laya_repo

perm_l = np.random.default_rng(42).permutation(len(all_paired))
res_laya_shuf = run_prequential_suite(phi_laya[perm_l], m0_laya[perm_l], yc_laya[perm_l], ye_laya[perm_l], cc_laya[perm_l], ce_laya[perm_l], batch_size=16, delay_batches=0, bandit=False)
print_scorecard("Exp 2B: REAL Frozen Laya + RMA on SWE-bench Shuffled Stream", res_laya_shuf)
ALL_RESULTS["laya_swebench_shuffled"] = res_laya_shuf
'''

    cell5_summary = '''#@title 5. Final JSON Summary & Falsification Gate Check
print("\\n=== FALSIFICATION GATE SUMMARY ===")
for name, res in ALL_RESULTS.items():
    f_ll, g_ll, r_ll, rb_ll = res["Frozen"]["logloss"], res["GlobalRecal"]["logloss"], res["RMA"]["logloss"], res["RMA_Budget"]["logloss"]
    f_u, g_u, r_u, rb_u = res["Frozen"]["utility"], res["GlobalRecal"]["utility"], res["RMA"]["utility"], res["RMA_Budget"]["utility"]
    print(f"{name:36s} | LL: Frozen={f_ll:.4f} Global={g_ll:.4f} RMA={r_ll:.4f} Budget={rb_ll:.4f} | Util: Frozen={f_u:.4f} Global={g_u:.4f} RMA={r_u:.4f}")

with open("decision_model_rma_results.json", "w") as f:
    json.dump(ALL_RESULTS, f, indent=2)
print("\\nSaved decision_model_rma_results.json")
'''

    def make_code_cell(src: str) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in src.splitlines()],
        }

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": "decision_model_rma_colab.ipynb", "provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Residual Memory Adapter (RMA) for Online System 1 Decision Models\n",
                    "\n",
                    "Self-contained falsification benchmark on **zero-LLM-rerun** datasets:\n",
                    "1. **Experiment 1 (`Wikit/RoutingCompendium`)**: Organic domain shift + zero-drift control on `RouterBench` (35.7k) and localized slice regression + selective bandit feedback on `OpenSWETraces_3di` (6.8k real SWE coding-agent traces).\n",
                    "2. **Experiment 2 (Flagship Real System 1 Encoder)**: Frozen [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) (ModernBERT-large RLCD) + RMA on [`jerryyan/routerbench-trajectories`](https://huggingface.co/datasets/jerryyan/routerbench-trajectories) (`swebench-verified` + `swebench-multilingual`).\n",
                ],
            },
            make_code_cell(cell1_setup),
            make_code_cell(cell2_rma),
            make_code_cell(cell3_exp1),
            make_code_cell(cell4_exp2),
            make_code_cell(cell5_summary),
        ],
    }

    out_path = root / "notebooks/decision_model_rma_colab.ipynb"
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print("Wrote", out_path.resolve(), "size:", out_path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
