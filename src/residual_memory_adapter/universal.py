"""Universal Residual Memory Adapter (RepresentationAdapter).

Model-agnostic nonparametric drift-repair memory operating on ANY frozen pretrained
predictor that exposes ``(phi(x), m0(x))``:
  - Vision-Language Models (CLIP, SigLIP, DINOv2): ``phi`` = normalized image embedding,
    ``m0`` = zero-shot / linear-probe class logits.
  - Large Language Models / Encoders (DeBERTa-v3, Qwen2.5, Llama): ``phi`` = pooled hidden
    state, ``m0`` = frozen classification / reward-head logits.
  - Tabular Foundation Models (TabPFN-v2, TabICL): ``phi`` = standardized features or
    internal representation, ``m0`` = frozen in-context logits / predictions.
  - Any frozen GBDT, neural net, or black-box API with embeddings + base predictions.

Core properties inherited and generalized from ``ResidualMemoryAdapter``:
  1. 100% frozen backbone & head (zero backpropagation, instant ``disable()`` rollback).
  2. Multi-task support: ``"binary"``, ``"multiclass"``, and ``"regression"``.
  3. Hierarchical Global-Local decomposition: recency-weighted online global recalibration
     (temperature + class bias for multiclass, Platt for binary, affine ridge for regression)
     strips global shift before localized representation-space repair.
  4. Strictly convex Pseudo-Huber exact vectorized multi-step local IRLS (binary & multiclass)
     fixing confident wrong margins (e.g., ``m0 = [-6, +6]``) where linear kNN / Tip-Adapter
     and 1-step Newton stall.
  5. Unanchored local-empirical escape-hatch experts (``escape_*``) for severe domain shift
     where the frozen head ``m0`` is inverted or uninformative.
  6. SafeBayes-tempered Discounted Fixed-Share aggregation with the frozen base as an explicit
     expert vertex (provably bounded stationary harm) plus exact O(W) selective unlearning
     (``evict(sample_ids)``) covering memory, global recalibrators, and meta-weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import sigmoid
from .online import (
    _fit_global_recal_binary,
    _fit_global_recal_regression,
    exact_local_irls_step,
)


@dataclass(frozen=True)
class UniversalExpertSpec:
    """Configuration for a single expert inside ``RepresentationAdapter``."""

    name: str
    kind: str  # "frozen", "global", "linear", "local", "local_on_linear", "escape"
    global_hl: float = 0.0
    local_hl: float = 0.0
    kappa: float = 15.0
    lam: float = 1.0
    linear_hl: float = 0.0
    linear_l2: float = 4.0


UNIVERSAL_DEFAULT_EXPERTS: tuple[UniversalExpertSpec, ...] = (
    UniversalExpertSpec("frozen_base", "frozen", global_hl=0.0),
    UniversalExpertSpec("global_fast", "global", global_hl=200.0),
    UniversalExpertSpec("global_med", "global", global_hl=800.0),
    # Raw-anchored local experts: surgical localized repair without disturbing intact classes
    UniversalExpertSpec("local_raw_sharp_fast", "local", global_hl=0.0, local_hl=200.0, kappa=25.0, lam=0.8),
    UniversalExpertSpec("local_raw_broad_med", "local", global_hl=0.0, local_hl=600.0, kappa=12.0, lam=1.2),
    # Hierarchical global+local experts: optimal under simultaneous global + localized shift
    UniversalExpertSpec("local_hier_sharp_fast", "local", global_hl=200.0, local_hl=150.0, kappa=25.0, lam=0.8),
    UniversalExpertSpec("local_hier_mid_med", "local", global_hl=500.0, local_hl=500.0, kappa=15.0, lam=1.2),
    UniversalExpertSpec("local_hier_broad_slow", "local", global_hl=1600.0, local_hl=2000.0, kappa=10.0, lam=2.5),
    # Unanchored escape-hatch experts: recover when frozen head m0 is severely inverted
    UniversalExpertSpec("escape_fast", "escape", global_hl=0.0, local_hl=250.0, kappa=20.0, lam=1.0),
    UniversalExpertSpec("escape_med", "escape", global_hl=0.0, local_hl=800.0, kappa=12.0, lam=1.5),
)


UNIVERSAL_3SCALE_EXPERTS: tuple[UniversalExpertSpec, ...] = (
    UniversalExpertSpec("frozen_base", "frozen"),
    UniversalExpertSpec("global_fast", "global", global_hl=200.0),
    UniversalExpertSpec("global_med", "global", global_hl=800.0),
    # Scale 2: Frozen-anchored recency-weighted Ridge-Logistic linear semantic residuals
    UniversalExpertSpec("lin_sharp", "linear", linear_hl=250.0, linear_l2=1.0),
    UniversalExpertSpec("lin_fast", "linear", linear_hl=500.0, linear_l2=2.5),
    UniversalExpertSpec("lin_med", "linear", linear_hl=1600.0, linear_l2=6.0),
    # Scale 3: Exact Pseudo-Huber local IRLS stacked ON TOP of linear semantic residuals
    UniversalExpertSpec(
        "local_on_lin_sharp", "local_on_linear", linear_hl=250.0, linear_l2=1.0, local_hl=150.0, kappa=22.0, lam=1.2
    ),
    UniversalExpertSpec(
        "local_on_lin_med", "local_on_linear", linear_hl=1600.0, linear_l2=6.0, local_hl=600.0, kappa=14.0, lam=1.5
    ),
    # Raw & global-anchored local + unanchored escape experts
    UniversalExpertSpec("local_raw_sharp_fast", "local", global_hl=0.0, local_hl=200.0, kappa=25.0, lam=0.8),
    UniversalExpertSpec("local_hier_mid_med", "local", global_hl=500.0, local_hl=500.0, kappa=15.0, lam=1.2),
    UniversalExpertSpec("escape_fast", "escape", local_hl=250.0, kappa=20.0, lam=1.0),
)


def _fit_linear_residual_binary(
    phi_ref: np.ndarray,
    phi_sq_ref: np.ndarray,
    m0_ref: np.ndarray,
    y_ref: np.ndarray,
    t_ref: np.ndarray,
    half_life: float = 500.0,
    lam_w: float = 2.5,
    lam_a: float = 2.0,
    lam_b: float = 0.5,
    init_state: tuple[np.ndarray, float, float] | None = None,
    n_newton: int = 1,
    n_cg: int = 5,
) -> tuple[np.ndarray, float, float]:
    """Recency-weighted Ridge-Logistic linear semantic residual anchored at frozen ``m0``.

    Minimizes the strictly convex objective over ``(w, a, b)``:
        sum_i wt_i * BCE(y_i, a * m0_i + b + w^T phi_i)
        + 0.5 * lam_w * ||w||^2 + 0.5 * lam_a * (a - 1)^2 + 0.5 * lam_b * b^2

    Uses Jacobi-preconditioned Newton-CG in pure NumPy. Warm-starting from the previous
    batch converges in 1 Newton step; passing ``init_state=None`` with ``n_newton=5``
    refits strictly from scratch for exact ``evict(sample_ids)`` unlearning.
    """
    n, d = phi_ref.shape
    if n < 20:
        return np.zeros(d, dtype=np.float32), 1.0, 0.0

    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t_ref))
    wt = np.exp(-decay * np.maximum(t_now - t_ref, 0.0)).astype(np.float64)
    if float(wt.sum()) < 1e-9:
        return np.zeros(d, dtype=np.float32), 1.0, 0.0

    X = np.asarray(phi_ref, dtype=np.float32)
    X2 = np.asarray(phi_sq_ref, dtype=np.float32)
    m0 = np.asarray(m0_ref, dtype=np.float64)
    y = np.asarray(y_ref, dtype=np.float64)

    if init_state is None:
        w = np.zeros(d, dtype=np.float64)
        a = 1.0
        b = 0.0
    else:
        w = np.asarray(init_state[0], dtype=np.float64).copy()
        a = float(init_state[1])
        b = float(init_state[2])

    for _ in range(n_newton):
        z = (X @ w.astype(np.float32)).astype(np.float64) + a * m0 + b
        p = sigmoid(z)
        diff = wt * (p - y)
        s = np.maximum(wt * p * (1.0 - p), 1e-8)

        gw = (X.T @ diff.astype(np.float32)).astype(np.float64) + lam_w * w
        ga = float(np.dot(diff, m0)) + lam_a * (a - 1.0)
        gb = float(np.sum(diff)) + lam_b * b
        if float(np.dot(gw, gw)) + ga * ga + gb * gb < 1e-10:
            break

        s32 = s.astype(np.float32)
        inv_dw = 1.0 / np.maximum((s32 @ X2).astype(np.float64) + lam_w, 1e-8)
        inv_da = 1.0 / max(float(np.dot(s, m0 * m0)) + lam_a, 1e-8)
        inv_db = 1.0 / max(float(np.sum(s)) + lam_b, 1e-8)

        dw = np.zeros(d, dtype=np.float64)
        da = 0.0
        db = 0.0
        rw, ra, rb = -gw, -ga, -gb
        zw, za, zb = rw * inv_dw, ra * inv_da, rb * inv_db
        pw, pa, pb = zw.copy(), za, zb
        rz_old = float(np.dot(rw, zw) + ra * za + rb * zb)

        for _ in range(n_cg):
            if rz_old < 1e-12:
                break
            u = (X @ pw.astype(np.float32)).astype(np.float64) + pa * m0 + pb
            su = s * u
            hpw = (X.T @ su.astype(np.float32)).astype(np.float64) + lam_w * pw
            hpa = float(np.dot(su, m0)) + lam_a * pa
            hpb = float(np.sum(su)) + lam_b * pb
            pHp = float(np.dot(pw, hpw) + pa * hpa + pb * hpb)
            if pHp <= 1e-12:
                break
            alpha = rz_old / pHp
            dw += alpha * pw
            da += alpha * pa
            db += alpha * pb
            rw -= alpha * hpw
            ra -= alpha * hpa
            rb -= alpha * hpb
            zw, za, zb = rw * inv_dw, ra * inv_da, rb * inv_db
            rz_new = float(np.dot(rw, zw) + ra * za + rb * zb)
            beta = rz_new / max(rz_old, 1e-15)
            pw = zw + beta * pw
            pa = za + beta * pa
            pb = zb + beta * pb
            rz_old = rz_new

        step_norm = math.sqrt(float(np.dot(dw, dw)) + da * da + db * db)
        scale = min(1.0, 3.0 / max(step_norm, 1e-12))
        w = w + scale * dw
        a = float(np.clip(a + scale * da, 0.1, 4.0))
        b = float(np.clip(b + scale * db, -6.0, 6.0))

    return w.astype(np.float32), a, b


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    z = np.asarray(logits, dtype=np.float64)
    z_max = np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z - z_max, -60.0, 0.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def _normalize_rows(X: np.ndarray) -> np.ndarray:
    """L2-normalize rows to unit length in float32."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[:, None]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, np.float32(1e-8))


def _exact_topk_cosine(
    Q: np.ndarray,
    Ref: np.ndarray,
    k: int = 64,
    bs: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact top-k cosine similarity retrieval for unit-normalized matrices."""
    nq, nref = Q.shape[0], Ref.shape[0]
    kk = min(k, nref)
    idx_out = np.empty((nq, kk), dtype=np.int32)
    sim_out = np.empty((nq, kk), dtype=np.float32)
    for s in range(0, nq, bs):
        e = min(s + bs, nq)
        m = e - s
        S = Q[s:e] @ Ref.T  # (m, nref)
        if kk >= nref:
            cands = np.broadcast_to(np.arange(nref, dtype=np.int32)[None, :], (m, nref))
        else:
            cands = np.argpartition(-S, kk - 1, axis=1)[:, :kk].astype(np.int32)
        rows = np.arange(m)[:, None]
        idx_out[s:e] = cands
        sim_out[s:e] = S[rows, cands].astype(np.float32)
    return idx_out, sim_out


def _exact_topk_euclidean(
    Q: np.ndarray,
    Ref: np.ndarray,
    k: int = 64,
    bs: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact top-k dimension-normalized squared Euclidean distance retrieval."""
    nq, nref = Q.shape[0], Ref.shape[0]
    kk = min(k, nref)
    dim = max(Q.shape[1], 1)
    sq_ref = np.sum(Ref * Ref, axis=1)
    idx_out = np.empty((nq, kk), dtype=np.int32)
    d2_out = np.empty((nq, kk), dtype=np.float32)
    for s in range(0, nq, bs):
        e = min(s + bs, nq)
        m = e - s
        Qq = Q[s:e]
        sq_q = np.sum(Qq * Qq, axis=1)
        D2 = np.maximum(sq_q[:, None] + sq_ref[None, :] - 2.0 * (Qq @ Ref.T), 0.0) / dim
        if kk >= nref:
            cands = np.broadcast_to(np.arange(nref, dtype=np.int32)[None, :], (m, nref))
        else:
            cands = np.argpartition(D2, kk - 1, axis=1)[:, :kk].astype(np.int32)
        rows = np.arange(m)[:, None]
        idx_out[s:e] = cands
        d2_out[s:e] = D2[rows, cands].astype(np.float32)
    return idx_out, d2_out


def exact_multiclass_irls_step(
    W: np.ndarray,
    y_nb: np.ndarray,
    m_nb: np.ndarray,
    n_classes: int,
    lam: float = 1.0,
    n_iter: int = 5,
    clip_r: float = 9.0,
    tau: float = 1.5,
) -> np.ndarray:
    """Vectorized damped multiclass local-likelihood IRLS with Pseudo-Huber prior.

    Solves for each query row ``q``:
        min_{r in R^C} sum_i W_{q,i} * CE(y_{q,i}, m_{q,i} + r)
                       + lam * tau^2 * sum_c (sqrt(1 + (r_c / tau)^2) - 1)

    Uses diagonal softmax Fisher information ``sum_i W_{q,i} * p_{q,i,c} * (1 - p_{q,i,c})``
    plus exact Pseudo-Huber curvature, with zero-sum centering at every iteration for
    identifiability. Automatically batches queries when ``nq * k * C`` is large.

    Parameters
    ----------
    W : ndarray of shape (nq, k)
        Nonnegative neighbor kernel weights.
    y_nb : ndarray of shape (nq, k)
        Integer class labels in ``0..n_classes-1``.
    m_nb : ndarray of shape (nq, k, n_classes)
        Base model (or globally recalibrated) class logits for each neighbor.
    n_classes : int
        Number of classes ``C``.
    lam : float, default=1.0
        Pseudo-Huber shrinkage strength.
    n_iter : int, default=5
        Number of damped Newton iterations.
    clip_r : float, default=9.0
        Maximum absolute per-class logit residual.
    tau : float, default=1.5
        Pseudo-Huber linear-transition scale.

    Returns
    -------
    r : ndarray of shape (nq, n_classes)
        Zero-sum centered local logit residual vector per query.
    """
    nq, k = W.shape
    C = int(n_classes)
    if nq == 0:
        return np.zeros((0, C), dtype=np.float64)

    # Batch over queries to cap peak temporary tensor size around ~32 MB
    max_elems = 4_000_000
    bs = max(1, min(nq, max_elems // max(k * C, 1)))
    r_out = np.zeros((nq, C), dtype=np.float64)
    inv_t2 = 1.0 / max(tau * tau, 1e-6)
    y_int = np.asarray(y_nb, dtype=np.int64)

    for s in range(0, nq, bs):
        e = min(s + bs, nq)
        m = e - s
        Wb = np.asarray(W[s:e], dtype=np.float64)       # (m, k)
        yb = y_int[s:e]                                  # (m, k)
        mb = np.asarray(m_nb[s:e], dtype=np.float64)     # (m, k, C)

        # Precompute weighted empirical class counts Wy[q, c] = sum_{i: y_qi == c} W_{q,i}
        Wy = np.zeros((m, C), dtype=np.float64)
        rows = np.broadcast_to(np.arange(m)[:, None], (m, k))
        np.add.at(Wy, (rows, yb), Wb)

        r = np.zeros((m, C), dtype=np.float64)
        for _ in range(n_iter):
            z = mb + r[:, None, :]                       # (m, k, C)
            z -= np.max(z, axis=-1, keepdims=True)
            exp_z = np.exp(np.clip(z, -60.0, 0.0))
            p = exp_z / np.sum(exp_z, axis=-1, keepdims=True)  # (m, k, C)

            # Weighted expected probabilities & diagonal Fisher info
            Wp = np.einsum("qk,qkc->qc", Wb, p)
            Wh = np.einsum("qk,qkc->qc", Wb, np.maximum(p * (1.0 - p), 1e-4))

            sv = np.sqrt(1.0 + (r * r) * inv_t2)
            g_prior = lam * r / sv
            h_prior = lam / (sv * sv * sv)

            g = (Wy - Wp) - g_prior
            h = Wh + h_prior + 1e-4
            step = np.clip(g / h, -3.0, 3.0)
            r = np.clip(r + step, -clip_r, clip_r)
            r -= np.mean(r, axis=-1, keepdims=True)
        r_out[s:e] = r
    return r_out


def _fit_global_recal_multiclass(
    m0: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    half_life: float,
    n_classes: int,
    init_a: float = 1.0,
    init_b: np.ndarray | None = None,
    l2_a: float = 1e-2,
    l2_b: float = 1e-2,
) -> tuple[float, np.ndarray]:
    """Recency-weighted online temperature + class-bias recalibration ``a * m0 + b``."""
    C = int(n_classes)
    if init_b is None:
        b = np.zeros(C, dtype=np.float64)
    else:
        b = np.asarray(init_b, dtype=np.float64).copy()
    if len(y) < 20:
        return 1.0, np.zeros(C, dtype=np.float64)

    decay = math.log(2.0) / max(half_life, 1.0)
    t_now = float(np.max(t))
    w = np.exp(-decay * np.maximum(t_now - t, 0.0)).astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return 1.0, np.zeros(C, dtype=np.float64)
    w /= w_sum

    y_int = np.asarray(y, dtype=np.int64)
    a = float(init_a)

    # Precompute weighted empirical label frequencies and weighted true-class logit
    wy = np.zeros(C, dtype=np.float64)
    np.add.at(wy, y_int, w)
    m0_true = m0[np.arange(len(y_int)), y_int]

    for _ in range(20):
        z = a * m0 + b[None, :]
        p = _softmax(z)

        # 1) Diagonal Newton step on class bias b
        wp = w @ p  # (C,)
        wh = w @ np.maximum(p * (1.0 - p), 1e-5)  # (C,)
        gb = (wp - wy) + l2_b * b
        hb = wh + l2_b + 1e-5
        db = np.clip(gb / hb, -1.5, 1.5)
        b = np.clip(b - db, -6.0, 6.0)
        b -= float(np.mean(b))

        # 2) Scalar Newton step on temperature scale a
        z = a * m0 + b[None, :]
        p = _softmax(z)
        Em = np.sum(p * m0, axis=1)
        Em2 = np.sum(p * (m0 * m0), axis=1)
        var_m = np.maximum(Em2 - Em * Em, 1e-6)
        ga = float(np.sum(w * (Em - m0_true))) + l2_a * (a - 1.0)
        ha = float(np.sum(w * var_m)) + l2_a + 1e-5
        da = float(np.clip(ga / ha, -0.5, 0.5))
        a = float(np.clip(a - da, 0.1, 4.0))

        if abs(da) + float(np.max(np.abs(db))) < 1e-9:
            break

    return a, b


class RepresentationAdapter:
    """Universal Residual Memory Adapter for ANY frozen pretrained model ``(phi(x), m0(x))``.

    Parameters
    ----------
    task : {"binary", "multiclass", "regression"}, default="multiclass"
        Prediction task.
    n_classes : int, optional
        Number of classes when ``task="multiclass"``. Inferred from ``m0.shape[1]`` on
        first call if omitted.
    metric : {"cosine", "euclidean"}, default="cosine"
        Similarity geometry in representation space ``phi``.
        Use ``"cosine"`` for neural/VLM/LLM embeddings (L2-normalized internally) and
        ``"euclidean"`` for tabular features or unnormalized spaces where norm matters.
    window_size : int, default=5000
        Maximum number of recent labeled observations kept in sliding memory.
    k_neighbors : int, default=64
        Number of top representation-space neighbors retrieved per query.
    n_irls : int, default=5
        Number of vectorized Pseudo-Huber IRLS iterations (binary & multiclass).
    meta_eta : float, default=0.15
        SafeBayes tempering learning rate for Discounted Fixed-Share aggregation.
    meta_forgetting : float, default=0.996
        Per-sample exponential discounting factor in meta-weight updates.
    fixed_share_rate : float, default=1e-4
        Per-sample Fixed-Share switching hazard (batch-size invariant).
    min_mem_size : int, default=16
        Minimum stored rows before activating local/global adaptation (falls back to
        frozen base before reaching ``min_mem_size``).
    ood_cosine_floor : float, default=0.20
        For ``metric="cosine"``, queries whose maximum neighbor cosine similarity falls
        below this floor have local residuals smoothly damped toward zero.
    experts : tuple of UniversalExpertSpec, optional
        Custom multi-horizon expert bank; defaults to ``UNIVERSAL_3SCALE_EXPERTS`` when
        ``include_linear_residual=True`` (for ``task="binary"``) else
        ``UNIVERSAL_DEFAULT_EXPERTS``.
    include_linear_residual : bool, default=False
        When ``True`` (binary tasks), enables the 3-scale hierarchy
        (Frozen -> Global -> Frozen-Anchored Linear Semantic Residual -> Local IRLS)
        using ``UNIVERSAL_3SCALE_EXPERTS`` and sharper SafeBayes concentration
        (``meta_eta=0.45``, ``meta_forgetting=0.9985``, ``fixed_share_rate=2e-4``)
        unless explicitly overridden.
    """

    def __init__(
        self,
        task: str = "multiclass",
        n_classes: int | None = None,
        metric: str = "cosine",
        window_size: int = 5000,
        k_neighbors: int = 64,
        n_irls: int = 5,
        meta_eta: float | None = None,
        meta_forgetting: float | None = None,
        fixed_share_rate: float | None = None,
        min_mem_size: int = 16,
        ood_cosine_floor: float = 0.20,
        experts: tuple[UniversalExpertSpec, ...] | None = None,
        include_linear_residual: bool = False,
    ):
        if task not in ("binary", "multiclass", "regression"):
            raise ValueError(f"Unsupported task={task!r}; expected 'binary', 'multiclass', or 'regression'")
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"Unsupported metric={metric!r}; expected 'cosine' or 'euclidean'")
        if task == "multiclass" and n_classes is not None and n_classes < 2:
            raise ValueError(f"n_classes must be >= 2 for multiclass, got {n_classes}")
        if include_linear_residual and task != "binary":
            raise ValueError("include_linear_residual=True is currently supported for task='binary'")

        self.task = task
        self.n_classes: int | None = int(n_classes) if n_classes is not None else None
        self.metric = metric
        self.window_size = int(window_size)
        self.k_neighbors = int(k_neighbors)
        self.n_irls = int(n_irls)
        self.include_linear_residual = bool(include_linear_residual)
        if experts is not None:
            self.experts = experts
        elif self.include_linear_residual:
            self.experts = UNIVERSAL_3SCALE_EXPERTS
        else:
            self.experts = UNIVERSAL_DEFAULT_EXPERTS

        has_lin = any(e.kind in ("linear", "local_on_linear") for e in self.experts)
        if has_lin and task != "binary":
            raise ValueError("Linear residual experts ('linear', 'local_on_linear') require task='binary'")
        self.meta_eta = float(meta_eta if meta_eta is not None else (0.45 if has_lin else 0.15))
        self.meta_forgetting = float(
            meta_forgetting if meta_forgetting is not None else (0.9985 if has_lin else 0.996)
        )
        self.fixed_share_rate = float(
            fixed_share_rate if fixed_share_rate is not None else (2e-4 if has_lin else 1e-4)
        )
        self.min_mem_size = int(min_mem_size)
        self.ood_cosine_floor = float(ood_cosine_floor)
        self.enabled = True

        # Lazily allocated once embedding dimension D (and n_classes) are known
        self._dim: int | None = None
        self._phi: np.ndarray | None = None
        self._phi_sq: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._m0: np.ndarray | None = None
        self._t: np.ndarray | None = None
        self._ids: np.ndarray | None = None
        self._alive: np.ndarray | None = None
        self._meta_scores: np.ndarray | None = None  # per-row prequential expert scores for exact unlearning
        self._meta_valid: np.ndarray | None = None
        self._count = 0
        self._next_t = 0.0
        self._next_id = 0

        # Euclidean running standardization (fit lazily on first batch if metric == "euclidean")
        self._euclid_med: np.ndarray | None = None
        self._euclid_scale: np.ndarray | None = None

        # Global recalibration parameters per distinct global_hl
        self._global_hls = sorted({e.global_hl for e in self.experts if e.global_hl > 0.0})
        self.global_params_: dict[float, Any] = {}
        self._init_global_params()

        # Linear semantic residual parameters per distinct (linear_hl, linear_l2)
        self._linear_keys: list[tuple[float, float]] = sorted(
            {(e.linear_hl, e.linear_l2) for e in self.experts if e.kind in ("linear", "local_on_linear")}
        )
        self.linear_params_: dict[tuple[float, float], tuple[np.ndarray, float, float]] = {}

        # Meta-weights initialized with slight prior preference for frozen base (expert 0)
        self.expert_weights_ = self._initial_expert_weights()
        self.n_updates_ = 0
        self._reg_var_ema = 1.0

    def _initial_expert_weights(self) -> np.ndarray:
        n_exp = len(self.experts)
        init_w = np.ones(n_exp, dtype=np.float64)
        init_w[0] = 2.0
        return init_w / init_w.sum()

    def _init_global_params(self) -> None:
        self.global_params_ = {}
        for hl in self._global_hls:
            if self.task == "multiclass":
                C = self.n_classes if self.n_classes is not None else 0
                self.global_params_[hl] = (1.0, np.zeros(C, dtype=np.float64))
            else:
                self.global_params_[hl] = np.array([1.0, 0.0], dtype=np.float64)

    def _ensure_initialized(self, phi: np.ndarray, m0: np.ndarray) -> None:
        if self.task == "multiclass":
            if m0.ndim != 2:
                raise ValueError(f"Expected 2D logits (N, C) for multiclass, got shape {m0.shape}")
            if self.n_classes is None:
                self.n_classes = int(m0.shape[1])
                self._init_global_params()
            elif m0.shape[1] != self.n_classes:
                raise ValueError(f"Expected {self.n_classes} classes, got m0.shape[1]={m0.shape[1]}")

        if self._phi is None:
            self._dim = int(phi.shape[1])
            cap = self.window_size
            n_exp = len(self.experts)
            self._phi = np.empty((cap, self._dim), dtype=np.float32)
            if self._linear_keys:
                self._phi_sq = np.empty((cap, self._dim), dtype=np.float32)
            self._y = np.empty(cap, dtype=np.int64 if self.task == "multiclass" else np.float64)
            if self.task == "multiclass":
                assert self.n_classes is not None
                self._m0 = np.empty((cap, self.n_classes), dtype=np.float64)
            else:
                self._m0 = np.empty(cap, dtype=np.float64)
            self._t = np.empty(cap, dtype=np.float64)
            self._ids = np.empty(cap, dtype=np.int64)
            self._alive = np.zeros(cap, dtype=bool)
            self._meta_scores = np.zeros((cap, n_exp), dtype=np.float64)
            self._meta_valid = np.zeros(cap, dtype=bool)

            if self.metric == "euclidean":
                Xf = np.asarray(phi, dtype=np.float64)
                med = np.nanmedian(Xf, axis=0)
                med = np.where(np.isfinite(med), med, 0.0)
                mad = np.nanmedian(np.abs(Xf - med[None, :]), axis=0) * 1.4826
                std = np.nanstd(Xf, axis=0)
                sc = np.where(mad > 1e-6, mad, np.where(std > 1e-6, std, 1.0))
                self._euclid_med = med
                self._euclid_scale = sc
        elif phi.shape[1] != self._dim:
            raise ValueError(f"Expected phi dim {self._dim}, got {phi.shape[1]}")

    def _transform_phi(self, phi: np.ndarray) -> np.ndarray:
        X = np.asarray(phi, dtype=np.float32)
        if X.ndim == 1:
            X = X[:, None]
        if self.metric == "cosine":
            return _normalize_rows(X)
        assert self._euclid_med is not None and self._euclid_scale is not None
        Xf = np.asarray(X, dtype=np.float64)
        Xi = np.where(np.isfinite(Xf), Xf, self._euclid_med[None, :])
        Z = 3.0 * np.arcsinh(((Xi - self._euclid_med[None, :]) / self._euclid_scale[None, :]) / 3.0)
        return Z.astype(np.float32)

    def _format_m0(self, m0: np.ndarray) -> np.ndarray:
        arr = np.asarray(m0, dtype=np.float64)
        if self.task == "multiclass":
            if arr.ndim == 1:
                arr = arr[None, :]
            return arr
        return arr.ravel()

    def disable(self) -> "RepresentationAdapter":
        """Instant feature-flag rollback: returns exact frozen base predictions."""
        self.enabled = False
        return self

    def enable(self) -> "RepresentationAdapter":
        """Re-enable online residual memory adaptation."""
        self.enabled = True
        return self

    @property
    def n_stored(self) -> int:
        if self._alive is None or self._count == 0:
            return 0
        return int(np.sum(self._alive[: self._count]))

    def _active_view(self):
        if self._phi is None or self._count == 0:
            return None
        assert self._alive is not None and self._y is not None and self._m0 is not None and self._t is not None
        mask = self._alive[: self._count]
        if not np.any(mask):
            return None
        if np.all(mask):
            c = self._count
            return self._phi[:c], self._y[:c], self._m0[:c], self._t[:c]
        return (
            self._phi[: self._count][mask],
            self._y[: self._count][mask],
            self._m0[: self._count][mask],
            self._t[: self._count][mask],
        )

    def _base_pred(self, m0: np.ndarray) -> np.ndarray:
        if self.task == "binary":
            return sigmoid(m0)
        if self.task == "multiclass":
            return _softmax(m0)
        return m0.copy()

    def _apply_global(self, m0: np.ndarray, hl: float) -> np.ndarray:
        if self.task == "multiclass":
            a, b = self.global_params_[hl]
            return a * m0 + b
        ab = self.global_params_[hl]
        return ab[0] * m0 + ab[1]

    def _refit_global_recals(self, reset_init: bool = False) -> None:
        view = self._active_view()
        if view is None:
            self._init_global_params()
            return
        _, y_ref, m0_ref, t_ref = view
        for hl in self._global_hls:
            if self.task == "binary":
                init_ab = np.array([1.0, 0.0], dtype=np.float64) if reset_init else self.global_params_[hl]
                self.global_params_[hl] = _fit_global_recal_binary(m0_ref, y_ref, t_ref, hl, init_ab)
            elif self.task == "multiclass":
                assert self.n_classes is not None
                if reset_init:
                    ia, ib = 1.0, np.zeros(self.n_classes, dtype=np.float64)
                else:
                    ia, ib = self.global_params_[hl]
                self.global_params_[hl] = _fit_global_recal_multiclass(
                    m0_ref, y_ref, t_ref, hl, self.n_classes, init_a=ia, init_b=ib
                )
            else:
                self.global_params_[hl] = _fit_global_recal_regression(m0_ref, y_ref, t_ref, hl)

    def _compute_row_meta_scores(self, expert_preds: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute per-row per-expert score matrix of shape (m, n_exp) for SafeBayes updates."""
        n_exp = len(self.experts)
        m = len(y)
        if self.task == "binary":
            p_c = np.clip(expert_preds, 1e-6, 1.0 - 1e-6)  # (n_exp, m)
            ll = y[None, :] * np.log(p_c) + (1.0 - y[None, :]) * np.log(1.0 - p_c)
            return (self.meta_eta * ll).T  # (m, n_exp)
        if self.task == "multiclass":
            y_int = np.asarray(y, dtype=np.int64)
            # expert_preds has shape (n_exp, m, C)
            p_true = np.clip(expert_preds[:, np.arange(m), y_int], 1e-6, 1.0)
            return (self.meta_eta * np.log(p_true)).T  # (m, n_exp)
        # regression
        sq_err = (expert_preds - y[None, :]) ** 2  # (n_exp, m)
        batch_mse0 = float(np.mean(sq_err[0]))
        if self.n_updates_ == 0:
            self._reg_var_ema = max(batch_mse0, 1e-6)
        else:
            self._reg_var_ema = 0.9 * self._reg_var_ema + 0.1 * max(batch_mse0, 1e-6)
        eta = (0.5 * self.meta_eta) / max(self._reg_var_ema, 1e-6)
        return (-eta * sq_err).T  # (m, n_exp)

    def _apply_meta_scores(self, scores: np.ndarray) -> None:
        """Apply a batch of prequential expert scores (shape (m, n_exp)) to expert_weights_."""
        m, n_exp = scores.shape
        if m == 0:
            return
        w = self.expert_weights_.copy()
        rho = self.meta_forgetting
        eps = self.fixed_share_rate
        inv_n = eps / n_exp
        one_minus_eps = 1.0 - eps
        for i in range(m):
            lw = rho * np.log(np.maximum(w, 1e-15)) + scores[i]
            lw -= float(np.max(lw))
            ww = np.exp(lw)
            ww /= float(np.sum(ww))
            w = one_minus_eps * ww + inv_n
        self.expert_weights_ = w

    def _replay_meta_weights_exact(self) -> None:
        """Recompute expert_weights_ strictly from surviving alive rows (exact unlearning)."""
        self.expert_weights_ = self._initial_expert_weights()
        if self._alive is None or self._meta_scores is None or self._meta_valid is None or self._count == 0:
            return
        mask = self._alive[: self._count] & self._meta_valid[: self._count]
        if not np.any(mask):
            return
        scores = self._meta_scores[: self._count][mask]
        # Replay row-by-row with exact Fixed-Share dynamics (fast: ~0.05 ms per 1000 rows)
        w = self.expert_weights_.copy()
        rho = self.meta_forgetting
        eps = self.fixed_share_rate
        n_exp = len(self.experts)
        inv_n = eps / n_exp
        one_minus_eps = 1.0 - eps
        for i in range(scores.shape[0]):
            lw = rho * np.log(np.maximum(w, 1e-15)) + scores[i]
            lw -= float(np.max(lw))
            ww = np.exp(lw)
            ww /= float(np.sum(ww))
            w = one_minus_eps * ww + inv_n
        self.expert_weights_ = w

    def _compact_and_append(
        self,
        phi_t: np.ndarray,
        y: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray,
        sample_ids: np.ndarray,
        meta_scores: np.ndarray | None,
    ) -> None:
        assert (
            self._phi is not None
            and self._y is not None
            and self._m0 is not None
            and self._t is not None
            and self._ids is not None
            and self._alive is not None
            and self._meta_scores is not None
            and self._meta_valid is not None
        )
        m = len(y)
        if m == 0:
            return
        cap = self.window_size
        has_scores = meta_scores is not None

        if m >= cap:
            s = m - cap
            self._phi[:] = phi_t[s:]
            if self._phi_sq is not None:
                self._phi_sq[:] = phi_t[s:] * phi_t[s:]
            self._y[:] = y[s:]
            self._m0[:] = m0[s:]
            self._t[:] = t[s:]
            self._ids[:] = sample_ids[s:]
            self._alive[:] = True
            if has_scores:
                assert meta_scores is not None
                self._meta_scores[:] = meta_scores[s:]
                self._meta_valid[:] = True
            else:
                self._meta_scores[:] = 0.0
                self._meta_valid[:] = False
            self._count = cap
            return

        if self._count + m > cap:
            alive_mask = self._alive[: self._count]
            n_alive = int(np.sum(alive_mask))
            keep_old = min(n_alive, cap - m)
            if keep_old > 0:
                idx_alive = np.flatnonzero(alive_mask)[-keep_old:]
                self._phi[:keep_old] = self._phi[idx_alive]
                if self._phi_sq is not None:
                    self._phi_sq[:keep_old] = self._phi_sq[idx_alive]
                self._y[:keep_old] = self._y[idx_alive]
                self._m0[:keep_old] = self._m0[idx_alive]
                self._t[:keep_old] = self._t[idx_alive]
                self._ids[:keep_old] = self._ids[idx_alive]
                self._meta_scores[:keep_old] = self._meta_scores[idx_alive]
                self._meta_valid[:keep_old] = self._meta_valid[idx_alive]
                self._alive[:keep_old] = True
            self._alive[keep_old:] = False
            self._meta_valid[keep_old:] = False
            self._count = keep_old

        c = self._count
        self._phi[c : c + m] = phi_t
        if self._phi_sq is not None:
            self._phi_sq[c : c + m] = phi_t * phi_t
        self._y[c : c + m] = y
        self._m0[c : c + m] = m0
        self._t[c : c + m] = t
        self._ids[c : c + m] = sample_ids
        self._alive[c : c + m] = True
        if has_scores:
            assert meta_scores is not None
            self._meta_scores[c : c + m] = meta_scores
            self._meta_valid[c : c + m] = True
        else:
            self._meta_scores[c : c + m] = 0.0
            self._meta_valid[c : c + m] = False
        self._count = c + m

    def _refit_linear_residuals(self, reset_init: bool = False) -> None:
        if not self._linear_keys:
            return
        view = self._active_view()
        if view is None or self.task != "binary" or self._phi_sq is None or self._alive is None:
            self.linear_params_ = {}
            return
        phi_ref, y_ref, m0_ref, t_ref = view
        mask = self._alive[: self._count]
        phi_sq_ref = self._phi_sq[: self._count] if np.all(mask) else self._phi_sq[: self._count][mask]
        for key in self._linear_keys:
            hl, lam_w = key
            init_state = None if reset_init else self.linear_params_.get(key)
            n_newton = 5 if init_state is None else 1
            self.linear_params_[key] = _fit_linear_residual_binary(
                phi_ref,
                phi_sq_ref,
                m0_ref,
                y_ref,
                t_ref,
                half_life=hl,
                lam_w=lam_w,
                init_state=init_state,
                n_newton=n_newton,
                n_cg=5,
            )

    def _apply_linear(self, phi_t: np.ndarray, m0: np.ndarray, key: tuple[float, float]) -> np.ndarray:
        st = self.linear_params_.get(key)
        if st is None:
            return m0.copy()
        w, a, b = st
        return (phi_t @ w).astype(np.float64) + a * m0 + b

    def evict(self, sample_ids: np.ndarray | list[int], replay_meta: bool = True) -> int:
        """Exact O(W) selective unlearning of specific sample IDs.

        Removes all target rows from memory, refits global recalibrators and linear
        semantic residuals from scratch on the surviving rows, and (when
        ``replay_meta=True``) replays SafeBayes meta-weights strictly over surviving
        rows so evicted rows leave zero residual state anywhere in the adapter.
        """
        if self._alive is None or self._ids is None or self._count == 0:
            return 0
        id_set = np.asarray(sample_ids, dtype=np.int64)
        hit = self._alive[: self._count] & np.isin(self._ids[: self._count], id_set)
        n_removed = int(np.sum(hit))
        if n_removed > 0:
            self._alive[: self._count][hit] = False
            self._refit_global_recals(reset_init=True)
            self._refit_linear_residuals(reset_init=True)
            if replay_meta:
                self._replay_meta_weights_exact()
        return n_removed

    def _evaluate_experts(
        self,
        phi_t: np.ndarray,
        m0_q: np.ndarray,
        t_query: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        nq = phi_t.shape[0]
        n_exp = len(self.experts)
        if self.task == "multiclass":
            assert self.n_classes is not None
            expert_preds = np.empty((n_exp, nq, self.n_classes), dtype=np.float64)
        else:
            expert_preds = np.empty((n_exp, nq), dtype=np.float64)

        view = self._active_view()
        has_mem = view is not None and len(view[1]) >= self.min_mem_size

        idx = sim_or_d2 = dt = y_nb = m0_nb = ood_env = None
        phi_ref = m0_ref = None
        n_eff_out = np.zeros(nq, dtype=np.float64)
        dt_stale = 0.0

        if has_mem:
            phi_ref, y_ref, m0_ref, t_ref = view
            dt_stale = max(float(np.mean(t_query)) - float(np.max(t_ref)) - float(nq), 0.0)
            if self.metric == "cosine":
                idx, sim_or_d2 = _exact_topk_cosine(phi_t, phi_ref, k=self.k_neighbors)
                s_max = np.max(sim_or_d2, axis=1).astype(np.float64)
                ood_env = np.exp(-np.maximum(self.ood_cosine_floor - s_max, 0.0) * 6.0)
            else:
                idx, sim_or_d2 = _exact_topk_euclidean(phi_t, phi_ref, k=self.k_neighbors)
                d2_min = np.min(sim_or_d2, axis=1).astype(np.float64)
                ood_env = np.exp(-np.maximum(d2_min - 4.0, 0.0))
            dt = np.maximum(t_query[:, None] - t_ref[idx], 0.0).astype(np.float32)
            y_nb = y_ref[idx]
            m0_nb = m0_ref[idx]

        # Precompute globally recalibrated margins per unique global_hl
        cal_q: dict[float, np.ndarray] = {}
        cal_nb: dict[float, np.ndarray] = {}
        for hl in self._global_hls:
            cal_q[hl] = self._apply_global(m0_q, hl)
            if has_mem and m0_nb is not None:
                cal_nb[hl] = self._apply_global(m0_nb, hl)

        # Precompute linear semantic residual margins per unique (linear_hl, linear_l2)
        lin_q: dict[tuple[float, float], np.ndarray] = {}
        lin_nb: dict[tuple[float, float], np.ndarray] = {}
        if has_mem and self._linear_keys and phi_ref is not None and m0_ref is not None and idx is not None:
            for key in self._linear_keys:
                lin_q[key] = self._apply_linear(phi_t, m0_q, key)
                lin_all = self._apply_linear(phi_ref, m0_ref, key)
                lin_nb[key] = lin_all[idx]

        base_pred = self._base_pred(m0_q)
        dom_idx = int(np.argmax(self.expert_weights_))

        for ei, spec in enumerate(self.experts):
            if spec.kind == "frozen" or not has_mem:
                expert_preds[ei] = base_pred
                continue
            if spec.kind == "global":
                expert_preds[ei] = self._base_pred(cal_q[spec.global_hl])
                continue
            if spec.kind == "linear":
                expert_preds[ei] = sigmoid(lin_q[(spec.linear_hl, spec.linear_l2)])
                continue

            assert sim_or_d2 is not None and dt is not None and y_nb is not None and m0_nb is not None and ood_env is not None
            decay = np.float32(math.log(2.0) / max(spec.local_hl, 1.0))
            if self.metric == "cosine":
                S = np.float32(spec.kappa) * sim_or_d2 - decay * dt
            else:
                S = -np.float32(spec.kappa) * sim_or_d2 - decay * dt
            W = np.exp(np.clip(S - np.max(S, axis=1, keepdims=True), -30.0, 0.0)).astype(np.float64)

            if spec.kind == "escape":
                w_sum = np.sum(W, axis=1)
                if self.task == "binary":
                    pred_loc = (np.sum(W * y_nb, axis=1) + spec.lam * 0.5) / (w_sum + spec.lam)
                    expert_preds[ei] = ood_env * pred_loc + (1.0 - ood_env) * base_pred
                elif self.task == "multiclass":
                    assert self.n_classes is not None
                    C = self.n_classes
                    Wy = np.zeros((nq, C), dtype=np.float64)
                    rows = np.broadcast_to(np.arange(nq)[:, None], W.shape)
                    np.add.at(Wy, (rows, y_nb), W)
                    pred_loc = (Wy + spec.lam / C) / (w_sum[:, None] + spec.lam)
                    expert_preds[ei] = ood_env[:, None] * pred_loc + (1.0 - ood_env[:, None]) * base_pred
                else:
                    prior_reg = cal_q[self._global_hls[-1]] if self._global_hls else m0_q
                    pred_loc = (np.sum(W * y_nb, axis=1) + spec.lam * prior_reg) / (w_sum + spec.lam)
                    expert_preds[ei] = ood_env * pred_loc + (1.0 - ood_env) * prior_reg
            elif spec.kind == "local_on_linear":
                key = (spec.linear_hl, spec.linear_l2)
                r = exact_local_irls_step(W, y_nb, lin_nb[key], lam=spec.lam, n_iter=self.n_irls)
                expert_preds[ei] = sigmoid(lin_q[key] + r * ood_env)
            else:
                m_base_q = cal_q[spec.global_hl] if spec.global_hl > 0.0 else m0_q
                m_base_nb = cal_nb[spec.global_hl] if spec.global_hl > 0.0 else m0_nb

                if self.task == "binary":
                    r = exact_local_irls_step(W, y_nb, m_base_nb, lam=spec.lam, n_iter=self.n_irls)
                    expert_preds[ei] = sigmoid(m_base_q + r * ood_env)
                elif self.task == "multiclass":
                    assert self.n_classes is not None
                    r = exact_multiclass_irls_step(
                        W, y_nb, m_base_nb, self.n_classes, lam=spec.lam, n_iter=self.n_irls
                    )
                    expert_preds[ei] = _softmax(m_base_q + r * ood_env[:, None])
                else:
                    r = np.sum(W * (y_nb - m_base_nb), axis=1) / (np.sum(W, axis=1) + spec.lam)
                    expert_preds[ei] = m_base_q + r * ood_env

            if ei == dom_idx:
                w_sum = np.sum(W, axis=1)
                w_sq = np.sum(W * W, axis=1) + 1e-12
                n_eff_out = (w_sum * w_sum) / w_sq

        diag = {
            "n_eff": n_eff_out,
            "dt_stale": dt_stale,
            "top_idx": idx[:, :5] if idx is not None else None,
            "top_sim_or_d2": sim_or_d2[:, :5] if sim_or_d2 is not None else None,
        }
        return expert_preds, diag

    def _combine_experts(self, expert_preds: np.ndarray) -> np.ndarray:
        if self.task == "multiclass":
            return np.tensordot(self.expert_weights_, expert_preds, axes=([0], [0]))
        return np.asarray(self.expert_weights_ @ expert_preds, dtype=np.float64)

    def predict_with_diagnostics(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Predict adapted probabilities/values with full regime and neighborhood diagnostics."""
        phi_arr = np.asarray(phi, dtype=np.float32)
        if phi_arr.ndim == 1:
            phi_arr = phi_arr[:, None]
        m0_q = self._format_m0(m0)
        nq = phi_arr.shape[0]
        if m0_q.shape[0] != nq:
            raise ValueError(f"Mismatched batch sizes: phi has {nq} rows, m0 has {m0_q.shape[0]} rows")

        base_pred = self._base_pred(m0_q)
        if not self.enabled or self._phi is None:
            return base_pred, {
                "enabled": self.enabled,
                "m0": m0_q,
                "base_pred": base_pred,
                "expert_weights": self.report_weights(),
                "dominant_expert": self.experts[int(np.argmax(self.expert_weights_))].name,
            }

        phi_t = self._transform_phi(phi_arr)
        if t is None:
            t_query = self._next_t + np.arange(nq, dtype=np.float64)
        elif np.ndim(t) == 0:
            t_query = np.full(nq, float(t), dtype=np.float64)
        else:
            t_query = np.asarray(t, dtype=np.float64).ravel()

        expert_preds, diag = self._evaluate_experts(phi_t, m0_q, t_query)
        pred = self._combine_experts(expert_preds)

        return pred, {
            "enabled": True,
            "m0": m0_q,
            "base_pred": base_pred,
            "delta_pred": pred - base_pred,
            "expert_preds": expert_preds,
            "expert_weights": self.report_weights(),
            "dominant_expert": self.experts[int(np.argmax(self.expert_weights_))].name,
            "n_eff": diag["n_eff"],
            "dt_stale": diag["dt_stale"],
            "top_neighbor_idx": diag["top_idx"],
            "top_neighbor_sim_or_d2": diag["top_sim_or_d2"],
            "t_query": t_query,
        }

    def predict_proba(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Predict calibrated class probabilities: (N, 2) for binary, (N, C) for multiclass."""
        if self.task == "regression":
            raise ValueError("predict_proba is not valid for task='regression'")
        out, _ = self.predict_with_diagnostics(phi, m0, t=t)
        if self.task == "binary":
            p1 = np.clip(out, 1e-12, 1.0 - 1e-12)
            return np.column_stack([1.0 - p1, p1])
        p = np.clip(out, 1e-12, 1.0)
        return p / np.sum(p, axis=-1, keepdims=True)

    def predict(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        t: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Predict class labels (binary/multiclass) or scalar targets (regression)."""
        out, _ = self.predict_with_diagnostics(phi, m0, t=t)
        if self.task == "binary":
            return (out >= 0.5).astype(np.int64)
        if self.task == "multiclass":
            return np.argmax(out, axis=-1).astype(np.int64)
        return out

    def update(
        self,
        phi: np.ndarray,
        m0: np.ndarray,
        y: np.ndarray,
        t: np.ndarray | float | None = None,
        sample_ids: np.ndarray | list[int] | None = None,
        expert_preds: np.ndarray | None = None,
        update_meta: bool = True,
    ) -> np.ndarray:
        """Strictly causal prequential update: score experts BEFORE ingesting rows into memory.

        Returns
        -------
        assigned_ids : ndarray of int64
            Sample IDs stored in memory (pass to ``evict(sample_ids)`` for exact unlearning).
        """
        phi_arr = np.asarray(phi, dtype=np.float32)
        if phi_arr.ndim == 1:
            phi_arr = phi_arr[:, None]
        m0_obs = self._format_m0(m0)
        y_obs = np.asarray(y, dtype=np.int64 if self.task == "multiclass" else np.float64).ravel()
        m = len(y_obs)
        if m == 0:
            return np.empty(0, dtype=np.int64)
        if phi_arr.shape[0] != m or m0_obs.shape[0] != m:
            raise ValueError(
                f"Mismatched batch sizes: phi={phi_arr.shape[0]}, m0={m0_obs.shape[0]}, y={m}"
            )

        self._ensure_initialized(phi_arr, m0_obs)
        phi_t = self._transform_phi(phi_arr)

        if t is None:
            t_obs = self._next_t + np.arange(m, dtype=np.float64)
        elif np.ndim(t) == 0:
            t_obs = np.full(m, float(t), dtype=np.float64)
        else:
            t_obs = np.asarray(t, dtype=np.float64).ravel()
        self._next_t = max(self._next_t, float(np.max(t_obs)) + 1.0)

        if sample_ids is None:
            ids = np.arange(self._next_id, self._next_id + m, dtype=np.int64)
            self._next_id += m
        else:
            ids = np.asarray(sample_ids, dtype=np.int64).ravel()
            self._next_id = max(self._next_id, int(np.max(ids)) + 1)

        meta_scores = None
        if update_meta:
            if expert_preds is None:
                exp_p, _ = self._evaluate_experts(phi_t, m0_obs, t_obs)
            else:
                exp_p = np.asarray(expert_preds, dtype=np.float64)
            meta_scores = self._compute_row_meta_scores(exp_p, y_obs)
            self._apply_meta_scores(meta_scores)

        self._compact_and_append(phi_t, y_obs, m0_obs, t_obs, ids, meta_scores)
        self._refit_global_recals(reset_init=False)
        self._refit_linear_residuals(reset_init=False)
        self.n_updates_ += m
        return ids

    def report_weights(self) -> dict[str, float]:
        """Return current human-readable multi-horizon expert weights."""
        return {spec.name: round(float(w), 4) for spec, w in zip(self.experts, self.expert_weights_)}
