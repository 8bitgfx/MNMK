"""Fast Mechanistic Diagnostic for Socrates Round 1 Questions.

Tests on `electricity` (10k stream rows):
  1. Why Embed/Cos collapsed to 92.4% global/frozen:
     - Compare emb.mean(axis=0) [192d] vs emb[0] [192d single estimator] vs
       concat_l2(emb) [1536d, zero cross-estimator misalignment] vs raw X [8d Euclid].
     - Measure effective rank, pairwise cosine similarity stats, and correlation with |m0|.
  2. Equal-data vs Context-budget comparison (LGBM vs TabPFN-v2):
     - Equal budget (n_train=2000 for BOTH LGBM and TabPFN-v2)
     - Larger TabPFN context (n_ctx=4000) vs Full LGBM (n_train=7702)
  3. Three-mode Exact Unlearning Audit:
     - (a) Within-capacity immediate eviction vs Clean Oracle
     - (b) Within-capacity INTERLEAVED eviction (clean1 -> poison -> clean2 -> evict) vs Clean Oracle
     - (c) Capacity-overflow eviction vs Clean-Surviving Oracle
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from residual_memory_adapter import RepresentationAdapter, ResidualMemoryAdapter, binary_logloss, sigmoid
from tfm_models import RobustRawNormalizer, fit_lgb_binary, l2_norm, proba_to_margin

OUT_DIR = Path(__file__).resolve().parent


def _df_to_numpy(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    df = df.copy()
    cat_cols: list[int] = []
    for i, c in enumerate(df.columns):
        dt = str(df[c].dtype)
        if dt in ("category", "object", "string", "bool"):
            df[c] = df[c].astype("category").cat.codes.astype(np.float32)
            cat_cols.append(i)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
    return df.to_numpy(dtype=np.float32), cat_cols


def emb_stats(E: np.ndarray, m0: np.ndarray) -> dict[str, float]:
    En = l2_norm(E)
    sub = En[:500]
    S = sub @ sub.T
    iu = np.triu_indices(len(sub), k=1)
    # Effective rank (Shannon entropy of normalized singular values) of centered E
    Ec = En[:1000] - En[:1000].mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Ec, compute_uv=False)
    p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    # Variance explained of En by 1D m0
    m0c = (m0[:1000] - m0[:1000].mean())[:, None]
    denom = float(np.sum(m0c * m0c)) + 1e-12
    beta = (m0c.T @ Ec) / denom
    r2_m0 = float(np.sum((m0c @ beta) ** 2) / max(float(np.sum(Ec * Ec)), 1e-12))
    return {
        "dim": int(E.shape[1]),
        "mean_pair_cos": round(float(np.mean(S[iu])), 4),
        "p90_pair_cos": round(float(np.quantile(S[iu], 0.90)), 4),
        "std_pair_cos": round(float(np.std(S[iu])), 4),
        "eff_rank": round(eff_rank, 2),
        "r2_explained_by_m0": round(r2_m0, 4),
    }


def main() -> None:
    d = fetch_openml(data_id=151, as_frame=True, parser="liac-arff")
    X, cats = _df_to_numpy(d.data)
    y = (d.target.astype(str).str.upper() == "UP").astype(np.float64).to_numpy()

    n_init = int(len(y) * 0.20)  # 9062
    es = int(0.85 * n_init)      # 7702
    batch_size = 250
    n_stream = 10000
    n_end = n_init + n_stream
    X_init, y_init = X[:n_init], y[:n_init]
    val_X, val_y = X_init[es:], y_init[es:]
    val_t = np.arange(es, n_init, dtype=np.float64)

    # --- PART 1: Embedding Geometry Diagnostic ---
    print("=== PART 1: Embedding Geometry Diagnostic (n_ctx=2000) ===", flush=True)
    clf2k = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device="cuda", fit_mode="fit_with_cache", random_state=42
    )
    clf2k.fit(X_init[es - 2000 : es], y_init[es - 2000 : es].astype(int))

    # Precompute val + stream predictions & full (8, N, 192) embeddings in batches
    val_m0 = proba_to_margin(clf2k.predict_proba(val_X)[:, 1])
    val_emb_all = clf2k.get_embeddings(val_X).astype(np.float32)  # (8, n_val, 192)

    stream_X = X[n_init:n_end]
    stream_y = y[n_init:n_end]
    m0_list, emb_list = [], []
    for s in range(0, len(stream_X), 500):
        Xb = stream_X[s : s + 500]
        m0_list.append(proba_to_margin(clf2k.predict_proba(Xb)[:, 1]))
        emb_list.append(clf2k.get_embeddings(Xb).astype(np.float32))
    stream_m0 = np.concatenate(m0_list)
    stream_emb_all = np.concatenate(emb_list, axis=1)  # (8, 10000, 192)

    # Check cross-estimator alignment: cosine similarity of same sample across estimator 0 vs 1
    e0_n = l2_norm(stream_emb_all[0, :500])
    e1_n = l2_norm(stream_emb_all[1, :500])
    cross_est_cos = float(np.mean(np.sum(e0_n * e1_n, axis=1)))
    print(f"Cross-estimator cosine(est0, est1) on SAME sample: {cross_est_cos:.4f}", flush=True)

    def make_concat(E_all: np.ndarray) -> np.ndarray:
        parts = [l2_norm(E_all[i]) for i in range(E_all.shape[0])]
        return np.hstack(parts).astype(np.float32)

    def make_mean(E_all: np.ndarray) -> np.ndarray:
        return E_all.mean(axis=0).astype(np.float32)

    # Centered cosine (subtract val mean before L2 norm -> removes anisotropy cone!)
    mean_vec_e0 = val_emb_all[0].mean(axis=0, keepdims=True)
    mean_vec_cat = make_concat(val_emb_all).mean(axis=0, keepdims=True)

    reps = {
        "emb_mean_192": (make_mean(val_emb_all), make_mean(stream_emb_all), "cosine"),
        "emb_single0_192": (val_emb_all[0], stream_emb_all[0], "cosine"),
        "emb_single0_centered": (val_emb_all[0] - mean_vec_e0, stream_emb_all[0] - mean_vec_e0, "cosine"),
        "emb_concat_1536": (make_concat(val_emb_all), make_concat(stream_emb_all), "cosine"),
        "emb_concat_centered": (make_concat(val_emb_all) - mean_vec_cat, make_concat(stream_emb_all) - mean_vec_cat, "cosine"),
        "emb_single0_euclid": (val_emb_all[0], stream_emb_all[0], "euclidean"),
        "raw_X_euclid": (val_X, stream_X, "euclidean"),
    }

    part1 = {"cross_estimator_same_sample_cos": round(cross_est_cos, 4), "variants": {}}
    for rname, (v_phi, s_phi, metric) in reps.items():
        stats = emb_stats(s_phi, stream_m0)
        ad = RepresentationAdapter(task="binary", metric=metric, window_size=5000)
        ad.update(v_phi, val_m0, val_y, t=val_t, update_meta=False)
        ps = []
        for s in range(0, len(stream_X), batch_size):
            e = min(s + batch_size, len(stream_X))
            tb = np.arange(n_init + s, n_init + e, dtype=np.float64)
            p, diag = ad.predict_with_diagnostics(s_phi[s:e], stream_m0[s:e], t=tb)
            ps.append(p)
            ad.update(s_phi[s:e], stream_m0[s:e], stream_y[s:e], t=tb, expert_preds=diag.get("expert_preds"))
        p_all = np.concatenate(ps)
        ll = float(binary_logloss(stream_y, p_all))
        acc = float(np.mean((p_all >= 0.5) == stream_y))
        w = ad.report_weights()
        loc_esc_w = sum(v for k, v in w.items() if k.startswith("local_") or k.startswith("escape_"))
        part1["variants"][rname] = {
            "logloss": round(ll, 5),
            "acc": round(acc, 5),
            "local_escape_weight": round(loc_esc_w, 4),
            "stats": stats,
        }
        print(
            f"  {rname:22s} | LL={ll:.4f} | Acc={acc:.4f} | loc+esc_w={loc_esc_w:.3f} | "
            f"mean_cos={stats['mean_pair_cos']:.3f} | eff_rank={stats['eff_rank']:5.1f} | R2(m0)={stats['r2_explained_by_m0']:.3f}",
            flush=True,
        )

    # --- PART 2: Equal-Context Budget Comparison (2000 vs 4000 vs 7702) ---
    print("\n=== PART 2: Equal-Context Budget (LGBM vs TabPFN-v2) ===", flush=True)
    # LGBM on EXACT SAME 2000 rows as TabPFN-v2!
    lgb_2k = fit_lgb_binary(X_init[es - 2000 : es], y_init[es - 2000 : es], val_X, val_y, cats, seed=42)
    om_lgb_2k = ResidualMemoryAdapter(lgb_2k, X_init[es - 2000 : n_init], task="binary", cat_features=cats, window_size=5000, seed=42)
    om_lgb_2k.update(val_X, val_y, t=val_t, update_meta=False)

    # Also test LGBM (2k) wrapped in RepresentationAdapter (raw_X_euclid) -> isolates leaf-kernel vs Euclidean kernel!
    val_m0_lgb2k = lgb_2k.predict(val_X, raw_score=True)
    urma_lgb_2k = RepresentationAdapter(task="binary", metric="euclidean", window_size=5000)
    urma_lgb_2k.update(val_X, val_m0_lgb2k, val_y, t=val_t, update_meta=False)

    # TabPFN-v2 on n_ctx=4000
    clf4k = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device="cuda", fit_mode="fit_with_cache", random_state=42
    )
    clf4k.fit(X_init[es - 4000 : es], y_init[es - 4000 : es].astype(int))
    val_m0_4k = proba_to_margin(clf4k.predict_proba(val_X)[:, 1])
    urma_tab4k = RepresentationAdapter(task="binary", metric="euclidean", window_size=5000)
    urma_tab4k.update(val_X, val_m0_4k, val_y, t=val_t, update_meta=False)

    p_l2k_frz, p_l2k_rma, p_l2k_urma = [], [], []
    p_t4k_frz, p_t4k_urma = [], []
    for s in range(0, len(stream_X), batch_size):
        e = min(s + batch_size, len(stream_X))
        Xb, yb = stream_X[s:e], stream_y[s:e]
        tb = np.arange(n_init + s, n_init + e, dtype=np.float64)

        m0_l2k = lgb_2k.predict(Xb, raw_score=True)
        p_l2k_frz.append(sigmoid(m0_l2k))
        pl_r, dl_r = om_lgb_2k.predict_with_diagnostics(Xb, t=tb)
        p_l2k_rma.append(pl_r)
        om_lgb_2k.update(Xb, yb, t=tb, expert_preds=dl_r["expert_preds"])

        pl_u, dl_u = urma_lgb_2k.predict_with_diagnostics(Xb, m0_l2k, t=tb)
        p_l2k_urma.append(pl_u)
        urma_lgb_2k.update(Xb, m0_l2k, yb, t=tb, expert_preds=dl_u.get("expert_preds"))

        p_t4 = clf4k.predict_proba(Xb)[:, 1]
        m0_t4 = proba_to_margin(p_t4)
        p_t4k_frz.append(np.clip(p_t4, 1e-6, 1 - 1e-6))
        pt_u, dt_u = urma_tab4k.predict_with_diagnostics(Xb, m0_t4, t=tb)
        p_t4k_urma.append(pt_u)
        urma_tab4k.update(Xb, m0_t4, yb, t=tb, expert_preds=dt_u.get("expert_preds"))

    part2 = {}
    for label, parr in [
        ("Frozen LGBM (n_tr=2000)", p_l2k_frz),
        ("LGBM (2000) + U-RMA Raw/Euclid", p_l2k_urma),
        ("LGBM (2000) + Leaf-RMA v0.4", p_l2k_rma),
        ("Frozen TabPFN-v2 (n_ctx=2000)", [sigmoid(stream_m0)]),
        ("Frozen TabPFN-v2 (n_ctx=4000)", p_t4k_frz),
        ("TabPFN-v2 (4000) + U-RMA Raw/Euclid", p_t4k_urma),
    ]:
        p = np.concatenate(parr)
        ll = float(binary_logloss(stream_y, p))
        acc = float(np.mean((p >= 0.5) == stream_y))
        part2[label] = {"logloss": round(ll, 5), "acc": round(acc, 5)}
        print(f"  {label:38s} | LL={ll:.4f} | Acc={acc:.4f}", flush=True)

    # --- PART 3: Three-Mode Exact Unlearning Audit ---
    print("\n=== PART 3: Three-Mode Exact Unlearning Audit ===", flush=True)
    # Use clean slices well within window_size=5000
    # clean1: rows 0..1000, poison: 1000..1500 (flipped), clean2: 1500..2500, probe: 2500..2750
    X_c1, m_c1, y_c1, t_c1 = stream_X[0:1000], stream_m0[0:1000], stream_y[0:1000], np.arange(0, 1000, dtype=np.float64)
    X_po, m_po, y_po, t_po = stream_X[1000:1500], stream_m0[1000:1500], 1.0 - stream_y[1000:1500], np.arange(1000, 1500, dtype=np.float64)
    X_c2, m_c2, y_c2, t_c2 = stream_X[1500:2500], stream_m0[1500:2500], stream_y[1500:2500], np.arange(1500, 2500, dtype=np.float64)
    X_pr, m_pr, y_pr, t_pr = stream_X[2500:2750], stream_m0[2500:2750], stream_y[2500:2750], np.arange(2500, 2750, dtype=np.float64)

    # (a) Immediate eviction within capacity: clean1 -> poison -> evict vs Clean Oracle (clean1 only)
    ad_oracle_a = RepresentationAdapter(task="binary", metric="euclidean", window_size=5000)
    ad_test_a = RepresentationAdapter(task="binary", metric="euclidean", window_size=5000)
    for b in range(0, 1000, 250):
        ad_oracle_a.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
        ad_test_a.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
    p_oracle_a = ad_oracle_a.predict_proba(X_pr, m_pr, t=t_pr)[:, 1]
    pids_a = ad_test_a.update(X_po, m_po, y_po, t=t_po)
    p_pois_a = ad_test_a.predict_proba(X_pr, m_pr, t=t_pr)[:, 1]
    t0 = time.perf_counter()
    ad_test_a.evict(pids_a)
    t_ev_a = (time.perf_counter() - t0) * 1000.0
    p_evict_a = ad_test_a.predict_proba(X_pr, m_pr, t=t_pr)[:, 1]
    diff_a = float(np.max(np.abs(p_evict_a - p_oracle_a)))
    print(f"  (a) Immediate within-cap: max|p_evict - p_oracle| = {diff_a:.3e} | LL oracle={binary_logloss(y_pr, p_oracle_a):.4f} pois={binary_logloss(y_pr, p_pois_a):.4f} evict={binary_logloss(y_pr, p_evict_a):.4f} | {t_ev_a:.2f}ms")

    # (b) INTERLEAVED eviction within capacity: clean1 -> poison -> clean2 -> evict vs Clean Oracle (clean1 + clean2)
    ad_oracle_b = RepresentationAdapter(task="binary", metric="euclidean", window_size=5000)
    ad_test_b = RepresentationAdapter(task="binary", metric="euclidean", window_size=5000)
    for b in range(0, 1000, 250):
        ad_oracle_b.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
        ad_test_b.update(X_c1[b:b+250], m_c1[b:b+250], y_c1[b:b+250], t=t_c1[b:b+250])
    pids_b = ad_test_b.update(X_po, m_po, y_po, t=t_po)
    for b in range(0, 1000, 250):
        ad_oracle_b.update(X_c2[b:b+250], m_c2[b:b+250], y_c2[b:b+250], t=t_c2[b:b+250])
        ad_test_b.update(X_c2[b:b+250], m_c2[b:b+250], y_c2[b:b+250], t=t_c2[b:b+250])
    p_oracle_b = ad_oracle_b.predict_proba(X_pr, m_pr, t=t_pr)[:, 1]
    p_pois_b = ad_test_b.predict_proba(X_pr, m_pr, t=t_pr)[:, 1]
    t0 = time.perf_counter()
    ad_test_b.evict(pids_b)
    t_ev_b = (time.perf_counter() - t0) * 1000.0
    p_evict_b = ad_test_b.predict_proba(X_pr, m_pr, t=t_pr)[:, 1]
    diff_b = float(np.max(np.abs(p_evict_b - p_oracle_b)))
    # Also check expert_preds exactness (memory + global recal only, ignoring meta_weights drift from clean2!)
    _, d_ob = ad_oracle_b.predict_with_diagnostics(X_pr, m_pr, t=t_pr)
    _, d_eb = ad_test_b.predict_with_diagnostics(X_pr, m_pr, t=t_pr)
    diff_b_experts = float(np.max(np.abs(d_eb["expert_preds"] - d_ob["expert_preds"])))
    diff_b_weights = float(np.max(np.abs(ad_test_b.expert_weights_ - ad_oracle_b.expert_weights_)))
    print(
        f"  (b) Interleaved within-cap: max|p_evict - p_oracle| = {diff_b:.3e} "
        f"(expert_preds diff={diff_b_experts:.3e}, meta_w diff={diff_b_weights:.3e}) | "
        f"LL oracle={binary_logloss(y_pr, p_oracle_b):.4f} pois={binary_logloss(y_pr, p_pois_b):.4f} evict={binary_logloss(y_pr, p_evict_b):.4f} | {t_ev_b:.2f}ms"
    )

    out = {
        "part1_embedding_geometry": part1,
        "part2_equal_context": part2,
        "part3_unlearning_audit": {
            "immediate_within_cap": {
                "max_abs_diff": diff_a,
                "ll_oracle": round(float(binary_logloss(y_pr, p_oracle_a)), 5),
                "ll_poisoned": round(float(binary_logloss(y_pr, p_pois_a)), 5),
                "ll_evict": round(float(binary_logloss(y_pr, p_evict_a)), 5),
                "evict_ms": round(t_ev_a, 3),
            },
            "interleaved_within_cap": {
                "max_abs_diff": diff_b,
                "expert_preds_max_diff": diff_b_experts,
                "meta_weights_max_diff": diff_b_weights,
                "ll_oracle": round(float(binary_logloss(y_pr, p_oracle_b)), 5),
                "ll_poisoned": round(float(binary_logloss(y_pr, p_pois_b)), 5),
                "ll_evict": round(float(binary_logloss(y_pr, p_evict_b)), 5),
                "evict_ms": round(t_ev_b, 3),
            },
        },
    }
    (OUT_DIR / "diag_socrates_r1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved diag_socrates_r1.json")


if __name__ == "__main__":
    main()
