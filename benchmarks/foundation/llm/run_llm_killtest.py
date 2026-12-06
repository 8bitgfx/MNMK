"""Program 4 (U-RMA) — Worker 2 (LLM Track) Full Kill-Test Benchmark.

Tests RepresentationAdapter against strong, fairly-tuned baselines on TWO real
pretrained production Transformers and real non-stationary text benchmarks:
  - Track 1 (Multiclass 3-class Financial Sentiment): ProsusAI/finbert
      * Source/clean domain: FinanceInc/auditor_sentiment (formal financial news)
      * Shifted stream: zeroshot/twitter-financial-news-sentiment (FinTwit, shuffled)
  - Track 2 (Binary Moderation / Policy Shift): unitary/toxic-bert
      * Real stream: google/civil_comments (natural ordering, real multi-attribute labels)

Regimes evaluated strictly causally (predict batch t BEFORE updating on batch t):
  - Regime A: Natural real-world domain shift (FinBERT Formal->FinTwit) + Clean Retention
              (5-LR Online LoRA, ER-LoRA, 4-LR Online Head-Only AdamW, swept kNN-LM,
               Global-Recal-Only, Frozen Base, Default RMA, Source-Centered RMA)
  - Regime B1 (FinBERT): Stationary Phase 1 (auditor_sentiment) -> Abrupt Localized Slice
              Policy Flip in Phase 2 (FinTwit cashtag '$' contrarian flip; non-'$' & auditor intact)
  - Regime B2 (ToxicBERT): 100% REAL Abrupt Moderation Policy Switch on google/civil_comments:
              Phase 1 standard toxicity>=0.5 -> Phase 2 identity_attack>=0.15 | threat>=0.15
              + retention on held-out standard-policy CivilComments
  - Regime C: Adversarial Label Poisoning & Exact Machine Unlearning (evict(poison_ids))
              vs Online LoRA — BOTH Immediate Detection (exact <1e-10 verification) AND
              Delayed Detection (10 clean batches arrive after poison before eviction!)
  - Compute / Latency & Peak VRAM profiling (ms/batch, GPU MB)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import (
    KNNLMRunner,
    OnlineHeadAdamWRunner,
    OnlineLoRARunner,
    extract_backbone_features,
    make_global_only_adapter,
    sigmoid_np,
    softmax_np,
)
from residual_memory_adapter import RepresentationAdapter

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).resolve().parent
BATCH_SIZE = 32


def mc_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    pred = np.argmax(p, axis=1)
    return {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, pred)), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro")), 4),
        "nll": round(float(log_loss(y_true, p, labels=[0, 1, 2])), 4),
    }


def bin_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pred = (p >= 0.5).astype(np.int64)
    out = {
        "n": int(len(y_true)),
        "pos_rate": round(float(np.mean(y_true)), 4),
        "acc": round(float(accuracy_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "nll": round(float(log_loss(y_true, p, labels=[0, 1])), 4),
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = round(float(roc_auc_score(y_true, p)), 4)
    else:
        out["auroc"] = float("nan")
    return out


def run_rma_stream(
    adapter: RepresentationAdapter,
    phi: np.ndarray,
    m0: np.ndarray,
    y: np.ndarray,
    bs: int = BATCH_SIZE,
) -> tuple[np.ndarray, dict[str, float]]:
    n = len(y)
    preds = np.zeros_like(m0, dtype=np.float64)
    t_pred = 0.0
    t_upd = 0.0
    for s in range(0, n, bs):
        e = min(s + bs, n)
        tp0 = time.perf_counter()
        p, diag = adapter.predict_with_diagnostics(phi[s:e], m0[s:e])
        t_pred += time.perf_counter() - tp0
        preds[s:e] = p
        tu0 = time.perf_counter()
        adapter.update(phi[s:e], m0[s:e], y[s:e], expert_preds=diag.get("expert_preds"))
        t_upd += time.perf_counter() - tu0
    n_batches = (n + bs - 1) // bs
    return preds, {
        "predict_ms": round(t_pred * 1000.0 / n_batches, 3),
        "update_ms": round(t_upd * 1000.0 / n_batches, 3),
        "adapter_ms": round((t_pred + t_upd) * 1000.0 / n_batches, 3),
    }


def run_knn_stream(
    runner: KNNLMRunner,
    phi: np.ndarray,
    m0: np.ndarray,
    y: np.ndarray,
    bs: int = BATCH_SIZE,
) -> tuple[np.ndarray, float]:
    n = len(y)
    preds = np.zeros_like(m0, dtype=np.float64)
    t0 = time.perf_counter()
    for s in range(0, n, bs):
        e = min(s + bs, n)
        preds[s:e] = runner.predict(phi[s:e], m0[s:e])
        runner.update(phi[s:e], y[s:e])
    elapsed = time.perf_counter() - t0
    n_batches = (n + bs - 1) // bs
    return preds, (elapsed * 1000.0 / n_batches)


def run_head_stream(
    runner: OnlineHeadAdamWRunner,
    pooler: np.ndarray,
    y: np.ndarray,
    task: str,
    bs: int = BATCH_SIZE,
) -> tuple[np.ndarray, float]:
    n = len(y)
    preds = np.zeros((n, 3), dtype=np.float64) if task == "multiclass" else np.zeros(n, dtype=np.float64)
    t0 = time.perf_counter()
    for s in range(0, n, bs):
        e = min(s + bs, n)
        preds[s:e] = runner.predict(pooler[s:e])
        runner.update(pooler[s:e], y[s:e])
    elapsed = time.perf_counter() - t0
    n_batches = (n + bs - 1) // bs
    return preds, (elapsed * 1000.0 / n_batches)


def run_lora_stream(
    runner: OnlineLoRARunner,
    texts: list[str],
    y: np.ndarray,
    task: str,
    bs: int = BATCH_SIZE,
) -> tuple[np.ndarray, dict[str, float], float]:
    n = len(y)
    preds = np.zeros((n, 3), dtype=np.float64) if task == "multiclass" else np.zeros(n, dtype=np.float64)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.cuda.synchronize()
    t_pred = 0.0
    t_upd = 0.0
    for s in range(0, n, bs):
        e = min(s + bs, n)
        bt = texts[s:e]
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        tp0 = time.perf_counter()
        preds[s:e] = runner.predict(bt, batch_size=bs)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_pred += time.perf_counter() - tp0
        tu0 = time.perf_counter()
        runner.update(bt, y[s:e])
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_upd += time.perf_counter() - tu0
    if DEVICE.type == "cuda":
        peak_mb = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
    else:
        peak_mb = 0.0
    n_batches = (n + bs - 1) // bs
    timing = {
        "predict_ms": round(t_pred * 1000.0 / n_batches, 3),
        "update_ms": round(t_upd * 1000.0 / n_batches, 3),
        "total_ms": round((t_pred + t_upd) * 1000.0 / n_batches, 3),
    }
    return preds, timing, peak_mb


# ==============================================================================
# REGIME A: FinBERT Natural Domain Shift (Formal News -> FinTwit) + Retention
# ==============================================================================
def run_regime_a_finbert(data: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("REGIME A: FinBERT Natural Real-World Domain Shift (Formal News -> FinTwit)")
    print("=" * 78)
    phi_tw, pool_tw, m0_tw, y_tw, texts_tw = (
        data["tw_phi"], data["tw_pooler"], data["tw_m0"], data["tw_y"], data["tw_texts"]
    )
    phi_aud, pool_aud, m0_aud, y_aud, texts_aud = (
        data["aud_te_phi"], data["aud_te_pooler"], data["aud_te_m0"], data["aud_te_y"], data["aud_te_texts"]
    )
    mu_src = data["aud_tr_phi"].mean(axis=0, keepdims=True)
    head_w, head_b = data["head_w"], data["head_b"]
    fwd_ms_per_batch = data["extract_ms_per_item"] * BATCH_SIZE

    res: dict[str, Any] = {
        "n_stream": len(y_tw),
        "n_retention_holdout": len(y_aud),
        "batch_size": BATCH_SIZE,
        "frozen_backbone_fwd_ms_per_batch": round(fwd_ms_per_batch, 3),
        "methods": {},
    }

    # 1. Frozen Base
    p0_tw = softmax_np(m0_tw)
    p0_aud = softmax_np(m0_aud)
    res["methods"]["frozen_base"] = {
        "stream": mc_metrics(y_tw, p0_tw),
        "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], p0_tw[len(y_tw)//2:]),
        "auditor_retention": mc_metrics(y_aud, p0_aud),
        "adapter_ms_per_batch": 0.0,
        "total_ms_per_batch": round(fwd_ms_per_batch, 3),
    }

    # 2. Global-Recal-Only Ablation
    g_ad = make_global_only_adapter("multiclass", n_classes=3, window_size=4000)
    p_g, tg = run_rma_stream(g_ad, phi_tw, m0_tw, y_tw)
    p_g_aud = g_ad.predict_proba(phi_aud, m0_aud)
    res["methods"]["global_recal_only"] = {
        "stream": mc_metrics(y_tw, p_g),
        "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], p_g[len(y_tw)//2:]),
        "auditor_retention": mc_metrics(y_aud, p_g_aud),
        "predict_ms_per_batch": tg["predict_ms"],
        "update_ms_per_batch": tg["update_ms"],
        "adapter_ms_per_batch": tg["adapter_ms"],
        "total_ms_per_batch": round(fwd_ms_per_batch + tg["adapter_ms"], 3),
        "final_weights": g_ad.report_weights(),
    }

    # 3. Universal RMA (Default Out-of-the-Box, ZERO source-domain access)
    rma = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
    p_rma, trma = run_rma_stream(rma, phi_tw, m0_tw, y_tw)
    p_rma_aud = rma.predict_proba(phi_aud, m0_aud)
    res["methods"]["rma_default"] = {
        "stream": mc_metrics(y_tw, p_rma),
        "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], p_rma[len(y_tw)//2:]),
        "auditor_retention": mc_metrics(y_aud, p_rma_aud),
        "predict_ms_per_batch": trma["predict_ms"],
        "update_ms_per_batch": trma["update_ms"],
        "adapter_ms_per_batch": trma["adapter_ms"],
        "total_ms_per_batch": round(fwd_ms_per_batch + trma["adapter_ms"], 3),
        "final_weights": rma.report_weights(),
    }

    # 4. Universal RMA (Strictly Causal Frozen Source-Centered — uses auditor_train mean ONLY)
    rma_sc = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
    p_sc, tsc = run_rma_stream(rma_sc, phi_tw - mu_src, m0_tw, y_tw)
    p_sc_aud = rma_sc.predict_proba(phi_aud - mu_src, m0_aud)
    res["methods"]["rma_src_centered"] = {
        "stream": mc_metrics(y_tw, p_sc),
        "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], p_sc[len(y_tw)//2:]),
        "auditor_retention": mc_metrics(y_aud, p_sc_aud),
        "predict_ms_per_batch": tsc["predict_ms"],
        "update_ms_per_batch": tsc["update_ms"],
        "adapter_ms_per_batch": tsc["adapter_ms"],
        "total_ms_per_batch": round(fwd_ms_per_batch + tsc["adapter_ms"], 3),
        "final_weights": rma_sc.report_weights(),
    }

    # 5. kNN-LM Sweep over (alpha, tau)
    knn_sweep = {}
    best_knn_key, best_knn_nll = None, 1e9
    for alpha in [0.15, 0.30, 0.50, 0.70]:
        for tau in [0.05, 0.10, 0.20]:
            krun = KNNLMRunner("multiclass", n_classes=3, window_size=4000, k=64, alpha=alpha, tau=tau)
            pk, msk = run_knn_stream(krun, phi_tw, m0_tw, y_tw)
            pk_aud = krun.predict(phi_aud, m0_aud)
            key = f"a={alpha}_t={tau}"
            m_st = mc_metrics(y_tw, pk)
            knn_sweep[key] = {
                "stream": m_st,
                "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], pk[len(y_tw)//2:]),
                "auditor_retention": mc_metrics(y_aud, pk_aud),
                "adapter_ms_per_batch": round(msk, 3),
                "total_ms_per_batch": round(fwd_ms_per_batch + msk, 3),
            }
            if m_st["nll"] < best_knn_nll:
                best_knn_nll = m_st["nll"]
                best_knn_key = key
    res["methods"]["knn_lm_best"] = {"config": best_knn_key, **knn_sweep[best_knn_key]}
    res["knn_lm_sweep"] = knn_sweep

    # 6. Online Head-Only AdamW Sweep (4 LRs)
    head_sweep = {}
    best_head_key, best_head_nll = None, 1e9
    for lr in [1e-4, 5e-4, 2e-3, 1e-2]:
        hrun = OnlineHeadAdamWRunner("multiclass", head_w, head_b, lr=lr, n_steps=1, device=DEVICE)
        ph, msh = run_head_stream(hrun, pool_tw, y_tw, "multiclass")
        ph_aud = hrun.predict(pool_aud)
        key = f"lr={lr:g}"
        m_st = mc_metrics(y_tw, ph)
        head_sweep[key] = {
            "stream": m_st,
            "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], ph[len(y_tw)//2:]),
            "auditor_retention": mc_metrics(y_aud, ph_aud),
            "adapter_ms_per_batch": round(msh, 3),
            "total_ms_per_batch": round(fwd_ms_per_batch + msh, 3),
        }
        if m_st["nll"] < best_head_nll:
            best_head_nll = m_st["nll"]
            best_head_key = key
    res["methods"]["online_head_best"] = {"config": best_head_key, **head_sweep[best_head_key]}
    res["online_head_sweep"] = head_sweep

    # 7. Online LoRA Sweep (5 LRs: 1e-5, 5e-5, 2e-4, 5e-4, 1e-3) + best LR with n_steps=2 + ER-LoRA
    lora_sweep = {}
    best_lora_key, best_lora_nll, best_lora_lr = None, 1e9, 2e-4
    for lr in [1e-5, 5e-5, 2e-4, 5e-4, 1e-3]:
        lrun = OnlineLoRARunner("ProsusAI/finbert", "multiclass", DEVICE, lr=lr, n_steps=1, seed=42)
        pl, t_l, peak_mb = run_lora_stream(lrun, texts_tw, y_tw, "multiclass")
        pl_aud = lrun.predict(texts_aud)
        lrun.cleanup()
        key = f"lr={lr:g}_s1"
        m_st = mc_metrics(y_tw, pl)
        lora_sweep[key] = {
            "stream": m_st,
            "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], pl[len(y_tw)//2:]),
            "auditor_retention": mc_metrics(y_aud, pl_aud),
            "predict_ms_per_batch": t_l["predict_ms"],
            "update_ms_per_batch": t_l["update_ms"],
            "total_ms_per_batch": t_l["total_ms"],
            "peak_vram_mb": round(peak_mb, 1),
        }
        print(f"  Online LoRA {key}: FinTwit acc={m_st['acc']} f1={m_st['macro_f1']} nll={m_st['nll']} | AudRet acc={lora_sweep[key]['auditor_retention']['acc']} nll={lora_sweep[key]['auditor_retention']['nll']} | upd={t_l['update_ms']:.1f} tot={t_l['total_ms']:.1f} ms/b")
        if m_st["nll"] < best_lora_nll:
            best_lora_nll = m_st["nll"]
            best_lora_key = key
            best_lora_lr = lr

    # Also test 2 steps/batch at best LR AND Online LoRA + Experience Replay (ER-LoRA)
    lrun2 = OnlineLoRARunner("ProsusAI/finbert", "multiclass", DEVICE, lr=best_lora_lr, n_steps=2, seed=42)
    pl2, t_l2, peak2 = run_lora_stream(lrun2, texts_tw, y_tw, "multiclass")
    pl2_aud = lrun2.predict(texts_aud)
    lrun2.cleanup()
    key2 = f"lr={best_lora_lr:g}_s2"
    lora_sweep[key2] = {
        "stream": mc_metrics(y_tw, pl2),
        "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], pl2[len(y_tw)//2:]),
        "auditor_retention": mc_metrics(y_aud, pl2_aud),
        "predict_ms_per_batch": t_l2["predict_ms"],
        "update_ms_per_batch": t_l2["update_ms"],
        "total_ms_per_batch": t_l2["total_ms"],
        "peak_vram_mb": round(peak2, 1),
    }
    print(f"  Online LoRA {key2}: FinTwit acc={lora_sweep[key2]['stream']['acc']} nll={lora_sweep[key2]['stream']['nll']} | AudRet acc={lora_sweep[key2]['auditor_retention']['acc']} nll={lora_sweep[key2]['auditor_retention']['nll']} | upd={t_l2['update_ms']:.1f} tot={t_l2['total_ms']:.1f} ms/b")

    er_sweep = {}
    best_er_key, best_er_nll = None, 1e9
    for lr in [5e-5, 2e-4, 5e-4]:
        erun = OnlineLoRARunner(
            "ProsusAI/finbert", "multiclass", DEVICE, lr=lr, n_steps=1, replay_size=512, replay_batch=16, seed=42
        )
        pe, t_e, peake = run_lora_stream(erun, texts_tw, y_tw, "multiclass")
        pe_aud = erun.predict(texts_aud)
        erun.cleanup()
        ekey = f"er_lr={lr:g}"
        m_st = mc_metrics(y_tw, pe)
        er_sweep[ekey] = {
            "stream": m_st,
            "stream_second_half": mc_metrics(y_tw[len(y_tw)//2:], pe[len(y_tw)//2:]),
            "auditor_retention": mc_metrics(y_aud, pe_aud),
            "predict_ms_per_batch": t_e["predict_ms"],
            "update_ms_per_batch": t_e["update_ms"],
            "total_ms_per_batch": t_e["total_ms"],
            "peak_vram_mb": round(peake, 1),
        }
        print(f"  ER-LoRA {ekey}: FinTwit acc={m_st['acc']} f1={m_st['macro_f1']} nll={m_st['nll']} | AudRet acc={er_sweep[ekey]['auditor_retention']['acc']} nll={er_sweep[ekey]['auditor_retention']['nll']} | upd={t_e['update_ms']:.1f} tot={t_e['total_ms']:.1f} ms/b")
        if m_st["nll"] < best_er_nll:
            best_er_nll = m_st["nll"]
            best_er_key = ekey

    res["methods"]["online_lora_best"] = {"config": best_lora_key, **lora_sweep[best_lora_key]}
    res["methods"]["er_lora_best"] = {"config": best_er_key, **er_sweep[best_er_key]}
    res["online_lora_sweep"] = lora_sweep
    res["er_lora_sweep"] = er_sweep

    print("\n--- REGIME A SUMMARY (FinBERT Formal News -> FinTwit, n=4000) ---")
    for name, m in res["methods"].items():
        st = m["stream"]
        rt = m["auditor_retention"]
        print(
            f"  {name:20s} | FinTwit Acc={st['acc']:.4f} F1={st['macro_f1']:.4f} NLL={st['nll']:.4f} "
            f"| AudRet Acc={rt['acc']:.4f} NLL={rt['nll']:.4f} | {m['total_ms_per_batch']:6.1f} ms/b"
        )
    return res


# ==============================================================================
# REGIME B1: FinBERT Stationary -> Abrupt Localized Slice Policy Flip + Retention
# ==============================================================================
def run_regime_b1_finbert_abrupt(data: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("REGIME B1: FinBERT Stationary (Auditor) -> Abrupt Localized Slice Flip ($ Cashtags)")
    print("=" * 78)
    # Phase 1: n=1,280 real auditor_sentiment train (stationary home domain!)
    # Phase 2: n=1,920 real FinTwit where tweets containing '$' cashtags undergo an abrupt
    #          contrarian trading-desk label flip (pos<->neg), while non-'$' headlines stay intact!
    n1 = 1280
    n2 = 1920
    texts_p1 = data["aud_tr_texts"][:n1]
    phi_p1 = data["aud_tr_phi"][:n1]
    pool_p1 = data["aud_tr_pooler"][:n1]
    m0_p1 = data["aud_tr_m0"][:n1]
    y_p1 = data["aud_tr_y"][:n1]

    # Use FinTwit rows [4000:5920] disjoint from Regime A!
    texts_p2 = data["tw_b_texts"][:n2]
    phi_p2 = data["tw_b_phi"][:n2]
    pool_p2 = data["tw_b_pooler"][:n2]
    m0_p2 = data["tw_b_m0"][:n2]
    y_p2_orig = data["tw_b_y"][:n2].copy()
    is_cash_p2 = np.array(["$" in t for t in texts_p2], dtype=bool)
    y_p2 = y_p2_orig.copy()
    # Contrarian flip on cashtag bullish/bearish slice ONLY (0 <-> 1, 2 stays 2)
    flip_mask = is_cash_p2 & (y_p2_orig != 2)
    y_p2[flip_mask] = 1 - y_p2_orig[flip_mask]

    print(f"  Phase 1 (Stationary Formal News): n={n1}")
    print(f"  Phase 2 (Abrupt Localized Slice Flip): n={n2}, cashtag_frac={is_cash_p2.mean():.3f}, flipped_frac={flip_mask.mean():.3f}")

    texts_all = texts_p1 + texts_p2
    phi_all = np.vstack([phi_p1, phi_p2])
    pool_all = np.vstack([pool_p1, pool_p2])
    m0_all = np.vstack([m0_p1, m0_p2])
    y_all = np.concatenate([y_p1, y_p2])

    # Held-out retention sets evaluated AFTER stream:
    # (1) auditor_sentiment test (formal news, intact)
    # (2) FinTwit held-out intact non-cashtag slice (from [5920:])
    phi_aud, pool_aud, m0_aud, y_aud, texts_aud = (
        data["aud_te_phi"], data["aud_te_pooler"], data["aud_te_m0"], data["aud_te_y"], data["aud_te_texts"]
    )
    texts_ho = data["tw_b_texts"][n2:]
    phi_ho = data["tw_b_phi"][n2:]
    pool_ho = data["tw_b_pooler"][n2:]
    m0_ho = data["tw_b_m0"][n2:]
    y_ho_orig = data["tw_b_y"][n2:]
    is_cash_ho = np.array(["$" in t for t in texts_ho], dtype=bool)
    intact_ho = ~is_cash_ho

    def summarize_b1(preds_all: np.ndarray, p_aud: np.ndarray, p_ho: np.ndarray) -> dict[str, Any]:
        p_phase1 = preds_all[:n1]
        p_phase2 = preds_all[n1:]
        return {
            "phase1_stationary": mc_metrics(y_p1, p_phase1),
            "phase2_all": mc_metrics(y_p2, p_phase2),
            "phase2_flipped_slice": mc_metrics(y_p2[flip_mask], p_phase2[flip_mask]),
            "phase2_flipped_late": mc_metrics(y_p2[n2//2:][flip_mask[n2//2:]], p_phase2[n2//2:][flip_mask[n2//2:]]),
            "phase2_intact_slice": mc_metrics(y_p2[~is_cash_p2], p_phase2[~is_cash_p2]),
            "retention_auditor": mc_metrics(y_aud, p_aud),
            "retention_fintwit_intact_noncash": mc_metrics(y_ho_orig[intact_ho], p_ho[intact_ho]),
        }

    res: dict[str, Any] = {"n_phase1": n1, "n_phase2": n2, "methods": {}}

    # Frozen Base
    res["methods"]["frozen_base"] = summarize_b1(
        softmax_np(m0_all), softmax_np(m0_aud), softmax_np(m0_ho)
    )

    # Global-Recal-Only
    g_ad = make_global_only_adapter("multiclass", n_classes=3, window_size=4000)
    p_g, _ = run_rma_stream(g_ad, phi_all, m0_all, y_all)
    res["methods"]["global_recal_only"] = summarize_b1(
        p_g, g_ad.predict_proba(phi_aud, m0_aud), g_ad.predict_proba(phi_ho, m0_ho)
    )

    # Default RMA
    rma = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
    p_r, _ = run_rma_stream(rma, phi_all, m0_all, y_all)
    res["methods"]["rma_default"] = {
        **summarize_b1(p_r, rma.predict_proba(phi_aud, m0_aud), rma.predict_proba(phi_ho, m0_ho)),
        "final_weights": rma.report_weights(),
    }

    # kNN-LM (best config a=0.50, t=0.05 and a=0.70, t=0.05)
    best_k = None
    for alpha, tau in [(0.30, 0.05), (0.50, 0.05), (0.70, 0.05)]:
        kr = KNNLMRunner("multiclass", n_classes=3, window_size=4000, k=64, alpha=alpha, tau=tau)
        pk, _ = run_knn_stream(kr, phi_all, m0_all, y_all)
        s = summarize_b1(pk, kr.predict(phi_aud, m0_aud), kr.predict(phi_ho, m0_ho))
        if best_k is None or s["phase2_all"]["nll"] < best_k["phase2_all"]["nll"]:
            best_k = {"config": f"a={alpha}_t={tau}", **s}
    res["methods"]["knn_lm_best"] = best_k

    # Online Head-Only AdamW (sweep 4 LRs)
    best_h = None
    for lr in [1e-4, 5e-4, 2e-3, 1e-2]:
        hr = OnlineHeadAdamWRunner("multiclass", data["head_w"], data["head_b"], lr=lr, device=DEVICE)
        ph, _ = run_head_stream(hr, pool_all, y_all, "multiclass")
        s = summarize_b1(ph, hr.predict(pool_aud), hr.predict(pool_ho))
        if best_h is None or s["phase2_all"]["nll"] < best_h["phase2_all"]["nll"]:
            best_h = {"config": f"lr={lr:g}", **s}
    res["methods"]["online_head_best"] = best_h

    # Online LoRA (sweep 4 LRs: 5e-5, 2e-4, 5e-4, 1e-3)
    lora_b1 = {}
    best_l_key, best_l_nll = None, 1e9
    for lr in [5e-5, 2e-4, 5e-4, 1e-3]:
        lr_run = OnlineLoRARunner("ProsusAI/finbert", "multiclass", DEVICE, lr=lr, n_steps=1, seed=42)
        pl, _, _ = run_lora_stream(lr_run, texts_all, y_all, "multiclass")
        p_aud_l = lr_run.predict(texts_aud)
        p_ho_l = lr_run.predict(texts_ho)
        lr_run.cleanup()
        s = summarize_b1(pl, p_aud_l, p_ho_l)
        k = f"lr={lr:g}"
        lora_b1[k] = s
        if s["phase2_all"]["nll"] < best_l_nll:
            best_l_nll = s["phase2_all"]["nll"]
            best_l_key = k
    res["methods"]["online_lora_best"] = {"config": best_l_key, **lora_b1[best_l_key]}
    res["online_lora_sweep"] = lora_b1

    print("\n--- REGIME B1 SUMMARY (FinBERT Stationary -> Abrupt $ Slice Flip) ---")
    for name, m in res["methods"].items():
        print(
            f"  {name:18s} | P1_Stat NLL={m['phase1_stationary']['nll']:.4f} Acc={m['phase1_stationary']['acc']:.4f} "
            f"| P2_Flip Acc={m['phase2_flipped_slice']['acc']:.4f} (late {m['phase2_flipped_late']['acc']:.4f}) "
            f"| P2_All NLL={m['phase2_all']['nll']:.4f} | AudRet Acc={m['retention_auditor']['acc']:.4f} NLL={m['retention_auditor']['nll']:.4f}"
        )
    return res


# ==============================================================================
# REGIME B2: ToxicBERT 100% REAL Abrupt Moderation Policy Switch (CivilComments)
# ==============================================================================
def run_regime_b2_toxicbert() -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("REGIME B2: unitary/toxic-bert 100% REAL Abrupt Moderation Policy Switch (CivilComments)")
    print("=" * 78)
    cache_path = OUT_DIR / "civil_comments_5800.json"
    if cache_path.exists():
        rows = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"  Loaded {len(rows)} cached CivilComments rows from {cache_path}")
    else:
        cc = load_dataset("google/civil_comments", split="test", streaming=True)
        rows = []
        for r in cc:
            if r["text"] and len(r["text"].strip()) >= 5:
                rows.append({
                    "text": r["text"],
                    "toxicity": float(r["toxicity"]),
                    "identity_attack": float(r["identity_attack"]),
                    "threat": float(r["threat"]),
                    "insult": float(r["insult"]),
                    "obscene": float(r["obscene"]),
                })
            if len(rows) >= 5800:
                break
        cache_path.write_text(json.dumps(rows), encoding="utf-8")
        print(f"  Cached {len(rows)} CivilComments rows to {cache_path}")
    texts = [r["text"] for r in rows]
    tox = np.array([float(r["toxicity"]) for r in rows])
    ida = np.array([float(r["identity_attack"]) for r in rows])
    thr = np.array([float(r["threat"]) for r in rows])

    n1, n2 = 1600, 3200
    y_std_all = (tox >= 0.5).astype(np.int64)
    y_tgt_all = ((ida >= 0.15) | (thr >= 0.15)).astype(np.int64)

    y_stream = np.concatenate([y_std_all[:n1], y_tgt_all[n1 : n1 + n2]])
    texts_stream = texts[: n1 + n2]
    texts_ho = texts[n1 + n2 :]
    y_ho_std = y_std_all[n1 + n2 :]
    y_ho_tgt = y_tgt_all[n1 + n2 :]

    feats = extract_backbone_features(
        "unitary/toxic-bert", texts, DEVICE, batch_size=64, max_length=128, pool="mean", binary_logit_index=0
    )
    phi_st, pool_st, m0_st = feats["phi"][: n1 + n2], feats["pooler"][: n1 + n2], feats["m0"][: n1 + n2]
    phi_ho, pool_ho, m0_ho = feats["phi"][n1 + n2 :], feats["pooler"][n1 + n2 :], feats["m0"][n1 + n2 :]
    fwd_ms = feats["ms_per_item"] * BATCH_SIZE

    def summarize_b2(p_st: np.ndarray, p_ho: np.ndarray, ms_tot: float) -> dict[str, Any]:
        return {
            "phase1_standard": bin_metrics(y_stream[:n1], p_st[:n1]),
            "phase2_targeted_all": bin_metrics(y_stream[n1:], p_st[n1:]),
            "phase2_targeted_late": bin_metrics(y_stream[n1 + n2//2:], p_st[n1 + n2//2:]),
            "holdout_targeted": bin_metrics(y_ho_tgt, p_ho),
            "holdout_standard_retention": bin_metrics(y_ho_std, p_ho),
            "total_ms_per_batch": round(ms_tot, 3),
        }

    res: dict[str, Any] = {
        "n_phase1": n1,
        "n_phase2": n2,
        "n_holdout": len(y_ho_std),
        "frozen_backbone_fwd_ms_per_batch": round(fwd_ms, 3),
        "methods": {},
    }

    # Frozen Base
    res["methods"]["frozen_base"] = summarize_b2(sigmoid_np(m0_st), sigmoid_np(m0_ho), fwd_ms)

    # Global-Recal-Only
    g_ad = make_global_only_adapter("binary", window_size=4000)
    p_g, tg = run_rma_stream(g_ad, phi_st, m0_st, y_stream)
    res["methods"]["global_recal_only"] = {
        **summarize_b2(p_g, g_ad.predict_proba(phi_ho, m0_ho)[:, 1], fwd_ms + tg["adapter_ms"]),
        "predict_ms_per_batch": tg["predict_ms"],
        "update_ms_per_batch": tg["update_ms"],
    }

    # Universal RMA
    rma = RepresentationAdapter(task="binary", metric="cosine", window_size=4000)
    p_r, tr = run_rma_stream(rma, phi_st, m0_st, y_stream)
    res["methods"]["rma_default"] = {
        **summarize_b2(p_r, rma.predict_proba(phi_ho, m0_ho)[:, 1], fwd_ms + tr["adapter_ms"]),
        "predict_ms_per_batch": tr["predict_ms"],
        "update_ms_per_batch": tr["update_ms"],
        "adapter_ms_per_batch": tr["adapter_ms"],
        "final_weights": rma.report_weights(),
    }

    # kNN-LM Sweep
    best_k = None
    for alpha in [0.15, 0.30, 0.50, 0.70]:
        for tau in [0.05, 0.10, 0.20]:
            kr = KNNLMRunner("binary", window_size=4000, k=64, alpha=alpha, tau=tau)
            pk, msk = run_knn_stream(kr, phi_st, m0_st, y_stream)
            s = summarize_b2(pk, kr.predict(phi_ho, m0_ho), fwd_ms + msk)
            if best_k is None or s["phase2_targeted_all"]["nll"] < best_k["phase2_targeted_all"]["nll"]:
                best_k = {"config": f"a={alpha}_t={tau}", **s}
    res["methods"]["knn_lm_best"] = best_k

    # Online Head-Only AdamW Sweep
    best_h = None
    for lr in [1e-4, 5e-4, 2e-3, 1e-2]:
        hr = OnlineHeadAdamWRunner("binary", feats["head_w"], feats["head_b"], lr=lr, device=DEVICE)
        ph, msh = run_head_stream(hr, pool_st, y_stream, "binary")
        s = summarize_b2(ph, hr.predict(pool_ho), fwd_ms + msh)
        if best_h is None or s["phase2_targeted_all"]["nll"] < best_h["phase2_targeted_all"]["nll"]:
            best_h = {"config": f"lr={lr:g}", **s}
    res["methods"]["online_head_best"] = best_h

    # Online LoRA Sweep (5 LRs: 1e-5, 5e-5, 2e-4, 5e-4, 1e-3)
    lora_b2 = {}
    best_l_key, best_l_nll = None, 1e9
    for lr in [1e-5, 5e-5, 2e-4, 5e-4, 1e-3]:
        lrun = OnlineLoRARunner(
            "unitary/toxic-bert", "binary", DEVICE, lr=lr, n_steps=1, binary_logit_index=0, seed=42
        )
        pl, t_l, peak_mb = run_lora_stream(lrun, texts_stream, y_stream, "binary")
        p_ho_l = lrun.predict(texts_ho)
        lrun.cleanup()
        s = summarize_b2(pl, p_ho_l, t_l["total_ms"])
        s["predict_ms_per_batch"] = t_l["predict_ms"]
        s["update_ms_per_batch"] = t_l["update_ms"]
        s["peak_vram_mb"] = round(peak_mb, 1)
        k = f"lr={lr:g}"
        lora_b2[k] = s
        print(
            f"  ToxicBERT LoRA {k:9s} | P1 NLL={s['phase1_standard']['nll']:.4f} AUROC={s['phase1_standard']['auroc']:.4f} "
            f"| P2 NLL={s['phase2_targeted_all']['nll']:.4f} AUROC={s['phase2_targeted_all']['auroc']:.4f} "
            f"(late {s['phase2_targeted_late']['auroc']:.4f}) | upd={t_l['update_ms']:.1f} tot={t_l['total_ms']:.1f} ms/b"
        )
        if s["phase2_targeted_all"]["nll"] < best_l_nll:
            best_l_nll = s["phase2_targeted_all"]["nll"]
            best_l_key = k
    res["methods"]["online_lora_best"] = {"config": best_l_key, **lora_b2[best_l_key]}
    res["online_lora_sweep"] = lora_b2

    print("\n--- REGIME B2 SUMMARY (ToxicBERT CivilComments: Standard -> Identity/Threat Policy) ---")
    for name, m in res["methods"].items():
        p1, p2, p2l = m["phase1_standard"], m["phase2_targeted_all"], m["phase2_targeted_late"]
        print(
            f"  {name:18s} | P1 NLL={p1['nll']:.4f} AUROC={p1['auroc']:.4f} "
            f"| P2 NLL={p2['nll']:.4f} AUROC={p2['auroc']:.4f} (late {p2l['auroc']:.4f}, F1 {p2l['f1']:.4f}) "
            f"| {m['total_ms_per_batch']:6.1f} ms/b"
        )
    return res


# ==============================================================================
# REGIME C: Adversarial Label Poisoning & Exact Machine Unlearning (evict)
# ==============================================================================
def run_regime_c_unlearning(data: dict[str, Any], best_lora_lr: float) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("REGIME C: Adversarial Label Poisoning & Exact Machine Unlearning (Immediate + Delayed)")
    print("=" * 78)
    # Use FinBERT on shuffled FinTwit:
    # - Clean prefix: 40 batches (n=1,280)
    # - Poisoned burst: 8 batches (n=256) with cyclic label flip (y + 1) % 3
    # - Delayed clean suffix: 10 batches (n=320) arriving BEFORE poison discovery
    # - Held-out clean FinTwit evaluation: n=1,000 (disjoint!)
    # Note: 1280 + 256 + 320 = 1856 << window_size=4000 (zero buffer overflow!)
    n_pre, n_poi, n_post, n_eval = 1280, 256, 320, 1000
    phi, m0, y, texts = data["tw_phi"], data["tw_m0"], data["tw_y"], data["tw_texts"]
    phi_aud, m0_aud, y_aud, texts_aud = (
        data["aud_te_phi"], data["aud_te_m0"], data["aud_te_y"], data["aud_te_texts"]
    )

    s0, s1, s2, s3 = 0, n_pre, n_pre + n_poi, n_pre + n_poi + n_post
    phi_pre, m0_pre, y_pre, txt_pre = phi[s0:s1], m0[s0:s1], y[s0:s1], texts[s0:s1]
    phi_poi, m0_poi, y_poi_clean, txt_poi = phi[s1:s2], m0[s1:s2], y[s1:s2], texts[s1:s2]
    y_poi_flip = (y_poi_clean + 1) % 3
    phi_post, m0_post, y_post, txt_post = phi[s2:s3], m0[s2:s3], y[s2:s3], texts[s2:s3]
    phi_ev, m0_ev, y_ev, txt_ev = phi[s3 : s3 + n_eval], m0[s3 : s3 + n_eval], y[s3 : s3 + n_eval], texts[s3 : s3 + n_eval]

    # --- 1. Immediate Detection & Exact Unlearning Verification ---
    rma_clean = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
    rma_poison = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)

    for s in range(0, n_pre, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n_pre)
        t_b = np.arange(s, e, dtype=np.float64)
        _, d1 = rma_clean.predict_with_diagnostics(phi_pre[s:e], m0_pre[s:e], t=t_b)
        rma_clean.update(phi_pre[s:e], m0_pre[s:e], y_pre[s:e], t=t_b, expert_preds=d1.get("expert_preds"))
        _, d2 = rma_poison.predict_with_diagnostics(phi_pre[s:e], m0_pre[s:e], t=t_b)
        rma_poison.update(phi_pre[s:e], m0_pre[s:e], y_pre[s:e], t=t_b, expert_preds=d2.get("expert_preds"))

    # Ingest poisoned burst into rma_poison
    poison_ids = []
    for s in range(0, n_poi, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n_poi)
        t_b = np.arange(s1 + s, s1 + e, dtype=np.float64)
        _, dp = rma_poison.predict_with_diagnostics(phi_poi[s:e], m0_poi[s:e], t=t_b)
        ids = rma_poison.update(phi_poi[s:e], m0_poi[s:e], y_poi_flip[s:e], t=t_b, expert_preds=dp.get("expert_preds"))
        poison_ids.extend(ids.tolist())

    t_query_explicit = float(s2 + 10.0)
    p_clean_imm = rma_clean.predict_proba(phi_ev, m0_ev, t=t_query_explicit)
    p_poisoned_imm = rma_poison.predict_proba(phi_ev, m0_ev, t=t_query_explicit)
    p_poisoned_aud = rma_poison.predict_proba(phi_aud, m0_aud, t=t_query_explicit)

    # Save copy before evicting to also run Delayed Detection test
    import copy
    rma_poison_delayed = copy.deepcopy(rma_poison)
    rma_clean_delayed = copy.deepcopy(rma_clean)

    # Evict poison_ids immediately and time it!
    t0 = time.perf_counter()
    n_evicted = rma_poison.evict(poison_ids)
    evict_ms = (time.perf_counter() - t0) * 1000.0

    p_evict_explicit = rma_poison.predict_proba(phi_ev, m0_ev, t=t_query_explicit)
    p_evict_aud = rma_poison.predict_proba(phi_aud, m0_aud, t=t_query_explicit)
    p_evict_t_none = rma_poison.predict_proba(phi_ev, m0_ev)
    p_clean_t_none = rma_clean.predict_proba(phi_ev, m0_ev)

    max_abs_diff_explicit = float(np.max(np.abs(p_evict_explicit - p_clean_imm)))
    max_weight_diff = float(np.max(np.abs(rma_poison.expert_weights_ - rma_clean.expert_weights_)))
    max_abs_diff_t_none = float(np.max(np.abs(p_evict_t_none - p_clean_t_none)))

    # --- 2. Delayed Detection & Unlearning (10 clean batches arrive AFTER poison before eviction) ---
    for s in range(0, n_post, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n_post)
        t_b = np.arange(s2 + s, s2 + e, dtype=np.float64)
        _, d1 = rma_clean_delayed.predict_with_diagnostics(phi_post[s:e], m0_post[s:e], t=t_b)
        rma_clean_delayed.update(phi_post[s:e], m0_post[s:e], y_post[s:e], t=t_b, expert_preds=d1.get("expert_preds"))
        _, d2 = rma_poison_delayed.predict_with_diagnostics(phi_post[s:e], m0_post[s:e], t=t_b)
        rma_poison_delayed.update(phi_post[s:e], m0_post[s:e], y_post[s:e], t=t_b, expert_preds=d2.get("expert_preds"))

    t_q_del = float(s3 + 10.0)
    p_del_clean, diag_del_clean = rma_clean_delayed.predict_with_diagnostics(phi_ev, m0_ev, t=t_q_del)
    p_del_before = rma_poison_delayed.predict_proba(phi_ev, m0_ev, t=t_q_del)
    t0 = time.perf_counter()
    rma_poison_delayed.evict(poison_ids)
    evict_del_ms = (time.perf_counter() - t0) * 1000.0
    p_del_after, diag_del_after = rma_poison_delayed.predict_with_diagnostics(phi_ev, m0_ev, t=t_q_del)
    delayed_max_diff = float(np.max(np.abs(p_del_after - p_del_clean)))
    delayed_expert_preds_max_diff = float(
        np.max(np.abs(diag_del_after["expert_preds"] - diag_del_clean["expert_preds"]))
    )
    delayed_meta_weights_l1 = float(
        np.sum(np.abs(rma_poison_delayed.expert_weights_ - rma_clean_delayed.expert_weights_))
    )

    # --- 3. Online LoRA under identical poisoning (cannot evict!) ---
    lora_clean = OnlineLoRARunner("ProsusAI/finbert", "multiclass", DEVICE, lr=best_lora_lr, n_steps=1, seed=42)
    lora_poison = OnlineLoRARunner("ProsusAI/finbert", "multiclass", DEVICE, lr=best_lora_lr, n_steps=1, seed=42)
    for s in range(0, n_pre, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n_pre)
        lora_clean.update(txt_pre[s:e], y_pre[s:e])
        lora_poison.update(txt_pre[s:e], y_pre[s:e])
    p_lora_clean_imm = lora_clean.predict(txt_ev)
    p_lora_clean_aud = lora_clean.predict(texts_aud)

    for s in range(0, n_poi, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n_poi)
        lora_poison.update(txt_poi[s:e], y_poi_flip[s:e])
    p_lora_poi_imm = lora_poison.predict(txt_ev)
    p_lora_poi_aud = lora_poison.predict(texts_aud)

    # Now feed the 10 clean post-poison batches to both LoRA models (only way LoRA can "recover" without full retrain)
    for s in range(0, n_post, BATCH_SIZE):
        e = min(s + BATCH_SIZE, n_post)
        lora_clean.update(txt_post[s:e], y_post[s:e])
        lora_poison.update(txt_post[s:e], y_post[s:e])
    p_lora_clean_del = lora_clean.predict(txt_ev)
    p_lora_poi_del = lora_poison.predict(txt_ev)
    lora_del_max_diff = float(np.max(np.abs(p_lora_poi_del - p_lora_clean_del)))
    lora_clean.cleanup()
    lora_poison.cleanup()

    res = {
        "n_clean_prefix": n_pre,
        "n_poison_flipped": n_poi,
        "n_delayed_clean_suffix": n_post,
        "n_eval": n_eval,
        "lora_lr_used": best_lora_lr,
        "immediate_unlearning": {
            "rma_clean_ref": mc_metrics(y_ev, p_clean_imm),
            "rma_poisoned": mc_metrics(y_ev, p_poisoned_imm),
            "rma_poisoned_auditor": mc_metrics(y_aud, p_poisoned_aud),
            "rma_after_evict": mc_metrics(y_ev, p_evict_explicit),
            "rma_after_evict_auditor": mc_metrics(y_aud, p_evict_aud),
            "n_evicted": int(n_evicted),
            "evict_ms": round(evict_ms, 3),
            "max_abs_diff_explicit_t": max_abs_diff_explicit,
            "max_weight_diff": max_weight_diff,
            "max_abs_diff_t_none": max_abs_diff_t_none,
            "exact_recovery_lt_1e10": bool(max_abs_diff_explicit < 1e-10),
            "lora_clean_ref": mc_metrics(y_ev, p_lora_clean_imm),
            "lora_clean_auditor": mc_metrics(y_aud, p_lora_clean_aud),
            "lora_poisoned": mc_metrics(y_ev, p_lora_poi_imm),
            "lora_poisoned_auditor": mc_metrics(y_aud, p_lora_poi_aud),
        },
        "delayed_discovery_unlearning": {
            "rma_clean_ref": mc_metrics(y_ev, p_del_clean),
            "rma_poisoned_plus_10clean": mc_metrics(y_ev, p_del_before),
            "rma_after_delayed_evict": mc_metrics(y_ev, p_del_after),
            "evict_ms": round(evict_del_ms, 3),
            "rma_delayed_expert_preds_max_diff": delayed_expert_preds_max_diff,
            "rma_delayed_meta_weights_l1": round(delayed_meta_weights_l1, 6),
            "rma_delayed_max_abs_diff": round(delayed_max_diff, 6),
            "lora_clean_ref": mc_metrics(y_ev, p_lora_clean_del),
            "lora_poisoned_plus_10clean": mc_metrics(y_ev, p_lora_poi_del),
            "lora_delayed_max_abs_diff": round(lora_del_max_diff, 6),
        },
    }

    imm = res["immediate_unlearning"]
    dl = res["delayed_discovery_unlearning"]
    print(f"  [Immediate] RMA Clean={imm['rma_clean_ref']['acc']}/{imm['rma_clean_ref']['nll']} -> Poisoned={imm['rma_poisoned']['acc']}/{imm['rma_poisoned']['nll']} -> Evicted={imm['rma_after_evict']['acc']}/{imm['rma_after_evict']['nll']} (max_diff={imm['max_abs_diff_explicit_t']:.2e}, w_diff={imm['max_weight_diff']:.2e}, {imm['evict_ms']:.2f}ms)")
    print(f"  [Immediate] LoRA Clean={imm['lora_clean_ref']['acc']}/{imm['lora_clean_ref']['nll']} -> Poisoned={imm['lora_poisoned']['acc']}/{imm['lora_poisoned']['nll']} (AudRet dropped {imm['lora_clean_auditor']['acc']} -> {imm['lora_poisoned_auditor']['acc']})")
    print(f"  [Delayed+10] RMA Clean={dl['rma_clean_ref']['acc']}/{dl['rma_clean_ref']['nll']} -> StillPoisoned={dl['rma_poisoned_plus_10clean']['acc']}/{dl['rma_poisoned_plus_10clean']['nll']} -> DelayedEvict={dl['rma_after_delayed_evict']['acc']}/{dl['rma_after_delayed_evict']['nll']} (exp_diff={dl['rma_delayed_expert_preds_max_diff']:.2e}, comb_diff={dl['rma_delayed_max_abs_diff']:.4f}, w_l1={dl['rma_delayed_meta_weights_l1']:.4f})")
    print(f"  [Delayed+10] LoRA Clean={dl['lora_clean_ref']['acc']}/{dl['lora_clean_ref']['nll']} -> Poisoned+10Clean={dl['lora_poisoned_plus_10clean']['acc']}/{dl['lora_poisoned_plus_10clean']['nll']} (max_diff={dl['lora_delayed_max_abs_diff']:.4f})")
    return res


def load_finbert_datasets() -> dict[str, Any]:
    print("Loading FinBERT datasets & extracting frozen features (fp16 on GPU)...")
    tw = load_dataset("zeroshot/twitter-financial-news-sentiment")
    tw_texts_all = list(tw["train"]["text"]) + list(tw["validation"]["text"])
    tw_raw_all = np.array(list(tw["train"]["label"]) + list(tw["validation"]["label"]), dtype=np.int64)
    tw_y_all = np.array([1, 0, 2], dtype=np.int64)[tw_raw_all]  # canonical FinBERT {0:pos, 1:neg, 2:neu}

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tw_texts_all))
    # 4000 for Regime A/C, next 2920 for Regime B1 (1920 stream + 1000 holdout)
    idx_a = perm[:4000]
    idx_b = perm[4000:6920]

    aud = load_dataset("FinanceInc/auditor_sentiment")
    aud_map = np.array([1, 2, 0], dtype=np.int64)
    aud_tr_texts_raw = list(aud["train"]["sentence"])
    aud_tr_y_raw = aud_map[np.array(aud["train"]["label"], dtype=np.int64)]
    perm_aud = rng.permutation(len(aud_tr_texts_raw))
    aud_tr_texts = [aud_tr_texts_raw[i] for i in perm_aud[:1500]]
    aud_tr_y = aud_tr_y_raw[perm_aud[:1500]]

    aud_te_texts = list(aud["test"]["sentence"])
    aud_te_y = aud_map[np.array(aud["test"]["label"], dtype=np.int64)]

    tw_texts = [tw_texts_all[i] for i in idx_a]
    tw_y = tw_y_all[idx_a]
    tw_b_texts = [tw_texts_all[i] for i in idx_b]
    tw_b_y = tw_y_all[idx_b]

    f_tw = extract_backbone_features("ProsusAI/finbert", tw_texts, DEVICE, pool="cls")
    f_tw_b = extract_backbone_features("ProsusAI/finbert", tw_b_texts, DEVICE, pool="cls")
    f_aud_tr = extract_backbone_features("ProsusAI/finbert", aud_tr_texts, DEVICE, pool="cls")
    f_aud_te = extract_backbone_features("ProsusAI/finbert", aud_te_texts, DEVICE, pool="cls")

    return {
        "tw_texts": tw_texts, "tw_y": tw_y, "tw_phi": f_tw["phi"], "tw_pooler": f_tw["pooler"], "tw_m0": f_tw["m0"],
        "tw_b_texts": tw_b_texts, "tw_b_y": tw_b_y, "tw_b_phi": f_tw_b["phi"], "tw_b_pooler": f_tw_b["pooler"], "tw_b_m0": f_tw_b["m0"],
        "aud_tr_texts": aud_tr_texts, "aud_tr_y": aud_tr_y, "aud_tr_phi": f_aud_tr["phi"], "aud_tr_pooler": f_aud_tr["pooler"], "aud_tr_m0": f_aud_tr["m0"],
        "aud_te_texts": aud_te_texts, "aud_te_y": aud_te_y, "aud_te_phi": f_aud_te["phi"], "aud_te_pooler": f_aud_te["pooler"], "aud_te_m0": f_aud_te["m0"],
        "head_w": f_tw["head_w"], "head_b": f_tw["head_b"],
        "extract_ms_per_item": f_tw["ms_per_item"],
    }


def _save_partial(full: dict[str, Any], out_path: Path) -> None:
    out_path.write_text(json.dumps(full, indent=2), encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    out_path = OUT_DIR / "results_llm_killtest.json"
    full: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
    }
    if out_path.exists():
        try:
            full = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    fin_data = load_finbert_datasets()

    if "regime_a_finbert_domain_shift" not in full:
        full["regime_a_finbert_domain_shift"] = run_regime_a_finbert(fin_data)
        _save_partial(full, out_path)
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    best_lora_cfg = full["regime_a_finbert_domain_shift"]["methods"]["online_lora_best"]["config"]
    best_lora_lr = float(best_lora_cfg.split("_")[0].split("=")[1])

    if "regime_b1_finbert_abrupt_slice_flip" not in full:
        full["regime_b1_finbert_abrupt_slice_flip"] = run_regime_b1_finbert_abrupt(fin_data)
        _save_partial(full, out_path)
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if "regime_c_poisoning_unlearning" not in full:
        full["regime_c_poisoning_unlearning"] = run_regime_c_unlearning(fin_data, best_lora_lr=best_lora_lr)
        _save_partial(full, out_path)
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if "regime_b2_toxicbert_abrupt_policy" not in full:
        full["regime_b2_toxicbert_abrupt_policy"] = run_regime_b2_toxicbert()
        _save_partial(full, out_path)
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    full["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    _save_partial(full, out_path)
    print(f"\nALL REGIMES COMPLETE in {full['total_wall_sec']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
