"""Scrutiny Gauntlet 1: Ruthless Anti-Forgetting Audit (Zero-Slop Check).

Tests whether Spike A's "External Geometry = Free Anti-Forgetting" is:
  (A) Genuine Pareto superiority driven by lower cross-domain kernel bleed (W_cross / W_self), OR
  (B) Simply a weaker plasticity-stability trade-off point on the exact same curve!

Audits BOTH:
  1. Cross-Style Shift: FinBERT (FinTwit n=4,000 -> Auditor formal news n=969)
  2. Same-Style Shift: ToxicBERT (CivilComments P1 toxicity n=800 -> P2 id_attack|threat n=3,200,
     evaluated on HO_tgt n=1,000 and HO_std n=1,000 — IDENTICAL writing style!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from residual_memory_adapter.universal import (
    RepresentationAdapter,
    UniversalExpertSpec,
    diagnose_representation,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_JSON = Path(__file__).resolve().parent / "results" / "scrutiny_1_results.json"


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


@torch.no_grad()
def embed_external(model_id: str, texts: list[str], batch_size: int = 128) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
    is_bge = "bge" in model_id.lower()
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        h = mdl(**enc).last_hidden_state
        if is_bge:
            v = h[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        outs.append(v.cpu().numpy().astype(np.float32))
    del mdl
    torch.cuda.empty_cache()
    return _l2(np.concatenate(outs, axis=0))


@torch.no_grad()
def extract_clf(model_id: str, texts: list[str], pool: str, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_id).to(DEVICE).eval()
    phis, logits = [], []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        out = mdl(**enc, output_hidden_states=True)
        h = out.hidden_states[-1]
        if pool == "cls":
            v = h[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        phis.append(v.cpu().numpy().astype(np.float32))
        logits.append(out.logits.cpu().numpy().astype(np.float32))
    del mdl
    torch.cuda.empty_cache()
    return _l2(np.concatenate(phis, axis=0)), np.concatenate(logits, axis=0)


def kernel_bleed_audit(
    mem_phi: np.ndarray,
    q_self: np.ndarray,
    q_cross: np.ndarray,
    k: int = 64,
    kappa: float = 15.0,
) -> dict[str, float]:
    """Compute exact cosine & kernel bleed ratio W_cross / W_self."""
    M = _l2(mem_phi)
    Qs = _l2(q_self)
    Qc = _l2(q_cross)

    sim_s = Qs @ M.T
    sim_c = Qc @ M.T
    # Top-k similarities
    top_s = np.partition(sim_s, -k, axis=1)[:, -k:]
    top_c = np.partition(sim_c, -k, axis=1)[:, -k:]

    w_s = np.exp(kappa * (top_s - 1.0)).sum(axis=1)
    w_c = np.exp(kappa * (top_c - 1.0)).sum(axis=1)

    return {
        "top64_cos_self": round(float(top_s.mean()), 4),
        "top64_cos_cross": round(float(top_c.mean()), 4),
        "cos_gap_self_minus_cross": round(float(top_s.mean() - top_c.mean()), 4),
        "kernel_mass_self": round(float(w_s.mean()), 4),
        "kernel_mass_cross": round(float(w_c.mean()), 4),
        "bleed_ratio_Wcross_over_Wself": round(float(w_c.mean() / max(w_s.mean(), 1e-12)), 4),
    }


def make_scaled_experts(lam_scale: float, kappa_scale: float = 1.0) -> tuple[UniversalExpertSpec, ...]:
    """Scale regularization lambda and sharpness kappa to sweep plasticity-stability Pareto curve."""
    return (
        UniversalExpertSpec("frozen_base", "frozen", global_hl=0.0),
        UniversalExpertSpec("global_fast", "global", global_hl=200.0),
        UniversalExpertSpec("global_med", "global", global_hl=800.0),
        UniversalExpertSpec("local_raw_sharp_fast", "local", global_hl=0.0, local_hl=200.0, kappa=25.0 * kappa_scale, lam=0.8 * lam_scale),
        UniversalExpertSpec("local_raw_broad_med", "local", global_hl=0.0, local_hl=600.0, kappa=12.0 * kappa_scale, lam=1.2 * lam_scale),
        UniversalExpertSpec("local_hier_sharp_fast", "local", global_hl=200.0, local_hl=150.0, kappa=25.0 * kappa_scale, lam=0.8 * lam_scale),
        UniversalExpertSpec("local_hier_mid_med", "local", global_hl=500.0, local_hl=500.0, kappa=15.0 * kappa_scale, lam=1.2 * lam_scale),
        UniversalExpertSpec("local_hier_broad_slow", "local", global_hl=1600.0, local_hl=2000.0, kappa=10.0 * kappa_scale, lam=2.5 * lam_scale),
        UniversalExpertSpec("escape_fast", "escape", global_hl=0.0, local_hl=250.0, kappa=20.0 * kappa_scale, lam=1.0 * lam_scale),
        UniversalExpertSpec("escape_med", "escape", global_hl=0.0, local_hl=800.0, kappa=12.0 * kappa_scale, lam=1.5 * lam_scale),
    )


def nll_mc(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def nll_bin(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def run_fintwit_audit() -> dict:
    print("\n" + "=" * 78)
    print("AUDIT 1A: CROSS-STYLE SHIFT (FinBERT -> FinTwit n=4,000 + Auditor n=969)")
    print("=" * 78)
    ds_ft = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(ds_ft))[:4000]
    ft_texts = [ds_ft[int(i)]["text"] for i in idx]
    # Dataset label: 0=Bearish, 1=Bullish, 2=Neutral -> FinBERT order: 0=positive, 1=negative, 2=neutral
    map_ft = {0: 1, 1: 0, 2: 2}
    ft_y = np.array([map_ft[int(ds_ft[int(i)]["label"])] for i in idx], dtype=int)

    ds_au = load_dataset("FinanceInc/auditor_sentiment", split="test")
    au_texts = [r["sentence"] for r in ds_au]
    # auditor_sentiment: 0=negative, 1=neutral, 2=positive -> FinBERT order: 0=pos, 1=neg, 2=neu
    map_au = {0: 1, 1: 2, 2: 0}
    au_y = np.array([map_au[int(r["label"])] for r in ds_au], dtype=int)

    ft_int, ft_m0 = extract_clf("ProsusAI/finbert", ft_texts, pool="cls")
    au_int, au_m0 = extract_clf("ProsusAI/finbert", au_texts, pool="cls")
    ft_bge = embed_external("BAAI/bge-small-en-v1.5", ft_texts)
    au_bge = embed_external("BAAI/bge-small-en-v1.5", au_texts)
    ft_mini = embed_external("sentence-transformers/all-MiniLM-L6-v2", ft_texts)
    au_mini = embed_external("sentence-transformers/all-MiniLM-L6-v2", au_texts)
    ft_hyb = _l2(np.concatenate([ft_int, ft_bge], axis=1))
    au_hyb = _l2(np.concatenate([au_int, au_bge], axis=1))

    reps = {
        "internal_finbert_cls": (ft_int, au_int),
        "decoupled_BGE_33M": (ft_bge, au_bge),
        "decoupled_MiniLM_22M": (ft_mini, au_mini),
        "hybrid_int_plus_BGE": (ft_hyb, au_hyb),
    }

    out = {"bleed": {}, "pareto": {}}
    print("\n--- Kernel Bleed Matrix (Memory = first 3000 FinTwit; Q_self = last 1000 FinTwit; Q_cross = 969 Auditor) ---")
    for name, (fp, ap) in reps.items():
        b = kernel_bleed_audit(fp[:3000], fp[3000:], ap, k=64, kappa=15.0)
        diag = diagnose_representation(fp[:1000], ft_m0[:1000])
        b["PR"] = round(float(diag["participation_ratio"]), 2)
        b["R2"] = round(float(diag["r2_phi_from_m0"]), 4)
        out["bleed"][name] = b
        print(
            f"  {name:24s} | cos_self={b['top64_cos_self']:.4f} cos_cross={b['top64_cos_cross']:.4f} "
            f"(gap={b['cos_gap_self_minus_cross']:+.4f}) | W_cross/W_self={b['bleed_ratio_Wcross_over_Wself']:.4f} "
            f"| PR={b['PR']} R2={b['R2']}"
        )

    print("\n--- Matched-Plasticity Pareto Sweep (lam_scale in [0.25, 0.5, 1.0, 2.5, 6.0]) ---")
    for name, (fp, ap) in reps.items():
        out["pareto"][name] = []
        for lam_s in [0.25, 0.5, 1.0, 2.5, 6.0]:
            ad = RepresentationAdapter(
                task="multiclass",
                n_classes=3,
                metric="cosine",
                experts=make_scaled_experts(lam_s),
                window_size=5000,
                k_neighbors=64,
            )
            preds = []
            bs = 32
            for s in range(0, len(ft_y), bs):
                e = min(s + bs, len(ft_y))
                p = ad.predict_proba(fp[s:e], ft_m0[s:e])
                preds.append(p)
                ad.update(fp[s:e], ft_m0[s:e], ft_y[s:e])
            P = np.vstack(preds)
            ft_acc = float(np.mean(np.argmax(P, axis=1) == ft_y))
            ft_nll = nll_mc(P, ft_y)
            # Retention on Auditor + mean residual L2 norm shift vs frozen on last 200 FinTwit vs Auditor
            P_au = ad.predict_proba(ap, au_m0)
            au_acc = float(np.mean(np.argmax(P_au, axis=1) == au_y))
            au_nll = nll_mc(P_au, au_y)
            # Logit shift magnitude
            ft_shift = float(np.mean(np.linalg.norm(np.log(np.clip(ad.predict_proba(fp[-256:], ft_m0[-256:]), 1e-7, 1.0)) - np.log(np.clip(np.exp(ft_m0[-256:] - ft_m0[-256:].max(1, keepdims=True)) / np.exp(ft_m0[-256:] - ft_m0[-256:].max(1, keepdims=True)).sum(1, keepdims=True), 1e-7, 1.0)), axis=1)))
            au_shift = float(np.mean(np.linalg.norm(np.log(np.clip(P_au, 1e-7, 1.0)) - np.log(np.clip(np.exp(au_m0 - au_m0.max(1, keepdims=True)) / np.exp(au_m0 - au_m0.max(1, keepdims=True)).sum(1, keepdims=True), 1e-7, 1.0)), axis=1)))
            rec = {
                "lam_scale": lam_s,
                "ft_acc": round(ft_acc, 4),
                "ft_nll": round(ft_nll, 4),
                "au_acc": round(au_acc, 4),
                "au_nll": round(au_nll, 4),
                "self_logit_shift": round(ft_shift, 4),
                "cross_logit_shift": round(au_shift, 4),
                "shift_bleed_ratio": round(au_shift / max(ft_shift, 1e-9), 4),
            }
            out["pareto"][name].append(rec)
            print(
                f"  {name:24s} lam={lam_s:<4} | FinTwit={ft_acc:.4f}/{ft_nll:.4f} | "
                f"Auditor={au_acc:.4f}/{au_nll:.4f} | |dlogp|_self={ft_shift:.3f} |dlogp|_cross={au_shift:.3f} (ratio={rec['shift_bleed_ratio']:.3f})"
            )
    return out


def run_civil_audit() -> dict:
    print("\n" + "=" * 78)
    print("AUDIT 1B: SAME-STYLE POLICY SWITCH (ToxicBERT on CivilComments — ZERO Style Cheat)")
    print("=" * 78)
    ds = load_dataset("google/civil_comments", split="train[:15000]")
    rng = np.random.default_rng(123)
    # Balance positives for target policy (identity_attack >= 0.15 | threat >= 0.15)
    texts_all = [r["text"] for r in ds]
    y_std_all = np.array([1 if r["toxicity"] >= 0.5 else 0 for r in ds], dtype=int)
    y_tgt_all = np.array([1 if (r["identity_attack"] >= 0.15 or r["threat"] >= 0.15) else 0 for r in ds], dtype=int)
    perm = rng.permutation(len(ds))

    p1_idx = perm[:800]
    p2_idx = perm[800:4000]
    ho_idx = perm[4000:5000]

    stream_idx = np.concatenate([p1_idx, p2_idx])
    stream_texts = [texts_all[int(i)] for i in stream_idx]
    stream_y = np.concatenate([y_std_all[p1_idx], y_tgt_all[p2_idx]])
    ho_texts = [texts_all[int(i)] for i in ho_idx]
    ho_y_tgt = y_tgt_all[ho_idx]
    ho_y_std = y_std_all[ho_idx]

    st_int, st_logits = extract_clf("unitary/toxic-bert", stream_texts, pool="mean")
    ho_int, ho_logits = extract_clf("unitary/toxic-bert", ho_texts, pool="mean")
    st_m0 = st_logits[:, 0]
    ho_m0 = ho_logits[:, 0]

    st_bge = embed_external("BAAI/bge-small-en-v1.5", stream_texts)
    ho_bge = embed_external("BAAI/bge-small-en-v1.5", ho_texts)
    st_mini = embed_external("sentence-transformers/all-MiniLM-L6-v2", stream_texts)
    ho_mini = embed_external("sentence-transformers/all-MiniLM-L6-v2", ho_texts)
    st_hyb = _l2(np.concatenate([st_int, st_bge], axis=1))
    ho_hyb = _l2(np.concatenate([ho_int, ho_bge], axis=1))

    reps = {
        "internal_toxicbert_mean": (st_int, ho_int),
        "decoupled_BGE_33M": (st_bge, ho_bge),
        "decoupled_MiniLM_22M": (st_mini, ho_mini),
        "hybrid_int_plus_BGE": (st_hyb, ho_hyb),
    }

    # For same-style CivilComments, compare kernel bleed between target-positive comments vs std-only-positive comments!
    ho_only_tgt = (ho_y_tgt == 1) & (ho_y_std == 0)
    ho_only_std = (ho_y_std == 1) & (ho_y_tgt == 0)
    print(f"  Holdout slice counts: target_only={int(ho_only_tgt.sum())}, std_only={int(ho_only_std.sum())}")

    out = {"bleed_same_style": {}, "pareto": {}}
    for name, (sp, hp) in reps.items():
        # Memory = P2 rows; compare W for holdout target-only vs holdout std-only (same writing style!)
        b = kernel_bleed_audit(sp[800:], hp[ho_only_tgt], hp[ho_only_std], k=64, kappa=15.0)
        out["bleed_same_style"][name] = b
        print(
            f"  {name:24s} | cos_tgt={b['top64_cos_self']:.4f} cos_std={b['top64_cos_cross']:.4f} "
            f"(gap={b['cos_gap_self_minus_cross']:+.4f}) | W_std/W_tgt={b['bleed_ratio_Wcross_over_Wself']:.4f}"
        )

    print("\n--- Matched-Plasticity Pareto Sweep on Same-Style CivilComments (lam_scale in [0.25, 0.5, 1.0, 2.5, 6.0]) ---")
    for name, (sp, hp) in reps.items():
        out["pareto"][name] = []
        for lam_s in [0.25, 0.5, 1.0, 2.5, 6.0]:
            ad = RepresentationAdapter(
                task="binary",
                metric="cosine",
                experts=make_scaled_experts(lam_s),
                window_size=5000,
                k_neighbors=64,
            )
            preds = []
            bs = 32
            for s in range(0, len(stream_y), bs):
                e = min(s + bs, len(stream_y))
                p = ad.predict_proba(sp[s:e], st_m0[s:e])
                if p.ndim == 2:
                    p = p[:, 1]
                preds.append(p)
                ad.update(sp[s:e], st_m0[s:e], stream_y[s:e])
            P = np.concatenate(preds)
            p2_p = P[800:]
            p2_y = stream_y[800:]
            p2_nll = nll_bin(p2_p, p2_y)
            p2_auc = float(roc_auc_score(p2_y, p2_p))
            ho_p = ad.predict_proba(hp, ho_m0)
            if ho_p.ndim == 2:
                ho_p = ho_p[:, 1]
            ho_tgt_auc = float(roc_auc_score(ho_y_tgt, ho_p))
            ho_std_auc = float(roc_auc_score(ho_y_std, ho_p))
            rec = {
                "lam_scale": lam_s,
                "p2_nll": round(p2_nll, 4),
                "p2_auc": round(p2_auc, 4),
                "ho_tgt_auc": round(ho_tgt_auc, 4),
                "ho_std_auc": round(ho_std_auc, 4),
            }
            out["pareto"][name].append(rec)
            print(
                f"  {name:24s} lam={lam_s:<4} | P2 NLL={p2_nll:.4f} AUC={p2_auc:.4f} | "
                f"HO_tgt={ho_tgt_auc:.4f} | HO_std={ho_std_auc:.4f}"
            )
    return out


def main():
    t0 = time.perf_counter()
    res = {
        "fintwit_cross_style": run_fintwit_audit(),
        "civilcomments_same_style": run_civil_audit(),
    }
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nDONE in {res['wall_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
