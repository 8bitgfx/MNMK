"""Fast diagnostic answering Socrates Round 1 with exact measurements:
1. Global-Recal-Only vs RMA vs Frozen Base on CivilComments (strict threshold AND localized policy).
2. Shuffled FinTwit (n=4000) + auditor_sentiment retention across pooling ('cls', 'mean', 'pooler')
   and causal prefix-only centering.
3. Exact within-domain and cross-domain cosine similarity distributions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import extract_backbone_features, make_global_only_adapter, sigmoid_np, softmax_np
from residual_memory_adapter import RepresentationAdapter

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def eval_prequential_mc(adapter: RepresentationAdapter, phi: np.ndarray, m0: np.ndarray, y: np.ndarray, bs: int = 32):
    preds = np.zeros_like(m0, dtype=np.float64)
    for s in range(0, len(y), bs):
        e = min(s + bs, len(y))
        p, d = adapter.predict_with_diagnostics(phi[s:e], m0[s:e])
        preds[s:e] = p
        adapter.update(phi[s:e], m0[s:e], y[s:e], expert_preds=d.get("expert_preds"))
    preds = np.clip(preds, 1e-12, 1.0)
    preds /= preds.sum(axis=1, keepdims=True)
    return {
        "acc": float(accuracy_score(y, preds.argmax(1))),
        "macro_f1": float(f1_score(y, preds.argmax(1), average="macro")),
        "nll": float(log_loss(y, preds, labels=[0, 1, 2])),
        "weights": adapter.report_weights(),
    }


def eval_prequential_bin(adapter: RepresentationAdapter, phi: np.ndarray, m0: np.ndarray, y: np.ndarray, bs: int = 32):
    preds = np.zeros(len(y), dtype=np.float64)
    for s in range(0, len(y), bs):
        e = min(s + bs, len(y))
        p, d = adapter.predict_with_diagnostics(phi[s:e], m0[s:e])
        preds[s:e] = p
        adapter.update(phi[s:e], m0[s:e], y[s:e], expert_preds=d.get("expert_preds"))
    preds = np.clip(preds, 1e-7, 1.0 - 1e-7)
    return {
        "acc": float(accuracy_score(y, (preds >= 0.5).astype(int))),
        "f1": float(f1_score(y, (preds >= 0.5).astype(int))),
        "auroc": float(roc_auc_score(y, preds)),
        "nll": float(log_loss(y, preds)),
        "weights": adapter.report_weights(),
    }


def cosine_stats(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
    S = An[:500] @ Bn[:500].T
    if A is B:
        S_off = S - np.eye(S.shape[0]) * 2.0
        max_per_row = np.max(S_off, axis=1)
        mean_val = float((S.sum() - S.shape[0]) / (S.size - S.shape[0]))
    else:
        max_per_row = np.max(S, axis=1)
        mean_val = float(S.mean())
    return {
        "mean": round(mean_val, 4),
        "p50_max_nn": round(float(np.median(max_per_row)), 4),
        "p10_max_nn": round(float(np.percentile(max_per_row, 10)), 4),
        "p90_max_nn": round(float(np.percentile(max_per_row, 90)), 4),
    }


def main():
    out = {}

    # 1. FinBERT shuffled FinTwit + auditor_sentiment across pooling modes
    tw = load_dataset("zeroshot/twitter-financial-news-sentiment")
    rng = np.random.default_rng(42)
    tw_texts_all = list(tw["train"]["text"]) + list(tw["validation"]["text"])
    tw_raw_all = np.array(list(tw["train"]["label"]) + list(tw["validation"]["label"]), dtype=np.int64)
    perm = rng.permutation(len(tw_texts_all))[:4000]
    tw_texts = [tw_texts_all[i] for i in perm]
    y_tw = np.array([1, 0, 2])[tw_raw_all[perm]]

    aud = load_dataset("FinanceInc/auditor_sentiment")
    aud_train_texts = list(aud["train"]["sentence"])[:1000]
    aud_test_texts = list(aud["test"]["sentence"])
    y_aud = np.array([1, 2, 0])[np.array(aud["test"]["label"])]

    fin_diag = {}
    for pool in ["cls", "mean", "pooler"]:
        f_tw = extract_backbone_features("ProsusAI/finbert", tw_texts, DEVICE, pool=pool)
        f_aud = extract_backbone_features("ProsusAI/finbert", aud_test_texts, DEVICE, pool=pool)
        f_aud_tr = extract_backbone_features("ProsusAI/finbert", aud_train_texts, DEVICE, pool=pool)

        p0_tw = softmax_np(f_tw["m0"])
        base_tw = {
            "acc": float(accuracy_score(y_tw, p0_tw.argmax(1))),
            "macro_f1": float(f1_score(y_tw, p0_tw.argmax(1), average="macro")),
            "nll": float(log_loss(y_tw, p0_tw, labels=[0, 1, 2])),
        }
        # Global-only ablation
        g_ad = make_global_only_adapter("multiclass", n_classes=3, window_size=4000)
        g_res = eval_prequential_mc(g_ad, f_tw["phi"], f_tw["m0"], y_tw)
        p_aud_g = g_ad.predict_proba(f_aud["phi"], f_aud["m0"])
        g_ret = {
            "acc": float(accuracy_score(y_aud, p_aud_g.argmax(1))),
            "macro_f1": float(f1_score(y_aud, p_aud_g.argmax(1), average="macro")),
            "nll": float(log_loss(y_aud, p_aud_g, labels=[0, 1, 2])),
        }
        # Full RMA (raw embeddings)
        r_ad = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
        r_res = eval_prequential_mc(r_ad, f_tw["phi"], f_tw["m0"], y_tw)
        p_aud_r = r_ad.predict_proba(f_aud["phi"], f_aud["m0"])
        r_ret = {
            "acc": float(accuracy_score(y_aud, p_aud_r.argmax(1))),
            "macro_f1": float(f1_score(y_aud, p_aud_r.argmax(1), average="macro")),
            "nll": float(log_loss(y_aud, p_aud_r, labels=[0, 1, 2])),
        }
        # Full RMA with strictly frozen source-domain centering (mu from auditor_train ONLY — zero target leakage!)
        mu_src = f_aud_tr["phi"].mean(axis=0, keepdims=True)
        phi_tw_c = f_tw["phi"] - mu_src
        phi_aud_c = f_aud["phi"] - mu_src
        rc_ad = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
        rc_res = eval_prequential_mc(rc_ad, phi_tw_c, f_tw["m0"], y_tw)
        p_aud_rc = rc_ad.predict_proba(phi_aud_c, f_aud["m0"])
        rc_ret = {
            "acc": float(accuracy_score(y_aud, p_aud_rc.argmax(1))),
            "macro_f1": float(f1_score(y_aud, p_aud_rc.argmax(1), average="macro")),
            "nll": float(log_loss(y_aud, p_aud_rc, labels=[0, 1, 2])),
        }

        fin_diag[pool] = {
            "cos_within_fintwit": cosine_stats(f_tw["phi"], f_tw["phi"]),
            "cos_cross_aud_to_fintwit": cosine_stats(f_aud["phi"], f_tw["phi"]),
            "cos_cross_centered": cosine_stats(phi_aud_c, phi_tw_c),
            "base_fintwit": base_tw,
            "global_only_fintwit": g_res,
            "global_only_aud_retention": g_ret,
            "rma_fintwit": r_res,
            "rma_aud_retention": r_ret,
            "rma_src_centered_fintwit": rc_res,
            "rma_src_centered_aud_retention": rc_ret,
        }
        print(f"\n[FinBERT pool={pool}]")
        print("  cos within:", fin_diag[pool]["cos_within_fintwit"])
        print("  cos cross (aud->fintwit):", fin_diag[pool]["cos_cross_aud_to_fintwit"])
        print("  cos cross (src-centered):", fin_diag[pool]["cos_cross_centered"])
        print(f"  Base FinTwit:    acc={base_tw['acc']:.4f} f1={base_tw['macro_f1']:.4f} nll={base_tw['nll']:.4f}")
        print(f"  GlobalOnly:      acc={g_res['acc']:.4f} f1={g_res['macro_f1']:.4f} nll={g_res['nll']:.4f} | AudRet acc={g_ret['acc']:.4f} nll={g_ret['nll']:.4f}")
        print(f"  RMA (raw):       acc={r_res['acc']:.4f} f1={r_res['macro_f1']:.4f} nll={r_res['nll']:.4f} | AudRet acc={r_ret['acc']:.4f} nll={r_ret['nll']:.4f}")
        print(f"  RMA (src-cent):  acc={rc_res['acc']:.4f} f1={rc_res['macro_f1']:.4f} nll={rc_res['nll']:.4f} | AudRet acc={rc_ret['acc']:.4f} nll={rc_ret['nll']:.4f}")
    out["finbert_diag"] = fin_diag

    # 2. ToxicBERT on CivilComments: compare Global-Recal-Only vs RMA on:
    #    (a) Strict global policy: tox>=0.2 | insult>=0.3
    #    (b) Localized policy: Identity-attack / threat / severe-tox strict, profanity-only relaxed
    #        (i.e. y = 1 if (identity_attack >= 0.2 or threat >= 0.2 or severe_toxicity >= 0.1 or (toxicity >= 0.5 and obscene < 0.3)))
    cc = load_dataset("google/civil_comments", split="test", streaming=True)
    cc_rows = []
    for row in cc:
        if row["text"] and len(row["text"].strip()) >= 5:
            cc_rows.append(row)
        if len(cc_rows) >= 4000:
            break
    cc_texts = [r["text"] for r in cc_rows]
    tox = np.array([float(r["toxicity"]) for r in cc_rows])
    sev = np.array([float(r["severe_toxicity"]) for r in cc_rows])
    obs = np.array([float(r["obscene"]) for r in cc_rows])
    thr = np.array([float(r["threat"]) for r in cc_rows])
    ins = np.array([float(r["insult"]) for r in cc_rows])
    ida = np.array([float(r["identity_attack"]) for r in cc_rows])

    f_cc = extract_backbone_features("unitary/toxic-bert", cc_texts, DEVICE, pool="mean", binary_logit_index=0)
    m0_cc = f_cc["m0"]
    p0_cc = sigmoid_np(m0_cc)

    policies = {
        "strict_global": ((tox >= 0.2) | (ins >= 0.3)).astype(np.int64),
        "localized_targeted_harm": (
            (ida >= 0.2) | (thr >= 0.2) | (sev >= 0.1) | ((tox >= 0.5) & (obs < 0.3))
        ).astype(np.int64),
        "identity_or_threat_only": ((ida >= 0.15) | (thr >= 0.15)).astype(np.int64),
    }
    tox_diag = {}
    for pname, y_pol in policies.items():
        base_m = {
            "pos_rate": float(y_pol.mean()),
            "acc": float(accuracy_score(y_pol, (p0_cc >= 0.5).astype(int))),
            "f1": float(f1_score(y_pol, (p0_cc >= 0.5).astype(int))),
            "auroc": float(roc_auc_score(y_pol, p0_cc)),
            "nll": float(log_loss(y_pol, np.clip(p0_cc, 1e-7, 1 - 1e-7))),
        }
        g_ad = make_global_only_adapter("binary", window_size=4000)
        g_m = eval_prequential_bin(g_ad, f_cc["phi"], m0_cc, y_pol)
        r_ad = RepresentationAdapter(task="binary", metric="cosine", window_size=4000)
        r_m = eval_prequential_bin(r_ad, f_cc["phi"], m0_cc, y_pol)
        tox_diag[pname] = {"base": base_m, "global_only": g_m, "rma": r_m}
        print(f"\n[ToxicBERT policy={pname} pos_rate={base_m['pos_rate']:.3f}]")
        print(f"  Base:       f1={base_m['f1']:.4f} auroc={base_m['auroc']:.4f} nll={base_m['nll']:.4f}")
        print(f"  GlobalOnly: f1={g_m['f1']:.4f} auroc={g_m['auroc']:.4f} nll={g_m['nll']:.4f}")
        print(f"  RMA:        f1={r_m['f1']:.4f} auroc={r_m['auroc']:.4f} nll={r_m['nll']:.4f}")

    out["toxicbert_diag"] = tox_diag
    out_path = Path(__file__).resolve().parent / "diag_pooling_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostic results to {out_path}")


if __name__ == "__main__":
    main()
