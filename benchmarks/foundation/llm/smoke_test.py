"""Quick diagnostic & smoke test for Worker 2 (LLM Track):
1. Verify real label mappings & frozen-base performance for:
   - Track 1 (Multiclass): ProsusAI/finbert on FinanceInc/auditor_sentiment (in-domain)
     and zeroshot/twitter-financial-news-sentiment (shifted FinTwit stream).
   - Track 2 (Binary): unitary/toxic-bert on google/civil_comments (real moderation shift).
2. Run a fast prequential smoke test of RepresentationAdapter vs Frozen Base & kNN-LM.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from residual_memory_adapter import RepresentationAdapter

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def extract_phi_m0(
    model_name: str,
    texts: list[str],
    batch_size: int = 64,
    max_length: int = 128,
    pool: str = "cls",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen representation phi(x) and base logits m0(x) in fp16 (<= 2 GB VRAM)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32
    ).to(DEVICE)
    model.eval()

    phis = []
    logits_all = []
    t0 = time.perf_counter()
    for s in range(0, len(texts), batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(DEVICE)
        out = model(**enc, output_hidden_states=True)
        h_last = out.hidden_states[-1]  # (B, L, D)
        if pool == "cls":
            phi = h_last[:, 0, :]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).to(h_last.dtype)
            phi = (h_last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        phis.append(phi.float().cpu().numpy())
        logits_all.append(out.logits.float().cpu().numpy())

    elapsed = time.perf_counter() - t0
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[{model_name}] Extracted {len(texts)} rows in {elapsed:.2f}s (device={DEVICE})")
    return np.concatenate(phis, axis=0), np.concatenate(logits_all, axis=0)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def main() -> None:
    results = {}

    # ------------------------------------------------------------------
    # 1. FinBERT: verify label mappings on auditor_sentiment & twitter_fin
    # ------------------------------------------------------------------
    print("\n=== TRACK 1: ProsusAI/finbert ===")
    # FinBERT id2label: {0: 'positive', 1: 'negative', 2: 'neutral'}
    aud = load_dataset("FinanceInc/auditor_sentiment")
    aud_test_texts = list(aud["test"]["sentence"])
    aud_test_raw = np.array(aud["test"]["label"], dtype=np.int64)
    print("auditor_sentiment sample per raw label:")
    for lbl in [0, 1, 2]:
        idx = np.where(aud_test_raw == lbl)[0][:2]
        print(f"  raw {lbl}: {[aud_test_texts[i] for i in idx]}")

    # Map auditor_sentiment raw labels -> FinBERT canonical {0: pos, 1: neg, 2: neu}
    # Let's inspect predictions directly to be 100% certain of label alignment!
    phi_aud, m0_aud = extract_phi_m0("ProsusAI/finbert", aud_test_texts, batch_size=64)
    pred_aud = np.argmax(m0_aud, axis=1)
    # Confusion matrix between raw labels and FinBERT labels
    cm = np.zeros((3, 3), dtype=int)
    for r, p in zip(aud_test_raw, pred_aud):
        cm[r, p] += 1
    print("Confusion (rows=auditor_raw, cols=finbert {0:pos,1:neg,2:neu}):\n", cm)
    # Canonical mapping for auditor_sentiment: raw 0=neg->1, raw 1=neu->2, raw 2=pos->0
    aud_map = np.array([1, 2, 0], dtype=np.int64)
    y_aud = aud_map[aud_test_raw]
    p0_aud = softmax_np(m0_aud)
    fin_aud_metrics = {
        "n": len(y_aud),
        "acc": float(accuracy_score(y_aud, pred_aud)),
        "macro_f1": float(f1_score(y_aud, pred_aud, average="macro")),
        "nll": float(log_loss(y_aud, p0_aud, labels=[0, 1, 2])),
    }
    print("FinBERT on auditor_sentiment (in-domain test):", fin_aud_metrics)

    # Twitter financial news sentiment: raw {0: Bearish(neg), 1: Bullish(pos), 2: Neutral}
    # Map to FinBERT canonical {0: pos, 1: neg, 2: neu}: raw 0->1, raw 1->0, raw 2->2
    tw = load_dataset("zeroshot/twitter-financial-news-sentiment")
    tw_texts = list(tw["train"]["text"])[:3000]
    tw_raw = np.array(tw["train"]["label"][:3000], dtype=np.int64)
    tw_map = np.array([1, 0, 2], dtype=np.int64)
    y_tw = tw_map[tw_raw]

    phi_tw, m0_tw = extract_phi_m0("ProsusAI/finbert", tw_texts, batch_size=64)
    p0_tw = softmax_np(m0_tw)
    pred0_tw = np.argmax(p0_tw, axis=1)
    cm_tw = np.zeros((3, 3), dtype=int)
    for r, p in zip(y_tw, pred0_tw):
        cm_tw[r, p] += 1
    print("Confusion (rows=tw_canonical {0:pos,1:neg,2:neu}, cols=finbert_pred):\n", cm_tw)
    fin_tw_base = {
        "n": len(y_tw),
        "acc": float(accuracy_score(y_tw, pred0_tw)),
        "macro_f1": float(f1_score(y_tw, pred0_tw, average="macro")),
        "nll": float(log_loss(y_tw, p0_tw, labels=[0, 1, 2])),
    }
    print("FinBERT Frozen Base on FinTwit (3000 stream):", fin_tw_base)

    # Smoke test RepresentationAdapter (strictly prequential, batch_size=32)
    adapter = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
    preds_rma = np.zeros_like(p0_tw)
    bs = 32
    t0 = time.perf_counter()
    for s in range(0, len(y_tw), bs):
        e = min(s + bs, len(y_tw))
        p_hat, diag = adapter.predict_with_diagnostics(phi_tw[s:e], m0_tw[s:e])
        preds_rma[s:e] = p_hat
        adapter.update(phi_tw[s:e], m0_tw[s:e], y_tw[s:e], expert_preds=diag.get("expert_preds"))
    dt_rma = time.perf_counter() - t0
    preds_rma = np.clip(preds_rma, 1e-12, 1.0)
    preds_rma /= preds_rma.sum(axis=1, keepdims=True)
    fin_tw_rma = {
        "acc": float(accuracy_score(y_tw, np.argmax(preds_rma, axis=1))),
        "macro_f1": float(f1_score(y_tw, np.argmax(preds_rma, axis=1), average="macro")),
        "nll": float(log_loss(y_tw, preds_rma, labels=[0, 1, 2])),
        "ms_per_batch": float(dt_rma * 1000.0 / (len(y_tw) / bs)),
        "final_weights": adapter.report_weights(),
    }
    print("FinBERT + RMA on FinTwit (prequential):", fin_tw_rma)

    # Check retention on auditor_sentiment test set AFTER adapting to FinTwit!
    p_aud_after = adapter.predict_proba(phi_aud, m0_aud)
    fin_aud_after = {
        "acc": float(accuracy_score(y_aud, np.argmax(p_aud_after, axis=1))),
        "macro_f1": float(f1_score(y_aud, np.argmax(p_aud_after, axis=1), average="macro")),
        "nll": float(log_loss(y_aud, p_aud_after, labels=[0, 1, 2])),
    }
    print("FinBERT + RMA Retention on auditor_sentiment (in-domain test):", fin_aud_after)

    results["finbert_smoke"] = {
        "auditor_base": fin_aud_metrics,
        "fintwit_base": fin_tw_base,
        "fintwit_rma": fin_tw_rma,
        "auditor_rma_after_fintwit": fin_aud_after,
    }

    # ------------------------------------------------------------------
    # 2. unitary/toxic-bert on google/civil_comments (streaming 4000 rows)
    # ------------------------------------------------------------------
    print("\n=== TRACK 2: unitary/toxic-bert on google/civil_comments ===")
    cc = load_dataset("google/civil_comments", split="test", streaming=True)
    cc_texts, cc_tox, cc_insult, cc_idatt = [], [], [], []
    for row in cc:
        txt = row["text"]
        if not txt or len(txt.strip()) < 5:
            continue
        cc_texts.append(txt)
        cc_tox.append(float(row["toxicity"]))
        cc_insult.append(float(row["insult"]))
        cc_idatt.append(float(row["identity_attack"]))
        if len(cc_texts) >= 4000:
            break
    cc_tox_arr = np.array(cc_tox, dtype=np.float64)
    cc_ins_arr = np.array(cc_insult, dtype=np.float64)
    cc_ida_arr = np.array(cc_idatt, dtype=np.float64)
    y_cc = (cc_tox_arr >= 0.5).astype(np.int64)
    print(
        f"CivilComments 4000 sample stats: tox>=0.5: {y_cc.mean():.3f}, "
        f"tox>=0.2: {(cc_tox_arr>=0.2).mean():.3f}, "
        f"insult>=0.3: {(cc_ins_arr>=0.3).mean():.3f}, "
        f"id_attack>=0.2: {(cc_ida_arr>=0.2).mean():.3f}"
    )

    phi_cc, m0_cc_all = extract_phi_m0("unitary/toxic-bert", cc_texts, batch_size=64)
    m0_cc = m0_cc_all[:, 0].astype(np.float64)  # label 0 = 'toxic'
    p0_cc = sigmoid_np(m0_cc)
    tox_base = {
        "n": len(y_cc),
        "pos_rate": float(y_cc.mean()),
        "acc": float(accuracy_score(y_cc, (p0_cc >= 0.5).astype(int))),
        "f1": float(f1_score(y_cc, (p0_cc >= 0.5).astype(int))),
        "auroc": float(roc_auc_score(y_cc, p0_cc)),
        "nll": float(log_loss(y_cc, np.clip(p0_cc, 1e-7, 1 - 1e-7))),
    }
    print("toxic-bert Frozen Base on CivilComments (tox>=0.5):", tox_base)

    # Also test stricter real moderation policy (tox >= 0.2 OR insult >= 0.3)
    y_cc_strict = ((cc_tox_arr >= 0.2) | (cc_ins_arr >= 0.3)).astype(np.int64)
    tox_base_strict = {
        "pos_rate": float(y_cc_strict.mean()),
        "acc": float(accuracy_score(y_cc_strict, (p0_cc >= 0.5).astype(int))),
        "f1": float(f1_score(y_cc_strict, (p0_cc >= 0.5).astype(int))),
        "auroc": float(roc_auc_score(y_cc_strict, p0_cc)),
        "nll": float(log_loss(y_cc_strict, np.clip(p0_cc, 1e-7, 1 - 1e-7))),
    }
    print("toxic-bert Frozen Base on CivilComments (strict policy):", tox_base_strict)

    adapter_cc = RepresentationAdapter(task="binary", metric="cosine", window_size=4000)
    preds_cc = np.zeros_like(p0_cc)
    t0 = time.perf_counter()
    for s in range(0, len(y_cc_strict), bs):
        e = min(s + bs, len(y_cc_strict))
        p_hat, diag = adapter_cc.predict_with_diagnostics(phi_cc[s:e], m0_cc[s:e])
        preds_cc[s:e] = p_hat
        adapter_cc.update(phi_cc[s:e], m0_cc[s:e], y_cc_strict[s:e], expert_preds=diag.get("expert_preds"))
    dt_cc = time.perf_counter() - t0
    tox_rma_strict = {
        "acc": float(accuracy_score(y_cc_strict, (preds_cc >= 0.5).astype(int))),
        "f1": float(f1_score(y_cc_strict, (preds_cc >= 0.5).astype(int))),
        "auroc": float(roc_auc_score(y_cc_strict, preds_cc)),
        "nll": float(log_loss(y_cc_strict, np.clip(preds_cc, 1e-7, 1 - 1e-7))),
        "ms_per_batch": float(dt_cc * 1000.0 / (len(y_cc_strict) / bs)),
        "final_weights": adapter_cc.report_weights(),
    }
    print("toxic-bert + RMA on CivilComments (strict policy, prequential):", tox_rma_strict)

    results["toxicbert_smoke"] = {
        "civil_standard_base": tox_base,
        "civil_strict_base": tox_base_strict,
        "civil_strict_rma": tox_rma_strict,
    }

    out_path = OUT_DIR / "smoke_test_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved smoke test results to {out_path}")


if __name__ == "__main__":
    main()
