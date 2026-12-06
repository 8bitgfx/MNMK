"""Program 4 (U-RMA) — Worker 2 (LLM Track) Extensions (Socrates Round 2):
1. Delayed-Feedback Stress Test (D = 0, 5, 20 batches) on:
   - ToxicBERT on CivilComments (100% real abrupt policy switch: standard -> identity/threat)
   - FinBERT on FinTwit (natural domain shift)
   Compares Frozen Base, Default RMA (meta_eta=0.15), Delayed-Tempered RMA (meta_eta=0.15/(1+D/5)),
   and Online LoRA under identical causal feedback delay D.
2. Modern Autoregressive Decoder LLM Track: Qwen/Qwen2.5-1.5B-Instruct (1.54B params, 28 layers, bf16)
   - Frozen representation phi(x): last-token final hidden state (1536-d)
   - Frozen base m0(x): zero-shot prompted next-token logits over {' Positive', ' Negative', ' Neutral'}
   - Prequential adaptation on real FinTwit (n=2,400) + retention on auditor_sentiment (n=969)
   - Compares Frozen Zero-Shot Qwen2.5-1.5B, Global-Recal-Only, kNN-LM, Online Head-Only AdamW,
     Online LoRA (r=8 on q_proj/v_proj, swept 4 LRs: 1e-5, 5e-5, 2e-4, 5e-4), and Universal RMA,
     with exact predict_ms, update_ms, total_ms, and peak GPU VRAM.
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import (
    KNNLMRunner,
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
    out["auroc"] = round(float(roc_auc_score(y_true, p)), 4) if len(np.unique(y_true)) == 2 else float("nan")
    return out


def compute_geometry_invariants(phi: np.ndarray, m0: np.ndarray) -> dict[str, float]:
    """Unified cross-track geometric invariants (VLM / LLM / TFM):
    - eff_rank: exp(-sum p_i log p_i) on centered L2-normalized phi(x) singular values squared
    - r2_phi_given_m0: fraction of variance of centered L2-normalized phi(x) linearly explained by m0(x)
    """
    X = np.asarray(phi, dtype=np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Xc = X - X.mean(axis=0, keepdims=True)
    # SVD on up to 2000 rows for fast exact spectrum
    Xs = Xc[:2000]
    s = np.linalg.svd(Xs, compute_uv=False)
    eig = (s ** 2)
    p = eig / max(float(eig.sum()), 1e-12)
    p_pos = p[p > 1e-12]
    eff_rank_entropy = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    eff_rank_pr = float(1.0 / max(float(np.sum(p ** 2)), 1e-12))

    M = np.asarray(m0, dtype=np.float64)
    if M.ndim == 1:
        M = M[:, None]
    Ms = M[: len(Xs)]
    Ms = Ms - Ms.mean(axis=0, keepdims=True)
    reg = 1e-6 * np.eye(Ms.shape[1])
    B = np.linalg.solve(Ms.T @ Ms + reg, Ms.T @ Xs)
    pred = Ms @ B
    tot_var = float(np.sum(Xs ** 2))
    exp_var = float(np.sum(pred ** 2))
    r2 = exp_var / max(tot_var, 1e-12)
    return {
        "dim": int(X.shape[1]),
        "eff_rank_pr": round(eff_rank_pr, 2),
        "eff_rank_entropy": round(eff_rank_entropy, 2),
        "r2_phi_given_m0": round(r2, 4),
    }


# ==============================================================================
# PART 1: Delayed Feedback Stress Test (D = 0, 5, 20 batches)
# ==============================================================================
def run_delayed_rma(
    task: str,
    phi: np.ndarray,
    m0: np.ndarray,
    y: np.ndarray,
    delay_batches: int,
    meta_eta: float = 0.15,
    n_classes: int | None = None,
    bs: int = BATCH_SIZE,
) -> np.ndarray:
    """Strictly causal delayed-feedback prequential loop for RepresentationAdapter.

    At step b:
      1. Predict on batch b using current state (and cache expert_preds ticket from prediction time!).
      2. Enqueue (phi_b, m0_b, y_b, t_b, expert_preds_b) into FIFO delay queue of length D.
      3. Once batch b - D matures (i.e. queue has > D items, or after b >= D), pop oldest batch and update!
    """
    adapter = RepresentationAdapter(
        task=task, n_classes=n_classes, metric="cosine", window_size=4000, meta_eta=meta_eta
    )
    n = len(y)
    preds = np.zeros_like(m0, dtype=np.float64)
    queue: deque = deque()
    for b_idx, s in enumerate(range(0, n, bs)):
        e = min(s + bs, n)
        t_b = np.arange(s, e, dtype=np.float64)
        p, diag = adapter.predict_with_diagnostics(phi[s:e], m0[s:e], t=t_b)
        preds[s:e] = p
        queue.append((phi[s:e], m0[s:e], y[s:e], t_b, diag.get("expert_preds")))
        if len(queue) > delay_batches:
            q_phi, q_m0, q_y, q_t, q_ep = queue.popleft()
            adapter.update(q_phi, q_m0, q_y, t=q_t, expert_preds=q_ep)
    return preds


def run_delayed_rma_with_envelope(
    task: str,
    phi: np.ndarray,
    m0: np.ndarray,
    y: np.ndarray,
    delay_batches: int,
    eta_env: float = 0.05,
    fixed_share_rate: float = 1e-4,
    n_classes: int | None = None,
    bs: int = BATCH_SIZE,
) -> np.ndarray:
    """RepresentationAdapter wrapped with DelayedSafetyEnvelope (mixture.py) outer SafeBayes mixture."""
    adapter = RepresentationAdapter(task=task, n_classes=n_classes, metric="cosine", window_size=4000)
    log_odds = 0.0
    n = len(y)
    preds = np.zeros_like(m0, dtype=np.float64)
    queue: deque = deque()

    def _expit(v: float) -> float:
        return 1.0 / (1.0 + float(np.exp(-np.clip(v, -35.0, 35.0))))

    for s in range(0, n, bs):
        e = min(s + bs, n)
        t_b = np.arange(s, e, dtype=np.float64)
        adaptive, diag = adapter.predict_with_diagnostics(phi[s:e], m0[s:e], t=t_b)
        frozen = np.asarray(diag.get("base_pred", adaptive), dtype=np.float64)
        adaptive = np.asarray(adaptive, dtype=np.float64)
        wa = _expit(log_odds)
        mixture = wa * adaptive + (1.0 - wa) * frozen
        preds[s:e] = mixture
        queue.append((phi[s:e], m0[s:e], y[s:e], t_b, diag.get("expert_preds"), frozen, adaptive))
        if len(queue) > delay_batches:
            q_phi, q_m0, q_y, q_t, q_ep, q_f, q_a = queue.popleft()
            adapter.update(q_phi, q_m0, q_y, t=q_t, expert_preds=q_ep)
            m = len(q_y)
            if task == "binary":
                qf = np.clip(q_f, 1e-12, 1.0 - 1e-12)
                qa = np.clip(q_a, 1e-12, 1.0 - 1e-12)
                delta = float(np.sum(q_y * (np.log(qa) - np.log(qf)) + (1.0 - q_y) * (np.log1p(-qa) - np.log1p(-qf))))
            else:
                yi = np.asarray(q_y, dtype=np.int64)
                pf = np.clip(q_f[np.arange(m), yi], 1e-12, 1.0)
                pa = np.clip(q_a[np.arange(m), yi], 1e-12, 1.0)
                delta = float(np.sum(np.log(pa) - np.log(pf)))
            log_odds += eta_env * delta
            wa_new = _expit(log_odds)
            eps = 1.0 - (1.0 - fixed_share_rate) ** m
            wa_mix = float(np.clip((1.0 - eps) * wa_new + 0.5 * eps, 1e-12, 1.0 - 1e-12))
            log_odds = float(np.log(wa_mix / (1.0 - wa_mix)))
    return preds


def run_delayed_lora(
    model_name: str,
    task: str,
    texts: list[str],
    y: np.ndarray,
    delay_batches: int,
    lr: float,
    binary_logit_index: int | None = None,
    bs: int = BATCH_SIZE,
) -> np.ndarray:
    """Strictly causal delayed-feedback prequential loop for Online LoRA."""
    runner = OnlineLoRARunner(
        model_name, task, DEVICE, lr=lr, n_steps=1, binary_logit_index=binary_logit_index, seed=42
    )
    n = len(y)
    preds = np.zeros((n, 3), dtype=np.float64) if task == "multiclass" else np.zeros(n, dtype=np.float64)
    queue: deque = deque()
    for s in range(0, n, bs):
        e = min(s + bs, n)
        bt = texts[s:e]
        preds[s:e] = runner.predict(bt, batch_size=bs)
        queue.append((bt, y[s:e]))
        if len(queue) > delay_batches:
            qt, qy = queue.popleft()
            runner.update(qt, qy)
    runner.cleanup()
    return preds


def run_delayed_feedback_suite() -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 1: DELAYED FEEDBACK STRESS TEST (D = 0, 5, 20 batches) + GEOMETRY INVARIANTS")
    print("=" * 78)
    out: dict[str, Any] = {"geometry_invariants": {}}

    # A. CivilComments (ToxicBERT abrupt policy switch: Phase 1 std -> Phase 2 identity/threat)
    cache_path = OUT_DIR / "civil_comments_5800.json"
    if cache_path.exists():
        rows = json.loads(cache_path.read_text(encoding="utf-8"))[:4800]
    else:
        cc = load_dataset("google/civil_comments", split="test", streaming=True)
        rows = []
        for r in cc:
            if r["text"] and len(r["text"].strip()) >= 5:
                rows.append(r)
            if len(rows) >= 4800:
                break
    cc_texts = [r["text"] for r in rows]
    tox = np.array([float(r["toxicity"]) for r in rows])
    ida = np.array([float(r["identity_attack"]) for r in rows])
    thr = np.array([float(r["threat"]) for r in rows])
    n1, n2 = 1600, 3200
    y_cc = np.concatenate([(tox[:n1] >= 0.5).astype(np.int64), ((ida[n1:] >= 0.15) | (thr[n1:] >= 0.15)).astype(np.int64)])
    f_cc = extract_backbone_features("unitary/toxic-bert", cc_texts, DEVICE, pool="mean", binary_logit_index=0)
    out["geometry_invariants"]["toxicbert_mean"] = compute_geometry_invariants(f_cc["phi"], f_cc["m0"])
    out["geometry_invariants"]["toxicbert_pooler"] = compute_geometry_invariants(f_cc["pooler"], f_cc["m0"])
    print("  Geometry ToxicBERT:", out["geometry_invariants"]["toxicbert_mean"], "pooler:", out["geometry_invariants"]["toxicbert_pooler"])
    p0_cc = sigmoid_np(f_cc["m0"])

    cc_res: dict[str, Any] = {
        "frozen_base": {
            "phase1": bin_metrics(y_cc[:n1], p0_cc[:n1]),
            "phase2": bin_metrics(y_cc[n1:], p0_cc[n1:]),
        },
        "delays": {},
    }
    for D in [0, 5, 20]:
        p_def = run_delayed_rma("binary", f_cc["phi"], f_cc["m0"], y_cc, delay_batches=D, meta_eta=0.15)
        p_env = run_delayed_rma_with_envelope("binary", f_cc["phi"], f_cc["m0"], y_cc, delay_batches=D, eta_env=0.05)
        p_lor = run_delayed_lora("unitary/toxic-bert", "binary", cc_texts, y_cc, delay_batches=D, lr=2e-4, binary_logit_index=0)
        cc_res["delays"][f"D={D}"] = {
            "rma_default": {"phase1": bin_metrics(y_cc[:n1], p_def[:n1]), "phase2": bin_metrics(y_cc[n1:], p_def[n1:])},
            "rma_delayed_envelope": {"phase1": bin_metrics(y_cc[:n1], p_env[:n1]), "phase2": bin_metrics(y_cc[n1:], p_env[n1:])},
            "online_lora_2e4": {"phase1": bin_metrics(y_cc[:n1], p_lor[:n1]), "phase2": bin_metrics(y_cc[n1:], p_lor[n1:])},
        }
        d_m = cc_res["delays"][f"D={D}"]
        print(
            f"  [CivilComments D={D:2d}] "
            f"RMA(def) P1={d_m['rma_default']['phase1']['nll']:.4f} P2={d_m['rma_default']['phase2']['nll']:.4f} (AUC {d_m['rma_default']['phase2']['auroc']:.4f}) | "
            f"RMA(env) P1={d_m['rma_delayed_envelope']['phase1']['nll']:.4f} P2={d_m['rma_delayed_envelope']['phase2']['nll']:.4f} (AUC {d_m['rma_delayed_envelope']['phase2']['auroc']:.4f}) | "
            f"LoRA P2={d_m['online_lora_2e4']['phase2']['nll']:.4f} (AUC {d_m['online_lora_2e4']['phase2']['auroc']:.4f})"
        )
    out["civilcomments_toxicbert"] = cc_res

    # B. FinTwit (FinBERT natural domain shift, n=4000) + geometry invariants across cls/mean/pooler
    tw = load_dataset("zeroshot/twitter-financial-news-sentiment")
    tw_texts_all = list(tw["train"]["text"]) + list(tw["validation"]["text"])
    tw_raw_all = np.array(list(tw["train"]["label"]) + list(tw["validation"]["label"]), dtype=np.int64)
    tw_y_all = np.array([1, 0, 2], dtype=np.int64)[tw_raw_all]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tw_texts_all))[:4000]
    tw_texts = [tw_texts_all[i] for i in perm]
    tw_y = tw_y_all[perm]
    f_tw_cls = extract_backbone_features("ProsusAI/finbert", tw_texts, DEVICE, pool="cls")
    f_tw_mean = extract_backbone_features("ProsusAI/finbert", tw_texts[:2000], DEVICE, pool="mean")
    out["geometry_invariants"]["finbert_cls"] = compute_geometry_invariants(f_tw_cls["phi"], f_tw_cls["m0"])
    out["geometry_invariants"]["finbert_mean"] = compute_geometry_invariants(f_tw_mean["phi"], f_tw_mean["m0"])
    out["geometry_invariants"]["finbert_pooler"] = compute_geometry_invariants(f_tw_cls["pooler"], f_tw_cls["m0"])
    print("  Geometry FinBERT cls:", out["geometry_invariants"]["finbert_cls"],
          "mean:", out["geometry_invariants"]["finbert_mean"],
          "pooler:", out["geometry_invariants"]["finbert_pooler"])

    p0_tw = softmax_np(f_tw_cls["m0"])
    tw_res: dict[str, Any] = {"frozen_base": mc_metrics(tw_y, p0_tw), "delays": {}}
    for D in [0, 5, 20]:
        p_def = run_delayed_rma("multiclass", f_tw_cls["phi"], f_tw_cls["m0"], tw_y, delay_batches=D, meta_eta=0.15, n_classes=3)
        p_env = run_delayed_rma_with_envelope("multiclass", f_tw_cls["phi"], f_tw_cls["m0"], tw_y, delay_batches=D, eta_env=0.05, n_classes=3)
        p_lor = run_delayed_lora("ProsusAI/finbert", "multiclass", tw_texts, tw_y, delay_batches=D, lr=2e-4)
        tw_res["delays"][f"D={D}"] = {
            "rma_default": mc_metrics(tw_y, p_def),
            "rma_delayed_envelope": mc_metrics(tw_y, p_env),
            "online_lora_2e4": mc_metrics(tw_y, p_lor),
        }
        d_m = tw_res["delays"][f"D={D}"]
        print(
            f"  [FinTwit       D={D:2d}] "
            f"RMA(def) Acc={d_m['rma_default']['acc']:.4f} NLL={d_m['rma_default']['nll']:.4f} | "
            f"RMA(env) Acc={d_m['rma_delayed_envelope']['acc']:.4f} NLL={d_m['rma_delayed_envelope']['nll']:.4f} | "
            f"LoRA(2e-4) Acc={d_m['online_lora_2e4']['acc']:.4f} NLL={d_m['online_lora_2e4']['nll']:.4f}"
        )
    out["fintwit_finbert"] = tw_res
    return out


# ==============================================================================
# PART 2: Modern Decoder LLM — Qwen/Qwen2.5-1.5B-Instruct (1.54B params, bf16)
# ==============================================================================
QWEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_PROMPT = (
    "Classify the financial sentiment of the following text as Positive, Negative, or Neutral. "
    "Answer with one word.\nText: {text}\nSentiment:"
)


def format_qwen_prompts(texts: list[str]) -> list[str]:
    return [QWEN_PROMPT.format(text=t.strip().replace("\n", " ")) for t in texts]


@torch.no_grad()
def extract_qwen_phi_m0(
    texts: list[str],
    batch_size: int = 16,
    max_length: int = 160,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tok_ids = [
        tokenizer.encode(" Positive", add_special_tokens=False)[0],
        tokenizer.encode(" Negative", add_special_tokens=False)[0],
        tokenizer.encode(" Neutral", add_special_tokens=False)[0],
    ]
    model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL, dtype=torch.bfloat16, use_kernels=False).to(DEVICE)
    model._use_kernels = False
    model.eval()
    lm_head_w = model.lm_head.weight[tok_ids].detach().float().cpu().numpy().copy()  # (3, 1536)

    prompts = format_qwen_prompts(texts)
    phis_last, phis_mean, logits_all = [], [], []
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for s in range(0, len(prompts), batch_size):
        enc = tokenizer(
            prompts[s : s + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(DEVICE)
        base_out = model.model(**enc)
        h = base_out.last_hidden_state  # (B, L, 1536)
        h_last = h[:, -1, :]
        mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        h_mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        w_verb = model.lm_head.weight[tok_ids]  # (3, 1536)
        m0_b = F.linear(h_last, w_verb)  # (B, 3)
        phis_last.append(h_last.float().cpu().numpy())
        phis_mean.append(h_mean.float().cpu().numpy())
        logits_all.append(m0_b.float().cpu().numpy())

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        peak_mb = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
    else:
        peak_mb = 0.0
    elapsed = time.perf_counter() - t0
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[Qwen2.5-1.5B-Instruct] Extracted {len(texts)} rows in {elapsed:.2f}s (peak VRAM {peak_mb:.0f} MB)")
    return {
        "phi_last": np.concatenate(phis_last, axis=0).astype(np.float32),
        "phi_mean": np.concatenate(phis_mean, axis=0).astype(np.float32),
        "m0": np.concatenate(logits_all, axis=0).astype(np.float64),
        "tok_ids": tok_ids,
        "lm_head_w": lm_head_w,
        "ms_per_item": elapsed * 1000.0 / max(len(texts), 1),
        "peak_vram_mb": round(peak_mb, 1),
    }


class QwenOnlineLoRARunner:
    """Authentic Online LoRA (r=8, alpha=16 on q_proj, v_proj) for Qwen2.5-1.5B-Instruct."""

    def __init__(self, lr: float = 1e-4, r: int = 8, lora_alpha: int = 16, max_length: int = 160, seed: int = 42):
        torch.manual_seed(seed)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tok_ids = [
            self.tokenizer.encode(" Positive", add_special_tokens=False)[0],
            self.tokenizer.encode(" Negative", add_special_tokens=False)[0],
            self.tokenizer.encode(" Neutral", add_special_tokens=False)[0],
        ]
        base = AutoModelForCausalLM.from_pretrained(QWEN_MODEL, dtype=torch.bfloat16, use_kernels=False)
        base._use_kernels = False
        lora_cfg = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        self.model = get_peft_model(base, lora_cfg).to(DEVICE)
        self.w_verb = self.model.base_model.model.lm_head.weight[self.tok_ids].detach()
        self.opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
        )

    def _forward_logits(self, texts: list[str]) -> torch.Tensor:
        enc = self.tokenizer(
            format_qwen_prompts(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(DEVICE)
        base_out = self.model.base_model.model.model(**enc)
        h_last = base_out.last_hidden_state[:, -1, :]
        return F.linear(h_last, self.w_verb).float()

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        self.model.eval()
        out = []
        for s in range(0, len(texts), batch_size):
            lg = self._forward_logits(texts[s : s + batch_size]).cpu().numpy().astype(np.float64)
            out.append(softmax_np(lg))
        return np.concatenate(out, axis=0)

    def update(self, texts: list[str], y: np.ndarray) -> None:
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        logits = self._forward_logits(texts)
        yt = torch.tensor(y, dtype=torch.long, device=DEVICE)
        loss = F.cross_entropy(logits, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()

    def cleanup(self) -> None:
        del self.model
        del self.opt
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


def run_qwen_decoder_track() -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 2: MODERN DECODER LLM — Qwen/Qwen2.5-1.5B-Instruct (1.54B params, Zero-Shot -> FinTwit)")
    print("=" * 78)
    bs_qwen = 16
    n_stream = 2400

    tw = load_dataset("zeroshot/twitter-financial-news-sentiment")
    tw_texts_all = list(tw["train"]["text"]) + list(tw["validation"]["text"])
    tw_raw_all = np.array(list(tw["train"]["label"]) + list(tw["validation"]["label"]), dtype=np.int64)
    tw_y_all = np.array([1, 0, 2], dtype=np.int64)[tw_raw_all]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tw_texts_all))[:n_stream]
    tw_texts = [tw_texts_all[i] for i in perm]
    tw_y = tw_y_all[perm]

    aud = load_dataset("FinanceInc/auditor_sentiment")["test"]
    aud_texts = list(aud["sentence"])
    aud_y = np.array([1, 2, 0], dtype=np.int64)[np.array(aud["label"], dtype=np.int64)]

    f_tw = extract_qwen_phi_m0(tw_texts, batch_size=bs_qwen)
    f_aud = extract_qwen_phi_m0(aud_texts, batch_size=bs_qwen)
    fwd_ms = f_tw["ms_per_item"] * bs_qwen

    geom_last = compute_geometry_invariants(f_tw["phi_last"], f_tw["m0"])
    geom_mean = compute_geometry_invariants(f_tw["phi_mean"], f_tw["m0"])
    print("  Geometry Qwen2.5-1.5B last_token:", geom_last, "| mean_pool:", geom_mean)

    res: dict[str, Any] = {
        "model": QWEN_MODEL,
        "n_stream": n_stream,
        "n_retention_auditor": len(aud_y),
        "batch_size": bs_qwen,
        "frozen_backbone_fwd_ms_per_batch": round(fwd_ms, 3),
        "frozen_backbone_peak_vram_mb": f_tw["peak_vram_mb"],
        "geometry_invariants": {"last_token": geom_last, "mean_pool": geom_mean},
        "methods": {},
    }
    nb = (n_stream + bs_qwen - 1) // bs_qwen

    # 1. Frozen Zero-Shot Qwen2.5-1.5B
    res["methods"]["frozen_base"] = {
        "stream": mc_metrics(tw_y, softmax_np(f_tw["m0"])),
        "stream_second_half": mc_metrics(tw_y[n_stream//2:], softmax_np(f_tw["m0"][n_stream//2:])),
        "auditor_retention": mc_metrics(aud_y, softmax_np(f_aud["m0"])),
        "predict_ms_per_batch": round(fwd_ms, 3),
        "update_ms_per_batch": 0.0,
        "total_ms_per_batch": round(fwd_ms, 3),
    }

    # 2. Global-Recal-Only
    g_ad = make_global_only_adapter("multiclass", n_classes=3, window_size=4000)
    pg = np.zeros_like(f_tw["m0"])
    tp, tu = 0.0, 0.0
    for s in range(0, n_stream, bs_qwen):
        e = min(s + bs_qwen, n_stream)
        t0 = time.perf_counter()
        p, d = g_ad.predict_with_diagnostics(f_tw["phi_last"][s:e], f_tw["m0"][s:e])
        tp += time.perf_counter() - t0
        pg[s:e] = p
        t1 = time.perf_counter()
        g_ad.update(f_tw["phi_last"][s:e], f_tw["m0"][s:e], tw_y[s:e], expert_preds=d.get("expert_preds"))
        tu += time.perf_counter() - t1
    res["methods"]["global_recal_only"] = {
        "stream": mc_metrics(tw_y, pg),
        "stream_second_half": mc_metrics(tw_y[n_stream//2:], pg[n_stream//2:]),
        "auditor_retention": mc_metrics(aud_y, g_ad.predict_proba(f_aud["phi_last"], f_aud["m0"])),
        "adapter_predict_ms_per_batch": round(tp * 1000.0 / nb, 3),
        "adapter_update_ms_per_batch": round(tu * 1000.0 / nb, 3),
        "total_ms_per_batch": round(fwd_ms + (tp + tu) * 1000.0 / nb, 3),
    }

    # 3. Universal RMA on BOTH phi_last AND phi_mean (tests Decision-Axis Collapse directly!)
    for tag, phi_tr, phi_te in [
        ("rma_last_token", f_tw["phi_last"], f_aud["phi_last"]),
        ("rma_mean_pool", f_tw["phi_mean"], f_aud["phi_mean"]),
    ]:
        rma = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
        pr = np.zeros_like(f_tw["m0"])
        tp, tu = 0.0, 0.0
        for s in range(0, n_stream, bs_qwen):
            e = min(s + bs_qwen, n_stream)
            t0 = time.perf_counter()
            p, d = rma.predict_with_diagnostics(phi_tr[s:e], f_tw["m0"][s:e])
            tp += time.perf_counter() - t0
            pr[s:e] = p
            t1 = time.perf_counter()
            rma.update(phi_tr[s:e], f_tw["m0"][s:e], tw_y[s:e], expert_preds=d.get("expert_preds"))
            tu += time.perf_counter() - t1
        res["methods"][tag] = {
            "stream": mc_metrics(tw_y, pr),
            "stream_second_half": mc_metrics(tw_y[n_stream//2:], pr[n_stream//2:]),
            "auditor_retention": mc_metrics(aud_y, rma.predict_proba(phi_te, f_aud["m0"])),
            "adapter_predict_ms_per_batch": round(tp * 1000.0 / nb, 3),
            "adapter_update_ms_per_batch": round(tu * 1000.0 / nb, 3),
            "total_ms_per_batch": round(fwd_ms + (tp + tu) * 1000.0 / nb, 3),
            "peak_vram_mb": f_tw["peak_vram_mb"],
            "final_weights": rma.report_weights(),
        }

    # 4. kNN-LM Sweep (on phi_last)
    best_k = None
    for alpha in [0.15, 0.30, 0.50, 0.70]:
        for tau in [0.05, 0.10, 0.20]:
            kr = KNNLMRunner("multiclass", n_classes=3, window_size=4000, k=64, alpha=alpha, tau=tau)
            pk = np.zeros_like(f_tw["m0"])
            t0 = time.perf_counter()
            for s in range(0, n_stream, bs_qwen):
                e = min(s + bs_qwen, n_stream)
                pk[s:e] = kr.predict(f_tw["phi_last"][s:e], f_tw["m0"][s:e])
                kr.update(f_tw["phi_last"][s:e], tw_y[s:e])
            msk = (time.perf_counter() - t0) * 1000.0 / nb
            st = mc_metrics(tw_y, pk)
            if best_k is None or st["nll"] < best_k["stream"]["nll"]:
                best_k = {
                    "config": f"a={alpha}_t={tau}",
                    "stream": st,
                    "stream_second_half": mc_metrics(tw_y[n_stream//2:], pk[n_stream//2:]),
                    "auditor_retention": mc_metrics(aud_y, kr.predict(f_aud["phi_last"], f_aud["m0"])),
                    "total_ms_per_batch": round(fwd_ms + msk, 3),
                }
    res["methods"]["knn_lm_best"] = best_k

    # 5. Online Head-Only AdamW (initialized at exact frozen Qwen verbalizer lm_head slice!)
    best_h = None
    for lr in [1e-4, 5e-4, 2e-3, 1e-2]:
        head = nn.Linear(f_tw["phi_last"].shape[1], 3, bias=True).to(DEVICE)
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(f_tw["lm_head_w"]).to(DEVICE))
            head.bias.zero_()
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        ph = np.zeros_like(f_tw["m0"])
        t0 = time.perf_counter()
        for s in range(0, n_stream, bs_qwen):
            e = min(s + bs_qwen, n_stream)
            xb = torch.from_numpy(f_tw["phi_last"][s:e]).to(DEVICE)
            yb = torch.from_numpy(tw_y[s:e]).long().to(DEVICE)
            with torch.no_grad():
                ph[s:e] = softmax_np(head(xb).cpu().numpy())
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        msh = (time.perf_counter() - t0) * 1000.0 / nb
        with torch.no_grad():
            ph_aud = softmax_np(head(torch.from_numpy(f_aud["phi_last"]).to(DEVICE)).cpu().numpy())
        st = mc_metrics(tw_y, ph)
        if best_h is None or st["nll"] < best_h["stream"]["nll"]:
            best_h = {
                "config": f"lr={lr:g}",
                "stream": st,
                "stream_second_half": mc_metrics(tw_y[n_stream//2:], ph[n_stream//2:]),
                "auditor_retention": mc_metrics(aud_y, ph_aud),
                "total_ms_per_batch": round(fwd_ms + msh, 3),
            }
    res["methods"]["online_head_best"] = best_h

    # 6. Online LoRA on Qwen2.5-1.5B-Instruct (4 LRs: 1e-5, 5e-5, 2e-4, 5e-4)
    lora_sweep = {}
    best_l_key, best_l_nll = None, 1e9
    for lr in [1e-5, 5e-5, 2e-4, 5e-4]:
        qrun = QwenOnlineLoRARunner(lr=lr, r=8, lora_alpha=16, seed=42)
        pl = np.zeros((n_stream, 3), dtype=np.float64)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
            torch.cuda.synchronize()
        tp, tu = 0.0, 0.0
        for s in range(0, n_stream, bs_qwen):
            e = min(s + bs_qwen, n_stream)
            bt = tw_texts[s:e]
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pl[s:e] = qrun.predict(bt, batch_size=bs_qwen)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            tp += time.perf_counter() - t0
            t1 = time.perf_counter()
            qrun.update(bt, tw_y[s:e])
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            tu += time.perf_counter() - t1
        peak_mb = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)) if DEVICE.type == "cuda" else 0.0
        pl_aud = qrun.predict(aud_texts, batch_size=bs_qwen)
        qrun.cleanup()

        st = mc_metrics(tw_y, pl)
        k = f"lr={lr:g}"
        lora_sweep[k] = {
            "stream": st,
            "stream_second_half": mc_metrics(tw_y[n_stream//2:], pl[n_stream//2:]),
            "auditor_retention": mc_metrics(aud_y, pl_aud),
            "predict_ms_per_batch": round(tp * 1000.0 / nb, 3),
            "update_ms_per_batch": round(tu * 1000.0 / nb, 3),
            "total_ms_per_batch": round((tp + tu) * 1000.0 / nb, 3),
            "peak_vram_mb": round(peak_mb, 1),
        }
        print(
            f"  Qwen2.5-1.5B LoRA {k:8s} | FinTwit Acc={st['acc']:.4f} F1={st['macro_f1']:.4f} NLL={st['nll']:.4f} "
            f"| AudRet Acc={lora_sweep[k]['auditor_retention']['acc']:.4f} NLL={lora_sweep[k]['auditor_retention']['nll']:.4f} "
            f"| upd={lora_sweep[k]['update_ms_per_batch']:.1f} tot={lora_sweep[k]['total_ms_per_batch']:.1f} ms/b | VRAM={peak_mb:.0f} MB"
        )
        if st["nll"] < best_l_nll:
            best_l_nll = st["nll"]
            best_l_key = k

    res["methods"]["online_lora_best"] = {"config": best_l_key, **lora_sweep[best_l_key]}
    res["online_lora_sweep"] = lora_sweep

    print("\n--- QWEN2.5-1.5B-INSTRUCT SUMMARY (Zero-Shot -> FinTwit n=2400 + Auditor Retention) ---")
    for name, m in res["methods"].items():
        st, rt = m["stream"], m["auditor_retention"]
        print(
            f"  {name:18s} | FinTwit Acc={st['acc']:.4f} F1={st['macro_f1']:.4f} NLL={st['nll']:.4f} "
            f"| AudRet Acc={rt['acc']:.4f} NLL={rt['nll']:.4f} | {m['total_ms_per_batch']:6.1f} ms/b"
        )
    return res


def main() -> None:
    t0 = time.perf_counter()
    delay_res = run_delayed_feedback_suite()
    qwen_res = run_qwen_decoder_track()
    out = {
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "delayed_feedback_stress_test": delay_res,
        "qwen25_1p5b_decoder_track": qwen_res,
    }
    path = OUT_DIR / "results_qwen_and_delay.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved delayed-feedback + Qwen2.5-1.5B results in {out['total_wall_sec']:.1f}s -> {path}")


if __name__ == "__main__":
    main()
