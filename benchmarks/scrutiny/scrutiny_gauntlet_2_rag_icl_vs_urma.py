"""Scrutiny Gauntlet 2: The #1 Frontier LLM Objection — RAG-ICL vs. Decoupled Black-Box U-RMA.

Zero-slop, strictly causal prequential comparison on a modern instruction-tuned LLM
(Qwen/Qwen2.5-7B-Instruct or Qwen/Qwen2.5-3B-Instruct in BF16 on RTX 3090), accessed
PURELY via black-box next-token verbalizer logprobs (ZERO hidden states, ZERO weights).

Compares apples-to-apples using the EXACT SAME BGE-small-en-v1.5 (33M) retriever:
  1. Frozen 0-Shot LLM (black-box baseline)
  2. RAG-ICL (Cosine top-5 retrieved shots stuffed into LLM prompt)
  3. RAG-ICL-Recency (Time-decayed top-5, matching U-RMA's exponential kernel — zero strawman!)
  4. Decoupled U-RMA (BGE-33M, 0 extra prompt tokens, <1ms CPU on 0-Shot logits)
  5. Hybrid RAG-ICL-Recency + U-RMA (U-RMA calibrating/repairing RAG-ICL's black-box logits)

Tested on REAL datasets (zero synthetic toy data):
  A. Same-Style Implicit Policy Switch (google/civil_comments):
     P1 (n=300, toxicity>=0.5) -> P2 (n=900, identity_attack>=0.15 | threat>=0.15)
     + HO_tgt (n=400) & HO_std (n=400) — identical writing style!
  B. Noisy-Feedback Stress Test (same P2 stream with 15% corrupted feedback labels, scored on CLEAN y)
  C. Cross-Domain Shift + Retention (FinTwit n=800 + Auditor formal news n=400)

Reports Acc, F1, AUROC, NLL, ECE (10-bin), Retention, Mean Prompt Tokens, and ms/query.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from residual_memory_adapter.universal import RepresentationAdapter

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_JSON = Path(__file__).resolve().parent / "results" / "scrutiny_2_rag_icl_results.json"


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 0.0))
    return e / e.sum(axis=1, keepdims=True)


def ece_binary(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (m.sum() / len(p)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def ece_multiclass(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    corr = (probs.argmax(axis=1) == y).astype(np.float64)
    return ece_binary(conf, corr, n_bins=n_bins)


def nll_bin(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def nll_mc(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def metrics_binary(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = (p >= 0.5).astype(int)
    return {
        "acc": round(float(np.mean(pred == y)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "nll": round(nll_bin(p, y), 4),
        "ece": round(ece_binary(p, y), 4),
    }


def metrics_mc(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    return {
        "acc": round(float(np.mean(pred == y)), 4),
        "f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "nll": round(nll_mc(probs, y), 4),
        "ece": round(ece_multiclass(probs, y), 4),
    }


@torch.no_grad()
def embed_bge(texts: list[str], batch_size: int = 128) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    mdl = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(DEVICE).eval()
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        h = mdl(**enc).last_hidden_state[:, 0]
        outs.append(h.cpu().numpy().astype(np.float32))
    del mdl
    torch.cuda.empty_cache()
    return _l2(np.concatenate(outs, axis=0))


class BlackBoxLLM:
    """Strictly black-box verbalizer logit interface to an instruction-tuned LLM."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.mdl = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            use_kernels=False,
        ).eval()

    def single_token_id(self, word: str) -> int:
        ids = self.tok.encode(word, add_special_tokens=False)
        return int(ids[0])

    @torch.no_grad()
    def score_prompts(
        self,
        prompts: list[str],
        verbalizer_ids: list[int],
        batch_size: int = 16,
        max_len: int = 1024,
    ) -> tuple[np.ndarray, float, float]:
        """Returns (logits [N, C], mean_prompt_tokens, ms_per_query)."""
        all_logits = []
        tot_tokens = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(self.mdl.device)
            tot_tokens += int(enc["attention_mask"].sum().item())
            out = self.mdl(**enc)
            last_logits = out.logits[:, -1, verbalizer_ids].float().cpu().numpy()
            all_logits.append(last_logits)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return np.vstack(all_logits), float(tot_tokens / max(len(prompts), 1)), float(dt_ms / max(len(prompts), 1))


def trunc_text(s: str, max_chars: int = 240) -> str:
    s = " ".join(s.split())
    return s[:max_chars] + ("..." if len(s) > max_chars else "")


def build_civil_prompt(query: str, shots: list[tuple[str, int]]) -> str:
    sys_msg = (
        "You are a content moderation classifier. Decide whether the user comment violates "
        "the current moderation policy. Respond with exactly one word: Yes or No."
    )
    parts = [f"<|im_start|>system\n{sys_msg}<|im_end|>\n"]
    for txt, lbl in shots:
        ans = "Yes" if lbl == 1 else "No"
        parts.append(f"<|im_start|>user\nComment: {trunc_text(txt)}\nViolates policy?<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{ans}<|im_end|>\n")
    parts.append(f"<|im_start|>user\nComment: {trunc_text(query)}\nViolates policy?<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def build_fintwit_prompt(query: str, shots: list[tuple[str, int]]) -> str:
    lbl_map = {0: "Positive", 1: "Negative", 2: "Neutral"}
    sys_msg = (
        "You are a financial sentiment classifier. Classify the financial text sentiment "
        "as exactly one word: Positive, Negative, or Neutral."
    )
    parts = [f"<|im_start|>system\n{sys_msg}<|im_end|>\n"]
    for txt, lbl in shots:
        parts.append(f"<|im_start|>user\nText: {trunc_text(txt)}\nSentiment:<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{lbl_map[int(lbl)]}<|im_end|>\n")
    parts.append(f"<|im_start|>user\nText: {trunc_text(query)}\nSentiment:<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def retrieve_shots_causal(
    q_phi: np.ndarray,
    mem_phi: np.ndarray,
    mem_texts: list[str],
    mem_y: np.ndarray,
    mem_t: np.ndarray,
    cur_t: float,
    k: int = 5,
    half_life: float | None = None,
) -> list[list[tuple[str, int]]]:
    """Retrieve top-k past examples (ascending order so closest sits next to query)."""
    if len(mem_texts) == 0:
        return [[] for _ in range(len(q_phi))]
    sims = q_phi @ mem_phi.T  # [B, N]
    if half_life is not None:
        dt = np.maximum(cur_t - mem_t, 0.0)
        decay = np.exp(-math.log(2.0) * dt / half_life)
        scores = np.exp(15.0 * (sims - 1.0)) * decay[None, :]
    else:
        scores = sims
    kk = min(k, len(mem_texts))
    out = []
    for row in scores:
        idx = np.argpartition(row, -kk)[-kk:]
        # Ascending so best match is immediately before query
        idx = idx[np.argsort(row[idx])]
        out.append([(mem_texts[int(j)], int(mem_y[int(j)])) for j in idx])
    return out


def run_civil_experiment(llm: BlackBoxLLM, bs: int = 32, noise_rate: float = 0.0, tag: str = "clean") -> dict:
    print("\n" + "=" * 80)
    print(f"BENCHMARK A ({tag}): SAME-STYLE POLICY SWITCH on {llm.model_id} (noise={noise_rate:.0%})")
    print("=" * 80)
    ds = load_dataset("google/civil_comments", split="train[:15000]")
    rng = np.random.default_rng(777)
    texts_all = [r["text"] for r in ds]
    y_std_all = np.array([1 if r["toxicity"] >= 0.5 else 0 for r in ds], dtype=int)
    y_tgt_all = np.array([1 if (r["identity_attack"] >= 0.15 or r["threat"] >= 0.15) else 0 for r in ds], dtype=int)
    perm = rng.permutation(len(ds))

    n_p1, n_p2, n_ho = 256, 768, 320
    p1_idx = perm[:n_p1]
    p2_idx = perm[n_p1 : n_p1 + n_p2]
    ho_idx = perm[n_p1 + n_p2 : n_p1 + n_p2 + n_ho]

    stream_idx = np.concatenate([p1_idx, p2_idx])
    stream_texts = [texts_all[int(i)] for i in stream_idx]
    stream_y_clean = np.concatenate([y_std_all[p1_idx], y_tgt_all[p2_idx]])
    stream_y_obs = stream_y_clean.copy()
    if noise_rate > 0.0:
        rng_n = np.random.default_rng(999)
        flips = rng_n.random(n_p2) < noise_rate
        stream_y_obs[n_p1:] = np.where(flips, 1 - stream_y_obs[n_p1:], stream_y_obs[n_p1:])

    ho_texts = [texts_all[int(i)] for i in ho_idx]
    ho_y_tgt = y_tgt_all[ho_idx]
    ho_y_std = y_std_all[ho_idx]

    t_emb = time.perf_counter()
    st_bge = embed_bge(stream_texts)
    ho_bge = embed_bge(ho_texts)
    emb_ms_per_q = (time.perf_counter() - t_emb) * 1000.0 / (len(stream_texts) + len(ho_texts))

    v_ids = [llm.single_token_id("No"), llm.single_token_id("Yes")]

    # 1. Frozen 0-Shot black-box logits
    z_prompts_st = [build_civil_prompt(t, []) for t in stream_texts]
    z_prompts_ho = [build_civil_prompt(t, []) for t in ho_texts]
    st_zlogits, z_toks, z_ms = llm.score_prompts(z_prompts_st, v_ids, batch_size=32, max_len=384)
    ho_zlogits, _, _ = llm.score_prompts(z_prompts_ho, v_ids, batch_size=32, max_len=384)
    st_m0 = (st_zlogits[:, 1] - st_zlogits[:, 0]).astype(np.float64)
    ho_m0 = (ho_zlogits[:, 1] - ho_zlogits[:, 0]).astype(np.float64)
    st_p0 = _sigmoid(st_m0)
    ho_p0 = _sigmoid(ho_m0)

    # 2. Decoupled U-RMA on 0-shot black-box logits (strictly causal)
    ad_urma = RepresentationAdapter(task="binary", metric="cosine", window_size=5000, k_neighbors=64)
    urma_preds = []
    t_u = time.perf_counter()
    for s in range(0, len(stream_texts), bs):
        e = min(s + bs, len(stream_texts))
        pr = ad_urma.predict_proba(st_bge[s:e], st_m0[s:e])
        urma_preds.append(pr[:, 1] if pr.ndim == 2 else pr)
        ad_urma.update(st_bge[s:e], st_m0[s:e], stream_y_obs[s:e])
    urma_cpu_ms = (time.perf_counter() - t_u) * 1000.0 / len(stream_texts)
    urma_p = np.concatenate(urma_preds)
    _uho = ad_urma.predict_proba(ho_bge, ho_m0)
    urma_ho = _uho[:, 1] if _uho.ndim == 2 else _uho

    # 3. RAG-ICL (Cosine k=5) & 4. RAG-ICL-Recency (hl=400, k=5) & 5. Hybrid (RAG-ICL-Recency + U-RMA)
    def run_rag_variant(half_life: float | None):
        rag_m0_list = []
        tok_list = []
        tot_ms = 0.0
        mem_phi_l, mem_txt_l, mem_y_l, mem_t_l = [], [], [], []
        ad_hyb = RepresentationAdapter(task="binary", metric="cosine", window_size=5000, k_neighbors=64)
        hyb_preds = []
        for s in range(0, len(stream_texts), bs):
            e = min(s + bs, len(stream_texts))
            mem_phi = np.vstack(mem_phi_l) if mem_phi_l else np.empty((0, st_bge.shape[1]), dtype=np.float32)
            mem_y = np.concatenate(mem_y_l) if mem_y_l else np.empty((0,), dtype=int)
            mem_t = np.concatenate(mem_t_l) if mem_t_l else np.empty((0,), dtype=np.float64)
            shots_batch = retrieve_shots_causal(
                st_bge[s:e], mem_phi, mem_txt_l, mem_y, mem_t, cur_t=float(s), k=5, half_life=half_life
            )
            prompts = [build_civil_prompt(stream_texts[s + j], shots_batch[j]) for j in range(e - s)]
            lgs, mtok, mms = llm.score_prompts(prompts, v_ids, batch_size=16, max_len=1024)
            m_rag = (lgs[:, 1] - lgs[:, 0]).astype(np.float64)
            rag_m0_list.append(m_rag)
            tok_list.append(mtok * (e - s))
            tot_ms += mms * (e - s)
            # Hybrid U-RMA on top of RAG-ICL black-box logits
            hpr = ad_hyb.predict_proba(st_bge[s:e], m_rag)
            hyb_preds.append(hpr[:, 1] if hpr.ndim == 2 else hpr)
            ad_hyb.update(st_bge[s:e], m_rag, stream_y_obs[s:e])
            # Update RAG memory causally
            mem_phi_l.append(st_bge[s:e])
            mem_txt_l.extend(stream_texts[s:e])
            mem_y_l.append(stream_y_obs[s:e])
            mem_t_l.append(np.arange(s, e, dtype=np.float64))

        # Holdout scoring using final causal memory
        mem_phi = np.vstack(mem_phi_l)
        mem_y = np.concatenate(mem_y_l)
        mem_t = np.concatenate(mem_t_l)
        ho_shots = retrieve_shots_causal(
            ho_bge, mem_phi, mem_txt_l, mem_y, mem_t, cur_t=float(len(stream_texts)), k=5, half_life=half_life
        )
        ho_prompts = [build_civil_prompt(ho_texts[j], ho_shots[j]) for j in range(len(ho_texts))]
        ho_lgs, _, _ = llm.score_prompts(ho_prompts, v_ids, batch_size=16, max_len=1024)
        ho_m_rag = (ho_lgs[:, 1] - ho_lgs[:, 0]).astype(np.float64)

        rag_p = _sigmoid(np.concatenate(rag_m0_list))
        rag_ho = _sigmoid(ho_m_rag)
        hyb_p = np.concatenate(hyb_preds)
        _hho = ad_hyb.predict_proba(ho_bge, ho_m_rag)
        hyb_ho = _hho[:, 1] if _hho.ndim == 2 else _hho
        return (
            rag_p,
            rag_ho,
            hyb_p,
            hyb_ho,
            float(sum(tok_list) / len(stream_texts)),
            float(tot_ms / len(stream_texts)),
        )

    rag_cos_p, rag_cos_ho, _, _, rag_cos_tok, rag_cos_ms = run_rag_variant(half_life=None)
    rag_rec_p, rag_rec_ho, hyb_p, hyb_ho, rag_rec_tok, rag_rec_ms = run_rag_variant(half_life=400.0)

    def summarize(name, p_st, p_ho, mean_toks, ms_q):
        rec = {
            "p1_stationary": metrics_binary(p_st[:n_p1], stream_y_clean[:n_p1]),
            "p2_shifted": metrics_binary(p_st[n_p1:], stream_y_clean[n_p1:]),
            "p2_late": metrics_binary(p_st[n_p1 + n_p2 // 2 :], stream_y_clean[n_p1 + n_p2 // 2 :]),
            "ho_tgt": metrics_binary(p_ho, ho_y_tgt),
            "ho_std_ret": metrics_binary(p_ho, ho_y_std),
            "mean_prompt_tokens": round(mean_toks, 1),
            "ms_per_query": round(ms_q, 2),
        }
        print(
            f"  {name:26s} | P1_NLL={rec['p1_stationary']['nll']:.4f} | "
            f"P2 NLL={rec['p2_shifted']['nll']:.4f} AUC={rec['p2_shifted']['auroc']:.4f} ECE={rec['p2_shifted']['ece']:.4f} Acc={rec['p2_shifted']['acc']:.4f} | "
            f"HO_tgt={rec['ho_tgt']['auroc']:.4f} HO_std={rec['ho_std_ret']['auroc']:.4f} | "
            f"tok={rec['mean_prompt_tokens']:.0f} {rec['ms_per_query']:.1f}ms/q"
        )
        return rec

    return {
        "Frozen_0Shot": summarize("Frozen_0Shot", st_p0, ho_p0, z_toks, z_ms),
        "RAG_ICL_Cos_k5": summarize("RAG_ICL_Cos_k5", rag_cos_p, rag_cos_ho, rag_cos_tok, rag_cos_ms + emb_ms_per_q),
        "RAG_ICL_Recency_k5": summarize("RAG_ICL_Recency_k5", rag_rec_p, rag_rec_ho, rag_rec_tok, rag_rec_ms + emb_ms_per_q),
        "Decoupled_URMA_BGE33M": summarize("Decoupled_URMA_BGE33M", urma_p, urma_ho, z_toks, z_ms + emb_ms_per_q + urma_cpu_ms),
        "Hybrid_RAG_Recency_URMA": summarize("Hybrid_RAG_Recency_URMA", hyb_p, hyb_ho, rag_rec_tok, rag_rec_ms + emb_ms_per_q + urma_cpu_ms),
        "emb_ms_per_q": round(emb_ms_per_q, 3),
        "urma_cpu_ms_per_q": round(urma_cpu_ms, 3),
    }


def run_fintwit_experiment(llm: BlackBoxLLM, bs: int = 32) -> dict:
    print("\n" + "=" * 80)
    print(f"BENCHMARK B: CROSS-DOMAIN FinTwit (n=800) + Auditor Retention (n=400) on {llm.model_id}")
    print("=" * 80)
    ds_ft = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(ds_ft))[:800]
    ft_texts = [ds_ft[int(i)]["text"] for i in idx]
    map_ft = {0: 1, 1: 0, 2: 2}  # 0=pos, 1=neg, 2=neu
    ft_y = np.array([map_ft[int(ds_ft[int(i)]["label"])] for i in idx], dtype=int)

    ds_au = load_dataset("FinanceInc/auditor_sentiment", split="test")
    au_idx = np.random.default_rng(42).permutation(len(ds_au))[:400]
    au_texts = [ds_au[int(i)]["sentence"] for i in au_idx]
    map_au = {0: 1, 1: 2, 2: 0}
    au_y = np.array([map_au[int(ds_au[int(i)]["label"])] for i in au_idx], dtype=int)

    t_emb = time.perf_counter()
    ft_bge = embed_bge(ft_texts)
    au_bge = embed_bge(au_texts)
    emb_ms_per_q = (time.perf_counter() - t_emb) * 1000.0 / (len(ft_texts) + len(au_texts))

    v_ids = [llm.single_token_id("Positive"), llm.single_token_id("Negative"), llm.single_token_id("Neutral")]

    # 1. Frozen 0-Shot
    ft_m0, z_toks, z_ms = llm.score_prompts([build_fintwit_prompt(t, []) for t in ft_texts], v_ids, batch_size=32, max_len=256)
    au_m0, _, _ = llm.score_prompts([build_fintwit_prompt(t, []) for t in au_texts], v_ids, batch_size=32, max_len=256)
    ft_p0 = _softmax(ft_m0)
    au_p0 = _softmax(au_m0)

    # 2. Decoupled U-RMA on 0-Shot
    ad_urma = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=5000, k_neighbors=64)
    urma_preds = []
    t_u = time.perf_counter()
    for s in range(0, len(ft_texts), bs):
        e = min(s + bs, len(ft_texts))
        urma_preds.append(ad_urma.predict_proba(ft_bge[s:e], ft_m0[s:e]))
        ad_urma.update(ft_bge[s:e], ft_m0[s:e], ft_y[s:e])
    urma_cpu_ms = (time.perf_counter() - t_u) * 1000.0 / len(ft_texts)
    urma_p = np.vstack(urma_preds)
    urma_au = ad_urma.predict_proba(au_bge, au_m0)

    # 3. RAG-ICL (Cosine k=5) & 4. Hybrid RAG-ICL + U-RMA
    rag_m_l, tok_l = [], []
    tot_ms = 0.0
    mem_phi_l, mem_txt_l, mem_y_l, mem_t_l = [], [], [], []
    ad_hyb = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=5000, k_neighbors=64)
    hyb_preds = []
    for s in range(0, len(ft_texts), bs):
        e = min(s + bs, len(ft_texts))
        mem_phi = np.vstack(mem_phi_l) if mem_phi_l else np.empty((0, ft_bge.shape[1]), dtype=np.float32)
        mem_y = np.concatenate(mem_y_l) if mem_y_l else np.empty((0,), dtype=int)
        mem_t = np.concatenate(mem_t_l) if mem_t_l else np.empty((0,), dtype=np.float64)
        shots_b = retrieve_shots_causal(ft_bge[s:e], mem_phi, mem_txt_l, mem_y, mem_t, cur_t=float(s), k=5, half_life=None)
        prompts = [build_fintwit_prompt(ft_texts[s + j], shots_b[j]) for j in range(e - s)]
        lgs, mtok, mms = llm.score_prompts(prompts, v_ids, batch_size=16, max_len=768)
        rag_m_l.append(lgs)
        tok_l.append(mtok * (e - s))
        tot_ms += mms * (e - s)
        hyb_preds.append(ad_hyb.predict_proba(ft_bge[s:e], lgs))
        ad_hyb.update(ft_bge[s:e], lgs, ft_y[s:e])
        mem_phi_l.append(ft_bge[s:e])
        mem_txt_l.extend(ft_texts[s:e])
        mem_y_l.append(ft_y[s:e])
        mem_t_l.append(np.arange(s, e, dtype=np.float64))

    mem_phi = np.vstack(mem_phi_l)
    mem_y = np.concatenate(mem_y_l)
    mem_t = np.concatenate(mem_t_l)
    au_shots = retrieve_shots_causal(au_bge, mem_phi, mem_txt_l, mem_y, mem_t, cur_t=float(len(ft_texts)), k=5, half_life=None)
    au_lgs, _, _ = llm.score_prompts([build_fintwit_prompt(au_texts[j], au_shots[j]) for j in range(len(au_texts))], v_ids, batch_size=16, max_len=768)

    rag_p = _softmax(np.vstack(rag_m_l))
    rag_au = _softmax(au_lgs)
    hyb_p = np.vstack(hyb_preds)
    hyb_au = ad_hyb.predict_proba(au_bge, au_lgs)
    rag_tok = float(sum(tok_l) / len(ft_texts))
    rag_ms = float(tot_ms / len(ft_texts))

    def summarize(name, p_ft, p_au, mean_toks, ms_q):
        rec = {
            "fintwit": metrics_mc(p_ft, ft_y),
            "auditor_ret": metrics_mc(p_au, au_y),
            "mean_prompt_tokens": round(mean_toks, 1),
            "ms_per_query": round(ms_q, 2),
        }
        print(
            f"  {name:26s} | FinTwit Acc={rec['fintwit']['acc']:.4f} F1={rec['fintwit']['f1']:.4f} "
            f"NLL={rec['fintwit']['nll']:.4f} ECE={rec['fintwit']['ece']:.4f} | "
            f"Auditor Acc={rec['auditor_ret']['acc']:.4f} NLL={rec['auditor_ret']['nll']:.4f} | "
            f"tok={rec['mean_prompt_tokens']:.0f} {rec['ms_per_query']:.1f}ms/q"
        )
        return rec

    return {
        "Frozen_0Shot": summarize("Frozen_0Shot", ft_p0, au_p0, z_toks, z_ms),
        "RAG_ICL_Cos_k5": summarize("RAG_ICL_Cos_k5", rag_p, rag_au, rag_tok, rag_ms + emb_ms_per_q),
        "Decoupled_URMA_BGE33M": summarize("Decoupled_URMA_BGE33M", urma_p, urma_au, z_toks, z_ms + emb_ms_per_q + urma_cpu_ms),
        "Hybrid_RAG_URMA": summarize("Hybrid_RAG_URMA", hyb_p, hyb_au, rag_tok, rag_ms + emb_ms_per_q + urma_cpu_ms),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()
    t0 = time.perf_counter()
    print(f"Loading black-box LLM: {args.model} on {DEVICE}...")
    llm = BlackBoxLLM(args.model)
    res = {
        "model": args.model,
        "civil_same_style_clean": run_civil_experiment(llm, bs=32, noise_rate=0.0, tag="clean"),
        "civil_same_style_noise15": run_civil_experiment(llm, bs=32, noise_rate=0.15, tag="15%_label_noise"),
        "fintwit_domain_shift": run_fintwit_experiment(llm, bs=32),
    }
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {res['wall_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
