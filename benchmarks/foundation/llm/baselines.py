"""Strong, fairly-tuned baselines and model feature extractors for Program 4 (LLM Track).

All runners follow strict prequential (causal) evaluation:
predict on batch t BEFORE observing labels y_t and updating state.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from residual_memory_adapter import RepresentationAdapter, UniversalExpertSpec


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _load_hf_tokenizer(model_name: str):
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name)


def _load_hf_seqcls(model_name: str, **kwargs):
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            model_name, use_kernels=False, local_files_only=True, **kwargs
        )
    except Exception:
        return AutoModelForSequenceClassification.from_pretrained(
            model_name, use_kernels=False, **kwargs
        )


@torch.no_grad()
def extract_backbone_features(
    model_name: str,
    texts: list[str],
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 128,
    pool: str = "mean",
    binary_logit_index: int | None = None,
) -> dict[str, Any]:
    """Extract frozen embeddings phi(x), pooler outputs, and base logits m0(x).

    Also returns initial classifier linear weights (W, b) so Online Head-Only SGD
    starts at exact m0(x) with zero cold-start disadvantage.
    """
    tokenizer = _load_hf_tokenizer(model_name)
    model = _load_hf_seqcls(
        model_name, dtype=torch.float16 if device.type == "cuda" else torch.float32
    ).to(device)
    model.eval()

    phis = []
    poolers = []
    logits_all = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for s in range(0, len(texts), batch_size):
        batch = texts[s : s + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc, output_hidden_states=True)
        h_last = out.hidden_states[-1]  # (B, L, D)
        if pool == "cls":
            phi = h_last[:, 0, :]
        elif pool == "mean":
            mask = enc["attention_mask"].unsqueeze(-1).to(h_last.dtype)
            phi = (h_last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        elif pool == "pooler":
            phi = model.bert.pooler(h_last)
        else:
            raise ValueError(f"Unknown pool={pool!r}")

        # Always also save pooler output for exact frozen-head linear probing
        if hasattr(model, "bert") and hasattr(model.bert, "pooler") and model.bert.pooler is not None:
            p_out = model.bert.pooler(h_last)
        else:
            p_out = h_last[:, 0, :]

        phis.append(phi.float().cpu().numpy())
        poolers.append(p_out.float().cpu().numpy())
        logits_all.append(out.logits.float().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    extract_sec = time.perf_counter() - t0

    head_w = model.classifier.weight.detach().float().cpu().numpy().copy()
    head_b = model.classifier.bias.detach().float().cpu().numpy().copy()
    logits_cat = np.concatenate(logits_all, axis=0).astype(np.float64)
    if binary_logit_index is not None:
        m0 = logits_cat[:, binary_logit_index]
        head_w = head_w[binary_logit_index : binary_logit_index + 1]
        head_b = head_b[binary_logit_index : binary_logit_index + 1]
    else:
        m0 = logits_cat

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "phi": np.concatenate(phis, axis=0).astype(np.float32),
        "pooler": np.concatenate(poolers, axis=0).astype(np.float32),
        "m0": m0,
        "head_w": head_w,
        "head_b": head_b,
        "extract_sec": extract_sec,
        "ms_per_item": extract_sec * 1000.0 / max(len(texts), 1),
    }


def make_global_only_adapter(task: str, n_classes: int | None = None, window_size: int = 4000) -> RepresentationAdapter:
    """Ablation: Frozen base + online global recalibration ONLY (no local/escape memory)."""
    experts = (
        UniversalExpertSpec("frozen_base", "frozen", global_hl=0.0),
        UniversalExpertSpec("global_fast", "global", global_hl=200.0),
        UniversalExpertSpec("global_med", "global", global_hl=800.0),
    )
    return RepresentationAdapter(
        task=task,
        n_classes=n_classes,
        metric="cosine",
        window_size=window_size,
        experts=experts,
    )


class KNNLMRunner:
    """Khandelwal et al. (2020) kNN-LM probability interpolation over sliding cosine memory.

    p_hat = (1 - alpha) * p0 + alpha * p_knn
    """

    def __init__(
        self,
        task: str,
        n_classes: int = 2,
        window_size: int = 4000,
        k: int = 64,
        alpha: float = 0.35,
        tau: float = 0.10,
        min_mem_size: int = 16,
    ):
        self.task = task
        self.n_classes = int(n_classes)
        self.window_size = int(window_size)
        self.k = int(k)
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.min_mem_size = int(min_mem_size)
        self._phi: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._count = 0

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(n, np.float32(1e-8))

    def predict(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        if self.task == "binary":
            p0 = sigmoid_np(m0)
        else:
            p0 = softmax_np(m0)

        if self._phi is None or self._count < self.min_mem_size:
            return p0

        q = self._norm(phi)
        ref = self._phi[: self._count]
        y_ref = self._y[: self._count]
        kk = min(self.k, self._count)
        S = q @ ref.T  # (nq, nref)
        if kk >= self._count:
            idx = np.broadcast_to(np.arange(self._count)[None, :], (q.shape[0], self._count))
        else:
            idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        rows = np.arange(q.shape[0])[:, None]
        sim = S[rows, idx].astype(np.float64)
        logits_k = sim / max(self.tau, 1e-4)
        logits_k -= np.max(logits_k, axis=1, keepdims=True)
        w = np.exp(np.clip(logits_k, -40.0, 0.0))
        w_sum = np.sum(w, axis=1)

        y_nb = y_ref[idx]
        if self.task == "binary":
            p_knn = (np.sum(w * y_nb, axis=1) + 0.5 * 1e-3) / (w_sum + 1e-3)
            p = (1.0 - self.alpha) * p0 + self.alpha * p_knn
            return np.clip(p, 1e-7, 1.0 - 1e-7)
        else:
            Wy = np.zeros((q.shape[0], self.n_classes), dtype=np.float64)
            r_idx = np.broadcast_to(np.arange(q.shape[0])[:, None], idx.shape)
            np.add.at(Wy, (r_idx, y_nb), w)
            p_knn = (Wy + 1e-3 / self.n_classes) / (w_sum[:, None] + 1e-3)
            p = (1.0 - self.alpha) * p0 + self.alpha * p_knn
            p = np.clip(p, 1e-12, 1.0)
            return p / np.sum(p, axis=1, keepdims=True)

    def update(self, phi: np.ndarray, y: np.ndarray) -> None:
        qn = self._norm(phi)
        m = len(y)
        if self._phi is None:
            self._phi = np.empty((self.window_size, qn.shape[1]), dtype=np.float32)
            self._y = np.empty(self.window_size, dtype=np.int64 if self.task == "multiclass" else np.float64)
        if m >= self.window_size:
            self._phi[:] = qn[-self.window_size :]
            self._y[:] = y[-self.window_size :]
            self._count = self.window_size
            return
        if self._count + m > self.window_size:
            keep = self.window_size - m
            if keep > 0:
                self._phi[:keep] = self._phi[self._count - keep : self._count]
                self._y[:keep] = self._y[self._count - keep : self._count]
            self._count = keep
        c = self._count
        self._phi[c : c + m] = qn
        self._y[c : c + m] = y
        self._count = c + m


class OnlineHeadAdamWRunner:
    """Online frozen-backbone linear head adaptation initialized at exact pretrained head.

    Operates on frozen pooler outputs so t=0 predictions equal exact frozen m0(x).
    """

    def __init__(
        self,
        task: str,
        head_w: np.ndarray,
        head_b: np.ndarray,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        n_steps: int = 1,
        device: torch.device | None = None,
    ):
        self.task = task
        self.n_steps = int(n_steps)
        self.device = device or torch.device("cpu")
        out_dim, in_dim = head_w.shape
        self.linear = nn.Linear(in_dim, out_dim).to(self.device)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(head_w).float().to(self.device))
            self.linear.bias.copy_(torch.from_numpy(head_b).float().to(self.device))
        self.opt = torch.optim.AdamW(self.linear.parameters(), lr=lr, weight_decay=weight_decay)

    @torch.no_grad()
    def predict(self, pooler_feat: np.ndarray) -> np.ndarray:
        self.linear.eval()
        x = torch.from_numpy(pooler_feat).float().to(self.device)
        logits = self.linear(x).cpu().numpy().astype(np.float64)
        if self.task == "binary":
            return sigmoid_np(logits[:, 0])
        return softmax_np(logits)

    def update(self, pooler_feat: np.ndarray, y: np.ndarray) -> None:
        self.linear.train()
        x = torch.from_numpy(pooler_feat).float().to(self.device)
        if self.task == "binary":
            yt = torch.from_numpy(y).float().to(self.device)
        else:
            yt = torch.from_numpy(y).long().to(self.device)
        for _ in range(self.n_steps):
            self.opt.zero_grad(set_to_none=True)
            logits = self.linear(x)
            if self.task == "binary":
                loss = F.binary_cross_entropy_with_logits(logits[:, 0], yt)
            else:
                loss = F.cross_entropy(logits, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.linear.parameters(), 1.0)
            self.opt.step()


class OnlineLoRARunner:
    """Authentic Online LoRA (r=8, alpha=16 on Q/V projections + trainable classifier head).

    Runs real causal forward/backward passes on raw tokenized text on GPU (bf16/fp16 autocast).
    Supports optional experience replay (replay_size > 0) for an even stronger baseline.
    """

    def __init__(
        self,
        model_name: str,
        task: str,
        device: torch.device,
        lr: float = 2e-4,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        weight_decay: float = 0.01,
        n_steps: int = 1,
        max_length: int = 128,
        binary_logit_index: int | None = None,
        replay_size: int = 0,
        replay_batch: int = 16,
        seed: int = 42,
    ):
        self.model_name = model_name
        self.task = task
        self.device = device
        self.lr = float(lr)
        self.n_steps = int(n_steps)
        self.max_length = int(max_length)
        self.binary_logit_index = binary_logit_index
        self.replay_size = int(replay_size)
        self.replay_batch = int(replay_batch)
        self.rng = np.random.default_rng(seed)

        torch.manual_seed(seed)
        self.tokenizer = _load_hf_tokenizer(model_name)
        base = _load_hf_seqcls(model_name)
        base._use_kernels = False
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
        )
        self.model = get_peft_model(base, lora_cfg).to(device)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=weight_decay,
        )
        self.use_amp = device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16))

        self._replay_texts: list[str] = []
        self._replay_y: list[float | int] = []

    def _tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

    @torch.no_grad()
    def predict(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        self.model.eval()
        out_list = []
        for s in range(0, len(texts), batch_size):
            enc = self._tokenize(texts[s : s + batch_size])
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                logits = self.model(**enc).logits
            lg = logits.float().cpu().numpy().astype(np.float64)
            if self.task == "binary":
                idx = 0 if self.binary_logit_index is None else self.binary_logit_index
                out_list.append(sigmoid_np(lg[:, idx]))
            else:
                out_list.append(softmax_np(lg))
        return np.concatenate(out_list, axis=0)

    def update(self, texts: list[str], y: np.ndarray) -> None:
        self.model.train()
        batch_texts = list(texts)
        batch_y = list(y)

        if self.replay_size > 0 and len(self._replay_texts) > 0:
            k_rep = min(self.replay_batch, len(self._replay_texts))
            rep_idx = self.rng.choice(len(self._replay_texts), size=k_rep, replace=False)
            for ri in rep_idx:
                batch_texts.append(self._replay_texts[int(ri)])
                batch_y.append(self._replay_y[int(ri)])

        enc = self._tokenize(batch_texts)
        if self.task == "binary":
            yt = torch.tensor(batch_y, dtype=torch.float32, device=self.device)
        else:
            yt = torch.tensor(batch_y, dtype=torch.long, device=self.device)

        for _ in range(self.n_steps):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                logits = self.model(**enc).logits
                if self.task == "binary":
                    idx = 0 if self.binary_logit_index is None else self.binary_logit_index
                    loss = F.binary_cross_entropy_with_logits(logits[:, idx], yt)
                else:
                    loss = F.cross_entropy(logits, yt)
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

        if self.replay_size > 0:
            self._replay_texts.extend(texts)
            self._replay_y.extend(y.tolist())
            if len(self._replay_texts) > self.replay_size:
                excess = len(self._replay_texts) - self.replay_size
                self._replay_texts = self._replay_texts[excess:]
                self._replay_y = self._replay_y[excess:]

    def cleanup(self) -> None:
        import gc
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        del self.model
        del self.optimizer
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
