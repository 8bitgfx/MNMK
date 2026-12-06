"""Fairly tuned VLM continual adaptation baselines for Program 4 Kill-Test.

Includes:
  - TipAdapterOnline: Zhang et al. (ECCV 2022) training-free cache model (sliding window)
  - KNNLMOnline: Probability-space cosine kNN blend with frozen base (sliding window)
  - OnlineLinearHead: Zero-shot-initialized linear probe updated via online AdamW (+ optional replay)
  - OnlineLoRACLIP: PEFT LoRA on CLIP ViT visual encoder (out_proj, c_fc, c_proj) (+ optional replay)
  - TENTCLIP: Wang et al. (ICLR 2021) unsupervised test-time entropy minimization on ViT LayerNorms
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def nll_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def acc_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(probs, axis=-1) == y))


def ece_from_probs(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=-1)
    pred = np.argmax(probs, axis=-1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


class TipAdapterOnline:
    """Streaming Tip-Adapter (Zhang et al., ECCV 2022) with bounded sliding window."""

    def __init__(
        self,
        n_classes: int,
        alpha: float = 1.0,
        beta: float = 5.5,
        window_size: int = 5000,
        normalize_cache: bool = False,
    ):
        self.n_classes = int(n_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.window_size = int(window_size)
        self.normalize_cache = bool(normalize_cache)
        self._keys: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._ids: list[np.ndarray] = []
        self._next_id = 0

    def _get_cache(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self._keys:
            return None, None
        K = np.concatenate(self._keys, axis=0)
        Y = np.concatenate(self._labels, axis=0)
        if len(Y) > self.window_size:
            K = K[-self.window_size :]
            Y = Y[-self.window_size :]
        return K, Y

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        K, Y = self._get_cache()
        if K is None or Y is None or len(Y) == 0:
            return softmax_np(m0)
        phi_n = phi / np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)
        sim = phi_n @ K.T  # (B, M)
        aff = np.exp(np.clip(-self.beta * (1.0 - sim), -50.0, 0.0)).astype(np.float64)
        cache_logits = np.zeros((len(phi), self.n_classes), dtype=np.float64)
        # Fast matrix-free or one-hot scatter
        oh = np.zeros((len(Y), self.n_classes), dtype=np.float64)
        oh[np.arange(len(Y)), Y] = 1.0
        cache_logits = aff @ oh
        if self.normalize_cache:
            row_sum = np.sum(aff, axis=1, keepdims=True) + 1e-8
            cache_logits = cache_logits / row_sum
        return softmax_np(m0.astype(np.float64) + self.alpha * cache_logits)

    def update(self, phi: np.ndarray, y: np.ndarray) -> np.ndarray:
        phi_n = (phi / np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        y_i = np.asarray(y, dtype=np.int64)
        ids = np.arange(self._next_id, self._next_id + len(y_i), dtype=np.int64)
        self._next_id += len(y_i)
        self._keys.append(phi_n)
        self._labels.append(y_i)
        self._ids.append(ids)
        # Compact occasionally to cap memory
        total = sum(len(x) for x in self._labels)
        if total > self.window_size + 512:
            K = np.concatenate(self._keys, axis=0)[-self.window_size :]
            Y = np.concatenate(self._labels, axis=0)[-self.window_size :]
            I = np.concatenate(self._ids, axis=0)[-self.window_size :]
            self._keys, self._labels, self._ids = [K], [Y], [I]
        return ids


class KNNLMOnline:
    """Streaming kNN-LM (probability-space cosine kernel interpolation with frozen base)."""

    def __init__(
        self,
        n_classes: int,
        lam: float = 0.5,
        kappa: float = 15.0,
        k_neighbors: int = 64,
        window_size: int = 5000,
    ):
        self.n_classes = int(n_classes)
        self.lam = float(lam)
        self.kappa = float(kappa)
        self.k_neighbors = int(k_neighbors)
        self.window_size = int(window_size)
        self._K: np.ndarray | None = None
        self._Y: np.ndarray | None = None

    def predict_proba(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        p0 = softmax_np(m0)
        if self._K is None or self._Y is None or len(self._Y) < 4:
            return p0
        phi_n = (phi / np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        S = phi_n @ self._K.T
        kk = min(self.k_neighbors, self._K.shape[0])
        if kk < self._K.shape[0]:
            idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            rows = np.arange(len(phi))[:, None]
            sim = S[rows, idx]
            y_nb = self._Y[idx]
        else:
            sim = S
            y_nb = np.broadcast_to(self._Y[None, :], S.shape)
        logits_w = self.kappa * sim
        logits_w -= np.max(logits_w, axis=1, keepdims=True)
        W = np.exp(np.clip(logits_w, -40.0, 0.0)).astype(np.float64)
        W /= np.sum(W, axis=1, keepdims=True) + 1e-12
        p_knn = np.zeros((len(phi), self.n_classes), dtype=np.float64)
        rows = np.broadcast_to(np.arange(len(phi))[:, None], W.shape)
        np.add.at(p_knn, (rows, y_nb), W)
        p = (1.0 - self.lam) * p0 + self.lam * p_knn
        return p / np.sum(p, axis=1, keepdims=True)

    def update(self, phi: np.ndarray, y: np.ndarray) -> None:
        phi_n = (phi / np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        y_i = np.asarray(y, dtype=np.int64)
        if self._K is None:
            self._K, self._Y = phi_n, y_i
        else:
            self._K = np.concatenate([self._K, phi_n], axis=0)[-self.window_size :]
            self._Y = np.concatenate([self._Y, y_i], axis=0)[-self.window_size :]


class OnlineLinearHead:
    """Zero-shot-initialized linear classifier on frozen phi(x) updated with online AdamW.

    Optional reservoir replay buffer for continual-learning retention.
    """

    def __init__(
        self,
        text_features: np.ndarray,
        logit_scale: float,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
        n_steps: int = 1,
        replay_size: int = 0,
        replay_batch: int = 64,
        device: str = "cuda",
        seed: int = 42,
    ):
        self.device = device
        self.n_steps = int(n_steps)
        self.replay_size = int(replay_size)
        self.replay_batch = int(replay_batch)
        self.rng = np.random.default_rng(seed)

        C, D = text_features.shape
        self.head = nn.Linear(D, C, bias=True).to(device)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(text_features * logit_scale).float().to(device))
            self.head.bias.zero_()
        self.opt = torch.optim.AdamW(self.head.parameters(), lr=lr, weight_decay=weight_decay)

        self._rep_phi: list[np.ndarray] = []
        self._rep_y: list[int] = []
        self._seen = 0

    @torch.no_grad()
    def predict_proba(self, phi: np.ndarray) -> np.ndarray:
        self.head.eval()
        x = torch.from_numpy(phi).float().to(self.device)
        logits = self.head(x)
        return F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)

    def _update_reservoir(self, phi: np.ndarray, y: np.ndarray) -> None:
        if self.replay_size <= 0:
            return
        for i in range(len(y)):
            self._seen += 1
            if len(self._rep_y) < self.replay_size:
                self._rep_phi.append(phi[i].copy())
                self._rep_y.append(int(y[i]))
            else:
                j = int(self.rng.integers(0, self._seen))
                if j < self.replay_size:
                    self._rep_phi[j] = phi[i].copy()
                    self._rep_y[j] = int(y[i])

    def update(self, phi: np.ndarray, y: np.ndarray) -> None:
        self.head.train()
        x_cur = torch.from_numpy(phi).float().to(self.device)
        y_cur = torch.from_numpy(y).long().to(self.device)

        for _ in range(self.n_steps):
            if self.replay_size > 0 and len(self._rep_y) >= 8:
                k = min(self.replay_batch, len(self._rep_y))
                idx = self.rng.choice(len(self._rep_y), size=k, replace=False)
                x_rep = torch.from_numpy(np.stack([self._rep_phi[i] for i in idx])).float().to(self.device)
                y_rep = torch.tensor([self._rep_y[i] for i in idx], dtype=torch.long, device=self.device)
                x_in = torch.cat([x_cur, x_rep], dim=0)
                y_in = torch.cat([y_cur, y_rep], dim=0)
            else:
                x_in, y_in = x_cur, y_cur

            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.head(x_in), y_in)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
            self.opt.step()

        self._update_reservoir(phi, y)


class OnlineLoRACLIP:
    """Online PEFT LoRA on CLIP ViT visual encoder (Zanella & Ben Ayed CVPR 2024 style).

    Supports optional experience replay (reservoir buffer over raw image tensors on CPU).
    """

    def __init__(
        self,
        base_visual: nn.Module,
        text_features: np.ndarray,
        logit_scale: float,
        rank: int = 8,
        lora_alpha: int = 16,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        replay_size: int = 0,
        replay_batch: int = 32,
        device: str = "cuda",
        seed: int = 42,
    ):
        self.device = device
        self.logit_scale = float(logit_scale)
        self.text_features = torch.from_numpy(text_features).float().to(device)
        self.replay_size = int(replay_size)
        self.replay_batch = int(replay_batch)
        self.rng = np.random.default_rng(seed)

        vis_copy = copy.deepcopy(base_visual)
        cfg = LoraConfig(
            r=int(rank),
            lora_alpha=int(lora_alpha),
            target_modules=["out_proj", "c_fc", "c_proj"],
            lora_dropout=0.05,
        )
        self.visual = get_peft_model(vis_copy, cfg).to(device)
        trainable = [p for p in self.visual.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

        # Store replay images as float16 on CPU to keep VRAM tiny
        self._rep_imgs: list[torch.Tensor] = []
        self._rep_y: list[int] = []
        self._seen = 0

    def _forward_logits(self, imgs: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            feat = self.visual(imgs)
        feat = F.normalize(feat.float(), dim=-1)
        return self.logit_scale * (feat @ self.text_features.T)

    @torch.no_grad()
    def predict_proba(self, imgs: torch.Tensor) -> np.ndarray:
        self.visual.eval()
        imgs_d = imgs.to(self.device, non_blocking=True)
        logits = self._forward_logits(imgs_d)
        return F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)

    def _update_reservoir(self, imgs: torch.Tensor, y: np.ndarray) -> None:
        if self.replay_size <= 0:
            return
        imgs_cpu = imgs.detach().cpu().to(torch.float16)
        for i in range(len(y)):
            self._seen += 1
            if len(self._rep_y) < self.replay_size:
                self._rep_imgs.append(imgs_cpu[i].clone())
                self._rep_y.append(int(y[i]))
            else:
                j = int(self.rng.integers(0, self._seen))
                if j < self.replay_size:
                    self._rep_imgs[j] = imgs_cpu[i].clone()
                    self._rep_y[j] = int(y[i])

    def update(self, imgs: torch.Tensor, y: np.ndarray) -> None:
        self.visual.train()
        x_cur = imgs.to(self.device, non_blocking=True)
        y_cur = torch.from_numpy(y).long().to(self.device)

        if self.replay_size > 0 and len(self._rep_y) >= 8:
            k = min(self.replay_batch, len(self._rep_y))
            idx = self.rng.choice(len(self._rep_y), size=k, replace=False)
            x_rep = torch.stack([self._rep_imgs[i] for i in idx]).float().to(self.device)
            y_rep = torch.tensor([self._rep_y[i] for i in idx], dtype=torch.long, device=self.device)
            x_in = torch.cat([x_cur, x_rep], dim=0)
            y_in = torch.cat([y_cur, y_rep], dim=0)
        else:
            x_in, y_in = x_cur, y_cur

        self.opt.zero_grad(set_to_none=True)
        logits = self._forward_logits(x_in)
        loss = F.cross_entropy(logits, y_in)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.visual.parameters(), 1.0)
        self.opt.step()

        self._update_reservoir(imgs, y)

    def approx_unlearn_gradient_ascent(self, imgs: torch.Tensor, y: np.ndarray, lr_scale: float = 0.2) -> None:
        """Best-effort approximate unlearning via bounded gradient ascent (for Phase 4 comparison)."""
        self.visual.train()
        x_in = imgs.to(self.device, non_blocking=True)
        y_in = torch.from_numpy(y).long().to(self.device)
        for pg in self.opt.param_groups:
            pg["lr"] *= lr_scale
        self.opt.zero_grad(set_to_none=True)
        logits = self._forward_logits(x_in)
        loss = -F.cross_entropy(logits, y_in)  # negative CE ascent
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.visual.parameters(), 0.5)
        self.opt.step()
        for pg in self.opt.param_groups:
            pg["lr"] /= lr_scale


class TENTCLIP:
    """Unsupervised TENT (Wang et al., ICLR 2021) adapting CLIP ViT LayerNorm affine params."""

    def __init__(
        self,
        base_visual: nn.Module,
        text_features: np.ndarray,
        logit_scale: float,
        lr: float = 3e-4,
        device: str = "cuda",
    ):
        self.device = device
        self.logit_scale = float(logit_scale)
        self.text_features = torch.from_numpy(text_features).float().to(device)
        self.visual = copy.deepcopy(base_visual).to(device)

        params = []
        for p in self.visual.parameters():
            p.requires_grad = False
        for m in self.visual.modules():
            if isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    m.weight.requires_grad = True
                    params.append(m.weight)
                if m.bias is not None:
                    m.bias.requires_grad = True
                    params.append(m.bias)
        self.opt = torch.optim.Adam(params, lr=lr)

    def _forward_logits(self, imgs: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(self.device == "cuda")):
            feat = self.visual(imgs)
        feat = F.normalize(feat.float(), dim=-1)
        return self.logit_scale * (feat @ self.text_features.T)

    @torch.no_grad()
    def predict_proba(self, imgs: torch.Tensor) -> np.ndarray:
        self.visual.eval()
        logits = self._forward_logits(imgs.to(self.device, non_blocking=True))
        return F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)

    def adapt_step(self, imgs: torch.Tensor) -> None:
        self.visual.train()
        imgs_d = imgs.to(self.device, non_blocking=True)
        self.opt.zero_grad(set_to_none=True)
        logits = self._forward_logits(imgs_d)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        entropy.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.visual.parameters() if p.requires_grad], 1.0
        )
        self.opt.step()
