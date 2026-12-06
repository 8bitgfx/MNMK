"""Program 4 VLM Kill-Test: Universal Residual Memory Adapter vs Online LoRA, TENT, Tip-Adapter, kNN-LM, Online Linear Head.

Benchmarks:
  1. Office-Home Continual Multi-Domain Stream (65 classes, 4 real domains):
     P1 Stationary (Real World) -> P2 Continual Shift (Clipart -> Art -> Product)
     -> P3 Clean & Multi-Domain Retention (Forgetting) -> P4 Poisoning & Exact Unlearning -> P5 Latency/VRAM
  2. CIFAR-100 Continual Corruption + Localized Semantic Shift (100 classes):
     P1 Stationary Clean -> P2a Pixel Corruptions (Gaussian Noise -> Defocus Blur -> Sensor Tint)
     -> P2b Localized Concept Shift (20/100 classes swapped, 80/100 intact)
     -> P3 Clean Retention (Intact 80 vs Shifted 20) -> P4 Poisoning & Exact Unlearning -> P5 Latency/VRAM

Strictly causal prequential evaluation throughout: every method predicts batch t BEFORE updating on batch t.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
import torchvision
from datasets import load_dataset
from PIL import Image
from torchvision.transforms import CenterCrop, InterpolationMode, Resize

from residual_memory_adapter import RepresentationAdapter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baselines import (  # noqa: E402
    KNNLMOnline,
    OnlineLinearHead,
    OnlineLoRACLIP,
    TENTCLIP,
    TipAdapterOnline,
    acc_from_probs,
    ece_from_probs,
    nll_from_probs,
    softmax_np,
)
from cifar100_corruptions import CORRUPTIONS, build_localized_remap  # noqa: E402

CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def log(msg: str) -> None:
    print(msg, flush=True)


def uint8_to_clip_tensor(arr_nhwc: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """Convert (B, 224, 224, 3) uint8 numpy array to CLIP-normalized float32 tensor."""
    t = torch.from_numpy(arr_nhwc).to(device=device, dtype=torch.float32)
    t = t.permute(0, 3, 1, 2) / 255.0
    mean = CLIP_MEAN.to(device)
    std = CLIP_STD.to(device)
    return (t - mean) / std


def preprocess_pil_to_u8(img: Image.Image) -> np.ndarray:
    """Exact CLIP Resize(224, BICUBIC) + CenterCrop(224) stored compactly as uint8 (224,224,3)."""
    res = Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True)
    crop = CenterCrop(224)
    out = crop(res(img.convert("RGB")))
    return np.asarray(out, dtype=np.uint8)


@torch.no_grad()
def encode_text_ensemble(
    model,
    tokenizer,
    class_names: list[str],
    templates: list[str],
    device: str,
) -> tuple[np.ndarray, float]:
    text_embs = []
    for cname in class_names:
        prompts = [tmpl.format(cname) for tmpl in templates]
        toks = tokenizer(prompts).to(device)
        emb = model.encode_text(toks)
        emb = F.normalize(emb.float(), dim=-1).mean(dim=0)
        emb = F.normalize(emb, dim=-1)
        text_embs.append(emb)
    text_features = torch.stack(text_embs, dim=0)
    logit_scale = float(model.logit_scale.exp().item())
    return text_features.cpu().numpy().astype(np.float32), logit_scale


@torch.no_grad()
def encode_u8_images(
    model,
    imgs_u8: np.ndarray,
    text_features: np.ndarray,
    logit_scale: float,
    device: str,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode (N, 224, 224, 3) uint8 images with frozen CLIP; returns (phi, m0, ms_per_64_batch)."""
    tf = torch.from_numpy(text_features).float().to(device)
    phis, m0s = [], []
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(0, len(imgs_u8), batch_size):
        x = uint8_to_clip_tensor(imgs_u8[s : s + batch_size], device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            feat = model.encode_image(x)
        feat = F.normalize(feat.float(), dim=-1)
        logits = logit_scale * (feat @ tf.T)
        phis.append(feat.cpu().numpy().astype(np.float32))
        m0s.append(logits.cpu().numpy().astype(np.float32))
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_64 = (elapsed / max(len(imgs_u8), 1)) * 64.0 * 1000.0
    return np.concatenate(phis, axis=0), np.concatenate(m0s, axis=0), ms_per_64


def eval_frozen_clip_latency(model, imgs_u8: np.ndarray, device: str, bs: int = 64, n_batches: int = 20) -> float:
    """Measure exact frozen CLIP visual encoding ms per batch of size 64."""
    model.eval()
    # Warmup
    with torch.no_grad():
        x = uint8_to_clip_tensor(imgs_u8[:bs], device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            _ = model.encode_image(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n_batches):
            s = (i * bs) % (len(imgs_u8) - bs)
            x = uint8_to_clip_tensor(imgs_u8[s : s + bs], device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                _ = model.encode_image(x)
    if device == "cuda":
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / n_batches) * 1000.0


def eval_batch_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "acc": acc_from_probs(probs, y),
        "nll": nll_from_probs(probs, y),
        "ece": ece_from_probs(probs, y),
    }


def eval_visual_model_on_u8(model_obj, imgs_u8: np.ndarray, y: np.ndarray, bs: int = 128) -> dict[str, float]:
    probs = []
    for s in range(0, len(imgs_u8), bs):
        x = uint8_to_clip_tensor(imgs_u8[s : s + bs], device="cpu")
        probs.append(model_obj.predict_proba(x))
    return eval_batch_metrics(np.concatenate(probs, axis=0), y)


# ======================================================================================
# SUITE 1: OFFICE-HOME CONTINUAL MULTI-DOMAIN BENCHMARK (65 classes, 4 real domains)
# ======================================================================================
def prepare_officehome_data(model, tokenizer, device: str) -> dict[str, Any]:
    """Load or build Office-Home resized uint8 + frozen CLIP (phi, m0) cache for our exact splits."""
    meta_cache = CACHE_DIR / "officehome_killtest_v1_meta.npz"
    imgs_cache = CACHE_DIR / "officehome_killtest_v1_imgs_u8.npy"
    if meta_cache.exists() and imgs_cache.exists():
        log(f"Loading cached Office-Home Kill-Test bundle from {meta_cache}")
        d = np.load(meta_cache, allow_pickle=True)
        out = {k: d[k] for k in d.files}
        out["imgs_u8"] = np.load(imgs_cache, mmap_mode="r")
        return out

    log("Preparing Office-Home Kill-Test dataset (one-time 224x224 uint8 + CLIP cache)...")
    t0 = time.time()
    ds = load_dataset("flwrlabs/office-home", split="train")
    class_names = ds.features["label"].names
    clean_names = [c.replace("_", " ").lower() for c in class_names]
    templates = [
        "a photo of a {}.",
        "a picture of a {}.",
        "an image of a {}.",
        "a rendering of a {}.",
        "a drawing of a {}.",
        "clipart of a {}.",
        "a painting of a {}.",
    ]
    text_features, logit_scale = encode_text_ensemble(model, tokenizer, clean_names, templates, device)

    domains_all = np.array(ds["domain"], dtype=object)
    labels_all = np.array(ds["label"], dtype=np.int64)
    rng = np.random.default_rng(42)

    # Select exact stream + held-out test indices
    dom_idx = {}
    for dname in ["Real World", "Clipart", "Art", "Product"]:
        idx = np.flatnonzero(domains_all == dname)
        rng.shuffle(idx)
        dom_idx[dname] = idx

    # Stream & test sizes:
    # P1 Real World stream: 1024 | Real World held-out test: 1000
    # P2a Clipart stream: 2560 (40 batches) | Clipart held-out test: 1000 | Clipart poison pool: 200
    # P2b Art stream: 2048 (32 batches)
    # P2c Product stream: 2560 (40 batches) | Product held-out test: 1000
    # Total selected: 1024 + 1000 + 2560 + 1000 + 200 + 2048 + 2560 + 1000 = 11,392 images (~1.7 GB uint8)
    splits = {
        "p1_rw_stream": dom_idx["Real World"][:1024],
        "test_rw": dom_idx["Real World"][-1000:],
        "p2a_cl_stream": dom_idx["Clipart"][:2560],
        "poison_cl_pool": dom_idx["Clipart"][2560:2760],
        "test_cl": dom_idx["Clipart"][-1000:],
        "p2b_art_stream": dom_idx["Art"][:2048],
        "p2c_prod_stream": dom_idx["Product"][:2560],
        "test_prod": dom_idx["Product"][-1000:],
    }

    # Build compact contiguous array of only selected indices
    all_sel = np.concatenate(list(splits.values()))
    n_sel = len(all_sel)
    imgs_u8 = np.empty((n_sel, 224, 224, 3), dtype=np.uint8)
    y_sel = np.empty(n_sel, dtype=np.int64)
    for out_i, ds_i in enumerate(all_sel):
        item = ds[int(ds_i)]
        imgs_u8[out_i] = preprocess_pil_to_u8(item["image"])
        y_sel[out_i] = int(item["label"])
        if (out_i + 1) % 2000 == 0:
            log(f"  Preprocessed {out_i + 1}/{n_sel} Office-Home images ({time.time() - t0:.1f}s)...")

    phi_sel, m0_sel, _ = encode_u8_images(model, imgs_u8, text_features, logit_scale, device)

    # Map split names to contiguous slices in the compact array
    offsets = {}
    pos = 0
    for k, arr in splits.items():
        offsets[f"slice_{k}"] = np.array([pos, pos + len(arr)], dtype=np.int64)
        pos += len(arr)

    np.save(imgs_cache, imgs_u8)
    meta = {
        "phi": phi_sel,
        "m0": m0_sel,
        "y": y_sel,
        "text_features": text_features,
        "logit_scale": np.array([logit_scale], dtype=np.float32),
        "class_names": np.array(class_names, dtype=object),
        **offsets,
    }
    np.savez(meta_cache, **meta)
    log(f"Saved Office-Home Kill-Test cache ({n_sel} images) in {time.time() - t0:.1f}s")
    meta["imgs_u8"] = np.load(imgs_cache, mmap_mode="r")
    return meta


def run_officehome_suite(model, tokenizer, device: str) -> dict[str, Any]:
    log("\n" + "=" * 80)
    log("BENCHMARK 1: OFFICE-HOME CONTINUAL MULTI-DOMAIN KILL-TEST (65 classes, 4 domains)")
    log("=" * 80)
    data = prepare_officehome_data(model, tokenizer, device)
    phi, m0, y, imgs_u8 = data["phi"], data["m0"], data["y"], data["imgs_u8"]
    text_features = data["text_features"]
    logit_scale = float(data["logit_scale"][0])
    n_classes = int(m0.shape[1])
    bs = 64

    def sl(name: str) -> slice:
        a, b = data[f"slice_{name}"]
        return slice(int(a), int(b))

    phases = [
        ("P1_RealWorld_Stat", sl("p1_rw_stream")),
        ("P2a_Clipart", sl("p2a_cl_stream")),
        ("P2b_Art", sl("p2b_art_stream")),
        ("P2c_Product", sl("p2c_prod_stream")),
    ]
    s_test_rw = sl("test_rw")
    s_test_cl = sl("test_cl")
    s_test_prod = sl("test_prod")
    s_poison_cl = sl("poison_cl_pool")

    clip_fwd_ms = eval_frozen_clip_latency(model, imgs_u8[s_test_rw], device, bs=bs)
    log(f"Frozen CLIP ViT-B-32 forward pass latency (bs={bs}): {clip_fwd_ms:.2f} ms/batch")

    results: dict[str, Any] = {
        "benchmark": "Office-Home",
        "model": "CLIP ViT-B-32-quickgelu (openai)",
        "n_classes": n_classes,
        "batch_size": bs,
        "clip_fwd_ms_per_batch": clip_fwd_ms,
        "methods": {},
    }

    # --- 1. Frozen CLIP ---
    frozen_res: dict[str, Any] = {"phases": {}, "retention": {}}
    for pname, s_p in phases:
        frozen_res["phases"][pname] = eval_batch_metrics(softmax_np(m0[s_p]), y[s_p])
    frozen_res["retention"]["rw_before"] = eval_batch_metrics(softmax_np(m0[s_test_rw]), y[s_test_rw])
    frozen_res["retention"]["rw_after_cl"] = frozen_res["retention"]["rw_before"]
    frozen_res["retention"]["rw_after_all"] = frozen_res["retention"]["rw_before"]
    frozen_res["retention"]["cl_after_cl"] = eval_batch_metrics(softmax_np(m0[s_test_cl]), y[s_test_cl])
    frozen_res["retention"]["cl_after_all"] = frozen_res["retention"]["cl_after_cl"]
    frozen_res["retention"]["prod_after_all"] = eval_batch_metrics(softmax_np(m0[s_test_prod]), y[s_test_prod])
    frozen_res["adapter_ms_per_batch"] = 0.0
    frozen_res["total_ms_per_batch"] = clip_fwd_ms
    results["methods"]["Frozen_CLIP"] = frozen_res
    log(
        f"[Frozen_CLIP] P1_RW={frozen_res['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
        f"P2a_Cl={frozen_res['phases']['P2a_Clipart']['acc']*100:.2f}% | "
        f"P2b_Art={frozen_res['phases']['P2b_Art']['acc']*100:.2f}% | "
        f"P2c_Prod={frozen_res['phases']['P2c_Product']['acc']*100:.2f}% | "
        f"RW_test={frozen_res['retention']['rw_before']['acc']*100:.2f}%"
    )

    # --- 2. RepresentationAdapter (U-RMA) ---
    adapter = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    rma_res: dict[str, Any] = {"phases": {}, "retention": {}, "weights_by_phase": {}}
    t_total, n_b = 0.0, 0
    for pname, s_p in phases:
        p_all, y_all = [], []
        idx_arr = np.arange(s_p.start, s_p.stop)
        for i in range(0, len(idx_arr), bs):
            b = idx_arr[i : i + bs]
            t0 = time.perf_counter()
            pr, diag = adapter.predict_with_diagnostics(phi[b], m0[b])
            adapter.update(phi[b], m0[b], y[b], expert_preds=diag.get("expert_preds"))
            t_total += time.perf_counter() - t0
            n_b += 1
            p_all.append(pr)
            y_all.append(y[b])
        rma_res["phases"][pname] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
        rma_res["weights_by_phase"][pname] = adapter.report_weights()
        if pname == "P1_RealWorld_Stat":
            rma_res["retention"]["rw_before"] = eval_batch_metrics(
                adapter.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
            )
        elif pname == "P2a_Clipart":
            rma_res["retention"]["rw_after_cl"] = eval_batch_metrics(
                adapter.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
            )
            rma_res["retention"]["cl_after_cl"] = eval_batch_metrics(
                adapter.predict_proba(phi[s_test_cl], m0[s_test_cl]), y[s_test_cl]
            )
    rma_res["retention"]["rw_after_all"] = eval_batch_metrics(
        adapter.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
    )
    rma_res["retention"]["cl_after_all"] = eval_batch_metrics(
        adapter.predict_proba(phi[s_test_cl], m0[s_test_cl]), y[s_test_cl]
    )
    rma_res["retention"]["prod_after_all"] = eval_batch_metrics(
        adapter.predict_proba(phi[s_test_prod], m0[s_test_prod]), y[s_test_prod]
    )
    rma_res["adapter_ms_per_batch"] = (t_total / n_b) * 1000.0
    rma_res["total_ms_per_batch"] = clip_fwd_ms + rma_res["adapter_ms_per_batch"]
    results["methods"]["U_RMA_default"] = rma_res
    log(
        f"[U_RMA]       P1_RW={rma_res['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
        f"P2a_Cl={rma_res['phases']['P2a_Clipart']['acc']*100:.2f}% | "
        f"P2b_Art={rma_res['phases']['P2b_Art']['acc']*100:.2f}% | "
        f"P2c_Prod={rma_res['phases']['P2c_Product']['acc']*100:.2f}% | "
        f"RW_after={rma_res['retention']['rw_after_all']['acc']*100:.2f}% | "
        f"Cl_ret={rma_res['retention']['cl_after_all']['acc']*100:.2f}% | "
        f"{rma_res['adapter_ms_per_batch']:.1f}ms/b (+{clip_fwd_ms:.1f}ms CLIP)"
    )

    # --- 3. Tip-Adapter (fairly swept over alpha & beta + normalized cache) ---
    tip_configs = [
        ("TipAdapter_a0.5_b5.5", dict(alpha=0.5, beta=5.5, normalize_cache=False)),
        ("TipAdapter_a1.0_b5.5", dict(alpha=1.0, beta=5.5, normalize_cache=False)),
        ("TipAdapter_a0.2_b5.5", dict(alpha=0.2, beta=5.5, normalize_cache=False)),
        ("TipAdapter_a1.0_b15", dict(alpha=1.0, beta=15.0, normalize_cache=False)),
        ("TipAdapter_norm_a5_b15", dict(alpha=5.0, beta=15.0, normalize_cache=True)),
        ("TipAdapter_norm_a10_b20", dict(alpha=10.0, beta=20.0, normalize_cache=True)),
    ]
    for name, cfg in tip_configs:
        tip = TipAdapterOnline(n_classes=n_classes, window_size=5000, **cfg)
        res_m: dict[str, Any] = {"phases": {}, "retention": {}}
        t_total, n_b = 0.0, 0
        for pname, s_p in phases:
            p_all, y_all = [], []
            idx_arr = np.arange(s_p.start, s_p.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                t0 = time.perf_counter()
                pr = tip.predict_proba(phi[b], m0[b])
                tip.update(phi[b], y[b])
                t_total += time.perf_counter() - t0
                n_b += 1
                p_all.append(pr)
                y_all.append(y[b])
            res_m["phases"][pname] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pname == "P1_RealWorld_Stat":
                res_m["retention"]["rw_before"] = eval_batch_metrics(
                    tip.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
                )
            elif pname == "P2a_Clipart":
                res_m["retention"]["rw_after_cl"] = eval_batch_metrics(
                    tip.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
                )
                res_m["retention"]["cl_after_cl"] = eval_batch_metrics(
                    tip.predict_proba(phi[s_test_cl], m0[s_test_cl]), y[s_test_cl]
                )
        res_m["retention"]["rw_after_all"] = eval_batch_metrics(
            tip.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
        )
        res_m["retention"]["cl_after_all"] = eval_batch_metrics(
            tip.predict_proba(phi[s_test_cl], m0[s_test_cl]), y[s_test_cl]
        )
        res_m["retention"]["prod_after_all"] = eval_batch_metrics(
            tip.predict_proba(phi[s_test_prod], m0[s_test_prod]), y[s_test_prod]
        )
        res_m["adapter_ms_per_batch"] = (t_total / n_b) * 1000.0
        res_m["total_ms_per_batch"] = clip_fwd_ms + res_m["adapter_ms_per_batch"]
        results["methods"][name] = res_m
        log(
            f"[{name:22s}] P1={res_m['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
            f"Cl={res_m['phases']['P2a_Clipart']['acc']*100:.2f}% | "
            f"Art={res_m['phases']['P2b_Art']['acc']*100:.2f}% | "
            f"Prod={res_m['phases']['P2c_Product']['acc']*100:.2f}% | "
            f"RW_ret={res_m['retention']['rw_after_all']['acc']*100:.2f}% | "
            f"NLL_Cl={res_m['phases']['P2a_Clipart']['nll']:.3f}"
        )

    # --- 4. kNN-LM (fairly swept over lam & kappa) ---
    for lam, kappa in [(0.3, 15.0), (0.5, 15.0), (0.5, 25.0)]:
        name = f"kNN_LM_l{lam}_k{int(kappa)}"
        knn = KNNLMOnline(n_classes=n_classes, lam=lam, kappa=kappa, k_neighbors=64, window_size=5000)
        res_m = {"phases": {}, "retention": {}}
        t_total, n_b = 0.0, 0
        for pname, s_p in phases:
            p_all, y_all = [], []
            idx_arr = np.arange(s_p.start, s_p.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                t0 = time.perf_counter()
                pr = knn.predict_proba(phi[b], m0[b])
                knn.update(phi[b], y[b])
                t_total += time.perf_counter() - t0
                n_b += 1
                p_all.append(pr)
                y_all.append(y[b])
            res_m["phases"][pname] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pname == "P1_RealWorld_Stat":
                res_m["retention"]["rw_before"] = eval_batch_metrics(
                    knn.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
                )
            elif pname == "P2a_Clipart":
                res_m["retention"]["rw_after_cl"] = eval_batch_metrics(
                    knn.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
                )
                res_m["retention"]["cl_after_cl"] = eval_batch_metrics(
                    knn.predict_proba(phi[s_test_cl], m0[s_test_cl]), y[s_test_cl]
                )
        res_m["retention"]["rw_after_all"] = eval_batch_metrics(
            knn.predict_proba(phi[s_test_rw], m0[s_test_rw]), y[s_test_rw]
        )
        res_m["retention"]["cl_after_all"] = eval_batch_metrics(
            knn.predict_proba(phi[s_test_cl], m0[s_test_cl]), y[s_test_cl]
        )
        res_m["retention"]["prod_after_all"] = eval_batch_metrics(
            knn.predict_proba(phi[s_test_prod], m0[s_test_prod]), y[s_test_prod]
        )
        res_m["adapter_ms_per_batch"] = (t_total / n_b) * 1000.0
        res_m["total_ms_per_batch"] = clip_fwd_ms + res_m["adapter_ms_per_batch"]
        results["methods"][name] = res_m
        log(
            f"[{name:22s}] P1={res_m['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
            f"Cl={res_m['phases']['P2a_Clipart']['acc']*100:.2f}% | "
            f"Art={res_m['phases']['P2b_Art']['acc']*100:.2f}% | "
            f"Prod={res_m['phases']['P2c_Product']['acc']*100:.2f}% | "
            f"RW_ret={res_m['retention']['rw_after_all']['acc']*100:.2f}% | "
            f"NLL_Cl={res_m['phases']['P2a_Clipart']['nll']:.3f}"
        )

    # --- 5. Online Linear Head (zero-shot initialized, swept over 4 LRs + Replay variant) ---
    lin_configs = [
        ("OnlineLin_lr1e-3", dict(lr=1e-3, replay_size=0)),
        ("OnlineLin_lr3e-3", dict(lr=3e-3, replay_size=0)),
        ("OnlineLin_lr1e-2", dict(lr=1e-2, replay_size=0)),
        ("OnlineLin_lr3e-2", dict(lr=3e-2, replay_size=0)),
        ("OnlineLin_lr1e-2_Rep", dict(lr=1e-2, replay_size=1000, replay_batch=64)),
    ]
    for name, cfg in lin_configs:
        lin = OnlineLinearHead(text_features, logit_scale, device=device, **cfg)
        res_m = {"phases": {}, "retention": {}}
        t_total, n_b = 0.0, 0
        for pname, s_p in phases:
            p_all, y_all = [], []
            idx_arr = np.arange(s_p.start, s_p.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pr = lin.predict_proba(phi[b])
                lin.update(phi[b], y[b])
                if device == "cuda":
                    torch.cuda.synchronize()
                t_total += time.perf_counter() - t0
                n_b += 1
                p_all.append(pr)
                y_all.append(y[b])
            res_m["phases"][pname] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pname == "P1_RealWorld_Stat":
                res_m["retention"]["rw_before"] = eval_batch_metrics(lin.predict_proba(phi[s_test_rw]), y[s_test_rw])
            elif pname == "P2a_Clipart":
                res_m["retention"]["rw_after_cl"] = eval_batch_metrics(lin.predict_proba(phi[s_test_rw]), y[s_test_rw])
                res_m["retention"]["cl_after_cl"] = eval_batch_metrics(lin.predict_proba(phi[s_test_cl]), y[s_test_cl])
        res_m["retention"]["rw_after_all"] = eval_batch_metrics(lin.predict_proba(phi[s_test_rw]), y[s_test_rw])
        res_m["retention"]["cl_after_all"] = eval_batch_metrics(lin.predict_proba(phi[s_test_cl]), y[s_test_cl])
        res_m["retention"]["prod_after_all"] = eval_batch_metrics(lin.predict_proba(phi[s_test_prod]), y[s_test_prod])
        res_m["adapter_ms_per_batch"] = (t_total / n_b) * 1000.0
        res_m["total_ms_per_batch"] = clip_fwd_ms + res_m["adapter_ms_per_batch"]
        results["methods"][name] = res_m
        log(
            f"[{name:22s}] P1={res_m['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
            f"Cl={res_m['phases']['P2a_Clipart']['acc']*100:.2f}% | "
            f"Art={res_m['phases']['P2b_Art']['acc']*100:.2f}% | "
            f"Prod={res_m['phases']['P2c_Product']['acc']*100:.2f}% | "
            f"RW_ret={res_m['retention']['rw_after_all']['acc']*100:.2f}% | "
            f"NLL_Cl={res_m['phases']['P2a_Clipart']['nll']:.3f}"
        )

    # --- 6. Online LoRA (PEFT r=8 swept over 4 LRs + r=16 + Replay) ---
    lora_configs = [
        ("OnlineLoRA_r8_lr1e-4", dict(rank=8, lora_alpha=16, lr=1e-4, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-4", dict(rank=8, lora_alpha=16, lr=3e-4, replay_size=0)),
        ("OnlineLoRA_r8_lr1e-3", dict(rank=8, lora_alpha=16, lr=1e-3, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-3", dict(rank=8, lora_alpha=16, lr=3e-3, replay_size=0)),
        ("OnlineLoRA_r16_lr3e-4", dict(rank=16, lora_alpha=32, lr=3e-4, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-4_Rep", dict(rank=8, lora_alpha=16, lr=3e-4, replay_size=1000, replay_batch=32)),
    ]
    best_lora_lr = 3e-4
    best_lora_cl = -1.0
    for name, cfg in lora_configs:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        lora = OnlineLoRACLIP(model.visual, text_features, logit_scale, device=device, **cfg)
        res_m = {"phases": {}, "retention": {}}
        t_total, n_b = 0.0, 0
        for pname, s_p in phases:
            p_all, y_all = [], []
            idx_arr = np.arange(s_p.start, s_p.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                x_b = uint8_to_clip_tensor(imgs_u8[b], device="cpu")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pr = lora.predict_proba(x_b)
                lora.update(x_b, y[b])
                if device == "cuda":
                    torch.cuda.synchronize()
                t_total += time.perf_counter() - t0
                n_b += 1
                p_all.append(pr)
                y_all.append(y[b])
            res_m["phases"][pname] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pname == "P1_RealWorld_Stat":
                res_m["retention"]["rw_before"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_rw], y[s_test_rw])
            elif pname == "P2a_Clipart":
                res_m["retention"]["rw_after_cl"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_rw], y[s_test_rw])
                res_m["retention"]["cl_after_cl"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_cl], y[s_test_cl])
        res_m["retention"]["rw_after_all"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_rw], y[s_test_rw])
        res_m["retention"]["cl_after_all"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_cl], y[s_test_cl])
        res_m["retention"]["prod_after_all"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_prod], y[s_test_prod])
        res_m["total_ms_per_batch"] = (t_total / n_b) * 1000.0
        res_m["adapter_ms_per_batch"] = res_m["total_ms_per_batch"] - clip_fwd_ms
        res_m["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0
        results["methods"][name] = res_m
        if cfg["replay_size"] == 0 and cfg["rank"] == 8 and res_m["phases"]["P2a_Clipart"]["acc"] > best_lora_cl:
            best_lora_cl = res_m["phases"]["P2a_Clipart"]["acc"]
            best_lora_lr = cfg["lr"]
        log(
            f"[{name:24s}] P1={res_m['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
            f"Cl={res_m['phases']['P2a_Clipart']['acc']*100:.2f}% | "
            f"Art={res_m['phases']['P2b_Art']['acc']*100:.2f}% | "
            f"Prod={res_m['phases']['P2c_Product']['acc']*100:.2f}% | "
            f"RW_ret={res_m['retention']['rw_after_all']['acc']*100:.2f}% | "
            f"Cl_ret={res_m['retention']['cl_after_all']['acc']*100:.2f}% | "
            f"{res_m['total_ms_per_batch']:.1f}ms/b VRAM={res_m['peak_vram_mb']:.0f}MB"
        )
        del lora

    # --- 7. TENT (Unsupervised ViT LayerNorm Entropy Minimization, swept over 3 LRs) ---
    for lr in [1e-4, 3e-4, 1e-3]:
        name = f"TENT_unsup_lr{lr:.0e}"
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        tent = TENTCLIP(model.visual, text_features, logit_scale, lr=lr, device=device)
        res_m = {"phases": {}, "retention": {}, "unsupervised": True}
        t_total, n_b = 0.0, 0
        for pname, s_p in phases:
            p_all, y_all = [], []
            idx_arr = np.arange(s_p.start, s_p.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                x_b = uint8_to_clip_tensor(imgs_u8[b], device="cpu")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pr = tent.predict_proba(x_b)
                tent.adapt_step(x_b)
                if device == "cuda":
                    torch.cuda.synchronize()
                t_total += time.perf_counter() - t0
                n_b += 1
                p_all.append(pr)
                y_all.append(y[b])
            res_m["phases"][pname] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pname == "P1_RealWorld_Stat":
                res_m["retention"]["rw_before"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_rw], y[s_test_rw])
            elif pname == "P2a_Clipart":
                res_m["retention"]["rw_after_cl"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_rw], y[s_test_rw])
                res_m["retention"]["cl_after_cl"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_cl], y[s_test_cl])
        res_m["retention"]["rw_after_all"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_rw], y[s_test_rw])
        res_m["retention"]["cl_after_all"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_cl], y[s_test_cl])
        res_m["retention"]["prod_after_all"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_prod], y[s_test_prod])
        res_m["total_ms_per_batch"] = (t_total / n_b) * 1000.0
        res_m["adapter_ms_per_batch"] = res_m["total_ms_per_batch"] - clip_fwd_ms
        results["methods"][name] = res_m
        log(
            f"[{name:24s}] P1={res_m['phases']['P1_RealWorld_Stat']['acc']*100:.2f}% | "
            f"Cl={res_m['phases']['P2a_Clipart']['acc']*100:.2f}% | "
            f"Art={res_m['phases']['P2b_Art']['acc']*100:.2f}% | "
            f"Prod={res_m['phases']['P2c_Product']['acc']*100:.2f}% | "
            f"RW_ret={res_m['retention']['rw_after_all']['acc']*100:.2f}% | "
            f"{res_m['total_ms_per_batch']:.1f}ms/b"
        )
        del tent

    # --- Phase 4: Poisoned Batch (200 corrupted labels) & Exact Machine Unlearning ---
    log("\n--- Phase 4 (Office-Home): 200-Sample Label Poisoning & Machine Unlearning ---")
    cl_clean_idx = np.arange(sl("p2a_cl_stream").start, sl("p2a_cl_stream").start + 1024)
    poison_idx = np.arange(s_poison_cl.start, s_poison_cl.stop)  # 200 samples
    y_poison = (y[poison_idx] + 1) % n_classes

    # U-RMA twin check (clean vs poison-then-evict)
    ad_clean = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    ad_poison = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    t_cur = 0.0
    for i in range(0, len(cl_clean_idx), bs):
        b = cl_clean_idx[i : i + bs]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, d1 = ad_clean.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_clean.update(phi[b], m0[b], y[b], t=ts, expert_preds=d1.get("expert_preds"))
        _, d2 = ad_poison.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_poison.update(phi[b], m0[b], y[b], t=ts, expert_preds=d2.get("expert_preds"))

    t_eval = t_cur + np.arange(s_test_cl.stop - s_test_cl.start, dtype=np.float64)
    p_ref = ad_clean.predict_proba(phi[s_test_cl], m0[s_test_cl], t=t_eval)
    p_ref_not = ad_clean.predict_proba(phi[s_test_cl], m0[s_test_cl])

    # Ingest 200 poisoned samples in 4 batches of 50
    poison_ids_all = []
    for i in range(0, len(poison_idx), 50):
        b = poison_idx[i : i + 50]
        yb = y_poison[i : i + 50]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, dp = ad_poison.predict_with_diagnostics(phi[b], m0[b], t=ts)
        pids = ad_poison.update(phi[b], m0[b], yb, t=ts, expert_preds=dp.get("expert_preds"))
        poison_ids_all.append(pids)
    poison_ids = np.concatenate(poison_ids_all)

    p_poisoned = ad_poison.predict_proba(phi[s_test_cl], m0[s_test_cl], t=t_eval)
    t0 = time.perf_counter()
    n_evicted = ad_poison.evict(poison_ids, replay_meta=True)
    evict_ms = (time.perf_counter() - t0) * 1000.0
    p_evicted_t = ad_poison.predict_proba(phi[s_test_cl], m0[s_test_cl], t=t_eval)
    p_evicted_not = ad_poison.predict_proba(phi[s_test_cl], m0[s_test_cl])

    # Online LoRA (best LR) on identical 1024 clean -> 200 poisoned -> approximate gradient ascent unlearning
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    lora_u = OnlineLoRACLIP(model.visual, text_features, logit_scale, rank=8, lora_alpha=16, lr=best_lora_lr, device=device)
    for i in range(0, len(cl_clean_idx), bs):
        b = cl_clean_idx[i : i + bs]
        lora_u.update(uint8_to_clip_tensor(imgs_u8[b]), y[b])
    lora_before = eval_visual_model_on_u8(lora_u, imgs_u8[s_test_cl], y[s_test_cl])
    for i in range(0, len(poison_idx), 50):
        b = poison_idx[i : i + 50]
        lora_u.update(uint8_to_clip_tensor(imgs_u8[b]), y_poison[i : i + 50])
    lora_poisoned = eval_visual_model_on_u8(lora_u, imgs_u8[s_test_cl], y[s_test_cl])
    t0 = time.perf_counter()
    for i in range(0, len(poison_idx), 50):
        b = poison_idx[i : i + 50]
        lora_u.approx_unlearn_gradient_ascent(uint8_to_clip_tensor(imgs_u8[b]), y_poison[i : i + 50], lr_scale=0.25)
    if device == "cuda":
        torch.cuda.synchronize()
    lora_ga_ms = (time.perf_counter() - t0) * 1000.0
    lora_after_ga = eval_visual_model_on_u8(lora_u, imgs_u8[s_test_cl], y[s_test_cl])
    del lora_u

    results["phase4_unlearning"] = {
        "best_lora_lr": best_lora_lr,
        "rma": {
            "before_poison": eval_batch_metrics(p_ref, y[s_test_cl]),
            "during_poison": eval_batch_metrics(p_poisoned, y[s_test_cl]),
            "after_evict": eval_batch_metrics(p_evicted_t, y[s_test_cl]),
            "n_evicted": int(n_evicted),
            "evict_ms": evict_ms,
            "max_abs_diff_explicit_t": float(np.max(np.abs(p_evicted_t - p_ref))),
            "max_abs_diff_none_t": float(np.max(np.abs(p_evicted_not - p_ref_not))),
        },
        "online_lora": {
            "before_poison": lora_before,
            "during_poison": lora_poisoned,
            "after_approx_grad_ascent": lora_after_ga,
            "approx_ga_ms": lora_ga_ms,
        },
    }
    u_r = results["phase4_unlearning"]["rma"]
    u_l = results["phase4_unlearning"]["online_lora"]
    log(
        f"  U-RMA:      Before={u_r['before_poison']['acc']*100:.2f}% -> "
        f"Poisoned={u_r['during_poison']['acc']*100:.2f}% -> "
        f"Evicted({evict_ms:.2f}ms)={u_r['after_evict']['acc']*100:.2f}% | "
        f"max_diff(t)={u_r['max_abs_diff_explicit_t']:.2e}, max_diff(t=None)={u_r['max_abs_diff_none_t']:.2e}"
    )
    log(
        f"  OnlineLoRA: Before={u_l['before_poison']['acc']*100:.2f}% -> "
        f"Poisoned={u_l['during_poison']['acc']*100:.2f}% -> "
        f"ApproxGA({lora_ga_ms:.1f}ms)={u_l['after_approx_grad_ascent']['acc']*100:.2f}%"
    )

    out_path = ROOT / "results_officehome.json"
    out_path.write_text(json.dumps(results, indent=2))
    log(f"Saved Office-Home results -> {out_path}")
    return results


# ======================================================================================
# SUITE 2: CIFAR-100 CONTINUAL CORRUPTION + LOCALIZED CONCEPT SHIFT (100 classes)
# ======================================================================================
def prepare_cifar100_data(model, tokenizer, device: str) -> dict[str, Any]:
    """Prepare deterministic CIFAR-100 stream + corruptions + localized concept shift."""
    meta_cache = CACHE_DIR / "cifar100_killtest_v1_meta.npz"
    imgs_cache = CACHE_DIR / "cifar100_killtest_v1_imgs_u8.npy"
    if meta_cache.exists() and imgs_cache.exists():
        log(f"Loading cached CIFAR-100 Kill-Test bundle from {meta_cache}")
        d = np.load(meta_cache, allow_pickle=True)
        out = {k: d[k] for k in d.files}
        out["imgs_u8"] = np.load(imgs_cache, mmap_mode="r")
        return out

    log("Preparing CIFAR-100 Kill-Test dataset (pixel corruptions + localized concept shift)...")
    t0 = time.time()
    ds_tr = torchvision.datasets.CIFAR100(str(DATA_DIR), train=True, download=True)
    ds_te = torchvision.datasets.CIFAR100(str(DATA_DIR), train=False, download=True)
    class_names = list(ds_tr.classes)
    clean_names = [c.replace("_", " ") for c in class_names]
    templates = [
        "a photo of a {}.",
        "a blurry photo of a {}.",
        "a small photo of a {}.",
        "a close-up photo of a {}.",
        "a picture of a {}.",
        "a good photo of a {}.",
        "an image of a {}.",
    ]
    text_features, logit_scale = encode_text_ensemble(model, tokenizer, clean_names, templates, device)
    remap, shifted_mask = build_localized_remap(class_names)

    rng = np.random.default_rng(123)
    tr_perm = rng.permutation(len(ds_tr))
    te_perm = rng.permutation(len(ds_te))

    # Build segments:
    # P1_Clean_Stat: 1280 clean train images
    # P2a_Noise: 1920 gaussian_noise train images
    # P2b_Blur: 1920 defocus_blur train images
    # P2c_Tint: 1920 sensor_tint train images
    # P2d_LocShift: 3200 clean train images with 20/100 classes remapped (80/100 intact!)
    # Poison_Pool: 200 clean train images
    # Test_Clean: 2000 clean test images (balanced-ish random draw)
    # Test_Noise: 1000 gaussian_noise test images
    # Test_Tint: 1000 sensor_tint test images
    # Test_LocShift: 2000 clean test images with remapped labels (same images as Test_Clean, different y!)
    seg_specs = [
        ("p1_clean", ds_tr, tr_perm[0:1280], None, False),
        ("p2a_noise", ds_tr, tr_perm[1280:3200], "gaussian_noise", False),
        ("p2b_blur", ds_tr, tr_perm[3200:5120], "defocus_blur", False),
        ("p2c_tint", ds_tr, tr_perm[5120:7040], "sensor_tint", False),
        ("p2d_locshift", ds_tr, tr_perm[7040:10240], None, True),
        ("poison_pool", ds_tr, tr_perm[10240:10440], None, False),
        ("test_clean", ds_te, te_perm[0:2000], None, False),
        ("test_noise", ds_te, te_perm[2000:3000], "gaussian_noise", False),
        ("test_tint", ds_te, te_perm[3000:4000], "sensor_tint", False),
    ]
    n_total = sum(len(s[2]) for s in seg_specs)
    imgs_u8 = np.empty((n_total, 224, 224, 3), dtype=np.uint8)
    y_all = np.empty(n_total, dtype=np.int64)
    y_orig_all = np.empty(n_total, dtype=np.int64)
    offsets = {}

    pos = 0
    for name, ds_src, idxs, corr_name, use_remap in seg_specs:
        corr_fn = CORRUPTIONS[corr_name] if corr_name is not None else None
        start = pos
        for idx in idxs:
            img, lbl = ds_src[int(idx)]
            if corr_fn is not None:
                img = corr_fn(img, rng)
            imgs_u8[pos] = preprocess_pil_to_u8(img)
            y_orig_all[pos] = int(lbl)
            y_all[pos] = int(remap[lbl]) if use_remap else int(lbl)
            pos += 1
        offsets[f"slice_{name}"] = np.array([start, pos], dtype=np.int64)
        log(f"  Built segment {name:14s}: N={pos - start} ({time.time() - t0:.1f}s)")

    phi_all, m0_all, _ = encode_u8_images(model, imgs_u8, text_features, logit_scale, device)
    np.save(imgs_cache, imgs_u8)
    meta = {
        "phi": phi_all,
        "m0": m0_all,
        "y": y_all,
        "y_orig": y_orig_all,
        "remap": remap,
        "shifted_mask": shifted_mask,
        "text_features": text_features,
        "logit_scale": np.array([logit_scale], dtype=np.float32),
        "class_names": np.array(class_names, dtype=object),
        **offsets,
    }
    np.savez(meta_cache, **meta)
    log(f"Saved CIFAR-100 Kill-Test cache ({n_total} images) in {time.time() - t0:.1f}s")
    meta["imgs_u8"] = np.load(imgs_cache, mmap_mode="r")
    return meta


def run_cifar100_suite(model, tokenizer, device: str) -> dict[str, Any]:
    log("\n" + "=" * 80)
    log("BENCHMARK 2: CIFAR-100 CORRUPTIONS + LOCALIZED CONCEPT SHIFT (100 classes)")
    log("=" * 80)
    data = prepare_cifar100_data(model, tokenizer, device)
    phi, m0, y, y_orig, imgs_u8 = data["phi"], data["m0"], data["y"], data["y_orig"], data["imgs_u8"]
    remap = data["remap"]
    shifted_mask = data["shifted_mask"]
    text_features = data["text_features"]
    logit_scale = float(data["logit_scale"][0])
    n_classes = int(m0.shape[1])
    bs = 64

    def sl(name: str) -> slice:
        a, b = data[f"slice_{name}"]
        return slice(int(a), int(b))

    # Split into TWO sub-experiments so visual-corruption forgetting AND localized concept-shift surgical repair are cleanly disentangled!
    # Sub-Exp A: Visual Corruptions stream (P1_Clean -> P2a_Noise -> P2b_Blur -> P2c_Tint) + Clean Retention
    # Sub-Exp B: Localized Concept Shift (P1_Clean -> P2d_LocShift [20 swapped, 80 intact]) + Intact-80 vs Shifted-20 breakdown!
    corr_phases = [
        ("P1_Clean_Stat", sl("p1_clean")),
        ("P2a_GaussNoise", sl("p2a_noise")),
        ("P2b_DefocusBlur", sl("p2b_blur")),
        ("P2c_SensorTint", sl("p2c_tint")),
    ]
    s_test_clean = sl("test_clean")
    s_test_noise = sl("test_noise")
    s_test_tint = sl("test_tint")
    s_loc = sl("p2d_locshift")
    s_p1 = sl("p1_clean")

    # Masks on test_clean for localized shift evaluation
    y_te_clean = y[s_test_clean]
    y_te_remapped = remap[y_te_clean]
    te_is_shifted = shifted_mask[y_te_clean]
    te_is_intact = ~te_is_shifted

    clip_fwd_ms = eval_frozen_clip_latency(model, imgs_u8[s_test_clean], device, bs=bs)
    results: dict[str, Any] = {
        "benchmark": "CIFAR-100-C + Localized Concept Shift",
        "model": "CLIP ViT-B-32-quickgelu (openai)",
        "n_classes": n_classes,
        "batch_size": bs,
        "clip_fwd_ms_per_batch": clip_fwd_ms,
        "corruption_stream": {},
        "localized_concept_shift": {},
    }

    # =========================
    # SUB-EXP A: CORRUPTIONS
    # =========================
    log("\n--- Sub-Exp 2A: Pixel-Level Visual Corruption Stream (Clean -> Noise -> Blur -> Tint) ---")

    def record_corr_frozen():
        res = {"phases": {}, "retention": {}}
        for pn, sp in corr_phases:
            res["phases"][pn] = eval_batch_metrics(softmax_np(m0[sp]), y[sp])
        res["retention"]["clean_before"] = eval_batch_metrics(softmax_np(m0[s_test_clean]), y_te_clean)
        res["retention"]["clean_after"] = res["retention"]["clean_before"]
        res["retention"]["noise_after"] = eval_batch_metrics(softmax_np(m0[s_test_noise]), y[s_test_noise])
        res["retention"]["tint_after"] = eval_batch_metrics(softmax_np(m0[s_test_tint]), y[s_test_tint])
        res["total_ms_per_batch"] = clip_fwd_ms
        return res

    results["corruption_stream"]["Frozen_CLIP"] = record_corr_frozen()
    fc = results["corruption_stream"]["Frozen_CLIP"]
    log(
        f"[Frozen_CLIP] Clean={fc['phases']['P1_Clean_Stat']['acc']*100:.2f}% | "
        f"Noise={fc['phases']['P2a_GaussNoise']['acc']*100:.2f}% | "
        f"Blur={fc['phases']['P2b_DefocusBlur']['acc']*100:.2f}% | "
        f"Tint={fc['phases']['P2c_SensorTint']['acc']*100:.2f}% | "
        f"Clean_test={fc['retention']['clean_before']['acc']*100:.2f}%"
    )

    def run_feature_method_corr(name: str, obj, kind: str):
        res: dict[str, Any] = {"phases": {}, "retention": {}}
        t_tot, nb = 0.0, 0
        for pn, sp in corr_phases:
            p_all, y_all = [], []
            idx_arr = np.arange(sp.start, sp.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                t0 = time.perf_counter()
                if kind == "rma":
                    pr, diag = obj.predict_with_diagnostics(phi[b], m0[b])
                    obj.update(phi[b], m0[b], y[b], expert_preds=diag.get("expert_preds"))
                elif kind in ("tip", "knn"):
                    pr = obj.predict_proba(phi[b], m0[b])
                    obj.update(phi[b], y[b])
                elif kind == "lin":
                    pr = obj.predict_proba(phi[b])
                    obj.update(phi[b], y[b])
                t_tot += time.perf_counter() - t0
                nb += 1
                p_all.append(pr)
                y_all.append(y[b])
            res["phases"][pn] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pn == "P1_Clean_Stat":
                pr_te = obj.predict_proba(phi[s_test_clean]) if kind == "lin" else obj.predict_proba(phi[s_test_clean], m0[s_test_clean])
                res["retention"]["clean_before"] = eval_batch_metrics(pr_te, y_te_clean)
        if kind == "lin":
            res["retention"]["clean_after"] = eval_batch_metrics(obj.predict_proba(phi[s_test_clean]), y_te_clean)
            res["retention"]["noise_after"] = eval_batch_metrics(obj.predict_proba(phi[s_test_noise]), y[s_test_noise])
            res["retention"]["tint_after"] = eval_batch_metrics(obj.predict_proba(phi[s_test_tint]), y[s_test_tint])
        else:
            res["retention"]["clean_after"] = eval_batch_metrics(obj.predict_proba(phi[s_test_clean], m0[s_test_clean]), y_te_clean)
            res["retention"]["noise_after"] = eval_batch_metrics(obj.predict_proba(phi[s_test_noise], m0[s_test_noise]), y[s_test_noise])
            res["retention"]["tint_after"] = eval_batch_metrics(obj.predict_proba(phi[s_test_tint], m0[s_test_tint]), y[s_test_tint])
        if kind == "rma":
            res["final_weights"] = obj.report_weights()
        res["adapter_ms_per_batch"] = (t_tot / nb) * 1000.0
        res["total_ms_per_batch"] = clip_fwd_ms + res["adapter_ms_per_batch"]
        results["corruption_stream"][name] = res
        log(
            f"[{name:24s}] Clean={res['phases']['P1_Clean_Stat']['acc']*100:.2f}% | "
            f"Noise={res['phases']['P2a_GaussNoise']['acc']*100:.2f}% | "
            f"Blur={res['phases']['P2b_DefocusBlur']['acc']*100:.2f}% | "
            f"Tint={res['phases']['P2c_SensorTint']['acc']*100:.2f}% | "
            f"Clean_ret={res['retention']['clean_after']['acc']*100:.2f}% | "
            f"NLL_Tint={res['phases']['P2c_SensorTint']['nll']:.3f}"
        )

    run_feature_method_corr(
        "U_RMA_default",
        RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000),
        "rma",
    )
    run_feature_method_corr("TipAdapter_a0.5_b5.5", TipAdapterOnline(n_classes, alpha=0.5, beta=5.5, window_size=5000), "tip")
    run_feature_method_corr("TipAdapter_norm_a5_b15", TipAdapterOnline(n_classes, alpha=5.0, beta=15.0, window_size=5000, normalize_cache=True), "tip")
    run_feature_method_corr("kNN_LM_l0.5_k15", KNNLMOnline(n_classes, lam=0.5, kappa=15.0, k_neighbors=64, window_size=5000), "knn")
    for lr in [1e-3, 3e-3, 1e-2, 3e-2]:
        run_feature_method_corr(f"OnlineLin_lr{lr:.0e}", OnlineLinearHead(text_features, logit_scale, lr=lr, device=device), "lin")
    run_feature_method_corr("OnlineLin_lr1e-2_Rep", OnlineLinearHead(text_features, logit_scale, lr=1e-2, replay_size=1000, replay_batch=64, device=device), "lin")

    # Online LoRA (4 LRs + Replay) & TENT on Corruption Stream
    for name, cfg in [
        ("OnlineLoRA_r8_lr1e-4", dict(rank=8, lora_alpha=16, lr=1e-4, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-4", dict(rank=8, lora_alpha=16, lr=3e-4, replay_size=0)),
        ("OnlineLoRA_r8_lr1e-3", dict(rank=8, lora_alpha=16, lr=1e-3, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-3", dict(rank=8, lora_alpha=16, lr=3e-3, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-4_Rep", dict(rank=8, lora_alpha=16, lr=3e-4, replay_size=1000, replay_batch=32)),
    ]:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        lora = OnlineLoRACLIP(model.visual, text_features, logit_scale, device=device, **cfg)
        res = {"phases": {}, "retention": {}}
        t_tot, nb = 0.0, 0
        for pn, sp in corr_phases:
            p_all, y_all = [], []
            idx_arr = np.arange(sp.start, sp.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                x_b = uint8_to_clip_tensor(imgs_u8[b], device="cpu")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pr = lora.predict_proba(x_b)
                lora.update(x_b, y[b])
                if device == "cuda":
                    torch.cuda.synchronize()
                t_tot += time.perf_counter() - t0
                nb += 1
                p_all.append(pr)
                y_all.append(y[b])
            res["phases"][pn] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pn == "P1_Clean_Stat":
                res["retention"]["clean_before"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_clean], y_te_clean)
        res["retention"]["clean_after"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_clean], y_te_clean)
        res["retention"]["noise_after"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_noise], y[s_test_noise])
        res["retention"]["tint_after"] = eval_visual_model_on_u8(lora, imgs_u8[s_test_tint], y[s_test_tint])
        res["total_ms_per_batch"] = (t_tot / nb) * 1000.0
        results["corruption_stream"][name] = res
        log(
            f"[{name:24s}] Clean={res['phases']['P1_Clean_Stat']['acc']*100:.2f}% | "
            f"Noise={res['phases']['P2a_GaussNoise']['acc']*100:.2f}% | "
            f"Blur={res['phases']['P2b_DefocusBlur']['acc']*100:.2f}% | "
            f"Tint={res['phases']['P2c_SensorTint']['acc']*100:.2f}% | "
            f"Clean_ret={res['retention']['clean_after']['acc']*100:.2f}% | "
            f"NLL_Tint={res['phases']['P2c_SensorTint']['nll']:.3f}"
        )
        del lora

    for lr in [1e-4, 3e-4]:
        name = f"TENT_unsup_lr{lr:.0e}"
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        tent = TENTCLIP(model.visual, text_features, logit_scale, lr=lr, device=device)
        res = {"phases": {}, "retention": {}, "unsupervised": True}
        t_tot, nb = 0.0, 0
        for pn, sp in corr_phases:
            p_all, y_all = [], []
            idx_arr = np.arange(sp.start, sp.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                x_b = uint8_to_clip_tensor(imgs_u8[b], device="cpu")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pr = tent.predict_proba(x_b)
                tent.adapt_step(x_b)
                if device == "cuda":
                    torch.cuda.synchronize()
                t_tot += time.perf_counter() - t0
                nb += 1
                p_all.append(pr)
                y_all.append(y[b])
            res["phases"][pn] = eval_batch_metrics(np.concatenate(p_all), np.concatenate(y_all))
            if pn == "P1_Clean_Stat":
                res["retention"]["clean_before"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_clean], y_te_clean)
        res["retention"]["clean_after"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_clean], y_te_clean)
        res["retention"]["noise_after"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_noise], y[s_test_noise])
        res["retention"]["tint_after"] = eval_visual_model_on_u8(tent, imgs_u8[s_test_tint], y[s_test_tint])
        res["total_ms_per_batch"] = (t_tot / nb) * 1000.0
        results["corruption_stream"][name] = res
        log(
            f"[{name:24s}] Clean={res['phases']['P1_Clean_Stat']['acc']*100:.2f}% | "
            f"Noise={res['phases']['P2a_GaussNoise']['acc']*100:.2f}% | "
            f"Blur={res['phases']['P2b_DefocusBlur']['acc']*100:.2f}% | "
            f"Tint={res['phases']['P2c_SensorTint']['acc']*100:.2f}% | "
            f"Clean_ret={res['retention']['clean_after']['acc']*100:.2f}%"
        )
        del tent

    # =========================================================================
    # SUB-EXP B: LOCALIZED SEMANTIC CONCEPT SHIFT (20/100 swapped, 80/100 intact)
    # =========================================================================
    log("\n--- Sub-Exp 2B: Localized Concept Shift (20/100 classes swapped, 80/100 intact!) ---")
    loc_is_shifted = shifted_mask[y_orig[s_loc]]
    loc_is_intact = ~loc_is_shifted

    def eval_loc_breakdown(stream_probs: np.ndarray, test_probs: np.ndarray) -> dict[str, Any]:
        y_loc = y[s_loc]
        return {
            "stream_all": eval_batch_metrics(stream_probs, y_loc),
            "stream_shifted20": eval_batch_metrics(stream_probs[loc_is_shifted], y_loc[loc_is_shifted]),
            "stream_intact80": eval_batch_metrics(stream_probs[loc_is_intact], y_loc[loc_is_intact]),
            "test_all_new_taxonomy": eval_batch_metrics(test_probs, y_te_remapped),
            "test_shifted20_new": eval_batch_metrics(test_probs[te_is_shifted], y_te_remapped[te_is_shifted]),
            "test_intact80_clean": eval_batch_metrics(test_probs[te_is_intact], y_te_clean[te_is_intact]),
        }

    # Frozen CLIP
    p_fc_loc = softmax_np(m0[s_loc])
    p_fc_te = softmax_np(m0[s_test_clean])
    results["localized_concept_shift"]["Frozen_CLIP"] = eval_loc_breakdown(p_fc_loc, p_fc_te)
    r0 = results["localized_concept_shift"]["Frozen_CLIP"]
    log(
        f"[Frozen_CLIP]              StreamAll={r0['stream_all']['acc']*100:.2f}% | "
        f"Shifted20={r0['stream_shifted20']['acc']*100:.2f}% (Test={r0['test_shifted20_new']['acc']*100:.2f}%) | "
        f"Intact80={r0['stream_intact80']['acc']*100:.2f}% (Test={r0['test_intact80_clean']['acc']*100:.2f}%)"
    )

    def run_feature_loc(name: str, obj, kind: str):
        # Warm on P1 clean first (1280 samples), then stream P2d localized shift (3200 samples)
        for sp_cur, store in [(s_p1, False), (s_loc, True)]:
            p_all = []
            idx_arr = np.arange(sp_cur.start, sp_cur.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                if kind == "rma":
                    pr, diag = obj.predict_with_diagnostics(phi[b], m0[b])
                    obj.update(phi[b], m0[b], y[b], expert_preds=diag.get("expert_preds"))
                elif kind in ("tip", "knn"):
                    pr = obj.predict_proba(phi[b], m0[b])
                    obj.update(phi[b], y[b])
                elif kind == "lin":
                    pr = obj.predict_proba(phi[b])
                    obj.update(phi[b], y[b])
                if store:
                    p_all.append(pr)
        p_stream = np.concatenate(p_all)
        p_te = obj.predict_proba(phi[s_test_clean]) if kind == "lin" else obj.predict_proba(phi[s_test_clean], m0[s_test_clean])
        rb = eval_loc_breakdown(p_stream, p_te)
        if kind == "rma":
            rb["final_weights"] = obj.report_weights()
        results["localized_concept_shift"][name] = rb
        log(
            f"[{name:24s}] StreamAll={rb['stream_all']['acc']*100:.2f}% | "
            f"Shifted20={rb['stream_shifted20']['acc']*100:.2f}% (Test={rb['test_shifted20_new']['acc']*100:.2f}%) | "
            f"Intact80={rb['stream_intact80']['acc']*100:.2f}% (Test={rb['test_intact80_clean']['acc']*100:.2f}%)"
        )

    run_feature_loc("U_RMA_default", RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000), "rma")
    run_feature_loc("TipAdapter_a0.5_b5.5", TipAdapterOnline(n_classes, alpha=0.5, beta=5.5, window_size=5000), "tip")
    run_feature_loc("TipAdapter_norm_a10_b20", TipAdapterOnline(n_classes, alpha=10.0, beta=20.0, window_size=5000, normalize_cache=True), "tip")
    run_feature_loc("kNN_LM_l0.5_k15", KNNLMOnline(n_classes, lam=0.5, kappa=15.0, k_neighbors=64, window_size=5000), "knn")
    for lr in [3e-3, 1e-2, 3e-2]:
        run_feature_loc(f"OnlineLin_lr{lr:.0e}", OnlineLinearHead(text_features, logit_scale, lr=lr, device=device), "lin")
    run_feature_loc(
        "OnlineLin_lr1e-2_Rep",
        OnlineLinearHead(text_features, logit_scale, lr=1e-2, replay_size=1000, replay_batch=64, device=device),
        "lin",
    )

    # Online LoRA on Localized Concept Shift (4 LRs + Replay variants for full Pareto curve!)
    for name, cfg in [
        ("OnlineLoRA_r8_lr1e-4", dict(rank=8, lora_alpha=16, lr=1e-4, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-4", dict(rank=8, lora_alpha=16, lr=3e-4, replay_size=0)),
        ("OnlineLoRA_r8_lr1e-3", dict(rank=8, lora_alpha=16, lr=1e-3, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-3", dict(rank=8, lora_alpha=16, lr=3e-3, replay_size=0)),
        ("OnlineLoRA_r8_lr3e-4_Rep", dict(rank=8, lora_alpha=16, lr=3e-4, replay_size=1000, replay_batch=32)),
        ("OnlineLoRA_r8_lr1e-3_Rep", dict(rank=8, lora_alpha=16, lr=1e-3, replay_size=1000, replay_batch=32)),
    ]:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        lora = OnlineLoRACLIP(model.visual, text_features, logit_scale, device=device, **cfg)
        for sp_cur, store in [(s_p1, False), (s_loc, True)]:
            p_all = []
            idx_arr = np.arange(sp_cur.start, sp_cur.stop)
            for i in range(0, len(idx_arr), bs):
                b = idx_arr[i : i + bs]
                x_b = uint8_to_clip_tensor(imgs_u8[b], device="cpu")
                pr = lora.predict_proba(x_b)
                lora.update(x_b, y[b])
                if store:
                    p_all.append(pr)
        p_stream = np.concatenate(p_all)
        probs_te = []
        for i in range(0, s_test_clean.stop - s_test_clean.start, 128):
            probs_te.append(lora.predict_proba(uint8_to_clip_tensor(imgs_u8[s_test_clean.start + i : min(s_test_clean.start + i + 128, s_test_clean.stop)])))
        p_te = np.concatenate(probs_te, axis=0)
        rb = eval_loc_breakdown(p_stream, p_te)
        results["localized_concept_shift"][name] = rb
        log(
            f"[{name:24s}] StreamAll={rb['stream_all']['acc']*100:.2f}% | "
            f"Shifted20={rb['stream_shifted20']['acc']*100:.2f}% (Test={rb['test_shifted20_new']['acc']*100:.2f}%) | "
            f"Intact80={rb['stream_intact80']['acc']*100:.2f}% (Test={rb['test_intact80_clean']['acc']*100:.2f}%)"
        )
        del lora

    out_path = ROOT / "results_cifar100.json"
    out_path.write_text(json.dumps(results, indent=2))
    log(f"Saved CIFAR-100 results -> {out_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["officehome", "cifar100", "all"], default="all")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    model = model.to(device).eval()

    if args.suite in ("officehome", "all"):
        run_officehome_suite(model, tokenizer, device)
    if args.suite in ("cifar100", "all"):
        run_cifar100_suite(model, tokenizer, device)


if __name__ == "__main__":
    main()
