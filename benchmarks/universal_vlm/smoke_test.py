"""Fast end-to-end smoke test for Program 4 VLM Kill-Test (Office-Home + CLIP ViT-B-32)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from residual_memory_adapter import RepresentationAdapter

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def nll_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def acc_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(probs, axis=1) == y))


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / np.sum(e, axis=1, keepdims=True)


class HFImageDataset(Dataset):
    def __init__(self, hf_ds, transform):
        self.ds = hf_ds
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["image"].convert("RGB")
        return self.transform(img), int(item["label"]), item["domain"]


@torch.no_grad()
def build_or_load_officehome_cache(
    model_name: str = "ViT-B-32-quickgelu",
    pretrained: str = "openai",
    batch_size: int = 128,
) -> dict:
    cache_file = CACHE_DIR / f"officehome_{model_name}_{pretrained}.npz"
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=True)
        return {k: data[k] for k in data.files}

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device).eval()

    ds = load_dataset("flwrlabs/office-home", split="train")
    class_names = ds.features["label"].names
    clean_names = [c.replace("_", " ").lower() for c in class_names]

    # Standard CLIP prompt ensemble for strong zero-shot baseline (not a weak single-word prompt!)
    templates = [
        "a photo of a {}.",
        "a picture of a {}.",
        "an image of a {}.",
        "a rendering of a {}.",
        "a drawing of a {}.",
        "clipart of a {}.",
        "a painting of a {}.",
    ]
    text_embs = []
    for cname in clean_names:
        prompts = [tmpl.format(cname) for tmpl in templates]
        toks = tokenizer(prompts).to(device)
        emb = model.encode_text(toks)
        emb = F.normalize(emb.float(), dim=-1).mean(dim=0)
        emb = F.normalize(emb, dim=-1)
        text_embs.append(emb)
    text_features = torch.stack(text_embs, dim=0)  # (C, D)
    logit_scale = float(model.logit_scale.exp().item())

    loader = DataLoader(HFImageDataset(ds, preprocess), batch_size=batch_size, shuffle=False, num_workers=0)
    phis, m0s, ys, domains = [], [], [], []
    for imgs, labels, doms in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            feat = model.encode_image(imgs)
        feat = F.normalize(feat.float(), dim=-1)
        logits = logit_scale * (feat @ text_features.T)
        phis.append(feat.cpu().numpy().astype(np.float32))
        m0s.append(logits.cpu().numpy().astype(np.float32))
        ys.append(labels.numpy().astype(np.int64))
        domains.extend(doms)

    out = {
        "phi": np.concatenate(phis, axis=0),
        "m0": np.concatenate(m0s, axis=0),
        "y": np.concatenate(ys, axis=0),
        "domain": np.array(domains, dtype=object),
        "class_names": np.array(class_names, dtype=object),
        "text_features": text_features.cpu().numpy().astype(np.float32),
        "logit_scale": np.array([logit_scale], dtype=np.float32),
    }
    np.savez(cache_file, **out)
    print(f"Cached Office-Home ({len(ds)} images) in {time.time() - t0:.1f}s -> {cache_file}")
    return out


def tip_adapter_predict(
    phi_q: np.ndarray,
    m0_q: np.ndarray,
    K: np.ndarray | None,
    Y_oh: np.ndarray | None,
    alpha: float = 1.0,
    beta: float = 5.5,
) -> np.ndarray:
    if K is None or len(K) == 0:
        return softmax_np(m0_q)
    sim = phi_q @ K.T  # (B, M)
    aff = np.exp(-beta * (1.0 - sim))
    cache_logits = aff @ Y_oh
    # Standard Tip-Adapter: logits = m0 + alpha * cache_logits (normalized by mean or raw as in ECCV 2022)
    return softmax_np(m0_q + alpha * cache_logits)


def main():
    data = build_or_load_officehome_cache()
    phi, m0, y, domain = data["phi"], data["m0"], data["y"], data["domain"]
    n_classes = int(m0.shape[1])

    print("\n=== Frozen CLIP ViT-B-32 Zero-Shot Accuracy by Office-Home Domain ===")
    dom_indices = {}
    rng = np.random.default_rng(42)
    for d in ["Real World", "Clipart", "Art", "Product"]:
        idx = np.flatnonzero(domain == d)
        rng.shuffle(idx)
        dom_indices[d] = idx
        probs = softmax_np(m0[idx])
        print(f"  {d:12s} (N={len(idx):4d}): Acc={acc_from_probs(probs, y[idx])*100:.2f}%, NLL={nll_from_probs(probs, y[idx]):.4f}")

    # Split Real World into 3357 stream + 1000 held-out test; Clipart into 3365 stream + 1000 held-out test
    rw_stream, rw_test = dom_indices["Real World"][:-1000], dom_indices["Real World"][-1000:]
    cl_stream, cl_test = dom_indices["Clipart"][:-1000], dom_indices["Clipart"][-1000:]
    art_stream = dom_indices["Art"]
    prod_stream = dom_indices["Product"][:-1000]

    # Smoke test: Phase 1 (Real World stationary, 1024 samples) -> Phase 2 (Clipart 3365 -> Art 2427 -> Product 3439)
    # Strictly prequential batches of 64!
    bs = 64
    adapter = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)

    # Tip-Adapter cache
    tip_K, tip_Y = [], []

    def run_stream(indices, phase_name):
        p_clip, p_rma, p_tip, ys = [], [], [], []
        t_rma = 0.0
        for s in range(0, len(indices), bs):
            b = indices[s : s + bs]
            pb, mb, yb = phi[b], m0[b], y[b]
            p_clip.append(softmax_np(mb))

            t0 = time.perf_counter()
            pr, diag = adapter.predict_with_diagnostics(pb, mb)
            adapter.update(pb, mb, yb, expert_preds=diag.get("expert_preds"))
            t_rma += time.perf_counter() - t0
            p_rma.append(pr)

            K_mat = np.concatenate(tip_K, axis=0) if tip_K else None
            Y_mat = np.concatenate(tip_Y, axis=0) if tip_Y else None
            p_tip.append(tip_adapter_predict(pb, mb, K_mat, Y_mat, alpha=1.0, beta=5.5))
            oh = np.zeros((len(yb), n_classes), dtype=np.float32)
            oh[np.arange(len(yb)), yb] = 1.0
            tip_K.append(pb)
            tip_Y.append(oh)
            ys.append(yb)

        ys = np.concatenate(ys)
        p_clip = np.concatenate(p_clip)
        p_rma = np.concatenate(p_rma)
        p_tip = np.concatenate(p_tip)
        n_batches = (len(indices) + bs - 1) // bs
        res = {
            "phase": phase_name,
            "n": int(len(ys)),
            "clip_acc": acc_from_probs(p_clip, ys),
            "clip_nll": nll_from_probs(p_clip, ys),
            "rma_acc": acc_from_probs(p_rma, ys),
            "rma_nll": nll_from_probs(p_rma, ys),
            "tip_acc": acc_from_probs(p_tip, ys),
            "tip_nll": nll_from_probs(p_tip, ys),
            "rma_ms_per_batch": (t_rma / n_batches) * 1000.0,
            "rma_weights": adapter.report_weights(),
        }
        print(
            f"[{phase_name:18s}] CLIP={res['clip_acc']*100:.2f}% ({res['clip_nll']:.3f}) | "
            f"RMA={res['rma_acc']*100:.2f}% ({res['rma_nll']:.3f}) | "
            f"Tip={res['tip_acc']*100:.2f}% ({res['tip_nll']:.3f}) | "
            f"RMA {res['rma_ms_per_batch']:.1f}ms/b"
        )
        return res

    r_p1 = run_stream(rw_stream[:1024], "P1:RealWorld(stat)")
    rw_before = acc_from_probs(adapter.predict_proba(phi[rw_test], m0[rw_test]), y[rw_test])
    clip_rw = acc_from_probs(softmax_np(m0[rw_test]), y[rw_test])

    r_cl = run_stream(cl_stream, "P2a:Clipart")
    r_art = run_stream(art_stream, "P2b:Art")
    r_prod = run_stream(prod_stream, "P2c:Product")

    # Phase 3: Clean retention on held-out Real World
    rw_after_rma = acc_from_probs(adapter.predict_proba(phi[rw_test], m0[rw_test]), y[rw_test])
    K_mat, Y_mat = np.concatenate(tip_K, axis=0), np.concatenate(tip_Y, axis=0)
    rw_after_tip = acc_from_probs(tip_adapter_predict(phi[rw_test], m0[rw_test], K_mat, Y_mat), y[rw_test])
    print(
        f"\n[P3:Clean Retention on Real World test (N=1000)] "
        f"CLIP={clip_rw*100:.2f}% | RMA_before={rw_before*100:.2f}% -> RMA_after={rw_after_rma*100:.2f}% | "
        f"Tip_after={rw_after_tip*100:.2f}%"
    )

    # Phase 4: Poisoning + Exact Unlearning check (200 poisoned labels on Clipart test region)
    # Build two identical adapters on Clipart stream (first 1024 samples) to check bit-exactness
    ad_clean = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    ad_poison = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    t_cur = 0.0
    for s in range(0, 1024, bs):
        b = cl_stream[s : s + bs]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, d1 = ad_clean.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_clean.update(phi[b], m0[b], y[b], t=ts, expert_preds=d1.get("expert_preds"))
        _, d2 = ad_poison.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_poison.update(phi[b], m0[b], y[b], t=ts, expert_preds=d2.get("expert_preds"))

    t_eval = t_cur + np.arange(len(cl_test), dtype=np.float64)
    p_clean_ref = ad_clean.predict_proba(phi[cl_test], m0[cl_test], t=t_eval)
    acc_before_poison = acc_from_probs(p_clean_ref, y[cl_test])

    # Ingest 200 poisoned samples (shifted labels y -> (y + 1) % C on Clipart)
    p_idx = cl_stream[1024 : 1024 + 200]
    y_bad = (y[p_idx] + 1) % n_classes
    ts_p = t_cur + np.arange(len(p_idx), dtype=np.float64)
    poison_ids = ad_poison.update(phi[p_idx], m0[p_idx], y_bad, t=ts_p)
    p_during_poison = ad_poison.predict_proba(phi[cl_test], m0[cl_test], t=t_eval)
    acc_during_poison = acc_from_probs(p_during_poison, y[cl_test])

    t0 = time.perf_counter()
    n_evicted = ad_poison.evict(poison_ids, replay_meta=True)
    evict_ms = (time.perf_counter() - t0) * 1000.0
    p_after_evict = ad_poison.predict_proba(phi[cl_test], m0[cl_test], t=t_eval)
    acc_after_evict = acc_from_probs(p_after_evict, y[cl_test])
    max_abs_diff = float(np.max(np.abs(p_after_evict - p_clean_ref)))

    print(
        f"[P4:Poison & Exact Unlearning] Clean={acc_before_poison*100:.2f}% -> "
        f"Poisoned(200)={acc_during_poison*100:.2f}% -> Evicted({n_evicted} in {evict_ms:.2f}ms)={acc_after_evict*100:.2f}% | "
        f"max_abs_diff={max_abs_diff:.3e}"
    )

    summary = {
        "phases": [r_p1, r_cl, r_art, r_prod],
        "retention": {
            "clip_rw": clip_rw,
            "rma_before": rw_before,
            "rma_after": rw_after_rma,
            "tip_after": rw_after_tip,
        },
        "unlearning": {
            "acc_before_poison": acc_before_poison,
            "acc_during_poison": acc_during_poison,
            "acc_after_evict": acc_after_evict,
            "max_abs_diff": max_abs_diff,
            "evict_ms": evict_ms,
        },
    }
    (ROOT / "smoke_test_results.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved smoke test results to {ROOT / 'smoke_test_results.json'}")


if __name__ == "__main__":
    main()
