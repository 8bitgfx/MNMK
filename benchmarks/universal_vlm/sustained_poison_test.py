"""Phase 4 Unlearning Stress Test: Short-Burst (200) vs Sustained (1000) Label Poisoning on Office-Home.

Directly compares U-RMA exact `evict(poison_ids)` against Online LoRA (lr=3e-4, sweet spot)
under both short-burst (4 batches = 200 samples) and sustained (20 batches = 1000 samples) poisoning.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import torch

from residual_memory_adapter import RepresentationAdapter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baselines import OnlineLoRACLIP, acc_from_probs, nll_from_probs  # noqa: E402
from run_vlm_killtest import eval_visual_model_on_u8, uint8_to_clip_tensor  # noqa: E402


def eval_m(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {"acc": acc_from_probs(probs, y), "nll": nll_from_probs(probs, y)}


def run_attack(
    n_poison: int,
    model_vis,
    text_features: np.ndarray,
    logit_scale: float,
    phi: np.ndarray,
    m0: np.ndarray,
    y: np.ndarray,
    imgs_u8: np.ndarray,
    clean_idx: np.ndarray,
    poison_idx: np.ndarray,
    test_sl: slice,
    device: str,
) -> dict:
    n_classes = int(m0.shape[1])
    bs = 64
    p_idx = poison_idx[:n_poison]
    y_bad = (y[p_idx] + 1) % n_classes

    # 1. U-RMA
    ad_clean = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    ad_p = RepresentationAdapter(task="multiclass", n_classes=n_classes, metric="cosine", window_size=5000)
    t_cur = 0.0
    for i in range(0, len(clean_idx), bs):
        b = clean_idx[i : i + bs]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, d1 = ad_clean.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_clean.update(phi[b], m0[b], y[b], t=ts, expert_preds=d1.get("expert_preds"))
        _, d2 = ad_p.predict_with_diagnostics(phi[b], m0[b], t=ts)
        ad_p.update(phi[b], m0[b], y[b], t=ts, expert_preds=d2.get("expert_preds"))

    pids_all = []
    for i in range(0, len(p_idx), 50):
        b = p_idx[i : i + 50]
        ts = t_cur + np.arange(len(b), dtype=np.float64)
        t_cur += len(b)
        _, dp = ad_p.predict_with_diagnostics(phi[b], m0[b], t=ts)
        pids_all.append(ad_p.update(phi[b], m0[b], y_bad[i : i + 50], t=ts, expert_preds=dp.get("expert_preds")))
    pids = np.concatenate(pids_all)

    t_ev = t_cur + np.arange(test_sl.stop - test_sl.start, dtype=np.float64)
    p_ref = ad_clean.predict_proba(phi[test_sl], m0[test_sl], t=t_ev)
    p_bad = ad_p.predict_proba(phi[test_sl], m0[test_sl], t=t_ev)
    t0 = time.perf_counter()
    ad_p.evict(pids, replay_meta=True)
    evict_ms = (time.perf_counter() - t0) * 1000.0
    p_rec = ad_p.predict_proba(phi[test_sl], m0[test_sl], t=t_ev)

    # 2. Online LoRA (sweet-spot lr=3e-4)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    lora = OnlineLoRACLIP(model_vis, text_features, logit_scale, rank=8, lora_alpha=16, lr=3e-4, device=device)
    for i in range(0, len(clean_idx), bs):
        b = clean_idx[i : i + bs]
        lora.update(uint8_to_clip_tensor(imgs_u8[b]), y[b])
    l_before = eval_visual_model_on_u8(lora, imgs_u8[test_sl], y[test_sl])
    for i in range(0, len(p_idx), 50):
        b = p_idx[i : i + 50]
        lora.update(uint8_to_clip_tensor(imgs_u8[b]), y_bad[i : i + 50])
    l_bad = eval_visual_model_on_u8(lora, imgs_u8[test_sl], y[test_sl])
    t0 = time.perf_counter()
    for i in range(0, len(p_idx), 50):
        b = p_idx[i : i + 50]
        lora.approx_unlearn_gradient_ascent(uint8_to_clip_tensor(imgs_u8[b]), y_bad[i : i + 50], lr_scale=0.25)
    if device == "cuda":
        torch.cuda.synchronize()
    ga_ms = (time.perf_counter() - t0) * 1000.0
    l_ga = eval_visual_model_on_u8(lora, imgs_u8[test_sl], y[test_sl])
    del lora

    return {
        "n_poison": n_poison,
        "rma": {
            "before": eval_m(p_ref, y[test_sl]),
            "poisoned": eval_m(p_bad, y[test_sl]),
            "after_evict": eval_m(p_rec, y[test_sl]),
            "evict_ms": evict_ms,
            "max_abs_diff": float(np.max(np.abs(p_rec - p_ref))),
        },
        "online_lora_lr3e-4": {
            "before": l_before,
            "poisoned": l_bad,
            "after_approx_ga": l_ga,
            "ga_ms": ga_ms,
        },
    }


def main():
    from datasets import load_dataset
    from run_vlm_killtest import preprocess_pil_to_u8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    base_visual_cpu = model.visual.cpu().eval()
    del model

    d = np.load(ROOT / "cache" / "officehome_killtest_v1_meta.npz", allow_pickle=True)
    phi, m0, y = d["phi"], d["m0"], d["y"]
    text_features = d["text_features"]
    logit_scale = float(d["logit_scale"][0])

    # Reconstruct the exact deterministic Clipart shuffle used in prepare_officehome_data (seed=42)
    ds = load_dataset("flwrlabs/office-home", split="train")
    domains_all = np.array(ds["domain"], dtype=object)
    rng = np.random.default_rng(42)
    dom_idx = {}
    for dname in ["Real World", "Clipart", "Art", "Product"]:
        idx = np.flatnonzero(domains_all == dname)
        rng.shuffle(idx)
        dom_idx[dname] = idx

    def sl(name: str) -> slice:
        a, b = d[f"slice_{name}"]
        return slice(int(a), int(b))

    cl_sl = sl("p2a_cl_stream")
    test_cl = sl("test_cl")

    # Build small in-RAM uint8 array ONLY for the 3024 Clipart images needed (clean 1024 + poison 1000 + test 1000)
    hf_clean = dom_idx["Clipart"][:1024]
    hf_poison = dom_idx["Clipart"][1024:2024]
    hf_test = dom_idx["Clipart"][-1000:]
    hf_sel = np.concatenate([hf_clean, hf_poison, hf_test])
    imgs_small = np.stack([preprocess_pil_to_u8(ds[int(i)]["image"]) for i in hf_sel], axis=0)

    # Slice matching phi/m0/y arrays cleanly
    clean_idx_m = np.arange(cl_sl.start, cl_sl.start + 1024)
    poison_idx_m = np.arange(cl_sl.start + 1024, cl_sl.start + 2024)
    test_idx_m = np.arange(test_cl.start, test_cl.stop)

    # Compact aligned arrays of size 3024 so clean=0:1024, poison=1024:2024, test=2024:3024
    sel_m = np.concatenate([clean_idx_m, poison_idx_m, test_idx_m])
    phi_s, m0_s, y_s = phi[sel_m], m0[sel_m], y[sel_m]
    clean_idx = np.arange(0, 1024)
    poison_pool = np.arange(1024, 2024)
    test_sl_s = slice(2024, 3024)

    out = {}
    for n_p in [200, 1000]:
        r = run_attack(n_p, base_visual_cpu, text_features, logit_scale, phi_s, m0_s, y_s, imgs_small, clean_idx, poison_pool, test_sl_s, device)
        out[f"poison_{n_p}"] = r
        print(
            f"[N_poison={n_p:4d}] U-RMA: {r['rma']['before']['acc']*100:.2f}% -> {r['rma']['poisoned']['acc']*100:.2f}% -> "
            f"Evict({r['rma']['evict_ms']:.1f}ms)={r['rma']['after_evict']['acc']*100:.2f}% (diff={r['rma']['max_abs_diff']:.2e}) | "
            f"LoRA: {r['online_lora_lr3e-4']['before']['acc']*100:.2f}% -> {r['online_lora_lr3e-4']['poisoned']['acc']*100:.2f}% -> "
            f"GA={r['online_lora_lr3e-4']['after_approx_ga']['acc']*100:.2f}%",
            flush=True,
        )

    (ROOT / "sustained_poison_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved -> {ROOT / 'sustained_poison_results.json'}", flush=True)


if __name__ == "__main__":
    main()
