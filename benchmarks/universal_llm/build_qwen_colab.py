"""Build self-contained Colab GPU script (run_qwen_colab.py) embedding exact local
src/residual_memory_adapter so Qwen/Qwen2.5-1.5B-Instruct runs on Colab GPU with
ZERO local C: disk usage and 100% identical RepresentationAdapter code.
"""
from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "src" / "residual_memory_adapter"
OUT_SCRIPT = Path(__file__).resolve().parent / "run_qwen_colab.py"


def build() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for py_file in sorted(PKG_DIR.glob("*.py")):
            zf.write(py_file, arcname=f"residual_memory_adapter/{py_file.name}")
    b64_pkg = base64.b64encode(buf.getvalue()).decode("ascii")

    script = f'''"""Self-contained Colab GPU benchmark for Modern Decoder LLM (Qwen/Qwen2.5-1.5B-Instruct).
Runs strictly prequential FinTwit adaptation (n=2,400) + formal-news auditor_sentiment
retention (n=969) + Decision-Axis Collapse geometry invariants (last_token vs mean_pool)
+ full 4-LR Online LoRA (r=8 on q_proj, v_proj), Online Head-Only AdamW, kNN-LM,
Global-Recal-Only, Frozen Zero-Shot Base, and Universal RMA (RepresentationAdapter).
"""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# 1. Unpack exact repo residual_memory_adapter package into /tmp/urma_pkg
_PKG_B64 = "{b64_pkg}"
_PKG_ROOT = Path("/tmp/urma_pkg")
_PKG_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(_PKG_B64)), "r") as zf:
    zf.extractall(_PKG_ROOT)
sys.path.insert(0, str(_PKG_ROOT))

# Ensure peft & datasets are installed (Colab already has torch/transformers/sklearn)
for pkg in ["peft", "datasets", "accelerate"]:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, log_loss
from transformers import AutoModelForCausalLM, AutoTokenizer

from residual_memory_adapter import RepresentationAdapter, UniversalExpertSpec

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
QWEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_PROMPT = (
    "Classify the financial sentiment of the following text as Positive, Negative, or Neutral. "
    "Answer with one word.\\nText: {{text}}\\nSentiment:"
)


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def mc_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    pred = np.argmax(p, axis=1)
    return {{
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, pred)), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro")), 4),
        "nll": round(float(log_loss(y_true, p, labels=[0, 1, 2])), 4),
    }}


def compute_geometry_invariants(phi: np.ndarray, m0: np.ndarray) -> dict[str, float]:
    X = np.asarray(phi, dtype=np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Xc = X - X.mean(axis=0, keepdims=True)
    Xs = Xc[:2000]
    s = np.linalg.svd(Xs, compute_uv=False)
    eig = s ** 2
    p = eig / max(float(eig.sum()), 1e-12)
    p_pos = p[p > 1e-12]
    eff_ent = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    eff_pr = float(1.0 / max(float(np.sum(p ** 2)), 1e-12))

    # Pairwise cosine stats on 500 rows
    S = X[:500] @ X[:500].T
    S_off = S - np.eye(500) * 2.0
    cos_mean = float((S.sum() - 500.0) / (S.size - 500.0))
    cos_p50_nn = float(np.median(np.max(S_off, axis=1)))

    M = np.asarray(m0, dtype=np.float64)
    Ms = M[: len(Xs)]
    Ms = Ms - Ms.mean(axis=0, keepdims=True)
    B = np.linalg.solve(Ms.T @ Ms + 1e-6 * np.eye(Ms.shape[1]), Ms.T @ Xs)
    r2 = float(np.sum((Ms @ B) ** 2)) / max(float(np.sum(Xs ** 2)), 1e-12)
    return {{
        "dim": int(X.shape[1]),
        "eff_rank_pr": round(eff_pr, 2),
        "eff_rank_entropy": round(eff_ent, 2),
        "r2_phi_given_m0": round(r2, 4),
        "cos_mean": round(cos_mean, 4),
        "cos_p50_nn": round(cos_p50_nn, 4),
    }}


class KNNLMRunner:
    def __init__(self, n_classes: int = 3, window_size: int = 4000, k: int = 64, alpha: float = 0.35, tau: float = 0.10):
        self.n_classes, self.window_size, self.k, self.alpha, self.tau = n_classes, window_size, k, alpha, tau
        self._phi, self._y, self._count = None, None, 0

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), np.float32(1e-8))

    def predict(self, phi: np.ndarray, m0: np.ndarray) -> np.ndarray:
        p0 = softmax_np(m0)
        if self._phi is None or self._count < 16:
            return p0
        q = self._norm(phi)
        ref, y_ref = self._phi[: self._count], self._y[: self._count]
        kk = min(self.k, self._count)
        S = q @ ref.T
        idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk] if kk < self._count else np.broadcast_to(np.arange(self._count)[None, :], (q.shape[0], self._count))
        sim = S[np.arange(q.shape[0])[:, None], idx].astype(np.float64)
        lk = sim / max(self.tau, 1e-4)
        lk -= np.max(lk, axis=1, keepdims=True)
        w = np.exp(np.clip(lk, -40.0, 0.0))
        Wy = np.zeros((q.shape[0], self.n_classes), dtype=np.float64)
        np.add.at(Wy, (np.broadcast_to(np.arange(q.shape[0])[:, None], idx.shape), y_ref[idx]), w)
        p_knn = (Wy + 1e-3 / self.n_classes) / (np.sum(w, axis=1, keepdims=True) + 1e-3)
        p = np.clip((1.0 - self.alpha) * p0 + self.alpha * p_knn, 1e-12, 1.0)
        return p / np.sum(p, axis=1, keepdims=True)

    def update(self, phi: np.ndarray, y: np.ndarray) -> None:
        qn = self._norm(phi)
        m = len(y)
        if self._phi is None:
            self._phi = np.empty((self.window_size, qn.shape[1]), dtype=np.float32)
            self._y = np.empty(self.window_size, dtype=np.int64)
        if self._count + m > self.window_size:
            keep = self.window_size - m
            self._phi[:keep] = self._phi[self._count - keep : self._count]
            self._y[:keep] = self._y[self._count - keep : self._count]
            self._count = keep
        c = self._count
        self._phi[c : c + m] = qn
        self._y[c : c + m] = y
        self._count = c + m


def format_prompts(texts: list[str]) -> list[str]:
    return [QWEN_PROMPT.format(text=t.strip().replace("\\n", " ")) for t in texts]


def main() -> None:
    t_all = time.perf_counter()
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Running on {{torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'}} dtype={{amp_dtype}}", flush=True)

    n_stream = 1600
    bs = 16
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

    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tok_ids = [
        tokenizer.encode(" Positive", add_special_tokens=False)[0],
        tokenizer.encode(" Negative", add_special_tokens=False)[0],
        tokenizer.encode(" Neutral", add_special_tokens=False)[0],
    ]

    model = AutoModelForCausalLM.from_pretrained(QWEN_MODEL, torch_dtype=amp_dtype).to(DEVICE)
    model.eval()
    lm_head_w = model.lm_head.weight[tok_ids].detach().float().cpu().numpy().copy()

    @torch.no_grad()
    def extract(texts: list[str]):
        prompts = format_prompts(texts)
        pl, pm, lg = [], [], []
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        w_verb = model.lm_head.weight[tok_ids]
        for s in range(0, len(prompts), bs):
            enc = tokenizer(prompts[s : s + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(DEVICE)
            h = model.model(**enc).last_hidden_state
            h_last = h[:, -1, :]
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            h_mean = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            m0_b = F.linear(h_last, w_verb)
            pl.append(h_last.float().cpu().numpy())
            pm.append(h_mean.float().cpu().numpy())
            lg.append(m0_b.float().cpu().numpy())
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
            peak_mb = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
        else:
            peak_mb = 0.0
        dt = time.perf_counter() - t0
        return {{
            "phi_last": np.concatenate(pl).astype(np.float32),
            "phi_mean": np.concatenate(pm).astype(np.float32),
            "m0": np.concatenate(lg).astype(np.float64),
            "ms_per_batch": dt * 1000.0 / ((len(texts) + bs - 1) // bs),
            "peak_vram_mb": round(peak_mb, 1),
        }}

    f_tw = extract(tw_texts)
    f_aud = extract(aud_texts)
    del model
    torch.cuda.empty_cache()

    fwd_ms = f_tw["ms_per_batch"]
    geom_last = compute_geometry_invariants(f_tw["phi_last"], f_tw["m0"])
    geom_mean = compute_geometry_invariants(f_tw["phi_mean"], f_tw["m0"])
    print(f"Extracted Qwen2.5-1.5B: fwd={{fwd_ms:.1f}} ms/b, VRAM={{f_tw['peak_vram_mb']}} MB", flush=True)
    print(f"Geometry last_token={{geom_last}} | mean_pool={{geom_mean}}", flush=True)

    res = {{
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "model": QWEN_MODEL,
        "n_stream": n_stream,
        "n_retention_auditor": len(aud_y),
        "batch_size": bs,
        "frozen_backbone_fwd_ms_per_batch": round(fwd_ms, 3),
        "frozen_backbone_peak_vram_mb": f_tw["peak_vram_mb"],
        "geometry_invariants": {{"last_token": geom_last, "mean_pool": geom_mean}},
        "methods": {{}},
    }}
    nb = (n_stream + bs - 1) // bs

    # 1. Frozen Base
    res["methods"]["frozen_base"] = {{
        "stream": mc_metrics(tw_y, softmax_np(f_tw["m0"])),
        "stream_second_half": mc_metrics(tw_y[n_stream//2:], softmax_np(f_tw["m0"][n_stream//2:])),
        "auditor_retention": mc_metrics(aud_y, softmax_np(f_aud["m0"])),
        "predict_ms_per_batch": round(fwd_ms, 3),
        "update_ms_per_batch": 0.0,
        "total_ms_per_batch": round(fwd_ms, 3),
        "peak_vram_mb": f_tw["peak_vram_mb"],
    }}

    # 2. Global-Recal-Only
    g_experts = (
        UniversalExpertSpec("frozen_base", "frozen", global_hl=0.0),
        UniversalExpertSpec("global_fast", "global", global_hl=200.0),
        UniversalExpertSpec("global_med", "global", global_hl=800.0),
    )
    g_ad = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000, experts=g_experts)
    pg = np.zeros_like(f_tw["m0"])
    tp = tu = 0.0
    for s in range(0, n_stream, bs):
        e = min(s + bs, n_stream)
        t0 = time.perf_counter()
        p, d = g_ad.predict_with_diagnostics(f_tw["phi_last"][s:e], f_tw["m0"][s:e])
        tp += time.perf_counter() - t0
        pg[s:e] = p
        t1 = time.perf_counter()
        g_ad.update(f_tw["phi_last"][s:e], f_tw["m0"][s:e], tw_y[s:e], expert_preds=d.get("expert_preds"))
        tu += time.perf_counter() - t1
    res["methods"]["global_recal_only"] = {{
        "stream": mc_metrics(tw_y, pg),
        "stream_second_half": mc_metrics(tw_y[n_stream//2:], pg[n_stream//2:]),
        "auditor_retention": mc_metrics(aud_y, g_ad.predict_proba(f_aud["phi_last"], f_aud["m0"])),
        "adapter_predict_ms_per_batch": round(tp * 1000.0 / nb, 3),
        "adapter_update_ms_per_batch": round(tu * 1000.0 / nb, 3),
        "total_ms_per_batch": round(fwd_ms + (tp + tu) * 1000.0 / nb, 3),
    }}
    print(f"  frozen_base: FinTwit={{res['methods']['frozen_base']['stream']}} | AudRet={{res['methods']['frozen_base']['auditor_retention']}}", flush=True)
    print(f"  global_recal_only: FinTwit={{res['methods']['global_recal_only']['stream']}} | AudRet={{res['methods']['global_recal_only']['auditor_retention']}}", flush=True)

    # 3. Universal RMA (last_token AND mean_pool)
    for tag, p_tr, p_te in [
        ("rma_last_token", f_tw["phi_last"], f_aud["phi_last"]),
        ("rma_mean_pool", f_tw["phi_mean"], f_aud["phi_mean"]),
    ]:
        rma = RepresentationAdapter(task="multiclass", n_classes=3, metric="cosine", window_size=4000)
        pr = np.zeros_like(f_tw["m0"])
        tp = tu = 0.0
        for s in range(0, n_stream, bs):
            e = min(s + bs, n_stream)
            t0 = time.perf_counter()
            p, d = rma.predict_with_diagnostics(p_tr[s:e], f_tw["m0"][s:e])
            tp += time.perf_counter() - t0
            pr[s:e] = p
            t1 = time.perf_counter()
            rma.update(p_tr[s:e], f_tw["m0"][s:e], tw_y[s:e], expert_preds=d.get("expert_preds"))
            tu += time.perf_counter() - t1
        res["methods"][tag] = {{
            "stream": mc_metrics(tw_y, pr),
            "stream_second_half": mc_metrics(tw_y[n_stream//2:], pr[n_stream//2:]),
            "auditor_retention": mc_metrics(aud_y, rma.predict_proba(p_te, f_aud["m0"])),
            "adapter_predict_ms_per_batch": round(tp * 1000.0 / nb, 3),
            "adapter_update_ms_per_batch": round(tu * 1000.0 / nb, 3),
            "total_ms_per_batch": round(fwd_ms + (tp + tu) * 1000.0 / nb, 3),
            "peak_vram_mb": f_tw["peak_vram_mb"],
            "final_weights": rma.report_weights(),
        }}
        print(f"  {{tag}}: FinTwit={{res['methods'][tag]['stream']}} | AudRet={{res['methods'][tag]['auditor_retention']}}", flush=True)

    # 4. kNN-LM Sweep (test on both last_token and mean_pool, pick best!)
    best_k = None
    for ptag, p_tr, p_te in [("last", f_tw["phi_last"], f_aud["phi_last"]), ("mean", f_tw["phi_mean"], f_aud["phi_mean"])]:
        for alpha in [0.15, 0.30, 0.50, 0.70]:
            for tau in [0.05, 0.10, 0.20]:
                kr = KNNLMRunner(n_classes=3, window_size=4000, k=64, alpha=alpha, tau=tau)
                pk = np.zeros_like(f_tw["m0"])
                t0 = time.perf_counter()
                for s in range(0, n_stream, bs):
                    e = min(s + bs, n_stream)
                    pk[s:e] = kr.predict(p_tr[s:e], f_tw["m0"][s:e])
                    kr.update(p_tr[s:e], tw_y[s:e])
                msk = (time.perf_counter() - t0) * 1000.0 / nb
                st = mc_metrics(tw_y, pk)
                if best_k is None or st["nll"] < best_k["stream"]["nll"]:
                    best_k = {{
                        "config": f"{{ptag}}_a={{alpha}}_t={{tau}}",
                        "stream": st,
                        "stream_second_half": mc_metrics(tw_y[n_stream//2:], pk[n_stream//2:]),
                        "auditor_retention": mc_metrics(aud_y, kr.predict(p_te, f_aud["m0"])),
                        "total_ms_per_batch": round(fwd_ms + msk, 3),
                    }}
    res["methods"]["knn_lm_best"] = best_k

    # 5. Online Head-Only AdamW (initialized at exact Qwen verbalizer lm_head slice)
    best_h = None
    for lr in [1e-4, 5e-4, 2e-3, 1e-2]:
        head = nn.Linear(f_tw["phi_last"].shape[1], 3, bias=True).to(DEVICE)
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(lm_head_w).to(DEVICE))
            head.bias.zero_()
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        ph = np.zeros_like(f_tw["m0"])
        t0 = time.perf_counter()
        for s in range(0, n_stream, bs):
            e = min(s + bs, n_stream)
            xb = torch.from_numpy(f_tw["phi_last"][s:e]).to(DEVICE)
            yb = torch.from_numpy(tw_y[s:e]).long().to(DEVICE)
            with torch.no_grad():
                ph[s:e] = softmax_np(head(xb).cpu().numpy())
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        msh = (time.perf_counter() - t0) * 1000.0 / nb
        with torch.no_grad():
            ph_aud = softmax_np(head(torch.from_numpy(f_aud["phi_last"]).to(DEVICE)).cpu().numpy())
        st = mc_metrics(tw_y, ph)
        if best_h is None or st["nll"] < best_h["stream"]["nll"]:
            best_h = {{
                "config": f"lr={{lr:g}}",
                "stream": st,
                "stream_second_half": mc_metrics(tw_y[n_stream//2:], ph[n_stream//2:]),
                "auditor_retention": mc_metrics(aud_y, ph_aud),
                "total_ms_per_batch": round(fwd_ms + msh, 3),
            }}
    res["methods"]["online_head_best"] = best_h
    print(f"  knn_lm_best ({{best_k['config']}}): FinTwit={{best_k['stream']}} | AudRet={{best_k['auditor_retention']}}", flush=True)
    print(f"  online_head_best ({{best_h['config']}}): FinTwit={{best_h['stream']}} | AudRet={{best_h['auditor_retention']}}", flush=True)

    # 6. Online LoRA on Qwen2.5-1.5B-Instruct (4 LRs centered on sweet spot: 5e-5, 2e-4, 5e-4, 1e-3)
    lora_sweep = {{}}
    best_l_key, best_l_nll = None, 1e9
    prompts_tw = format_prompts(tw_texts)
    prompts_aud = format_prompts(aud_texts)
    scaler_enabled = (DEVICE.type == "cuda" and amp_dtype == torch.float16)

    for lr in [5e-5, 2e-4, 5e-4, 1e-3]:
        torch.manual_seed(42)
        base = AutoModelForCausalLM.from_pretrained(QWEN_MODEL, dtype=amp_dtype)
        if hasattr(base, "_use_kernels"):
            base._use_kernels = False
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none")
        lmodel = get_peft_model(base, lcfg).to(DEVICE)
        # Ensure LoRA trainable params are float32 for stable GradScaler in fp16!
        for p in lmodel.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        w_verb = lmodel.base_model.model.lm_head.weight[tok_ids].detach().float()
        opt = torch.optim.AdamW([p for p in lmodel.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

        pl = np.zeros((n_stream, 3), dtype=np.float64)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
            torch.cuda.synchronize()
        tp = tu = 0.0
        for s in range(0, n_stream, bs):
            e = min(s + bs, n_stream)
            enc = tokenizer(prompts_tw[s:e], padding=True, truncation=True, max_length=160, return_tensors="pt").to(DEVICE)
            # Predict
            lmodel.eval()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                h_last = lmodel.base_model.model.model(**enc).last_hidden_state[:, -1, :].float()
                pl[s:e] = softmax_np(F.linear(h_last, w_verb).cpu().numpy())
            torch.cuda.synchronize()
            tp += time.perf_counter() - t0
            # Update
            lmodel.train()
            t1 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                h_last = lmodel.base_model.model.model(**enc).last_hidden_state[:, -1, :].float()
                logits = F.linear(h_last, w_verb)
                loss = F.cross_entropy(logits, torch.tensor(tw_y[s:e], dtype=torch.long, device=DEVICE))
            if scaler_enabled:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lmodel.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lmodel.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            tu += time.perf_counter() - t1

        peak_mb = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
        lmodel.eval()
        pl_aud_list = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            for s in range(0, len(prompts_aud), bs):
                enc = tokenizer(prompts_aud[s : s + bs], padding=True, truncation=True, max_length=160, return_tensors="pt").to(DEVICE)
                h_last = lmodel.base_model.model.model(**enc).last_hidden_state[:, -1, :].float()
                pl_aud_list.append(softmax_np(F.linear(h_last, w_verb).cpu().numpy()))
        pl_aud = np.concatenate(pl_aud_list)
        torch.cuda.synchronize()
        del lmodel, base, opt
        torch.cuda.empty_cache()

        st = mc_metrics(tw_y, pl)
        k = f"lr={{lr:g}}"
        lora_sweep[k] = {{
            "stream": st,
            "stream_second_half": mc_metrics(tw_y[n_stream//2:], pl[n_stream//2:]),
            "auditor_retention": mc_metrics(aud_y, pl_aud),
            "predict_ms_per_batch": round(tp * 1000.0 / nb, 3),
            "update_ms_per_batch": round(tu * 1000.0 / nb, 3),
            "total_ms_per_batch": round((tp + tu) * 1000.0 / nb, 3),
            "peak_vram_mb": round(peak_mb, 1),
        }}
        print(f"  Qwen LoRA {{k}}: FinTwit={{st}} | AudRet={{lora_sweep[k]['auditor_retention']}} | upd={{lora_sweep[k]['update_ms_per_batch']}} tot={{lora_sweep[k]['total_ms_per_batch']}} ms/b VRAM={{peak_mb:.0f}} MB", flush=True)
        if st["nll"] < best_l_nll:
            best_l_nll = st["nll"]
            best_l_key = k

    res["methods"]["online_lora_best"] = {{"config": best_l_key, **lora_sweep[best_l_key]}}
    res["online_lora_sweep"] = lora_sweep
    res["total_wall_sec"] = round(time.perf_counter() - t_all, 2)

    print("===JSON_START===")
    print(json.dumps(res, indent=2))
    print("===JSON_END===")


if __name__ == "__main__":
    main()
'''
    OUT_SCRIPT.write_text(script, encoding="utf-8")
    print(f"Built self-contained Colab script ({len(script):,} bytes) -> {OUT_SCRIPT}")


if __name__ == "__main__":
    build()
