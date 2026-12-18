"""Measure exact parameter counts, FLOPs/MACs, GPU memory, and inference latency."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
import torch
import torch.nn as nn

from common.classifier import EEGClassifier
from common.classifier_mm import MMClassifier
from common.spectrogram import spec_to_classifier_input_torch
from common.v6_diffusion import XAttnTargetDiffusion, XAttnUNet2D
from scripts.train_eegnet import EEGNet


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def count_flops_forward(fn, *args, **kwargs) -> int:
    """Count FLOPs (2 * MACs) across Conv2d, ConvTranspose2d, Linear, and MultiheadAttention."""
    flops = [0]
    hooks = []

    def conv_hook(mod, inp, out):
        x = inp[0]
        B = x.shape[0]
        Cout, Hout, Wout = out.shape[1], out.shape[2], out.shape[3]
        kh, kw = mod.kernel_size
        Cin_g = mod.in_channels // mod.groups
        macs = B * Cout * Hout * Wout * Cin_g * kh * kw
        flops[0] += 2 * macs

    def linear_hook(mod, inp, out):
        x = inp[0]
        n_batch = int(np.prod(x.shape[:-1]))
        macs = n_batch * mod.in_features * mod.out_features
        flops[0] += 2 * macs

    def mha_hook(mod, inp, out):
        q, k, v = inp[0], inp[1], inp[2]
        B, Lq, D = q.shape
        Lk = k.shape[1]
        # Q,K,V projections + out_proj (4 * L * D^2) + attention matmuls (2 * B * H * Lq * Lk * d_k)
        proj_macs = B * (Lq + 2 * Lk + Lq) * D * D
        attn_macs = 2 * B * Lq * Lk * D
        flops[0] += 2 * (proj_macs + attn_macs)

    seen_roots = set()

    def attach(root: nn.Module):
        if id(root) in seen_roots:
            return
        seen_roots.add(id(root))
        for m in root.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                hooks.append(m.register_forward_hook(conv_hook))
            elif isinstance(m, nn.Linear):
                # Skip internal out_proj of MultiheadAttention (counted in mha_hook)
                hooks.append(m.register_forward_hook(linear_hook))
            elif isinstance(m, nn.MultiheadAttention):
                hooks.append(m.register_forward_hook(mha_hook))

    for obj in list(args) + list(kwargs.values()):
        if isinstance(obj, nn.Module):
            attach(obj)
        elif hasattr(obj, "ema_model") and isinstance(obj.ema_model, nn.Module):
            attach(obj.ema_model)

    with torch.no_grad():
        fn(*args, **kwargs)
    for h in hooks:
        h.remove()
    return int(flops[0])


@torch.no_grad()
def bench_latency_ms(fn, dev: torch.device, n_warmup: int = 8, n_rep: int = 25) -> tuple[float, float, float]:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    for _ in range(n_warmup):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    ts = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ts.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2) if dev.type == "cuda" else 0.0
    return float(np.median(ts)), float(np.percentile(ts, 90)), float(peak_mb)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"Benchmarking on device={dev} ({gpu_name})")

    eegnet = EEGNet(n_ch=3, n_samples=768).to(dev).eval()
    resnet_eeg = EEGClassifier(n_classes=2, pretrained=False).to(dev).eval()
    resnet_mm = MMClassifier(n_classes=2, pretrained=False, in_channels=3).to(dev).eval()
    unet = XAttnUNet2D(
        in_ch=1, base_ch=64, depth=4, time_dim=256, token_dim=256,
        past_in_ch=3, past_encoder_depth=3, past_self_attn_layers=2,
        n_mice=4, cond_mode="xattn_film", use_pos_emb=True,
    ).to(dev).eval()
    diff = XAttnTargetDiffusion(unet, num_timesteps=1000, device=dev, pred_mode="v")

    x_raw_1 = torch.randn(1, 3, 768, device=dev)
    x_raw_64 = torch.randn(64, 3, 768, device=dev)
    x_img_1 = torch.randn(1, 3, 224, 224, device=dev)
    x_img_64 = torch.randn(64, 3, 224, 224, device=dev)
    past_1 = torch.randn(1, 3, 31, 27, device=dev)
    past_64 = torch.randn(64, 3, 31, 27, device=dev)

    rows = []

    def add_row(name, params, flops_1, fn_1, fn_64):
        m1, p90_1, mem1 = bench_latency_ms(fn_1, dev)
        m64, _, mem64 = bench_latency_ms(fn_64, dev)
        rows.append({
            "model": name,
            "params": int(params),
            "params_M": round(params / 1e6, 3),
            "gflops_per_event": round(flops_1 / 1e9, 3),
            "latency_b1_median_ms": round(m1, 2),
            "latency_b1_p90_ms": round(p90_1, 2),
            "latency_b64_per_event_ms": round(m64 / 64.0, 3),
            "peak_vram_b1_mb": round(mem1, 1),
            "peak_vram_b64_mb": round(mem64, 1),
        })

    # 1) EEGNet-8,2 (1 seed & 5 seeds)
    fl_eegnet = count_flops_forward(lambda m: m(x_raw_1), eegnet)
    add_row("EEGNet-8,2 (1 seed)", count_params(eegnet), fl_eegnet,
            lambda: eegnet(x_raw_1), lambda: eegnet(x_raw_64))
    add_row("EEGNet-8,2 (5-seed ensemble)", 5 * count_params(eegnet), 5 * fl_eegnet,
            lambda: [eegnet(x_raw_1) for _ in range(5)], lambda: [eegnet(x_raw_64) for _ in range(5)])

    # 2) Direct ResNet18 MM (1 seed & 5 seeds)
    fl_res = count_flops_forward(lambda m: m(x_img_1), resnet_mm)
    add_row("Direct ResNet18 MM (1 seed)", count_params(resnet_mm), fl_res,
            lambda: resnet_mm(x_img_1), lambda: resnet_mm(x_img_64))
    add_row("Direct ResNet18 MM (5-seed ensemble)", 5 * count_params(resnet_mm), 5 * fl_res,
            lambda: [resnet_mm(x_img_1) for _ in range(5)], lambda: [resnet_mm(x_img_64) for _ in range(5)])

    # 3) Deterministic Target-Space Regression (1 pass + frozen target classifier, 1 seed & 5 seeds)
    def run_reg(p):
        B = p.shape[0]
        tok = unet.encode_past(p)
        x0 = unet(torch.zeros(B, 1, 31, 27, device=dev), torch.full((B,), 999, device=dev, dtype=torch.long),
                  past_spec=p, past_tokens=tok)
        return resnet_eeg(spec_to_classifier_input_torch(x0.squeeze(1)))

    fl_reg = count_flops_forward(lambda u, c: run_reg(past_1), unet, resnet_eeg)
    p_tot = count_params(unet) + count_params(resnet_eeg)
    add_row("Deterministic Target Regression (1 seed)", p_tot, fl_reg,
            lambda: run_reg(past_1), lambda: run_reg(past_64))
    add_row("Deterministic Target Regression (5-seed ensemble)", 5 * p_tot, 5 * fl_reg,
            lambda: [run_reg(past_1) for _ in range(5)], lambda: [run_reg(past_64) for _ in range(5)])

    # 4) Conditional Diffusion across (steps K, samples S, seeds M) — note S samples are batched in 1 GPU call!
    for K, S, M, cfg in [
        (10, 4, 1, 1.5),
        (10, 8, 1, 1.5),
        (25, 8, 1, 1.5),
        (25, 16, 1, 1.5),
        (25, 16, 5, 1.5),
        (50, 16, 5, 2.0),
    ]:
        def make_fns(K_=K, S_=S, M_=M, cfg_=cfg):
            def f1():
                p_rep = past_1.repeat(S_, 1, 1, 1)
                for _ in range(M_):
                    g = diff.sample_target_ddim(p_rep, (31, 27), steps=K_, guidance_scale=cfg_, progress=False, ddim_eta=0.2)
                    _ = resnet_eeg(spec_to_classifier_input_torch(g))

            def f64():
                # Chunk 64 * S_ into batches of <=256
                p_rep = past_64.repeat_interleave(S_, dim=0)
                for _ in range(M_):
                    for i in range(0, p_rep.shape[0], 256):
                        g = diff.sample_target_ddim(p_rep[i:i + 256], (31, 27), steps=K_, guidance_scale=cfg_,
                                                    progress=False, ddim_eta=0.2)
                        _ = resnet_eeg(spec_to_classifier_input_torch(g))
            return f1, f64

        fn1, fn64 = make_fns()
        fl_1sample = count_flops_forward(
            lambda d, c: c(spec_to_classifier_input_torch(
                d.sample_target_ddim(past_1, (31, 27), steps=K, guidance_scale=cfg, progress=False, ddim_eta=0.2)
            )),
            diff, resnet_eeg,
        )
        p_diff_tot = M * count_params(unet) + M * count_params(resnet_eeg)
        # Note: in paper/nested LOMO, target classifier can be shared or per-seed; report both clearly
        add_row(f"Target Diffusion (K={K}, S={S}, M={M}, CFG={cfg})",
                p_diff_tot, M * S * fl_1sample, fn1, fn64)

    out_dir = REPO / "results" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"gpu": gpu_name, "unet_params": count_params(unet), "resnet18_params": count_params(resnet_eeg),
               "eegnet_params": count_params(eegnet), "rows": rows}
    (out_dir / "compute_cost.json").write_text(json.dumps(payload, indent=2))
    print(f"{'Model':<46} {'Params(M)':>9} {'GFLOPs':>8} {'B=1(ms)':>9} {'B=64/ev(ms)':>11} {'VRAM(MB)':>9}")
    for r in rows:
        print(f"{r['model']:<46} {r['params_M']:9.2f} {r['gflops_per_event']:8.2f} "
              f"{r['latency_b1_median_ms']:9.2f} {r['latency_b64_per_event_ms']:11.3f} {r['peak_vram_b64_mb']:9.1f}")


if __name__ == "__main__":
    main()
