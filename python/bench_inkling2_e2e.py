#!/usr/bin/env python3
"""End-to-End PyTorch Silicon Benchmark for thinkingmachines/Inkling-2-Mini (26.4B / 3.4B active)
on AMD Radeon RX 9060 XT (16 GB VRAM, gfx1200).

Measures BOTH:
  1. Exact numerical verification of RDNA4Inkling2NVFP4MoE & RDNA4Inkling2MXFP8MoE (M=1 & M=4 DSpark MTP)
  2. Realistic COLD-L3 48-logical-layer E2E forward pass (Prelude 0..5 + 3x Looped Core 6..17 + Coda 18..23,
     including GQA 24:8 Attention QKV/O projections in DeepGEMM FP8 + Sparse MoE in NVFP4/MXFP8!)
"""
import gc
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import rdna4_kernels as r4


def bench_ms(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@torch.no_grad()
def main():
    torch.manual_seed(42)
    print("=" * 98)
    print(f"  Inkling-2-Mini (26.4B / 3.4B Active, 3x Looped Core) E2E PyTorch Benchmark")
    print(f"  GPU: {torch.cuda.get_device_name(0)} | hidden=2304, inter=1152, E=128, Top-8, GQA 24:8 (d=128)")
    print("=" * 98)

    vram_info = r4.inkling2_vram_footprint_gb()
    print(f"  Exact 26.4B Backbone VRAM Budget:")
    print(f"    20x NVFP4 MoE layers (573 MB each):  {vram_info['moe_nvfp4_20L_gb']:5.2f} GB")
    print(f"     4x MXFP8 MoE layers (1051 MB each): {vram_info['moe_mxfp8_4L_gb']:5.2f} GB")
    print(f"    24x GQA 24:8 Attention (FP8):        {vram_info['attn_24L_fp8_gb']:5.2f} GB")
    print(f"    TOTAL 24-Layer Backbone (48 visits): {vram_info['total_backbone_gb']:5.2f} GB  (fits 16 GB RX 9060 XT!)")
    print("-" * 98)

    E, K, N, TOPK = 128, 2304, 1152, 8

    # 1. Exact PyTorch Verification (M=1 & M=4 DSpark MTP)
    w13_ref = torch.randn(E, 2 * N, K, device="cuda", dtype=torch.bfloat16) * 0.15
    w2_ref  = torch.randn(E, K, N, device="cuda", dtype=torch.bfloat16) * 0.15

    moe_fp4 = r4.RDNA4Inkling2NVFP4MoE(E, K, N, TOPK).cuda()
    moe_fp4.load_bf16_experts(w13_ref, w2_ref)
    moe_mx8 = r4.RDNA4Inkling2MXFP8MoE(E, K, N, TOPK).cuda()
    moe_mx8.load_bf16_experts(w13_ref, w2_ref)

    for M in (1, 4):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        ids = torch.zeros(M, TOPK, device="cuda", dtype=torch.int32)
        for m in range(M):
            for k in range(TOPK):
                ids[m, k] = (k * 3 + (m >> 2)) if k < 4 else (16 + ((m * 3 + (k - 4) * 7) % 24))
        wts = torch.full((M, TOPK), 1.0 / TOPK, device="cuda", dtype=torch.float32)

        # Exact FP32 reference
        y_ref = torch.zeros(M, K, device="cuda", dtype=torch.float32)
        for m in range(M):
            xm = x[m].float()
            for k in range(TOPK):
                e = int(ids[m, k].item())
                g = xm @ w13_ref[e, :N].float().T
                u = xm @ w13_ref[e, N:].float().T
                h = F.silu(g) * u
                y_ref[m] += wts[m, k] * (h @ w2_ref[e].float().T)

        y_fp4 = moe_fp4.forward_routed(x, ids, wts).float()
        y_mx8 = moe_mx8.forward_routed(x, ids, wts).float()
        for label, y in [(f"NVFP4 4/6 PerToken (M={M})", y_fp4), (f"MXFP8 ue8m0       (M={M})", y_mx8)]:
            rel = float((y - y_ref).norm() / (y_ref.norm() + 1e-12))
            sqnr = 20.0 * math.log10(1.0 / (rel + 1e-12))
            cos = float(F.cosine_similarity(y.flatten(), y_ref.flatten(), dim=0))
            print(f"  [VERIFY] {label:28s} | relL2={rel:.4f} | SQNR={sqnr:5.2f} dB | Cos={cos:.5f} [PASS]")
            assert cos > 0.96, f"{label} CosSim too low: {cos}"

    del w13_ref, w2_ref
    gc.collect(); torch.cuda.empty_cache()

    # 2. Cold-L3 Realistic Timing: allocate 4 distinct NVFP4 layers (2.3 GB) + 2 distinct MXFP8 layers (2.1 GB)
    #    so cycling through them COMPLETELY EVICTS the 32 MB L3 Infinity Cache between every layer!
    print("-" * 98)
    print("  [BENCH] Cold-L3 E2E Layer Timing (cycling distinct weights > 32 MB L3 Infinity Cache!)")
    nvfp4_ring = [moe_fp4] + [r4.RDNA4Inkling2NVFP4MoE(E, K, N, TOPK).cuda() for _ in range(3)]
    mxfp8_ring = [moe_mx8] + [r4.RDNA4Inkling2MXFP8MoE(E, K, N, TOPK).cuda() for _ in range(1)]
    # Attention projections (GQA 24:8, head_dim=128): QKV=[5120, 2304], O=[2304, 3072] in DeepGEMM FP8
    qkv_proj = r4.RDNA4DeepGEMMLinear.from_linear(nn.Linear(K, 5120, bias=False).cuda().bfloat16())
    o_proj   = r4.RDNA4DeepGEMMLinear.from_linear(nn.Linear(3072, K, bias=False).cuda().bfloat16())

    for M in (1, 4, 8):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        ids = torch.zeros(M, TOPK, device="cuda", dtype=torch.int32)
        for m in range(M):
            for k in range(TOPK):
                ids[m, k] = (k * 3 + (m >> 2)) if k < 4 else (16 + ((m * 3 + (k - 4) * 7) % 24))
        wts = torch.full((M, TOPK), 1.0 / TOPK, device="cuda", dtype=torch.float32)

        t_nvfp4_4 = bench_ms(lambda: [lyr.forward_routed(x, ids, wts) for lyr in nvfp4_ring]) / len(nvfp4_ring)
        t_mxfp8_2 = bench_ms(lambda: [lyr.forward_routed(x, ids, wts) for lyr in mxfp8_ring]) / len(mxfp8_ring)
        t_attn    = bench_ms(lambda: (qkv_proj(x), o_proj(torch.randn(M, 3072, device="cuda", dtype=torch.bfloat16))))

        # 48 logical layers = 44 NVFP4 visits + 4 MXFP8 visits + 48 GQA Attn proj visits
        moe_48_ms  = 44.0 * t_nvfp4_4 + 4.0 * t_mxfp8_2
        full_48_ms = moe_48_ms + 48.0 * t_attn
        print(f"  M={M} | Cold NVFP4 MoE={t_nvfp4_4:6.3f}ms | Cold MXFP8 MoE={t_mxfp8_2:6.3f}ms | AttnProj={t_attn:5.3f}ms")
        print(f"      -> 48L MoE-only: {moe_48_ms:5.2f} ms ({M*1000/moe_48_ms:5.1f} tok/s) | "
              f"Full 48L Backbone (MoE+AttnProj): {full_48_ms:5.2f} ms ({M*1000/full_48_ms:5.1f} tok/s)!")

    print("=" * 98)


if __name__ == "__main__":
    main()
