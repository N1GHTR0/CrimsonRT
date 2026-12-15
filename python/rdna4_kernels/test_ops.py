#!/usr/bin/env python3
"""PyTorch verification & benchmark suite for _rdna4_ops on RX 9060 XT (gfx1200)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import rdna4_kernels as r4


def bench_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / (b.norm() + 1e-12))


def main():
    torch.manual_seed(42)
    print("=" * 96)
    print(f"  rdna4_kernels PyTorch Extension Verification — {torch.cuda.get_device_name(0)}")
    print("=" * 96)

    # 1. RDNA4DeepGEMMLinear vs PyTorch BF16 nn.Linear
    for M, N, K in [(4096, 3072, 3072), (4096, 12288, 3072), (1, 12288, 4096)]:
        lin = nn.Linear(K, N, bias=True).cuda().bfloat16()
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        qlin = r4.RDNA4DeepGEMMLinear.from_linear(lin, had_size=0)
        y_ref = lin(x)
        y_q   = qlin(x)
        err   = rel_l2(y_q, y_ref)
        cos   = float(F.cosine_similarity(y_q.float().flatten(), y_ref.float().flatten(), dim=0))
        t_ref = bench_ms(lambda: lin(x), warmup=5, iters=20)
        t_q   = bench_ms(lambda: qlin(x), warmup=5, iters=20)
        print(f"  [DeepGEMM Linear {M:4d}x{N:5d}x{K:4d}] relL2={err:.4f} Cos={cos:.5f} | "
              f"BF16={t_ref:6.3f}ms -> RDNA4-FP8={t_q:6.3f}ms ({t_ref/t_q:.2f}x)")
        assert cos > 0.998, f"DeepGEMM CosSim too low: {cos}"

    # 2. RDNA4NVFP4Linear (H128) vs PyTorch BF16 nn.Linear
    for M, N, K in [(4096, 3072, 3072), (1, 12288, 4096)]:
        lin = nn.Linear(K, N, bias=True).cuda().bfloat16()
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        qlin = r4.RDNA4NVFP4Linear.from_linear(lin, had_size=128)
        y_ref = lin(x)
        y_q   = qlin(x)
        err   = rel_l2(y_q, y_ref)
        cos   = float(F.cosine_similarity(y_q.float().flatten(), y_ref.float().flatten(), dim=0))
        t_ref = bench_ms(lambda: lin(x), warmup=5, iters=20)
        t_q   = bench_ms(lambda: qlin(x), warmup=5, iters=20)
        print(f"  [NVFP4 H128 Lin  {M:4d}x{N:5d}x{K:4d}] relL2={err:.4f} Cos={cos:.5f} | "
              f"BF16={t_ref:6.3f}ms -> RDNA4-FP4={t_q:6.3f}ms ({t_ref/t_q:.2f}x)")
        assert cos > 0.985, f"NVFP4 CosSim too low: {cos}"

    # 3. Turbo SageAttention-2++ vs PyTorch SDPA (Bidir DiT & Causal LLM)
    for name, H, S, causal in [("DiT Bidir H24 S=4096", 24, 4096, False), ("LLM Causal H32 S=4096", 32, 4096, True)]:
        q = torch.randn(1, H, S, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, H, S, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, H, S, 128, device="cuda", dtype=torch.bfloat16)
        o_ref  = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        o_sage = r4.sage_attention_bf16(q, k, v, causal=causal, k_smooth=True, had_128=True, v_per_block=False)
        err = rel_l2(o_sage, o_ref)
        cos = float(F.cosine_similarity(o_sage.float().flatten(), o_ref.float().flatten(), dim=0))
        t_sdpa = bench_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal), warmup=3, iters=10)
        t_sage = bench_ms(lambda: r4.sage_attention_bf16(q, k, v, causal=causal, k_smooth=True, had_128=True, v_per_block=False), warmup=3, iters=10)
        flops = (2.0 if causal else 4.0) * H * S * S * 128
        print(f"  [SageAttn {name:22s}] relL2={err:.4f} Cos={cos:.5f} | "
              f"Torch-SDPA={t_sdpa:6.2f}ms ({flops/(t_sdpa*1e9):4.1f}T) -> Sage={t_sage:6.2f}ms ({flops/(t_sage*1e9):4.1f}T, {t_sdpa/t_sage:.2f}x)")
        assert cos > 0.998, f"SageAttn CosSim too low: {cos}"

    # 4. L16 Fused FP16 VAE GroupNorm+SiLU vs PyTorch FP32 GroupNorm + SiLU
    for C, HW in [(512, 128), (256, 512), (128, 1024)]:
        x32 = torch.randn(1, C, HW, HW, device="cuda", dtype=torch.float32) + 5.0
        gn32 = nn.GroupNorm(32, C, eps=1e-6).cuda()
        x16 = x32.half()
        gn16 = r4.RDNA4GroupNorm.from_groupnorm(gn32, fuse_silu=True).cuda().half()
        y_ref = F.silu(gn32(x32))
        y_r4  = gn16(x16)
        err = rel_l2(y_r4, y_ref)
        sqnr = 20.0 * math.log10(1.0 / (err + 1e-12))
        t_ref = bench_ms(lambda: F.silu(gn32(x32)), warmup=5, iters=20)
        t_r4  = bench_ms(lambda: gn16(x16), warmup=5, iters=20)
        print(f"  [L16 VAE GN+SiLU C={C:3d} {HW:4d}x{HW:4d}] SQNR={sqnr:5.1f}dB | "
              f"FP32-Torch={t_ref:6.3f}ms -> L16-FP16={t_r4:6.3f}ms ({t_ref/t_r4:.2f}x)")
        assert sqnr > 48.0, f"VAE GroupNorm SQNR too low: {sqnr}"

    print("=" * 96)
    print("  ALL PYTORCH EXTENSION TESTS PASSED!")
    print("=" * 96)


if __name__ == "__main__":
    main()
