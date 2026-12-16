#!/usr/bin/env python3
"""Example 03: Drop-In DeepGEMM FP8 / Per-Token NVFP4 Linear & Turbo SageAttention-2++ on RDNA 4."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import rdna4_kernels as r4


@torch.no_grad()
def main():
    torch.manual_seed(0)

    # 1. Replace any nn.Linear with DeepGEMM 1x128 FP8 (2x less VRAM, 95 TFLOPS) or Per-Token NVFP4 4/6 (3.56x less VRAM!)
    lin = nn.Linear(4096, 12288, bias=True).cuda().bfloat16()
    x   = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16) * 0.5

    fp8_lin = r4.RDNA4DeepGEMMLinear.from_linear(lin)
    fp4_lin = r4.RDNA4NVFP4Linear.from_linear(lin, had_size=128)

    y_ref = lin(x)
    y_fp8 = fp8_lin(x)
    y_fp4 = fp4_lin(x)
    print("DeepGEMM FP8 CosSim:", float(F.cosine_similarity(y_fp8.float().flatten(), y_ref.float().flatten(), dim=0)))
    print("NVFP4 4/6 H128 CosSim:", float(F.cosine_similarity(y_fp4.float().flatten(), y_ref.float().flatten(), dim=0)))

    # 2. Drop-in SDPA Context Manager -> routes D=128 attention to L12 SageAttention-2++
    #    (30x-54x vs PyTorch default SDPA when AOTriton is disabled; 2.22x-2.64x vs fused BF16 FlashAttention-2)
    q = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
    with r4.SageAttentionSDPAContext(k_smooth=True, had_128=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    print("Turbo SageAttention-2++ output shape:", tuple(out.shape), out.dtype)


if __name__ == "__main__":
    main()
