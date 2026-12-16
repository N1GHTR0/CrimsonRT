#!/usr/bin/env python3
"""Example 01: One-Line Qwen/Qwen-Image-2.1-Turbo (1024x1024, 8-step) Acceleration on RDNA 4.

Default mode (DeepGEMM 1x128 FP8 + L13/L12 INT8-QK/FP8-V SageAttention-2++ + FP16/L16b VAE):
  - ~8.58s total (DiT 7.58s + VAE 1.00s) on RX 9060 XT 16 GB | 27.92 dB PSNR / 0.9634 SSIM vs BF16+FP32!
Ultra-low-VRAM mode (--mode nvfp4):
  - ~4.74 GB model VRAM (fits 8 GB GPUs!), Per-Token Four-Over-Six NVFP4 + H128!
"""
import argparse
import gc
import os
import time
import torch
from diffusers import QwenImage21Pipeline
import rdna4_kernels as r4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen-Image-2.1-Turbo")
    ap.add_argument("--prompt", default="A cinematic photograph of a neon-lit cyberpunk street in Tokyo after rain, 85mm lens")
    ap.add_argument("--mode", choices=["deepgemm_fp8", "nvfp4"], default="deepgemm_fp8")
    ap.add_argument("--out", default="output_qwen21_turbo.png")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

    pipe = QwenImage21Pipeline.from_pretrained(args.repo, torch_dtype=torch.bfloat16)
    r4.optimize_qwen_image_21_pipeline(pipe, mode=args.mode, use_sage_attn=True, vae_dtype=torch.float16)
    pipe.to("cuda")

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    t0 = time.perf_counter()
    image = pipe(
        prompt=args.prompt,
        width=1024,
        height=1024,
        num_inference_steps=8,
        use_kv_cache=True,
        generator=gen,
    ).images[0]
    torch.cuda.synchronize()
    print(f"Generated {args.out} in {time.perf_counter() - t0:.2f}s (mode={args.mode})")
    image.save(args.out)


if __name__ == "__main__":
    main()
