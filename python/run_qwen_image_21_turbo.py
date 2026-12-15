#!/usr/bin/env python3
"""End-to-End Qwen/Qwen-Image-2.1-Turbo (8-Step) Generator on AMD Radeon RX 9060 XT (16 GB).

Uses our default zero-spill RDNA 4 bare-metal HIP C++ engine:
  - DiT: DeepGEMM 1x128 x 128x128 Block-Scaled FP8 GEMMs + L13/L12 INT8-QK/FP8-V Turbo SageAttention-2++
  - VAE: FP16 + 62x L16b Fused Spatial RMSNorm+SiLU
  - Fits cleanly in 16 GB VRAM (text_encoder encodes prompt on CPU; DiT ~7.3 GB + VAE ~0.34 GB stay resident on GPU!)
  - ~8 seconds for a full 1024x1024 8-step image on RX 9060 XT!
"""
import argparse
import gc
import os
import time
import torch
import rdna4_kernels as r4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen-Image-2.1-Turbo")
    ap.add_argument(
        "--prompt",
        default="A cinematic ultra-detailed photograph of a cyberpunk samurai standing in rain-soaked neon Tokyo streets at night, reflections on wet asphalt, 85mm lens, shallow depth of field",
    )
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", default="deepgemm_fp8", choices=["deepgemm_fp8", "nvfp4"])
    ap.add_argument("--adaln-cache", type=float, default=0.0, help="Optional RDNA4AdaLNCache threshold (0=exact 8-step Turbo, 0.08=40-step base)")
    ap.add_argument("--out", default="qwen_image_21_turbo_rdna4.png")
    args = ap.parse_args()

    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    from diffusers import QwenImage21Pipeline

    print(f"Loading {args.repo} on {torch.cuda.get_device_name(0)}...")
    t0 = time.perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(args.repo, torch_dtype=torch.bfloat16)

    # 1. Encode prompt once on CPU so 17.5 GB VLM text_encoder never competes with 16 GB VRAM!
    t_enc = time.perf_counter()
    pipe.text_encoder.to("cpu")
    with torch.no_grad():
        prompt_embeds, prompt_embeds_mask, _ = pipe.encode_prompt(
            prompt=args.prompt, device=torch.device("cpu")
        )
    del pipe.text_encoder
    pipe.text_encoder = None
    gc.collect()
    print(f"Prompt encoded on CPU in {time.perf_counter() - t_enc:.2f}s (tokens={prompt_embeds.shape[1]})")

    # 2. Optimize DiT (default: DeepGEMM 1x128 FP8 + INT8-QK/FP8-V Turbo SageAttention-2++) & VAE (FP16 + L16b)!
    t_opt = time.perf_counter()
    stats = r4.optimize_qwen_image_21_pipeline(
        pipe,
        mode=args.mode,
        use_sage_attn=True,
        had_size=128,
        vae_dtype=torch.float16,
        adaln_cache_thresh=args.adaln_cache,
        total_steps=args.steps,
    )
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda", dtype=torch.float16)
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"Optimized in {time.perf_counter() - t_opt:.1f}s | {stats} | "
        f"GPU VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    # 3. Generate full 1024x1024 image with DiT + VAE 100% resident on GPU!
    pe_gpu = prompt_embeds.to(device="cuda", dtype=torch.bfloat16)
    pm_gpu = prompt_embeds_mask.to(device="cuda") if prompt_embeds_mask is not None else None

    torch.cuda.synchronize()
    t_run = time.perf_counter()
    with torch.no_grad():
        out = pipe(
            prompt_embeds=pe_gpu,
            prompt_embeds_mask=pm_gpu,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            use_kv_cache=True,
            generator=torch.Generator(device="cuda").manual_seed(args.seed),
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t_run
    img = out.images[0]
    img.save(args.out)
    print(
        f"Saved {args.out} ({args.width}x{args.height}, {args.steps} steps) "
        f"in {dt:.2f}s! Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
