#!/usr/bin/env python3
"""End-to-End Qwen/Qwen-Image-2.1-Turbo (8-Step) Generator on AMD Radeon RX 9060 XT (16 GB).

Uses CrimsonRT bare-metal RDNA 4 HIP C++ kernels:
  - DiT: DeepGEMM 1x128 x 128x128 Block-Scaled FP8 (or Per-Token NVFP4) + L13/L12 SageAttention-2++
  - VAE: BF16 + 62x L16b Fused Spatial RMSNorm+SiLU with VAE tiling enabled (keeps DiT + VAE
    simultaneously resident on 16 GB VRAM and avoids FP16 >65504 overflow on high-contrast prompts)
  - Prompt encoding runs on CPU first, then the ~17.5 GB text_encoder is freed before using the GPU.
"""
import argparse
import gc
import os
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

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
    ap.add_argument("--vae-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--adaln-cache", type=float, default=0.0, help="Optional RDNA4AdaLNCache threshold (0=disabled)")
    ap.add_argument("--bench-warm", action="store_true", help="Also time a second warm GPU DiT+VAE pass")
    ap.add_argument("--local-only", action="store_true", help="Load from local HuggingFace cache only")
    ap.add_argument("--out", default="qwen_image_21_turbo_rdna4.png")
    args = ap.parse_args()

    from diffusers import QwenImage21Pipeline

    print(f"Running {args.repo} (mode={args.mode}, vae={args.vae_dtype}, tiled=True) on {torch.cuda.get_device_name(0)}...")

    # 1. Load ~17.5 GB text_encoder on CPU, time load and encode_prompt separately, then free it.
    t_te0 = time.perf_counter()
    pipe_te = QwenImage21Pipeline.from_pretrained(
        args.repo,
        transformer=None,
        vae=None,
        dtype=torch.bfloat16,
        local_files_only=args.local_only,
    )
    t_te_load = time.perf_counter() - t_te0

    t_enc0 = time.perf_counter()
    with torch.no_grad():
        prompt_embeds, prompt_embeds_mask, _ = pipe_te.encode_prompt(
            prompt=args.prompt,
            device=torch.device("cpu"),
        )
    t_encode = time.perf_counter() - t_enc0
    del pipe_te
    gc.collect()
    print(
        f"CPU text_encoder load={t_te_load:.2f}s | CPU encode_prompt={t_encode:.2f}s "
        f"(tokens={prompt_embeds.shape[1]})"
    )

    # 2. Load DiT + VAE only, optimize with CrimsonRT, enable VAE tiling, and move to GPU.
    t_opt0 = time.perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(
        args.repo,
        text_encoder=None,
        dtype=torch.bfloat16,
        local_files_only=args.local_only,
    )
    vae_dt = torch.bfloat16 if args.vae_dtype == "bfloat16" else torch.float16
    stats = r4.optimize_qwen_image_21_pipeline(
        pipe,
        mode=args.mode,
        use_sage_attn=True,
        had_size=128,
        vae_dtype=vae_dt,
        adaln_cache_thresh=args.adaln_cache,
        total_steps=args.steps,
    )
    pipe.vae.enable_tiling()
    pipe.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    t_opt = time.perf_counter() - t_opt0

    pe_gpu = prompt_embeds.to(device="cuda", dtype=torch.bfloat16)
    pm_gpu = prompt_embeds_mask.to(device="cuda") if prompt_embeds_mask is not None else None
    resident_gb = torch.cuda.memory_allocated() / 1e9
    print(f"DiT+VAE load & optimize={t_opt:.2f}s | Resident VRAM={resident_gb:.2f} GB | {stats}")

    # 3. Generate full 1024x1024 image with DiT + tiled VAE simultaneously resident on GPU.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_run0 = time.perf_counter()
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
    t_cold = time.perf_counter() - t_run0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    img = out.images[0]
    img.save(args.out)

    warm_msg = ""
    if args.bench_warm:
        if args.adaln_cache > 0.0:
            r4.reset_adaln_cache(pipe.transformer)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_w0 = time.perf_counter()
        with torch.no_grad():
            _ = pipe(
                prompt_embeds=pe_gpu,
                prompt_embeds_mask=pm_gpu,
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                use_kv_cache=True,
                generator=torch.Generator(device="cuda").manual_seed(args.seed),
            )
        torch.cuda.synchronize()
        t_warm = time.perf_counter() - t_w0
        peak_warm_gb = torch.cuda.max_memory_allocated() / 1e9
        warm_msg = f" | GPU DiT+VAE (warm)={t_warm:.2f}s (Peak VRAM={peak_warm_gb:.2f} GB)"

    print(
        f"Saved {args.out} ({args.width}x{args.height}, {args.steps} steps, mode={args.mode}) | "
        f"GPU DiT+VAE (cold)={t_cold:.2f}s | Resident VRAM={resident_gb:.2f} GB | Peak VRAM={peak_gb:.2f} GB"
        f"{warm_msg}"
    )


if __name__ == "__main__":
    main()
