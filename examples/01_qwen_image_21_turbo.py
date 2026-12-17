#!/usr/bin/env python3
"""Example 01: Qwen/Qwen-Image-2.1-Turbo (1024x1024, 8-step) Acceleration on RDNA 4 (16 GB VRAM).

Because the Qwen2.5-VL text_encoder is ~17.5 GB in BF16 (larger than a 16 GB GPU),
this example encodes the prompt on CPU first, frees the text encoder, and then moves
only the quantized DiT + FP16/L16b tiled VAE onto the GPU (no DiT CPU offload needed).
"""
import argparse
import gc
import os
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import torch
from diffusers import QwenImage21Pipeline
import rdna4_kernels as r4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen-Image-2.1-Turbo")
    ap.add_argument(
        "--prompt",
        default="A cinematic photograph of a neon-lit cyberpunk street in Tokyo after rain, 85mm lens",
    )
    ap.add_argument("--mode", choices=["deepgemm_fp8", "nvfp4", "int8"], default="deepgemm_fp8")
    ap.add_argument("--vae-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--out", default="output_qwen21_turbo.png")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-only", action="store_true", help="Load from local HuggingFace cache only")
    args = ap.parse_args()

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

    # 2. Load DiT + VAE only, optimize in-place with CrimsonRT, and move to GPU.
    #    BF16 VAE avoids FP16 (>65504) overflow in AutoencoderKLQwenImage21 on high-contrast prompts
    #    while still using L16b fused RMSNorm+SiLU. Enabling VAE tiling keeps both the quantized DiT
    #    and VAE resident on 16 GB VRAM (untiled 1024x1024 VAE decode alone peaks at ~11.7 GB).
    pipe = QwenImage21Pipeline.from_pretrained(
        args.repo,
        text_encoder=None,
        dtype=torch.bfloat16,
        local_files_only=args.local_only,
    )
    vae_dt = torch.bfloat16 if args.vae_dtype == "bfloat16" else torch.float16
    r4.optimize_qwen_image_21_pipeline(
        pipe,
        mode=args.mode,
        use_sage_attn=True,
        had_size=128,
        vae_dtype=vae_dt,
    )
    pipe.vae.enable_tiling()
    pipe.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()

    pe_gpu = prompt_embeds.to("cuda", dtype=torch.bfloat16)
    pm_gpu = prompt_embeds_mask.to("cuda") if prompt_embeds_mask is not None else None
    model_vram_gb = torch.cuda.memory_allocated() / 1e9

    torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    torch.cuda.synchronize()
    t_gen0 = time.perf_counter()
    with torch.no_grad():
        image = pipe(
            prompt_embeds=pe_gpu,
            prompt_embeds_mask=pm_gpu,
            width=1024,
            height=1024,
            num_inference_steps=8,
            use_kv_cache=True,
            generator=gen,
        ).images[0]
    torch.cuda.synchronize()
    t_gen = time.perf_counter() - t_gen0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

    image.save(args.out)
    print(
        f"Saved {args.out} (mode={args.mode}) | "
        f"CPU text_encoder load={t_te_load:.2f}s | "
        f"CPU encode_prompt={t_encode:.2f}s | "
        f"GPU DiT+VAE={t_gen:.2f}s | "
        f"Resident VRAM={model_vram_gb:.2f} GB | Peak VRAM={peak_vram_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
