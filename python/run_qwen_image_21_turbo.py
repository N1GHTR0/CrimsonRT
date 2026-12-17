#!/usr/bin/env python3
"""End-to-End Qwen/Qwen-Image-2.1-Turbo (8-Step) Generator on AMD Radeon RX 9060 XT (16 GB).

Uses CrimsonRT bare-metal RDNA 4 HIP C++ kernels:
  - Text Encoder: CPU BF16 (default) OR DeepGEMM FP8 on GPU (~9.54 GB VRAM, freed before DiT load!)
                  with optional pre-quantized safetensors direct load (--quantized-te).
  - DiT:          DeepGEMM 1x128 FP8 (or Per-Token NVFP4) + L13/L12 SageAttention-2++
                  with optional pre-quantized safetensors direct load (--quantized-dit).
  - VAE:          BF16 + 62x L16b Fused Spatial RMSNorm+SiLU with VAE tiling enabled.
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
    ap.add_argument("--mode", default="deepgemm_fp8", choices=["deepgemm_fp8", "nvfp4", "int8"])
    ap.add_argument("--vae-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--fp8-text-encoder", action="store_true", help="Run DeepGEMM FP8 text_encoder on GPU (~9.5 GB VRAM) then free before DiT")
    ap.add_argument("--quantized-te", default="", help="Path to pre-quantized FP8 text_encoder .safetensors (auto-enables GPU FP8 TE)")
    ap.add_argument("--quantized-dit", default="", help="Path to pre-quantized DiT .safetensors for direct GPU load")
    ap.add_argument("--save-quantized", action="store_true", help="If --quantized-dit/--quantized-te path does not exist, save after quantizing")
    ap.add_argument("--adaln-cache", type=float, default=0.0, help="Optional RDNA4AdaLNCache threshold (0=disabled)")
    ap.add_argument("--bench-warm", action="store_true", help="Also time a second warm GPU DiT+VAE pass")
    ap.add_argument("--local-only", action="store_true", help="Load from local HuggingFace cache only")
    ap.add_argument("--out", default="qwen_image_21_turbo_rdna4.png")
    args = ap.parse_args()

    from diffusers import QwenImage21Pipeline

    use_gpu_te = args.fp8_text_encoder or bool(args.quantized_te)
    te_mode_str = "gpu_fp8_prequant" if (args.quantized_te and os.path.exists(args.quantized_te)) else ("gpu_fp8_online" if use_gpu_te else "cpu_bf16")
    dit_mode_str = f"{args.mode}_prequant" if (args.quantized_dit and os.path.exists(args.quantized_dit)) else f"{args.mode}_online"
    print(f"Running {args.repo} (te={te_mode_str}, dit={dit_mode_str}, vae={args.vae_dtype}, tiled=True) on {torch.cuda.get_device_name(0)}...")

    t_total0 = time.perf_counter()

    # 1. Text Encoder: either GPU FP8 (~9.5 GB, freed right after encode) or CPU BF16
    t_te0 = time.perf_counter()
    if use_gpu_te:
        if args.quantized_te and os.path.exists(args.quantized_te):
            te_mod = r4.load_quantized_qwen_image_21_text_encoder(
                args.repo, args.quantized_te, device="cuda", local_files_only=args.local_only
            )
            pipe_te = QwenImage21Pipeline.from_pretrained(
                args.repo, text_encoder=te_mod, transformer=None, vae=None,
                dtype=torch.bfloat16, local_files_only=args.local_only,
            )
        else:
            pipe_te = QwenImage21Pipeline.from_pretrained(
                args.repo, transformer=None, vae=None,
                dtype=torch.bfloat16, local_files_only=args.local_only,
            )
            r4.optimize_qwen_image_21_text_encoder(
                pipe_te.text_encoder, had_size=0, quantize_lm_head=True, device="cuda"
            )
            if args.save_quantized and args.quantized_te:
                r4.save_quantized_qwen_image_21_text_encoder(
                    pipe_te.text_encoder, args.quantized_te, had_size=0, quantize_lm_head=True
                )
        torch.cuda.synchronize()
        t_te_load = time.perf_counter() - t_te0
        te_vram_gb = torch.cuda.memory_allocated() / 1e9

        t_enc0 = time.perf_counter()
        with torch.no_grad():
            prompt_embeds, prompt_embeds_mask, _ = pipe_te.encode_prompt(
                prompt=args.prompt, device=torch.device("cuda")
            )
        torch.cuda.synchronize()
        t_encode = time.perf_counter() - t_enc0
        prompt_embeds = prompt_embeds.cpu()
        prompt_embeds_mask = prompt_embeds_mask.cpu() if prompt_embeds_mask is not None else None
        del pipe_te
        if "te_mod" in locals():
            del te_mod
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"GPU FP8 text_encoder load={t_te_load:.2f}s (VRAM={te_vram_gb:.2f} GB) | "
            f"GPU encode_prompt={t_encode:.3f}s (tokens={prompt_embeds.shape[1]})"
        )
    else:
        pipe_te = QwenImage21Pipeline.from_pretrained(
            args.repo, transformer=None, vae=None,
            dtype=torch.bfloat16, local_files_only=args.local_only,
        )
        t_te_load = time.perf_counter() - t_te0

        t_enc0 = time.perf_counter()
        with torch.no_grad():
            prompt_embeds, prompt_embeds_mask, _ = pipe_te.encode_prompt(
                prompt=args.prompt, device=torch.device("cpu")
            )
        t_encode = time.perf_counter() - t_enc0
        del pipe_te
        gc.collect()
        print(
            f"CPU text_encoder load={t_te_load:.2f}s | CPU encode_prompt={t_encode:.2f}s "
            f"(tokens={prompt_embeds.shape[1]})"
        )

    # 2. Load DiT + VAE (either direct from pre-quantized safetensors or online-quantized from BF16)
    t_opt0 = time.perf_counter()
    vae_dt = torch.bfloat16 if args.vae_dtype == "bfloat16" else torch.float16
    if args.quantized_dit and os.path.exists(args.quantized_dit):
        tr = r4.load_quantized_qwen_image_21_transformer(
            args.repo, args.quantized_dit, device="cuda", local_files_only=args.local_only
        )
        pipe = QwenImage21Pipeline.from_pretrained(
            args.repo, text_encoder=None, transformer=tr,
            dtype=torch.bfloat16, local_files_only=args.local_only,
        )
        v_norms = r4.optimize_qwen_image_21_vae(pipe.vae, dtype=vae_dt)
        if args.adaln_cache > 0.0:
            r4.enable_adaln_cache(pipe.transformer, rel_l1_thresh=args.adaln_cache, total_steps=args.steps)
        pipe.vae.enable_tiling()
        pipe.vae.to("cuda")
        stats = {"transformer": "prequantized_safetensors", "vae_fused_norms": v_norms}
    else:
        pipe = QwenImage21Pipeline.from_pretrained(
            args.repo, text_encoder=None,
            dtype=torch.bfloat16, local_files_only=args.local_only,
        )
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
        if args.save_quantized and args.quantized_dit:
            r4.save_quantized_qwen_image_21_transformer(
                pipe.transformer, args.quantized_dit, mode=args.mode, had_size=128
            )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t_opt = time.perf_counter() - t_opt0

    pe_gpu = prompt_embeds.to(device="cuda", dtype=torch.bfloat16)
    pm_gpu = prompt_embeds_mask.to(device="cuda") if prompt_embeds_mask is not None else None
    resident_gb = torch.cuda.memory_allocated() / 1e9
    print(f"DiT+VAE load & setup={t_opt:.2f}s | Resident VRAM={resident_gb:.2f} GB | {stats}")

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
    t_first_total = time.perf_counter() - t_total0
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
        f"First-image TOTAL={t_first_total:.2f}s | GPU DiT+VAE (cold)={t_cold:.2f}s | "
        f"Resident VRAM={resident_gb:.2f} GB | Peak VRAM={peak_gb:.2f} GB{warm_msg}"
    )


if __name__ == "__main__":
    main()
