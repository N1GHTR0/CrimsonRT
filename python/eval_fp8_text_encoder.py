#!/usr/bin/env python3
"""Evaluate DeepGEMM FP8 GPU Text Encoder (~9.5 GB VRAM) vs BF16 CPU Text Encoder
across 5 diverse prompts on Qwen/Qwen-Image-2.1-Turbo (1024x1024, 8 steps).

Reports:
  - CPU BF16 text_encoder load + #1 (cold mmap) vs #2..#5 (RAM-hot) encode_prompt times
  - GPU FP8 text_encoder quantization, safetensors save/load time, VRAM, and GPU encode_prompt times
  - Embedding quality (CosSim, SQNR, rel_L2, max_abs) for all 5 prompts
  - 1024x1024 generated image quality (PSNR, SSIM) for all 5 prompts (same DiT & seed)
"""
import argparse
import gc
import math
import os
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import QwenImage21Pipeline
import rdna4_kernels as r4

PROMPTS = [
    "A cinematic ultra-detailed photograph of a cyberpunk samurai standing in rain-soaked neon Tokyo streets at night, reflections on wet asphalt, 85mm lens, shallow depth of field",
    "A serene autumn forest beside a crystal clear mountain lake at sunrise, misty pine trees reflecting in the calm water, documentary nature photography",
    "Close-up studio portrait of an elderly clockmaker examining a golden pocket watch through a magnifying loupe, warm Rembrandt lighting, sharp focus",
    "Modern minimalist concrete house cantilevered over a coastal cliff in Norway, overcast Nordic sky, architectural digest photography, wide angle",
    "Vibrant oil painting of a bustling Mediterranean harbor at golden hour with wooden sailboats, terracotta rooftops, expressive brushstrokes",
]


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64)) ** 2)
    return 99.99 if mse < 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_ssim(a: np.ndarray, b: np.ndarray) -> float:
    x = torch.from_numpy(a[..., :3].astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    y = torch.from_numpy(b[..., :3].astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    c = torch.arange(11, dtype=torch.float32) - 5.0
    g1 = torch.exp(-(c ** 2) / (2.0 * 1.5 ** 2))
    g1 = g1 / g1.sum()
    w = (g1[:, None] @ g1[None, :]).unsqueeze(0).unsqueeze(0).expand(3, 1, 11, 11).contiguous()
    mx, my = F.conv2d(x, w, padding=5, groups=3), F.conv2d(y, w, padding=5, groups=3)
    sx2 = F.conv2d(x * x, w, padding=5, groups=3) - mx * mx
    sy2 = F.conv2d(y * y, w, padding=5, groups=3) - my * my
    sxy = F.conv2d(x * y, w, padding=5, groups=3) - mx * my
    C1, C2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    return float((((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sx2 + sy2 + C2))).mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen-Image-2.1-Turbo")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/crimsonrt"))
    ap.add_argument("--save-side-by-side", default="", help="Optional directory to save side-by-side BF16|FP8 PNGs")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    if args.save_side_by_side:
        os.makedirs(args.save_side_by_side, exist_ok=True)
    te_fp8_path = os.path.join(args.cache_dir, "qwen_image_21_turbo_te_deepgemm_fp8.safetensors")
    dit_fp8_path = os.path.join(args.cache_dir, "qwen_image_21_turbo_dit_deepgemm_fp8.safetensors")

    # 1. Exact BF16 CPU Text Encoder reference across all 5 prompts
    print("=" * 100)
    print("  [1/3] BF16 CPU Text Encoder Reference (5 Prompts)")
    print("=" * 100)
    t0 = time.perf_counter()
    pipe_te = QwenImage21Pipeline.from_pretrained(
        args.repo, transformer=None, vae=None, dtype=torch.bfloat16, local_files_only=args.local_only
    )
    t_cpu_load = time.perf_counter() - t0
    print(f"BF16 CPU text_encoder load = {t_cpu_load:.2f}s")

    bf16_embeds, bf16_masks = [], []
    with torch.no_grad():
        for i, p in enumerate(PROMPTS):
            ts = time.perf_counter()
            pe, pm, _ = pipe_te.encode_prompt(prompt=p, device=torch.device("cpu"))
            dt = time.perf_counter() - ts
            bf16_embeds.append(pe.cpu())
            bf16_masks.append(pm.cpu() if pm is not None else None)
            print(f"  Prompt {i+1} (CPU BF16): {dt:6.2f}s | shape={tuple(pe.shape)}")

    # 2. Quantize Text Encoder -> DeepGEMM FP8 (~9.5 GB), save safetensors, reload on GPU, encode all 5 prompts
    print("\n" + "=" * 100)
    print("  [2/3] DeepGEMM FP8 GPU Text Encoder (Quantize / Save / Direct Load / 5-Prompt Encode)")
    print("=" * 100)
    if not os.path.exists(te_fp8_path):
        tq0 = time.perf_counter()
        n_rep = r4.optimize_qwen_image_21_text_encoder(pipe_te.text_encoder, had_size=0, quantize_lm_head=True, device="cuda")
        torch.cuda.synchronize()
        t_quant_te = time.perf_counter() - tq0
        vram_te = torch.cuda.memory_allocated() / 1e9
        tsv0 = time.perf_counter()
        r4.save_quantized_qwen_image_21_text_encoder(pipe_te.text_encoder, te_fp8_path, had_size=0, quantize_lm_head=True)
        t_save_te = time.perf_counter() - tsv0
        print(f"Quantized {n_rep} linears -> GPU in {t_quant_te:.2f}s (VRAM={vram_te:.2f} GB) | Saved {os.path.getsize(te_fp8_path)/1e9:.2f} GB in {t_save_te:.2f}s")

    del pipe_te
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tl0 = time.perf_counter()
    te_fp8 = r4.load_quantized_qwen_image_21_text_encoder(args.repo, te_fp8_path, device="cuda", local_files_only=args.local_only)
    pipe_te_gpu = QwenImage21Pipeline.from_pretrained(
        args.repo, text_encoder=te_fp8, transformer=None, vae=None, dtype=torch.bfloat16, local_files_only=args.local_only
    )
    torch.cuda.synchronize()
    t_gpu_load = time.perf_counter() - tl0
    te_res_gb = torch.cuda.memory_allocated() / 1e9

    fp8_embeds, fp8_masks = [], []
    with torch.no_grad():
        for i, p in enumerate(PROMPTS):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            pe, pm, _ = pipe_te_gpu.encode_prompt(prompt=p, device=torch.device("cuda"))
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            fp8_embeds.append(pe.cpu())
            fp8_masks.append(pm.cpu() if pm is not None else None)
            ref = bf16_embeds[i].float().flatten()
            got = pe.cpu().float().flatten()
            rel = float((got - ref).norm() / (ref.norm() + 1e-12))
            sqnr = 20.0 * math.log10(1.0 / (rel + 1e-12))
            cos = float(F.cosine_similarity(got, ref, dim=0))
            max_abs = float((got - ref).abs().max())
            print(f"  Prompt {i+1} (GPU FP8):  {dt:6.3f}s | Embed Cos={cos:.6f} | SQNR={sqnr:5.2f} dB | relL2={rel:.4f} | max_abs={max_abs:.4f}")

    te_peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"FP8 GPU text_encoder direct load={t_gpu_load:.2f}s | Resident VRAM={te_res_gb:.2f} GB | Peak VRAM={te_peak_gb:.2f} GB")

    # Free FP8 text encoder completely before loading DiT + VAE
    del pipe_te_gpu, te_fp8
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Generate 1024x1024 images for all 5 prompts with identical pre-quantized DiT + seed
    print("\n" + "=" * 100)
    print("  [3/3] 1024x1024 Image Quality: FP8 GPU Text Encoder vs BF16 CPU Text Encoder (5 Prompts)")
    print("=" * 100)
    if not os.path.exists(dit_fp8_path):
        from diffusers import QwenImage21Transformer2DModel
        tr_tmp = QwenImage21Transformer2DModel.from_pretrained(args.repo, subfolder="transformer", dtype=torch.bfloat16, local_files_only=args.local_only).eval()
        r4.optimize_qwen_image_21_transformer(tr_tmp, mode="deepgemm_fp8", fuse_swiglu=True, use_sage_attn=True, had_size=128)
        tr_tmp.to("cuda")
        r4.save_quantized_qwen_image_21_transformer(tr_tmp, dit_fp8_path, mode="deepgemm_fp8", had_size=128)
        del tr_tmp
        gc.collect()
        torch.cuda.empty_cache()

    tr = r4.load_quantized_qwen_image_21_transformer(args.repo, dit_fp8_path, device="cuda", local_files_only=args.local_only)
    pipe = QwenImage21Pipeline.from_pretrained(
        args.repo, text_encoder=None, transformer=tr, dtype=torch.bfloat16, local_files_only=args.local_only
    )
    r4.optimize_qwen_image_21_vae(pipe.vae, dtype=torch.bfloat16)
    pipe.vae.enable_tiling()
    pipe.vae.to("cuda")

    psnrs, ssims = [], []
    with torch.no_grad():
        for i in range(len(PROMPTS)):
            init_lat = torch.randn(
                (1, 4096, tr.config.in_channels),
                generator=torch.Generator().manual_seed(args.seed + i),
                dtype=torch.bfloat16,
            )
            img_ref = np.array(
                pipe(
                    prompt_embeds=bf16_embeds[i].to("cuda", dtype=torch.bfloat16),
                    prompt_embeds_mask=bf16_masks[i].to("cuda") if bf16_masks[i] is not None else None,
                    latents=init_lat.clone().to("cuda"),
                    width=1024,
                    height=1024,
                    num_inference_steps=8,
                    use_kv_cache=True,
                ).images[0]
            )
            img_fp8 = np.array(
                pipe(
                    prompt_embeds=fp8_embeds[i].to("cuda", dtype=torch.bfloat16),
                    prompt_embeds_mask=fp8_masks[i].to("cuda") if fp8_masks[i] is not None else None,
                    latents=init_lat.clone().to("cuda"),
                    width=1024,
                    height=1024,
                    num_inference_steps=8,
                    use_kv_cache=True,
                ).images[0]
            )
            psnr = compute_psnr(img_fp8, img_ref)
            ssim = compute_ssim(img_fp8, img_ref)
            psnrs.append(psnr)
            ssims.append(ssim)
            if args.save_side_by_side:
                from PIL import Image
                sbs = np.concatenate([img_ref[..., :3], img_fp8[..., :3]], axis=1)
                out_p = os.path.join(args.save_side_by_side, f"prompt_{i+1}_bf16_left_fp8_right.png")
                Image.fromarray(sbs).save(out_p)
            print(f"  Prompt {i+1}: PSNR={psnr:5.2f} dB | SSIM={ssim:.5f}")

    print(
        f"  MEAN (5 prompts): PSNR={float(np.mean(psnrs)):5.2f} dB (min={min(psnrs):.2f}, max={max(psnrs):.2f}) | "
        f"SSIM={float(np.mean(ssims)):.5f} (min={min(ssims):.5f}, max={max(ssims):.5f})"
    )


if __name__ == "__main__":
    main()
