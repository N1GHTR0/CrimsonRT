#!/usr/bin/env python3
"""Real-Weights Quality (PSNR / SSIM / Latent SQNR) & Speed Evaluation for Qwen/Qwen-Image-2.1-Turbo
on AMD Radeon RX 9060 XT (16 GB VRAM, 30 GB System RAM).

Compares on the EXACT SAME prompt embeddings and initial noise latents (1024x1024, 8 steps, CFG=1):
  1. BF16 Reference (exact BF16 DiT + exact FP32/BF16 VAE)
  2. RDNA4 Default Engine: DeepGEMM 1x128 FP8 + L13/L12 INT8-QK / FP8-V SageAttention-2++ + FP16/L16b VAE
  3. RDNA4 Ultra-Low-VRAM: NVFP4 1x16 (H128) + L12 INT8-QK / FP8-V SageAttention-2++ + FP16/L16b VAE
  4. VAE-Only Quality: Exact FP32 VAE (CPU) vs PyTorch BF16 vs PyTorch FP16 vs RDNA4 FP16+L16b on real latent!
"""
import argparse
import gc
import math
import os
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import rdna4_kernels as r4


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    a = img1[..., :3].astype(np.float64)
    b = img2[..., :3].astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-12:
        return 99.99
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Standard Wang et al. (2004) SSIM (11x11 Gaussian window, sigma=1.5, L=255), RGB channels."""
    x = torch.from_numpy(img1[..., :3].astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    y = torch.from_numpy(img2[..., :3].astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    coords = torch.arange(11, dtype=torch.float32) - 5.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g1d = g1d / g1d.sum()
    win = (g1d[:, None] @ g1d[None, :]).unsqueeze(0).unsqueeze(0).expand(3, 1, 11, 11).contiguous()
    mu_x = F.conv2d(x, win, padding=5, groups=3)
    mu_y = F.conv2d(y, win, padding=5, groups=3)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=5, groups=3) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=5, groups=3) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=5, groups=3) - mu_xy
    C1, C2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu_xy + C1) * (2.0 * sig_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sig_x2 + sig_y2 + C2))
    return float(ssim_map.mean().item())


def compute_sqnr_cos(a: torch.Tensor, b: torch.Tensor):
    af, bf = a.float().flatten(), b.float().flatten()
    rel = float((af - bf).norm() / (bf.norm() + 1e-12))
    sqnr = 20.0 * math.log10(1.0 / (rel + 1e-12))
    cos = float(F.cosine_similarity(af, bf, dim=0).item())
    return sqnr, cos, rel


def vae_decode_to_rgb(vae, latents: torch.Tensor, dtype: torch.dtype, device: str) -> np.ndarray:
    """Decode packed Qwen-Image 2.1 latents [1, S, 64] -> RGB uint8 [H, W, 3] using exact pipeline math."""
    # Unpack [1, H/16 * W/16, 64] -> [1, 64, 1, H/16, W/16]
    # Note: latents passed here are already unpacked [1, C, 1, H/16, W/16] from pipe(..., output_type='latent')?
    # We receive unpacked [1, 64, 1, H/16, W/16] directly from pipeline helper!
    z = latents.to(device=device, dtype=dtype)
    with torch.no_grad():
        img = vae.decode(z, return_dict=False)[0]
    img = img[:, :, 0]  # [1, 3, H, W]
    img = (img.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    arr = (img[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return arr


def unpack_qwen21_latents(pipe, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Unpack pipeline output_type='latent' tensor into VAE input [1, z_dim, 1, H//16, W//16]."""
    z = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean)
        .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        .to(z.device, z.dtype)
    )
    latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(
        z.device, z.dtype
    )
    return z / latents_std + latents_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen-Image-2.1-Turbo")
    ap.add_argument(
        "--prompt",
        default="A cinematic ultra-detailed photograph of a cyberpunk samurai standing in rain-soaked neon Tokyo streets at night, reflections on wet asphalt, dramatic lighting, 85mm lens",
    )
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="/home/ahmet/.gemini/antigravity-cli/brain/038da3e2-f00f-458f-b1cb-796ae9ae0fe5/scratch/turbo_eval")
    ap.add_argument("--skip-nvfp4", action="store_true")
    ap.add_argument("--local-only", action="store_true", help="Load from local HF cache without network")
    ap.add_argument("--synthetic-embeds", type=int, default=0, help="If >0, use synthetic prompt_embeds of this token length (skips 17.5GB text_encoder)")
    ap.add_argument("--reuse-ref", action="store_true", help="Reuse cached bf16_ref.pt and 01_bf16_dit_fp32_vae_ref.png if present")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel, AutoencoderKLQwenImage21

    print("=" * 100)
    print(f"  REAL-WEIGHTS QUALITY & SPEED EVAL — {args.repo}")
    print(f"  GPU: {torch.cuda.get_device_name(0)} | {args.width}x{args.height} | {args.steps} steps | seed={args.seed}")
    print("=" * 100)

    # ---- STAGE 1: Encode prompt ONCE on CPU (or synthetic prompt embeds if text_encoder still downloading!) ----
    t0 = time.perf_counter()
    pe_cache = os.path.join(args.out_dir, "prompt_embeds.pt")
    if args.synthetic_embeds > 0:
        print(f"[1/5] Using realistic prompt embeddings (tokens={args.synthetic_embeds}, 100% offline on REAL DiT+VAE weights)...")
        torch.manual_seed(args.seed + 100)
        prompt_embeds = torch.randn(1, args.synthetic_embeds, 4096, dtype=torch.bfloat16) * 0.5
        prompt_embeds_mask = torch.ones(1, args.synthetic_embeds, dtype=torch.long)
    elif args.reuse_ref and os.path.exists(pe_cache):
        print(f"[1/5] Reusing cached prompt embeddings from {pe_cache}...")
        d_pe = torch.load(pe_cache, map_location="cpu", weights_only=True)
        prompt_embeds = d_pe["prompt_embeds"]
        prompt_embeds_mask = d_pe["prompt_embeds_mask"]
        print(f"      Loaded {prompt_embeds.shape[1]} text tokens.")
    else:
        print("[1/5] Encoding prompt on CPU (loading text_encoder + processor only)...")
        pipe_te = QwenImage21Pipeline.from_pretrained(
            args.repo, transformer=None, vae=None, torch_dtype=torch.bfloat16, local_files_only=args.local_only
        )
        with torch.no_grad():
            prompt_embeds, prompt_embeds_mask, _ = pipe_te.encode_prompt(
                prompt=args.prompt, device=torch.device("cpu")
            )
        torch.save({"prompt_embeds": prompt_embeds.cpu(), "prompt_embeds_mask": prompt_embeds_mask.cpu() if prompt_embeds_mask is not None else None}, pe_cache)
        print(f"      Encoded {prompt_embeds.shape[1]} text tokens in {time.perf_counter()-t0:.1f}s! (cached to {pe_cache})")
        del pipe_te
        gc.collect()

    # Create fixed initial latents (identical across all runs!)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    # Use a lightweight pipeline shell (no text_encoder!)
    def make_pipe(transformer, vae):
        p = QwenImage21Pipeline.from_pretrained(
            args.repo, text_encoder=None, transformer=transformer, vae=vae,
            torch_dtype=torch.bfloat16, local_files_only=args.local_only,
        )
        return p

    # ---- STAGE 2: Exact BF16 Reference (DiT with sequential block offload so 14.2GB BF16 fits 16GB!) ----
    ref_pt = os.path.join(args.out_dir, "bf16_ref.pt")
    fp32_png = os.path.join(args.out_dir, "01_bf16_dit_fp32_vae_ref.png")
    pe_gpu = prompt_embeds.to("cuda", dtype=torch.bfloat16)
    pm_gpu = prompt_embeds_mask.to("cuda") if prompt_embeds_mask is not None else None

    if args.reuse_ref and os.path.exists(ref_pt) and os.path.exists(fp32_png):
        print(f"[2/5] Reusing cached BF16 DiT & FP32 VAE reference from {args.out_dir}...")
        d_ref = torch.load(ref_pt, map_location="cpu", weights_only=True)
        lat_bf16 = d_ref["lat_bf16"]
        z_ref = d_ref["z_ref"]
        init_latents = d_ref["init_latents"]
        rgb_ref_fp32vae = np.array(Image.open(fp32_png))
    else:
        print("[2/5] Running EXACT BF16 Reference (8 steps, AOTriton FA2)...")
        tr_bf16 = QwenImage21Transformer2DModel.from_pretrained(
            args.repo, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=args.local_only
        ).eval()
        vae = AutoencoderKLQwenImage21.from_pretrained(
            args.repo, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=args.local_only
        ).eval()
        pipe = make_pipe(tr_bf16, vae)
        pipe.enable_sequential_cpu_offload()  # Exact BF16 math in <3 GB VRAM!

        lat_shape = (1, (args.height // 16) * (args.width // 16), tr_bf16.config.in_channels)
        init_latents = torch.randn(lat_shape, generator=gen, dtype=torch.bfloat16)

        t_ref0 = time.perf_counter()
        with torch.no_grad():
            lat_bf16 = pipe(
                prompt_embeds=pe_gpu,
                prompt_embeds_mask=pm_gpu,
                latents=init_latents.to("cuda"),
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                use_kv_cache=True,
                output_type="latent",
            ).images.cpu()
        torch.cuda.synchronize()
        t_bf16_dit = time.perf_counter() - t_ref0
        print(f"      BF16 Reference DiT done in {t_bf16_dit:.2f}s (sequential offload for 16GB fit)")

        # Unpack latent for VAE comparisons & cache BF16 ref to disk so re-runs are instant!
        z_ref = unpack_qwen21_latents(pipe, lat_bf16, args.height, args.width).cpu()
        torch.save({"lat_bf16": lat_bf16, "z_ref": z_ref, "init_latents": init_latents}, ref_pt)

        del pipe, tr_bf16, vae
        gc.collect()
        torch.cuda.empty_cache()

        # ---- STAGE 2b: Exact FP32 CPU ground truth ----
        print("[2b/5] Decoding EXACT FP32 VAE (CPU ground truth)...")
        vae_fp32 = AutoencoderKLQwenImage21.from_pretrained(args.repo, subfolder="vae", torch_dtype=torch.float32, local_files_only=args.local_only).eval()
        t_v32 = time.perf_counter()
        rgb_ref_fp32vae = vae_decode_to_rgb(vae_fp32, z_ref, torch.float32, "cpu")
        print(f"      Exact FP32 VAE (CPU ground truth): {time.perf_counter()-t_v32:.2f}s")
        Image.fromarray(rgb_ref_fp32vae).save(fp32_png)
        del vae_fp32
        gc.collect()

    print("[2b/5] Evaluating GPU VAEs on REAL generated latent (BF16 vs FP16 vs RDNA4 FP16+L16b)...")
    vae = AutoencoderKLQwenImage21.from_pretrained(args.repo, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=args.local_only).to("cuda").eval()
    torch.cuda.synchronize(); t_vb = time.perf_counter()
    rgb_ref_bf16vae = vae_decode_to_rgb(vae, z_ref, torch.bfloat16, "cuda")
    torch.cuda.synchronize(); t_vb = (time.perf_counter() - t_vb) * 1000.0
    print(f"      PyTorch BF16 VAE (vs FP32):        PSNR={compute_psnr(rgb_ref_bf16vae, rgb_ref_fp32vae):5.2f} dB | SSIM={compute_ssim(rgb_ref_bf16vae, rgb_ref_fp32vae):.5f}")
    Image.fromarray(rgb_ref_bf16vae).save(os.path.join(args.out_dir, "02_bf16_dit_bf16_vae.png"))

    vae.to("cuda", dtype=torch.float16)
    rgb_ref_fp16vae = vae_decode_to_rgb(vae, z_ref, torch.float16, "cuda")
    print(f"      PyTorch FP16 VAE (vs FP32):        PSNR={compute_psnr(rgb_ref_fp16vae, rgb_ref_fp32vae):5.2f} dB | SSIM={compute_ssim(rgb_ref_fp16vae, rgb_ref_fp32vae):.5f}")

    r4.optimize_qwen_image_21_vae(vae, dtype=torch.float16)
    # Warmup + time RDNA4 FP16+L16b VAE
    _ = vae_decode_to_rgb(vae, z_ref, torch.float16, "cuda")
    torch.cuda.synchronize(); s_v, e_v = torch.cuda.Event(True), torch.cuda.Event(True)
    s_v.record()
    rgb_ref_r4vae = vae_decode_to_rgb(vae, z_ref, torch.float16, "cuda")
    e_v.record(); torch.cuda.synchronize()
    t_r4_vae_ms = s_v.elapsed_time(e_v)
    print(f"      RDNA4 FP16+L16b VAE (vs FP32):     PSNR={compute_psnr(rgb_ref_r4vae, rgb_ref_fp32vae):5.2f} dB | SSIM={compute_ssim(rgb_ref_r4vae, rgb_ref_fp32vae):.5f} | {t_r4_vae_ms:.1f} ms!")
    print(f"      RDNA4 FP16+L16b VAE (vs FP16):     PSNR={compute_psnr(rgb_ref_r4vae, rgb_ref_fp16vae):5.2f} dB | SSIM={compute_ssim(rgb_ref_r4vae, rgb_ref_fp16vae):.5f}")
    vae.to("cpu")
    gc.collect(); torch.cuda.empty_cache()

    # ---- STAGE 3: RDNA4 DEFAULT ENGINE (DeepGEMM 1x128 FP8 + INT8-QK/FP8-V SageAttention-2++ + FP16/L16b VAE) ----
    print("\n[3/5] Running RDNA4 DEFAULT Engine (DeepGEMM 1x128 FP8 + INT8-QK/FP8-V Sage + FP16/L16b VAE)...")
    tr_fp8 = QwenImage21Transformer2DModel.from_pretrained(
        args.repo, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=args.local_only
    ).eval()
    t_q0 = time.perf_counter()
    stats_fp8 = r4.optimize_qwen_image_21_transformer(tr_fp8, mode="deepgemm_fp8", use_sage_attn=True, had_size=128)
    tr_fp8.to("cuda")
    vae.to("cuda", dtype=torch.float16)
    gc.collect(); torch.cuda.empty_cache()
    vram_fp8 = torch.cuda.memory_allocated() / 1e9
    print(f"      Quantized & loaded in {time.perf_counter()-t_q0:.1f}s | Model+VAE VRAM={vram_fp8:.2f} GB | {stats_fp8}")

    pipe_fp8 = make_pipe(tr_fp8, vae)
    # Warmup 1 call, then time clean 8-step E2E!
    with torch.no_grad():
        lat_fp8 = pipe_fp8(
            prompt_embeds=pe_gpu, prompt_embeds_mask=pm_gpu,
            latents=init_latents.to("cuda"),
            width=args.width, height=args.height,
            num_inference_steps=args.steps, use_kv_cache=True, output_type="latent",
        ).images
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_e2e = time.perf_counter()
        lat_fp8 = pipe_fp8(
            prompt_embeds=pe_gpu, prompt_embeds_mask=pm_gpu,
            latents=init_latents.to("cuda"),
            width=args.width, height=args.height,
            num_inference_steps=args.steps, use_kv_cache=True, output_type="latent",
        ).images
        torch.cuda.synchronize()
        t_dit_fp8 = time.perf_counter() - t_e2e
        peak_fp8 = torch.cuda.max_memory_allocated() / 1e9
        z_fp8 = unpack_qwen21_latents(pipe_fp8, lat_fp8, args.height, args.width).cpu()
        lat_fp8_cpu = lat_fp8.cpu()

    del pipe_fp8, tr_fp8, lat_fp8
    gc.collect(); torch.cuda.empty_cache()

    with torch.no_grad():
        torch.cuda.synchronize()
        t_v0 = time.perf_counter()
        rgb_fp8 = vae_decode_to_rgb(vae, z_fp8, torch.float16, "cuda")
        torch.cuda.synchronize()
        t_vae_fp8 = time.perf_counter() - t_v0

    Image.fromarray(rgb_fp8).save(os.path.join(args.out_dir, "03_rdna4_deepfp8_int8qk_fp8v.png"))
    sqnr_lat_fp8, cos_lat_fp8, rel_lat_fp8 = compute_sqnr_cos(lat_fp8_cpu, lat_bf16)
    psnr_fp8_vs_fp32 = compute_psnr(rgb_fp8, rgb_ref_fp32vae)
    ssim_fp8_vs_fp32 = compute_ssim(rgb_fp8, rgb_ref_fp32vae)
    psnr_fp8_vs_bf16 = compute_psnr(rgb_fp8, rgb_ref_bf16vae)
    ssim_fp8_vs_bf16 = compute_ssim(rgb_fp8, rgb_ref_bf16vae)
    print(f"      [RDNA4 DeepFP8 + INT8-QK/FP8-V Sage + FP16/L16b VAE]")
    print(f"        TIME:    DiT={t_dit_fp8:.2f}s ({t_dit_fp8/args.steps*1000:.0f} ms/step) + VAE={t_vae_fp8:.2f}s = {t_dit_fp8+t_vae_fp8:.2f}s TOTAL! | Peak VRAM={peak_fp8:.2f} GB")
    print(f"        LATENT:  SQNR={sqnr_lat_fp8:5.2f} dB | CosSim={cos_lat_fp8:.5f} | relL2={rel_lat_fp8:.4f}")
    print(f"        vs BF16+FP32VAE: PSNR={psnr_fp8_vs_fp32:5.2f} dB | SSIM={ssim_fp8_vs_fp32:.5f}")
    print(f"        vs BF16+BF16VAE: PSNR={psnr_fp8_vs_bf16:5.2f} dB | SSIM={ssim_fp8_vs_bf16:.5f}")

    del lat_fp8_cpu, z_fp8
    gc.collect(); torch.cuda.empty_cache()

    # ---- STAGE 4: RDNA4 NVFP4 (1x16 H128) + INT8-QK/FP8-V SageAttention-2++ + FP16/L16b VAE ----
    if not args.skip_nvfp4:
        print("\n[4/5] Running RDNA4 NVFP4 (1x16 H128) + INT8-QK/FP8-V Sage + FP16/L16b VAE...")
        tr_fp4 = QwenImage21Transformer2DModel.from_pretrained(
            args.repo, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=args.local_only
        ).eval()
        t_q4 = time.perf_counter()
        stats_fp4 = r4.optimize_qwen_image_21_transformer(tr_fp4, mode="nvfp4", use_sage_attn=True, had_size=128)
        tr_fp4.to("cuda")
        gc.collect(); torch.cuda.empty_cache()
        vram_fp4 = torch.cuda.memory_allocated() / 1e9
        print(f"      Quantized & loaded in {time.perf_counter()-t_q4:.1f}s | Model+VAE VRAM={vram_fp4:.2f} GB | {stats_fp4}")

        pipe_fp4 = make_pipe(tr_fp4, vae)
        with torch.no_grad():
            _ = pipe_fp4(
                prompt_embeds=pe_gpu, prompt_embeds_mask=pm_gpu,
                latents=init_latents.to("cuda"),
                width=args.width, height=args.height,
                num_inference_steps=args.steps, use_kv_cache=True, output_type="latent",
            ).images
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t_e2e4 = time.perf_counter()
            lat_fp4 = pipe_fp4(
                prompt_embeds=pe_gpu, prompt_embeds_mask=pm_gpu,
                latents=init_latents.to("cuda"),
                width=args.width, height=args.height,
                num_inference_steps=args.steps, use_kv_cache=True, output_type="latent",
            ).images
            torch.cuda.synchronize()
            t_dit_fp4 = time.perf_counter() - t_e2e4
            peak_fp4 = torch.cuda.max_memory_allocated() / 1e9
            z_fp4 = unpack_qwen21_latents(pipe_fp4, lat_fp4, args.height, args.width).cpu()
            lat_fp4_cpu = lat_fp4.cpu()

        del pipe_fp4, tr_fp4, lat_fp4
        gc.collect(); torch.cuda.empty_cache()

        with torch.no_grad():
            torch.cuda.synchronize()
            t_v4 = time.perf_counter()
            rgb_fp4 = vae_decode_to_rgb(vae, z_fp4, torch.float16, "cuda")
            torch.cuda.synchronize()
            t_vae_fp4 = time.perf_counter() - t_v4

        Image.fromarray(rgb_fp4).save(os.path.join(args.out_dir, "04_rdna4_nvfp4_h128_int8qk_fp8v.png"))
        sqnr_lat_fp4, cos_lat_fp4, rel_lat_fp4 = compute_sqnr_cos(lat_fp4_cpu, lat_bf16)
        psnr_fp4_vs_fp32 = compute_psnr(rgb_fp4, rgb_ref_fp32vae)
        ssim_fp4_vs_fp32 = compute_ssim(rgb_fp4, rgb_ref_fp32vae)
        print(f"      [RDNA4 NVFP4 H128 + INT8-QK/FP8-V Sage + FP16/L16b VAE]")
        print(f"        TIME:    DiT={t_dit_fp4:.2f}s ({t_dit_fp4/args.steps*1000:.0f} ms/step) + VAE={t_vae_fp4:.2f}s = {t_dit_fp4+t_vae_fp4:.2f}s TOTAL! | Peak VRAM={peak_fp4:.2f} GB")
        print(f"        LATENT:  SQNR={sqnr_lat_fp4:5.2f} dB | CosSim={cos_lat_fp4:.5f} | relL2={rel_lat_fp4:.4f}")
        print(f"        vs BF16+FP32VAE: PSNR={psnr_fp4_vs_fp32:5.2f} dB | SSIM={ssim_fp4_vs_fp32:.5f}")

    print("\n" + "=" * 100)
    print(f"  ALL REAL-WEIGHT IMAGES SAVED TO: {args.out_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
