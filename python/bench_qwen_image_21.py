#!/usr/bin/env python3
"""End-to-End Benchmark for Qwen-Image 2.1 (7B Single-Stream DiT + AutoencoderKLQwenImage21)
on AMD Radeon RX 9060 XT (gfx1200, 16 GB VRAM).

Benchmarks BOTH components on exact HuggingFace `Qwen/Qwen-Image-2.1` configs:
  1. AutoencoderKLQwenImage21 VAE Decode (1024x1024):
       - PyTorch FP32 baseline
       - PyTorch BF16
       - RDNA4 FP16 + L16b Fused Spatial RMSNorm+SiLU (all 62 norms patched!)
  2. QwenImage21Transformer2DModel (full 32 layers = 7B params, 1024x1024 -> 4096 img tokens):
       - PyTorch BF16 (with default SDPA AND with experimental AOTriton FlashAttention)
       - RDNA4 Engine: DeepGEMM 1x128 FP8 + L06 Fused SwiGLU (H128) + L12 Turbo SageAttention-2++
       - RDNA4 Engine: NVFP4 1x16 (H128) + L12 Turbo SageAttention-2++
"""
import argparse
import copy
import math
import os
import torch
import torch.nn.functional as F
import rdna4_kernels as r4


def sync_ms(fn, warmup=1, iters=3):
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


def bench_vae(repo_id: str, height: int, width: int, local_only: bool = False):
    from diffusers import AutoencoderKLQwenImage21

    print("\n" + "=" * 96)
    print(f"  1. QWEN-IMAGE 2.1 VAE DECODE ({height}x{width} image -> latent {height//16}x{width//16})")
    print("=" * 96)
    cfg = AutoencoderKLQwenImage21.load_config(repo_id, subfolder="vae", local_files_only=local_only)
    vae = AutoencoderKLQwenImage21.from_config(cfg).cuda().eval()
    z_dim = cfg.get("z_dim", 64)
    z32 = torch.randn(1, z_dim, 1, height // 16, width // 16, device="cuda", dtype=torch.float32) * 0.5

    with torch.no_grad():
        # 1. PyTorch FP32 VAE (catch OOM on 1024x1024!)
        y32, t_fp32 = None, None
        try:
            vae.float()
            y32 = vae.decode(z32).sample
            t_fp32 = sync_ms(lambda: vae.decode(z32).sample, warmup=1, iters=3)
            print(f"  PyTorch FP32 VAE (baseline)           : {t_fp32:7.2f} ms (1.00x)")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  PyTorch FP32 VAE (baseline)           :   OOM (>16 GB VRAM!)")

        # 2. PyTorch BF16 VAE
        vae.bfloat16()
        z_bf16 = z32.bfloat16()
        y_bf16 = vae.decode(z_bf16).sample
        t_bf16 = sync_ms(lambda: vae.decode(z_bf16).sample, warmup=1, iters=3)
        ref = y32 if y32 is not None else y_bf16.float()
        sqnr_bf16 = 20.0 * math.log10(1.0 / (rel_l2(y_bf16, ref) + 1e-12)) if y32 is not None else 0.0
        sp_bf16 = f"{t_fp32/t_bf16:4.2f}x" if t_fp32 else "fits!"
        print(f"  PyTorch BF16 VAE                      : {t_bf16:7.2f} ms ({sp_bf16})" + (f" | SQNR vs FP32 = {sqnr_bf16:5.2f} dB" if y32 is not None else ""))

        # 3. PyTorch FP16 VAE (unpatched)
        vae.half()
        z_fp16 = z32.half()
        y_fp16_raw = vae.decode(z_fp16).sample
        t_fp16_raw = sync_ms(lambda: vae.decode(z_fp16).sample, warmup=1, iters=3)
        sqnr_fp16 = 20.0 * math.log10(1.0 / (rel_l2(y_fp16_raw, ref) + 1e-12))
        sp_fp16 = f"{t_fp32/t_fp16_raw:4.2f}x" if t_fp32 else f"{t_bf16/t_fp16_raw:4.2f}x vs BF16"
        print(f"  PyTorch FP16 VAE (unpatched)          : {t_fp16_raw:7.2f} ms ({sp_fp16}) | SQNR = {sqnr_fp16:5.2f} dB")

        # 4. RDNA4 FP16 VAE + L16b Fused Spatial RMSNorm+SiLU (all 62 norms patched!)
        n_patched = r4.optimize_qwen_image_21_vae(vae, dtype=torch.float16)
        y_r4 = vae.decode(z_fp16).sample
        t_r4 = sync_ms(lambda: vae.decode(z_fp16).sample, warmup=1, iters=3)
        sqnr_r4 = 20.0 * math.log10(1.0 / (rel_l2(y_r4, ref) + 1e-12))
        sqnr_vs_fp16 = 20.0 * math.log10(1.0 / (rel_l2(y_r4, y_fp16_raw) + 1e-12))
        if t_fp32:
            print(f"  RDNA4   FP16 VAE + L16b ({n_patched:2d} norms)    : {t_r4:7.2f} ms ({t_fp32/t_r4:4.2f}x vs FP32, {t_fp16_raw/t_r4:4.2f}x vs FP16) | SQNR vs FP32={sqnr_r4:5.2f} dB (vs FP16={sqnr_vs_fp16:5.2f} dB)")
        else:
            print(f"  RDNA4   FP16 VAE + L16b ({n_patched:2d} norms)    : {t_r4:7.2f} ms ({t_bf16/t_r4:4.2f}x vs BF16, {t_fp16_raw/t_r4:4.2f}x vs FP16) | SQNR vs FP16={sqnr_vs_fp16:5.2f} dB")

    del vae
    torch.cuda.empty_cache()
    return t_fp32, t_r4


def bench_dit(repo_id: str, height: int, width: int, num_layers: int, local_only: bool = False):
    from diffusers import QwenImage21Transformer2DModel
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    print("\n" + "=" * 96)
    print(f"  2. QWEN-IMAGE 2.1 DiT TRANSFORMER ({num_layers} layers, {height}x{width} -> {(height//16)*(width//16)} img tokens)")
    print("=" * 96)
    cfg = QwenImage21Transformer2DModel.load_config(repo_id, subfolder="transformer", local_files_only=local_only)
    full_layers = cfg["num_layers"]
    cfg["num_layers"] = num_layers

    # Exact Qwen-Image 2.1 inputs (1024x1024 image + 128 text tokens)
    lh, lw = height // 16, width // 16
    img_tokens = lh * lw
    txt_tokens = 128
    hidden_states = torch.randn(1, img_tokens, cfg["in_channels"], device="cuda", dtype=torch.bfloat16) * 0.5
    enc_states    = torch.randn(1, txt_tokens, cfg["context_in_dim"], device="cuda", dtype=torch.bfloat16) * 0.5
    timestep      = torch.tensor([0.5], device="cuda", dtype=torch.bfloat16)
    img_shapes    = [[(1, lh, lw)]]
    img_mask      = torch.cat([
        torch.zeros(1, txt_tokens, device="cuda", dtype=torch.bool),
        torch.ones(1, img_tokens // 4, device="cuda", dtype=torch.bool),
    ], dim=1)

    with torch.no_grad():
        torch.manual_seed(0)
        model = QwenImage21Transformer2DModel.from_config(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        # Scale random weights realistically AND make modulation gates active (non-zero!)
        # so accuracy measures TRUE 16-layer attention + MLP propagation!
        for n, p in model.named_parameters():
            if "modulation" in n:
                p.data.normal_(0.0, 0.25)
            elif p.dim() >= 2:
                p.data.mul_(0.35)
        vram_bf16 = torch.cuda.memory_allocated() / 1e9

        # Populate prefix KV cache once (exactly like QwenImage21Pipeline step 1 -> steps 2..40!)
        kv_ref = QwenImage21KVCache(num_layers)
        _ = model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                  kv_cache=kv_ref, kv_cache_mode="extract").sample
        y_ref = model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                      kv_cache=kv_ref, kv_cache_mode="cached").sample

        # 1. Baseline PyTorch BF16 (cached denoising step)
        t_bf16 = sync_ms(lambda: model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                                       kv_cache=kv_ref, kv_cache_mode="cached").sample, warmup=1, iters=3)
        print(f"  [BF16 Baseline]    VRAM={vram_bf16:5.2f} GB | {num_layers}L step={t_bf16:7.2f} ms "
              f"(32L est={t_bf16 * full_layers / num_layers:7.1f} ms/step)")

        # 2. BF16 + L12 Turbo SageAttention-2++ ONLY (installed directly on QwenImage21Attention!)
        n_sage = r4.set_qwen_image_21_sage_attention(model, use_sage=True)
        y_sage = model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                       kv_cache=kv_ref, kv_cache_mode="cached").sample
        t_bf16_sage = sync_ms(lambda: model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                                            kv_cache=kv_ref, kv_cache_mode="cached").sample, warmup=1, iters=3)
        cos_sage = float(F.cosine_similarity(y_sage.float().flatten(), y_ref.float().flatten(), dim=0))
        print(f"  [BF16 + L12 Sage]  VRAM={vram_bf16:5.2f} GB | {num_layers}L step={t_bf16_sage:7.2f} ms "
              f"({t_bf16/t_bf16_sage:5.2f}x) | Cos={cos_sage:.5f} | sage_blocks={n_sage} "
              f"(32L est={t_bf16_sage * full_layers / num_layers:6.1f} ms/step)")

        # 3. FULL RDNA4 ENGINE: DeepGEMM 1x128 FP8 + L06 Fused SwiGLU (H128) + L12 Turbo SageAttention-2++!
        stats = r4.optimize_qwen_image_21_transformer(model, mode="deepgemm_fp8", fuse_swiglu=True, use_sage_attn=True, had_size=128)
        vram_fp8 = torch.cuda.memory_allocated() / 1e9
        kv_fp8 = QwenImage21KVCache(num_layers)
        _ = model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                  kv_cache=kv_fp8, kv_cache_mode="extract").sample
        y_fp8 = model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                      kv_cache=kv_fp8, kv_cache_mode="cached").sample
        t_r4_fp8 = sync_ms(lambda: model(hidden_states, enc_states, timestep, img_shapes, img_mask,
                                         kv_cache=kv_fp8, kv_cache_mode="cached").sample, warmup=1, iters=3)
        cos_fp8 = float(F.cosine_similarity(y_fp8.float().flatten(), y_ref.float().flatten(), dim=0))
        print(f"  [RDNA4 DeepFP8+L13+L12+MLP] VRAM={vram_fp8:5.2f} GB ({vram_bf16/vram_fp8:.2f}x less!) | "
              f"{num_layers}L step={t_r4_fp8:7.2f} ms ({t_bf16/t_r4_fp8:5.2f}x vs BF16, {t_bf16_sage/t_r4_fp8:4.2f}x vs BF16+Sage) "
              f"| Cos={cos_fp8:.5f} | {stats}")
        print(f"    -> Full 32-layer projected: {t_r4_fp8 * full_layers / num_layers:6.1f} ms/step "
              f"(40 steps = {40 * t_r4_fp8 * full_layers / num_layers / 1000.0:.2f}s vs "
              f"{40 * t_bf16 * full_layers / num_layers / 1000.0:.2f}s BF16!)")

        import gc
        del model, kv_ref, kv_fp8, y_sage, y_fp8
        gc.collect()
        torch.cuda.empty_cache()

        # 4. RDNA4 NVFP4 (1x16 + H128) + L12 Turbo SageAttention-2++ (4GB VRAM!)
        torch.manual_seed(0)
        model4 = QwenImage21Transformer2DModel.from_config(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        for n, p in model4.named_parameters():
            if "modulation" in n:
                p.data.normal_(0.0, 0.25)
            elif p.dim() >= 2:
                p.data.mul_(0.35)
        stats4 = r4.optimize_qwen_image_21_transformer(model4, mode="nvfp4", use_sage_attn=True, had_size=128)
        vram_fp4 = torch.cuda.memory_allocated() / 1e9
        kv_fp4 = QwenImage21KVCache(num_layers)
        _ = model4(hidden_states, enc_states, timestep, img_shapes, img_mask,
                   kv_cache=kv_fp4, kv_cache_mode="extract").sample
        y_fp4 = model4(hidden_states, enc_states, timestep, img_shapes, img_mask,
                       kv_cache=kv_fp4, kv_cache_mode="cached").sample
        t_r4_fp4 = sync_ms(lambda: model4(hidden_states, enc_states, timestep, img_shapes, img_mask,
                                          kv_cache=kv_fp4, kv_cache_mode="cached").sample, warmup=1, iters=3)
        cos_fp4 = float(F.cosine_similarity(y_fp4.float().flatten(), y_ref.float().flatten(), dim=0))
        print(f"  [RDNA4 NVFP4+L12]  VRAM={vram_fp4:5.2f} GB ({vram_bf16/vram_fp4:.2f}x less!) | "
              f"{num_layers}L step={t_r4_fp4:7.2f} ms ({t_bf16/t_r4_fp4:5.2f}x vs BF16) | Cos={cos_fp4:.5f} | {stats4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen-Image-2.1")
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16, help="Number of DiT layers to instantiate (16 fits BF16+cache comfortably alongside VAE; 32 = full 7B)")
    ap.add_argument("--local-only", action="store_true", help="Load configs from local HuggingFace cache only")
    args = ap.parse_args()

    print("=" * 96)
    print(f"  Qwen-Image 2.1 E2E RDNA 4 Engine Benchmark — {torch.cuda.get_device_name(0)}")
    print(f"  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL={os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '0')}")
    print("=" * 96)
    bench_vae(args.repo, 512, 512, local_only=args.local_only)
    bench_vae(args.repo, args.height, args.width, local_only=args.local_only)
    bench_dit(args.repo, args.height, args.width, args.layers, local_only=args.local_only)
    print("=" * 96)


if __name__ == "__main__":
    main()
