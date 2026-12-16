# Changelog

## [0.1.0] — 2026-12-16

First public release of **`rdna4_kernels`** — a header-only, 100% zero-VGPR-spill bare-metal HIP/ROCm C++20 kernel library and PyTorch extension (`_rdna4_ops`) purpose-built for **AMD RDNA 4 (`gfx1200` / `gfx1201`)**.

### Highlights
- **498 / 498 Compiler-Verified Zero-VGPR-Spill Kernels** (`ScratchSize [bytes/lane]: 0` verified across every benchmark & PyTorch op via `-Rpass-analysis=kernel-resource-usage`).
- **Base GEMMs (`gemm_base.hpp`):**
  - BF16 WMMA (`~75 TFLOPS`), OCP FP8 (`109–117 TFLOPS`), DeepGEMM `1×128 × 128×128` Block-Scaled FP8 (`95 TFLOPS`), and NVFP4 `1×16` E2M1 + E4M3 + Four-Over-Six (`4/6`) MAE + Per-Token `scaleA_tok[M]` (`71 TFLOPS` on 32-CU RX 9060 XT).
- **17 Fusion Levels (`L01–L17b`):**
  - `L01–L08`: Bias+Act, AdaLN-Zero Residual (Unit/PerChannel/PerToken), Dual-GEMM SwiGLU/GEGLU, 4-in-1 Pre-GEMM Norm+FWHT+Quant, QKV+QK-RMSNorm+RoPE+FWHT, Gated DeltaNet (`Qwen4-35B-A3B`), FlashAttn FP8 Prep.
  - `L09–L10`: 4-in-1 MoE Router+TopK (`E=128/256`) & Single-Launch Grouped MoE Expert SwiGLU.
  - `L11–L14`: Register-Q FlashAttention-2, Turbo SageAttention-2++ (INT8 QK + K-Smooth + H128 + FP8 V, direct BSHD-FP8 output), 7-in-1 `L13` QKV-SagePrep with permutation-invariant suffix KV caching, and `L14` GQA-Shared Split-KV FlashDecoding.
  - `L15–L16b`: Bandwidth-saturating Decode GEMV (`M=1..8`, `2.3×–6.5×` vs BF16) and Fused FP16/BF16 VAE GroupNorm+SiLU & Spatial RMSNorm+SiLU (`63.12 dB PSNR` vs FP32 VAE in `889 ms` untiled at `1024×1024`).
  - `L17–L17b`: Native **`Inkling-2-Mini` (26.4B / 3.4B active, 3× Looped MoE)** NVFP4 (`4/6` Per-Token) & OCP MXFP8 (`ue8m0`) Sparse MoE Decode with exact Softcapped SwiGLU (`4.0 / 25.0`) + GPU-grouped DSpark MTP speculative decode (`M=2..8`), hitting **`102.3 tok/s` (`M=1`) → `187.9 tok/s` (`M=4`) → `209.5 tok/s` (`M=8`)** Cold-L3 in PyTorch.
- **Drop-In PyTorch / Diffusers / Transformers Integrations:**
  - `r4.optimize_qwen_image_21_pipeline(pipe)`: **`8.58 s`** total for `1024×1024` 8-step `Qwen/Qwen-Image-2.1-Turbo` (`11.1×` vs BF16+FP32 offload, `27.92 dB PSNR` / `0.9634 SSIM`), plus `4.74 GB` Per-Token NVFP4 `4/6` mode (`0.9881` Latent CosSim) and opt-in `RDNA4AdaLNCache`.
  - `r4.load_inkling2_rdna4(...)`: Streams a 53.5 GB full-precision BF16 `Inkling-2-Mini` checkpoint layer-by-layer onto a 16 GB RX 9060 XT (`~14.6 GB` VRAM, `< 4 GB` RAM).
  - Automatic `gfx1200` / `gfx1201` architecture detection and `pip install -e . --no-build-isolation` packaging.
