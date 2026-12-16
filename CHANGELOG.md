# Changelog

## [0.1.0] — 2026-12-16

First public release of **CrimsonRT** (`rdna4_kernels`) — a header-only, zero-Triton bare-metal HIP/ROCm C++20 kernel fusion library and PyTorch inference runtime built and benchmarked on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`)** (`gfx1201` selectable via `RDNA4_GPU_TARGET=gfx1201`, untested on silicon).

### Highlights
- **End-to-End `Qwen/Qwen-Image-2.1-Turbo` (`1024×1024`, real weights + prompt):**
  - `~2×` faster per step than PyTorch ROCm AOTriton FA2 (`883.8 ms/step` vs `~1747 ms/step`), generating `1024×1024` in **`8.58 s`** total (`7.58 s` DiT + `1.00 s` FP16/L16b VAE, `13.0 GB` peak VRAM, no CPU offload) at **`27.92 dB PSNR / 0.9634 SSIM`** vs BF16+FP32 reference.
  - Ultra-low-VRAM Fused Per-Token Four-Over-Six NVFP4 `4/6` mode (`4.74 GB` model VRAM, `16.26 dB` Latent SQNR, `0.9881` Latent CosSim).
  - FP16 + 62× fused `L16b` Spatial RMSNorm+SiLU VAE: `889 ms` untiled at `1024×1024` (`1.26×` faster than PyTorch FP16, `63.12 dB PSNR` vs exact FP32 CPU VAE).
- **Block-Scaled GEMMs (`gemm_base.hpp`):**
  - BF16 WMMA, OCP FP8 (`109–117 TFLOPS`), Block-Scaled DeepGEMM `1×128 × 128×128` FP8 (`~95 TFLOPS`), and Per-Token Four-Over-Six (`4/6`) Block-Scaled NVFP4 `1×16` (`~71 TFLOPS`).
- **17 Bare-Metal Kernel Fusion Levels (`L01–L17b`):**
  - `L01–L08`: Bias+Act, AdaLN-Zero Residual (Unit/PerChannel/PerToken), Dual-GEMM SwiGLU/GEGLU, 4-in-1 Pre-GEMM Norm+FWHT+Quant, QKV+QK-RMSNorm+RoPE+FWHT, Gated DeltaNet, FlashAttn FP8 Prep.
  - `L09–L10`: 4-in-1 MoE Router+TopK (`E=128/256`) & Single-Launch Grouped MoE Expert SwiGLU.
  - `L11–L14`: Register-Q FlashAttention-2, SageAttention-2++ (`2.27×–2.75×` vs our BF16 FA2, INT8 QK + K-Smooth + H128 + FP8 V, direct BSHD-FP8 output), 7-in-1 `L13` QKV-SagePrep with permutation-invariant suffix KV caching, and `L14` GQA-Shared Split-KV FlashDecoding.
  - `L15–L16b`: Decode GEMV (`M=1..8`) and Fused FP16/BF16 VAE GroupNorm+SiLU & Spatial RMSNorm+SiLU.
  - `L17–L17b`: Native `Inkling-2-Mini` (26.4B, 3× Looped MoE) NVFP4 (`4/6` Per-Token) & OCP MXFP8 (`ue8m0`) Sparse MoE Decode with Softcapped SwiGLU (`4.0 / 25.0`), GPU-grouped `M=2..8` speculative decode (`256–295 GB/s` cold-L3 GDDR6), and a streaming `pread` BF16 → GPU quantized loader (`< 5 GB` system RAM).
