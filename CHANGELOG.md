# Changelog

## [0.3.0] — unreleased

INT8 engine for Qwen-Image 2.1 and Z-Image, measured against ComfyUI on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`)**.

### Added
- **`mode="int8"`** (`python/rdna4_kernels/int8.py`): 8 steps at 1024×1024 in 4.64 s, against 7.63 s with `deepgemm_fp8` (1.64×) and 5.97 s with ComfyUI + comfy-kitchen INT8 (1.29×). Mean per-step error vs BF16 0.0100, against 0.0210 and 0.0103. Peak VRAM 7.73 GB instead of 12.30 GB.
- **L18 `18_int8_fused_gemm.hpp`:** INT8 + Hadamard-256 GEMM with SwiGLU, the gated residual, or QK-norm + RoPE + quantized Q/K/V in the epilogue.
- **L19 `19_int8_transposed_attention.hpp`:** attention on K @ Q^T. V is Hadamard-rotated with one scale per 64 tokens, text tokens get one scale each. With per-channel INT8 V, near-zero attention-sink values in the text caused 15 % output error in block 0.
- The first denoising step runs the text prefix apart from the image, so the image uses the fused path (1392 ms → 608 ms against the FP8 engine).
- `benchmarks/comfyui`: same-input comparison with ComfyUI, with a per-step error that does not depend on how trajectories diverge. `python/rdna4_kernels/test_int8.py`: accuracy, edge shapes, sinks, determinism.
- `THIRD_PARTY_NOTICES.md`: L18 and L19 adapt code from comfy-kitchen (Apache-2.0).
- **ComfyUI node** (`custom_nodes/ComfyUI-CrimsonRT`): `Load Qwen-Image 2.1 (CrimsonRT INT8)`. In ComfyUI the transformer takes 4.6 s for 8 steps against 6.0 s for ComfyUI's INT8 model, at the same per-step error (0.0103). The INT8 weights are cached in `models/crimsonrt` and load in about a second; ComfyUI accounts for them like any model. Per image the whole graph takes 17.1 s against 17.8 s on a 16 GB card, because text encoding, model reloads and tiled VAE decoding dominate.
- **Z-Image / Ming-Image engine and node** (`custom_nodes/ComfyUI-CrimsonRT/z_image.py`, `Load Z-Image / Ming-Image (CrimsonRT INT8)`): Z-Image-Turbo, 8 steps at 1024×1024 in 4.09 s against 6.14 s with ComfyUI's INT8 model (1.50×) and 10.3 s with BF16. Mean error vs BF16 0.0274 against 0.0264. Per image through ComfyUI's nodes 13.6–14.3 s against 15.2–16.2 s. Any resolution and batch size; reference images and ControlNet patches use the fallback path. Ming-Image 0.1 / 0.2 Design share the transformer and load through the same node, but have not been run.
- **L18:** `int8_rms_quantize` (RMSNorm × per-channel factor → INT8) and `int8_resnorm_quantize` (post-norm residual in place, then the next pre-norm → INT8) for any width that is a multiple of 256. Between two GEMMs of a Z-Image block the hidden state is touched by one launch.
- **L19:** text-key probabilities are 16 bits wide. With the V scale of each token folded in, 8 bits left the caption rows of Z-Image-Turbo 5.6 % off; now 1.1 %. Qwen-Image 2.1 is unchanged (0.0100).
- `benchmarks/comfyui/replay.py`: records the model calls of a BF16 run and replays them on any model ComfyUI can load, with an optional FP32-arithmetic reference.

### Corrected
- The LDS race fixed in `dff066c` affected **v0.1.0–v0.1.2**. An independent run of the old kernels gave a different result in 1 of 6 pipeline runs (latent relative L2 0.0755); with the fix 6 of 6 were identical.
- The `2.2–2.6×` SageAttention speedups are against our own FlashAttention-2, not PyTorch. The README now gives the AOTriton comparison next to them.
- README Section 1 was recorded at `441d6be`, before the race fix. A new log from clean `21d62f6` is in `benchmarks/results/rx9060xt_gfx1200_qwen21_e2e_21d62f6.txt`; the 8-layer DiT and VAE timings agree within 1 %.
- The test machine has a SATA SSD, not NVMe.

### Not yet supported
- Pre-quantized files for `mode="int8"` in the diffusers path: the BF16 model is converted at every start, DiT + VAE setup took 71 s in one run. The ComfyUI node caches its INT8 weights.
- Only text-to-image at 1024×1024 has been measured for speed. Other sizes and batches of Z-Image were only checked against the fallback path.
- LoRAs in the ComfyUI nodes.

## [0.2.0] — 2026-12-16

First-image startup latency reduction, bit-exact determinism fix, and opt-in FP8 GPU text encoder on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`)**.

### Highlights
- **Pre-quantized DiT safetensors save & direct load (`save_quantized_qwen_image_21_transformer` / `load_quantized_qwen_image_21_transformer`):**
  - Eliminates online BF16→FP8 re-quantization on startup (`DiT+VAE load & setup`: `40.37 s → 18.10 s` cold NVMe / `5.59 s` OS-cached).
  - Verified bit-for-bit identical (`396/396` tensors match; `ONLINE vs PREQUANT` final latent `torch.equal=True, max_abs=0.0`).
- **Fixed LDS WAR race in `adaln_quant_{1x128_fp8,nvfp4_pertoken}` (`include/rdna4/quant_ops.hpp`, `dff066c`):**
  - Separated `sRed[8]` reuse into distinct `sMean[8]`, `sVar[8]`, `sMax[8]` arrays (zero extra barriers, zero VGPR spills), eliminating rare cross-wave spikes (`max_abs=714`) and making repeated 8-step runs 100% bit-deterministic (`torch.equal=True, max_abs=0.0`).
- **Diagnosed `encode_prompt` & added opt-in DeepGEMM FP8 GPU Text Encoder (`~9.54 GB` VRAM):**
  - Running `encode_prompt` repeatedly on CPU proved `#1 = 39.8–42.4 s` is `~30 s` lazy mmap disk paging + `~8.4–10.4 s` pure CPU compute (`#2–#5`).
  - Quantizing `Qwen3VLForConditionalGeneration` linears (342 layers, `had_size=0`) fits on GPU in `9.54 GB` resident / `9.67 GB` peak VRAM, encoding in `1.09–1.44 s` cold / `0.088–0.090 s` warm, cutting cold first-image wall-clock from `~94.6 s` → `50.95 s`.
  - Kept strictly **opt-in** (`--fp8-text-encoder` / `--quantized-te`), as 5-prompt image quality vs BF16 CPU text encoder averages `24.49 dB PSNR / 0.9144 SSIM` (`min 20.00 dB`, `max 33.87 dB`).
- **AOTriton BF16 baseline logged & README provenance audit:**
  - Added `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python/bench_qwen_image_21.py --layers 8` directly to `benchmarks/results/rx9060xt_gfx1200_qwen21_e2e.txt` (`441.97 ms` 8L / `1767.9 ms/step` 32L est vs `224.44 ms` / `897.7 ms/step`, `1.97×`).
  - Tagged all README numbers outside the two committed logs explicitly as `(separate measurement)`.

## [0.1.2] — 2026-12-16

Clean-tree benchmark verification & documentation accuracy update on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`)**.

### Changes
- **Headline & default pipeline alignment:**
  - Updated README headline to the DiT + tiled `BF16 + L16b` VAE simultaneously GPU-resident configuration (**`9.32 s`** warm / `12.72 s` cold single-shot, `7.83 GB` resident / `13.02 GB` peak VRAM, no DiT CPU offload); moved `8.58 s` (untiled FP16 VAE after releasing DiT) to a footnote with its exact condition.
  - Changed `optimize_qwen_image_21_pipeline` default `vae_dtype` to `torch.bfloat16` and added `pipe.vae.enable_tiling()` + separate `CPU text_encoder load` (`~1.05 s`) vs `CPU encode_prompt` (`~41.6–44.0 s`) timing to `python/run_qwen_image_21_turbo.py` and `examples/01_qwen_image_21_turbo.py`.
- **Full 10-benchmark suite + separate Qwen E2E raw log from clean commit (`5e1cf96`):**
  - Expanded `scripts/run_benchmarks.sh` to run all 10 C++ benchmark targets + `test_ops.py` (`benchmarks/results/rx9060xt_gfx1200.txt`, `Commit: 5e1cf96 (clean)`).
  - Added `scripts/run_qwen_e2e_bench.sh` and committed `benchmarks/results/rx9060xt_gfx1200_qwen21_e2e.txt` (`Commit: 5e1cf96 (clean)`).
  - Refreshed all README tables (including Section 5 `bench_qkv_sage_e2e` and `bench_deepgemm_fusions`) directly from the clean-commit logs.
- **Explicit slow-path & experimental reporting:**
  - Documented slow cases honestly in README: `L09` BF16 router (`0.97×` for E=128, `0.68×` for E=256), `NVFP4` linear at `M=4096` (`0.64×` vs BF16), `DeepGEMM` linear at small `N=3072` (`0.92×`), and `L15` GEMV at `M=8` DeepFP8 (`0.70×` vs WMMA).
  - Simplified Experimental `Inkling-2-Mini` section: removed the unprofiled Python-overhead claim and kernel projection table, keeping only the measured real-weights `4.7 tok/s` end-to-end result.

## [0.1.1] — 2026-12-16

Reproducibility, accuracy, and documentation audit release on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`)**.

### Fixes & Improvements
- **Fixed `examples/01_qwen_image_21_turbo.py` and README snippet for 16 GB VRAM:** Encodes prompts on CPU first and frees the ~17.5 GB Qwen2.5-VL `text_encoder` before moving only the quantized DiT + tiled `BF16 + L16b` VAE onto the GPU (avoiding both 16 GB OOM and `AutoencoderKLQwenImage21` FP16 overflow on high-contrast prompts). Verified in clean fresh processes for both `deepgemm_fp8` (`7.83 GB` resident / `13.01 GB` peak VRAM) and `nvfp4` (`4.74 GB` resident / `9.86 GB` peak VRAM).
- **Removed unverified claims & added measured metrics:**
  - Removed the `"Fits 8 GB GPUs"` claim for NVFP4; replaced with the measured `4.74 GB` resident / `9.86 GB` peak VRAM at `1024×1024`.
  - Clarified that `8.58 s` is GPU DiT + untiled FP16/L16b VAE **excluding CPU prompt encode** (`~41–42 s` on CPU).
  - Replaced the unmeasured 40-step Base `RDNA4AdaLNCache` projection with real-weight `Qwen/Qwen-Image-2.1-Turbo` measurements vs uncached output (`9.35 s → 7.65 s`, `1.22×`, `23.97 dB PSNR / 0.9303 SSIM` at `th=0.12`; `6.78 s`, `1.38×`, `22.99 dB / 0.8873 SSIM` at `th=0.30`).
- **Settled-clock FA2 vs SageAttention-2++ benchmark (`benchmarks/bench_sage_attention.cpp` & `bench_advanced_fusions.cpp`):**
  - Added `>= 1.0 s` GPU clock-settling warmup and 5× alternating-order trials reporting **median [min–max]** (`Bidir H24 S=2048` BF16 FA2 settled at `2.09 [2.08–2.12] ms`, Sage `0.94 [0.93–0.94] ms`, `2.23×`; overall `2.22×–2.64×` vs our fused BF16 FA2).
  - Updated `examples/03_dropin_linear_and_sage.py` comment to clarify `30×–54×` is against PyTorch default SDPA with AOTriton disabled (`2.22×–2.64×` vs fused BF16 FA2).
- **Reproducible benchmark suite & raw silicon log:** Added `scripts/run_benchmarks.sh` and committed unedited RX 9060 XT (`gfx1200`) output in `benchmarks/results/rx9060xt_gfx1200.txt`.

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
