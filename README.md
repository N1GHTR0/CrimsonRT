# CrimsonRT — Bare-Metal HIP/ROCm Kernel Fusion & Inference Runtime for AMD RDNA 4 (`gfx1200`)

[![Hardware](https://img.shields.io/badge/Tested%20On-RX%209060%20XT%2016GB%20(gfx1200)-red)]()
[![ROCm](https://img.shields.io/badge/ROCm-7.1%2B%20%2F%20HIP%20C%2B%2B20-blue)]()
[![Fusions](https://img.shields.io/badge/Kernel%20Fusions-19%20Levels%20(L01--L19)-brightgreen)]()
[![Release](https://img.shields.io/badge/Release-v0.3.0-orange)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Qwen-Image-2.1-Turbo at 1024×1024 on an RX 9060 XT 16 GB: 8 denoising steps in 4.64 s with `mode="int8"`, 1.29× faster than ComfyUI with comfy-kitchen's INT8 kernels on the same card and inputs, at the same per-step error and peak VRAM (transformer only, text encoder and VAE not included).**

**CrimsonRT** (`rdna4_kernels`) is a **header-only**, **zero-Triton** bare-metal HIP/ROCm C++20 kernel fusion library and PyTorch inference runtime focused on accelerating **Image & Video Diffusion models (DiT + VAE)** on **AMD RDNA 4**. It implements **block-scaled FP8 (`1×128 × 128×128` DeepGEMM)**, **per-token Four-Over-Six NVFP4 (`1×16`)**, **SageAttention-2++**, and full-block epilogue/mega-kernel fusions (`L13 → L12 → MLP → L16/L16b VAE`) that eliminate intermediate VRAM round-trips by aliasing GEMM LDS via `__shared__ union` and executing norms, RoPE, FWHT Hadamard rotations, SwiGLU, and quantization in Wave32 registers.

- **Production Focus:** `Qwen-Image 2.1` / `Qwen-Image-2.1-Turbo` (Diffusers and ComfyUI) and `Z-Image-Turbo` (ComfyUI node, Section 0b). `mode="int8"` is the fastest and most accurate engine here; `deepgemm_fp8` stays the default because only it and `nvfp4` support pre-quantized files so far.
- **Experimental:** Bare-metal LLM & Sparse MoE decode kernels (`L07`, `L09`, `L10`, `L14`, `L17/L17b` `Inkling-2-Mini`) — see Section 7.
- **Hardware Scope & Benchmark Provenance:** Measurements below were taken on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`, ROCm 7.1/7.2)**. Sections 2–6 come directly from [benchmarks/results/rx9060xt_gfx1200.txt](benchmarks/results/rx9060xt_gfx1200.txt) (`Commit: 5e1cf96 (clean)`); Section 0 comes from [benchmarks/results/rx9060xt_gfx1200_int8_vs_comfyui.txt](benchmarks/results/rx9060xt_gfx1200_int8_vs_comfyui.txt) (`Commit: 288e202 (clean)`), Section 1 from [benchmarks/results/rx9060xt_gfx1200_qwen21_e2e.txt](benchmarks/results/rx9060xt_gfx1200_qwen21_e2e.txt) (`Commit: 441d6be (clean)`), except items explicitly marked **`(separate measurement)`** (`eval_qwen_image_21_turbo.py`, `run_inkling2.py`, and post-WAR-fix `dff066c` determinism/5-prompt check). `gfx1201` (RX 9070 / 9070 XT) targets the same Wave32 WMMA ISA (`RDNA4_GPU_TARGET=gfx1201`) but is **currently untested on silicon** — **have an RX 9070 / 9070 XT?** Run `./scripts/run_benchmarks.sh` and share your log in an Issue or PR!

---

## Comparison with Existing RDNA 4 / ROCm Stacks

| Stack / Library | Target | Engine | Block-Scaled FP8 (`1×128`) | NVFP4 (`4/6` Per-Tok) | Full-Block DiT Fusion | Native MoE Decode (`NVFP4`+`MXFP8`) | Notes |
|---|---|---|---|---|---|---|---|
| **PyTorch ROCm + AOTriton FA2** | General ROCm | AOTriton + rocBLAS | No | No | No | No | Baseline (`~1.75 s/step` on 7B DiT; BF16 DiT + VAE OOMs on 16 GB) |
| **ROCm `CK` / `AITER`** | CDNA (`gfx942`/`950`) first | ASM (CDNA) + Triton (`gfx120x`) | Triton fallback | Experimental | No | CDNA-first | Consumer `gfx1200` is secondary target |
| **`SageAttention-RDNA4` / PR #368** | `gfx1200` / `gfx1201` | HIP + Triton | No | No | Attention-only | No | Speeds up SDPA (`~1.5–3×`), typical E2E DiT step gain `~5–14%` |
| **`comfy-kitchen` HIP + ComfyUI** | `gfx11` / `gfx12` | HIP C++ | No (per-tensor FP8; INT8 + Hadamard-256 instead) | Dequantize only | Per-kernel (AdaLN, RMS+RoPE, activation+quant) | No | `739 ms/step`, 5.97 s for 8 steps on the same card; wider model and op coverage than this repo |
| **`deepseek-ai/DeepGEMM`** | NVIDIA `SM90`/`SM100` | CUDA / PTX (TMA) | CUDA-only | Blackwell-only | Partial | CUDA-only | Does not run on AMD |
| **CrimsonRT (`v0.3.0`)** | **`gfx1200`** *(tested)* / `gfx1201` *(untested)* | **Pure HIP C++ (0 Triton)** | **`106.4 TFLOPS`** | **`~71 TFLOPS`** | **Full block** (`L18→L19→L18`, or `L13→L12→MLP`) | **`L17/L17b`** *(exp.)* | **`576 ms/step`**, **4.64 s** for 8 steps with `int8` (`7.73 GB` peak) |

---

## Repository Layout (1 Header per Fusion Level)

```text
CrimsonRT/
├── include/rdna4/
│   ├── common.hpp                            # WMMA types, XOR swizzles, DPP FP8 repack, 14-op NVFP4 unpack, Wave32 FWHT
│   ├── gemm_base.hpp                         # Base GEMMs: BF16, OCP FP8, Block-Scaled DeepGEMM (1x128), Block-Scaled NVFP4 (1x16)
│   ├── 01_gemm_bias_act.hpp                  # [L01] GEMM + Bias + SiLU / GELU / ReLU² (BF16 / FP8 / NVFP4)
│   ├── 02_gemm_adaln_residual.hpp            # [L02] GEMM + Bias + AdaLN-Zero Gate (Unit/PerCh/PerTok) + Residual
│   ├── 03_gemm_swiglu.hpp                    # [L03] Fused Dual-GEMM SwiGLU / GEGLU (shared X in LDS)
│   ├── 04_pre_gemm_norm_hadamard_quant.hpp   # [L04] 4-in-1 Pre-GEMM: Res + RMSNorm/AdaLN + FWHT + Quant
│   ├── 05_gemm_qk_rmsnorm_rope_hadamard.hpp  # [L05] 4-in-1 QKV + QK-RMSNorm + RoPE (Interleaved/HalfSplit/Partial) + FWHT
│   ├── 06_gemm_swiglu_hadamard_quant.hpp     # [L06] 5-in-1 Dual-GEMM SwiGLU/GEGLU + FWHT + Dynamic Quant
│   ├── 07_gemm_gated_deltanet_proj.hpp       # [L07] 4-in-1 Gated DeltaNet: QKVZ + SiLU + Per-Head L2Norm + FWHT
│   ├── 08_gemm_qk_norm_rope_fp8_quant.hpp    # [L08] 5-in-1 FlashAttn-FP8 Prep: QKV + QK-RMSNorm + RoPE + FWHT -> Per-Head FP8
│   ├── 09_moe_router_topk_softmax.hpp        # [L09] 4-in-1 MoE Router GEMM + Softmax/Sigmoid + Wave32 Top-K + Renorm (E=128/256)
│   ├── 10_moe_grouped_expert_swiglu.hpp      # [L10] Single-Launch Grouped MoE Expert Dual-GEMM SwiGLU + FWHT + Quant
│   ├── 11_flash_attention_rdna4.hpp          # [L11] Register-Q Pipelined WMMA FlashAttention-2 (D=128, GQA/Causal)
│   ├── 12_sage_attention_rdna4.hpp           # [L12] SageAttention-2++ (INT8/FP8 QK + K-Smooth + H128 + PerCh/64x1 FP8 V)
│   ├── 13_gemm_qkv_sage_prep.hpp             # [L13] 7-in-1 QKV + QK-RMSNorm + RoPE + H128 + INT8 Q/K + 64x1 FP8 V + BHSD
│   ├── 14_flash_decoding_splitkv.hpp         # [L14] GQA-Shared Split-KV FlashDecoding (BF16 & INT8-K/FP8-V KV-Cache, Sq=1)
│   ├── 15_gemv_decode.hpp                    # [L15] Decode GEMV (M=1..8, BF16 / DeepGEMM FP8 / NVFP4 + SwiGLU)
│   ├── 16_vae_groupnorm_silu.hpp             # [L16/L16b] Fused FP16/BF16 VAE GroupNorm(G=32)+SiLU & Spatial RMSNorm+SiLU
│   ├── 17_inkling2_moe_nvfp4_mxfp8.hpp       # [L17/L17b] Native Inkling-2-Mini NVFP4 (4/6) & MXFP8 (ue8m0) Direct + Grouped MoE
│   ├── 18_int8_fused_gemm.hpp                # [L18] INT8+H256 GEMM; SwiGLU / residual / QK-norm+RoPE+quantized Q,K,V in the epilogue
│   ├── 19_int8_transposed_attention.hpp      # [L19] INT8 attention on K @ Q^T, rotated V, per-token scales for text
│   └── quant_ops.hpp                         # DeepGEMM FP8, Per-Token NVFP4 (4/6), FWHT, AdaLN-Quant & SwiGLU-Quant Ops
├── csrc/rdna4_ops.hip, int8_ops.hip          # PyTorch C++/HIP extensions (_rdna4_ops, _int8_ops)
├── python/
│   ├── build_ext.py                          # Direct hipcc builder + kernel resource checker
│   ├── bench_qwen_image_21.py                # End-to-End Qwen-Image 2.1 DiT + VAE benchmark
│   ├── run_qwen_image_21_turbo.py            # 16 GB GPU-resident Qwen-Image-2.1-Turbo generator (CPU encode + tiled BF16 VAE)
│   ├── eval_qwen_image_21_turbo.py           # Real-weights 1024x1024 PSNR/SSIM/SQNR eval
│   ├── bench_inkling2_e2e.py                 # Cold-L3 Inkling-2-Mini microbenchmark
│   ├── run_inkling2.py                       # Streaming BF16 -> NVFP4/MXFP8 Inkling-2-Mini runner
│   └── rdna4_kernels/                        # PyTorch/Diffusers/Transformers integrations
├── scripts/
│   ├── run_benchmarks.sh                     # One-command runner for all 10 C++ benchmarks + PyTorch ops
│   └── run_qwen_e2e_bench.sh                 # Reproducible Qwen-Image-2.1-Turbo E2E log collector
├── custom_nodes/ComfyUI-CrimsonRT/           # ComfyUI nodes: Qwen-Image 2.1 and Z-Image / Ming-Image on the INT8 engine
├── examples/                                 # Minimal runnable usage examples
├── benchmarks/                               # C++/HIP benchmark suite, comfyui/ comparison, raw results/ logs
├── CMakeLists.txt
├── pyproject.toml
└── CHANGELOG.md
```

---

## Silicon Benchmarks — AMD Radeon RX 9060 XT 16 GB (`gfx1200`)

Sections 2–6 come directly from [benchmarks/results/rx9060xt_gfx1200.txt](benchmarks/results/rx9060xt_gfx1200.txt) (`5e1cf96 (clean)`). Section 0 comes from [benchmarks/results/rx9060xt_gfx1200_int8_vs_comfyui.txt](benchmarks/results/rx9060xt_gfx1200_int8_vs_comfyui.txt) (`Commit: 288e202 (clean)`), Section 1 from [benchmarks/results/rx9060xt_gfx1200_qwen21_e2e.txt](benchmarks/results/rx9060xt_gfx1200_qwen21_e2e.txt) (`441d6be (clean)`), with out-of-log evaluations explicitly tagged **`(separate measurement)`**.

### 0. INT8 engine vs ComfyUI + comfy-kitchen (`Qwen-Image-2.1-Turbo`, `1024×1024`, 8 steps, CFG 1)

Same card, prompt embeddings, noise and sigma schedule. Transformer only. Each round is the median of five warm runs, the engines alternate, and the table shows the median of three rounds. Reproduce with [benchmarks/comfyui](benchmarks/comfyui).

| | CrimsonRT `int8` | ComfyUI `d01a947` + comfy-kitchen `0.2.44` INT8 | CrimsonRT `deepgemm_fp8` |
|---|---:|---:|---:|
| 8 steps (range over rounds) | **4.64 s** (4.63–4.65) | 5.97 s (5.94–5.98) | 7.63 s |
| First step | **608 ms** | 797 ms | 1392 ms |
| Other steps | **576 ms** | 739 ms | 890 ms |
| Peak VRAM | 7.73 GB | 7.72 GB | 12.30 GB |
| Mean per-step error vs BF16 | 0.0100 | 0.0103 | 0.0210 |

- **Error** is the relative L2 distance to the BF16 velocity when every step starts from the BF16 trajectory, averaged over 5 prompts × 8 steps. ComfyUI's own BF16 model scores 0.0055 in this test *(separate measurement)*, which is the floor. PSNR of final images is not used: tiny early differences can lead to a different, equally good picture.
- **Where the speed comes from:** single kernels are on par with comfy-kitchen. The gain is from fusion: Q, K and V leave the GEMM as quantized attention operands, and SwiGLU and the residual run in the epilogue.
- **Settings:** ComfyUI ran with `--gpu-only`, called from Python without its server. The default settings, `--highvram`, `--enable-dynamic-vram` and `--use-ck-attention` were no faster. Its official INT8 model keeps BF16 attention in block 0.
- **Scope:** measured for text-to-image at 1024×1024 only. Reference images, padded batches and token counts that are not a multiple of 64 use a slower path. The diffusers engine is for hidden size 4096 with 128-dim heads; the kernels take any width that is a multiple of 256.
- **ComfyUI:** the same engine is available as a node, see [custom_nodes/ComfyUI-CrimsonRT](custom_nodes/ComfyUI-CrimsonRT). Inside ComfyUI the transformer takes 4.6 s against 6.0 s; per image the whole graph takes 17.1 s against 17.8 s, because text encoding, model reloads and tiled VAE decoding dominate on 16 GB *(separate measurement)*.
- **Credit:** the INT8 format, the GEMM schedule and the transposed attention are adapted from comfy-kitchen, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### 0b. INT8 engine vs ComfyUI + comfy-kitchen (`Z-Image-Turbo`, `1024×1024`, 8 steps, CFG 1)

Both run inside ComfyUI `d01a947` with `--gpu-only`; CrimsonRT is the node in [custom_nodes/ComfyUI-CrimsonRT](custom_nodes/ComfyUI-CrimsonRT). Transformer only, median of three alternating rounds, from [benchmarks/results/rx9060xt_gfx1200_zimage_vs_comfyui.txt](benchmarks/results/rx9060xt_gfx1200_zimage_vs_comfyui.txt) (`33dd910 (clean)`).

| | CrimsonRT node | ComfyUI + comfy-kitchen `0.2.44` INT8 | ComfyUI BF16 |
|---|---:|---:|---:|
| 8 steps (range over rounds) | **4.09 s** (4.09–4.13) | 6.14 s (6.06–6.14) | 10.3 s |
| Per step | **511 ms** | 767 ms | 1255 ms |
| Peak VRAM | 6.82 GB | 6.82 GB | 13.01 GB |
| Mean error vs BF16 (40 calls) | 0.0274 | 0.0264 | 0 |
| Mean error vs FP32 arithmetic (16 calls) | 0.0334 | 0.0325 | 0.0166 |

- **Speed:** 1.50× over ComfyUI's INT8 model, 2.5× over BF16.
- **Error:** ComfyUI's INT8 model is about 4 % closer to the reference than this engine. Both are dominated by the INT8 linear layers: with exact attention this engine scores 0.0246 vs BF16 *(separate measurement)*. Z-Image is far more sensitive than Qwen-Image 2.1: BF16 itself is 0.0166 away from the same weights run in FP32.
- **Whole graph per image** (text encode + KSampler + VAE decode through ComfyUI's nodes, files in the page cache): 13.6–14.3 s against 15.2–16.2 s with ComfyUI's INT8 model and 24.1 s with BF16 *(separate measurement)*. VAE decoding takes 6.7 s of that in all three.
- **Ming-Image 0.1 / 0.2 Design** have the same transformer (width 3840, 30 heads, 30 layers) and load through the same node. They have not been run here.

### 1. End-to-End `Qwen/Qwen-Image-2.1` & `Qwen/Qwen-Image-2.1-Turbo` (`1024×1024`, FP8 / NVFP4 engines)

*(PyTorch `2.13.0+rocm7.1`, Diffusers `0.44.0.dev0`, RX 9060 XT 16 GB. Running CPU `encode_prompt` repeatedly shows `#1 = 39.8–42.4 s` is `~30 s` lazy mmap disk paging + `8.4–10.4 s` pure CPU compute (`#2–#5`).)*

| Run | Baseline (Same Hardware) | CrimsonRT | Speedup | Quality / Measured VRAM |
|---|---|---|---|---|
| **AOTriton BF16 DiT vs CrimsonRT (`bench_qwen_image_21.py --layers 8`)** | `441.97 ms` (8L) / `1767.9 ms/step` *(32L est., AOTriton FA2)* | **`224.44 ms`** (8L) / **`897.7 ms/step`** *(32L est., DeepFP8+L13+L12+MLP)* | **`1.97×`** vs AOTriton | `2.02 GB` vs `3.84 GB` (8L), `Cos 0.99999` (random weights) |
| **First-Image Cold Wall-Clock — BEFORE (CPU BF16 TE + online FP8 DiT)** | `~94.6 s` cold disk *(v0.1.2)* / `78.53 s` partial OS cache *(TE `25.1 s` + DiT/VAE `40.4 s` + GPU `12.8 s`)* | — | Baseline | `7.83 GB` resident / `13.02 GB` peak VRAM; `9.35 s` warm GPU DiT+VAE |
| **First-Image — AFTER Step 1 (CPU BF16 TE + pre-quantized FP8 DiT `.safetensors`)** | `40.37 s` online DiT+VAE setup | **`18.10 s`** cold SATA SSD (`5.59 s` OS-cached) DiT+VAE setup · **`73.79 s`** total *(w/ `42.5 s` cold CPU TE)* | `2.2×–3.4×` faster DiT load | **Bit-exact** vs online DiT (`torch.equal=True, max_abs=0.0` after `dff066c` WAR fix, *separate measurement*) |
| **First-Image — AFTER Step 2 (Opt-in Pre-quantized FP8 GPU TE + pre-quantized FP8 DiT)** | `~94.6 s` cold baseline | **`50.95 s`** cold total *(GPU FP8 TE load `23.20 s` + **GPU encode `1.09 s`** / `0.089 s` warm + DiT load `15.29 s` + GPU `11.20 s` cold / **`9.23 s`** warm)* | **`1.86×`** cold first image (`~95×` warm encode) | TE `9.54 GB` resident / `9.67 GB` peak; **opt-in only** (5-prompt vs BF16 TE: `24.49 dB` mean PSNR / `0.9144` SSIM, `min 20.00 dB`, *post-fix separate measurement*) |
| **`Qwen-Image-2.1-Turbo` Low-VRAM (`nvfp4`, Per-Token `4/6` + H128 + tiled BF16/L16b VAE)** | `~15.0 s` *(AOTriton BF16 + FP16 VAE est.)*² | **`13.72 s`** warm / **`19.59 s`** cold GPU (`103.18 s` cold total w/ online quant) | Lower VRAM footprint | **`4.74 GB` resident / `9.87 GB` peak VRAM**; `16.26 dB` Latent SQNR, `0.8824 SSIM` *(separate measurement via `eval_qwen_image_21_turbo.py`)* |
| **`AutoencoderKLQwenImage21` VAE `1024×1024` (untiled)** | `1117.6 ms` *(PyTorch FP16)* / `1125.8 ms` *(BF16)* / **OOM** *(GPU FP32)* | **`878.2 ms`** *(FP16 + 62× L16b; `11.74 GB` peak alone)* | **`1.27×`** vs PyTorch FP16 | Real photo latent: `889.3 ms`, **`63.12 dB PSNR` / `0.99976 SSIM`** vs CPU FP32 *(separate measurement via `eval_qwen_image_21_turbo.py`)* |
| **Opt-in `RDNA4AdaLNCache` (`Qwen-Image-2.1-Turbo`, 8 steps, warm)** | `9.34 s` *(uncached warm DeepFP8 + tiled BF16/L16b VAE)* | **`7.65 s`** (`th=0.12`, `2/7` hits) / **`6.78 s`** (`th=0.30`, `3/7` hits) | **`1.22×` / `1.38×`** vs uncached | vs Uncached: **`26.30 dB` / `0.9433 SSIM`** (`th=0.12`) · **`22.50 dB` / `0.8825 SSIM`** (`th=0.30`) |

*¹ Untiled FP16/L16b VAE footnote (separate measurement via `eval_qwen_image_21_turbo.py`, which frees the DiT before decoding): warm GPU time is **`8.58 s`** (`7.58 s` DiT + `1.00 s` untiled FP16/L16b VAE, `12.99 GB` peak, **`27.92 dB PSNR` / `0.9634 SSIM`** vs exact BF16 DiT + FP32 CPU VAE). Untiled `1024×1024` VAE alone peaks at `11.74 GB`, and `AutoencoderKLQwenImage21` overflows FP16 (`>65504`) on bright/high-contrast prompts; therefore `optimize_qwen_image_21_pipeline` defaults to `vae_dtype=torch.bfloat16` and `run_qwen_image_21_turbo.py` enables `pipe.vae.enable_tiling()` so DiT and VAE stay simultaneously resident on 16 GB VRAM.*
*² Ground-truth accuracy reference for `Qwen-Image-2.1-Turbo` (separate measurement) was generated on this 16 GB card using exact BF16 DiT with sequential CPU offload (`51.6 s`) + exact FP32 VAE on CPU (`43.9 s`) = `95.5 s`.*

### 2. Fused vs Unfused Kernels (`L01–L11`, `bench_all_fusions` & `bench_advanced_fusions`)

| Level | Kernel | Shape / Config | Unfused | Fused | Speedup | Effective Perf |
|---|---|---|---:|---:|---:|---:|
| **L01** | `01_gemm_bias_act` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, GELU | `1.89 / 1.18 / 2.06 ms` | `1.62 / 0.96 / 1.77 ms` | `1.16× / 1.23× / 1.16×` | `63.6 / 107.4 / 58.3 TFLOPS` |
| **L02** | `02_gemm_adaln_residual` (BF16 / FP8 / NVFP4) | `4096×4096×4096`, AdaLN+Res | `2.73 / 1.71 / 2.64 ms` | `2.41 / 1.60 / 2.25 ms` | `1.13× / 1.07× / 1.18×` | `57.1 / 86.2 / 61.2 TFLOPS` |
| **L03** | `03_gemm_swiglu` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, SwiGLU | `3.47 / 2.04 / 3.66 ms` | `3.01 / 1.77 / 3.44 ms` | `1.15× / 1.15× / 1.06×` | `68.4 / 116.3 / 60.0 TFLOPS` |
| **L04** | `04_pre_gemm_norm_hadamard_quant` (BF16 / FP8 / NVFP4) | `4096×4096`, Res+Norm+FWHT+Quant | `1.25 / 1.22 / 1.13 ms` | `0.69 / 0.43 / 0.39 ms` | `1.81× / 2.84× / 2.87×` | `273–291 GB/s` |
| **L05** | `05_gemm_qk_rmsnorm_rope_hadamard` (BF16 / FP8) | `4096×9216×3072`, Int-RoPE+H128 | `4.58 / 3.18 ms` | `3.45 / 2.17 ms` | `1.33× / 1.46×` | `67.2 / 106.7 TFLOPS` |
| **L06** | `06_gemm_swiglu_hadamard_quant` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, SwiGLU+FWHT+Q | `3.83 / 2.47 / 4.11 ms` | `3.07 / 1.87 / 3.47 ms` | `1.25× / 1.32× / 1.18×` | `67.2 / 110.1 / 59.4 TFLOPS` |
| **L07** | `07_gemm_gated_deltanet_proj` (BF16 / FP8 / NVFP4) | `4096×6144×3072`, QKVZ+SiLU+L2+H128 | `3.06 / 2.15 / 3.33 ms` | `2.30 / 1.43 / 2.70 ms` | `1.33× / 1.51× / 1.23×` | `67.2 / 108.3 / 57.3 TFLOPS` |
| **L08** | `08_gemm_qk_norm_rope_fp8_quant` (BF16 / FP8) | `4096×9216×3072`, 5-in-1→FP8 | `4.92 / 3.61 ms` | `3.54 / 2.26 ms` | `1.39× / 1.59×` | `65.6 / 102.5 TFLOPS` |
| **L09** | `09_moe_router_topk_softmax` (BF16 `E=128` / BF16 `E=256` / FP8 `E=256`) | `4096×E×K`, Sigmoid/Softmax+Top8 | `0.123 / 0.198 / 0.133 ms` | `0.127 / 0.291 / 0.131 ms` | **`0.97×` / `0.68×`** / `1.01×` | `25.4 / 29.5 / 65.4 TFLOPS` *(BF16 slower than unfused)* |
| **L10** | `10_moe_grouped_expert_swiglu` (BF16 / FP8) | 64 experts, 4096 tok, `N=1024, K=2048` | `4.08 / 2.78 ms` | `2.94 / 1.42 ms` | `1.39× / 1.96×` | `11.6 / 24.2 TFLOPS` (1 launch vs 131) |
| **L11** | `11_flash_attention_rdna4` (Bidir / Causal / Long) | `H24 S=2048` / `H32:8 S=2048` / `H24 S=4096` | `4.18 / 5.16 / 13.07 ms` | `2.10 / 1.85 / 8.21 ms` | `1.99× / 2.79× / 1.59×` | `24.6 / 18.5 / 25.1 TFLOPS` |

#### PyTorch Drop-In Linear Regimes (`python/rdna4_kernels/test_ops.py`) — Fast & Slow Cases

| Op & Shape | vs PyTorch BF16 `nn.Linear` | `rel_L2` / `CosSim` | Notes |
|---|---:|---:|---|
| `DeepGEMM Linear 4096×3072×3072` | `0.988 ms → 1.069 ms` (**`0.92×`**, slower) | `0.0363` / `0.99934` | Unfused input quant overhead outweighs FP8 gain on smaller square `N=3072` |
| `DeepGEMM Linear 4096×12288×3072` | `4.929 ms → 3.666 ms` (**`1.34×`**) | `0.0363` / `0.99934` | Wider `N=12288` amortizes quant + wins cleanly |
| `DeepGEMM Linear 1×12288×4096` | `0.379 ms → 0.166 ms` (**`2.28×`**) | `0.0356` / `0.99937` | Bandwidth-bound decode (`M=1`) |
| `NVFP4 H128 Linear 4096×3072×3072` | `1.028 ms → 1.603 ms` (**`0.64×`**, slower) | `0.1247` / `0.99224` | Compute-bound large-M: software NVFP4 unpack + H128 is slower than BF16 (tradeoff for VRAM) |
| `NVFP4 H128 Linear 1×12288×4096` | `0.384 ms → 0.063 ms` (**`6.09×`**) | `0.1235` / `0.99237` | Decode GEMV (`M=1`, 28 MB L3-resident weight) |

### 3. Block-Scaled Quantization Accuracy vs Exact FP32 (`bench_quant_accuracy`, `M=1024, N=1024, K=3072`)

| Format | Clean Gaussian `rel_L2` | Clean `CosineSim` | 15× Outlier `rel_L2` | 15× Outlier `SQNR` | 15× Outlier `CosineSim` |
|---|---:|---:|---:|---:|---:|
| **BF16 GEMM** | `0.287%` | `0.999996` | `0.287%` | `50.84 dB` | `0.999996` |
| Per-Tensor FP8 (no block scale) | `3.751%` | `0.999296` | `3.759%` | `28.50 dB` | `0.999293` |
| **DeepGEMM `1×128` FP8** | `3.689%` | `0.999319` | `3.089%` | `30.20 dB` | `0.999523` |
| **NVFP4 `1×16` E2M1 + E4M3** | `13.41%` | `0.991005` | `13.24%` | `17.56 dB` | `0.991244` |

### 4. SageAttention-2++ (`bench_sage_attention`) vs Our BF16 FlashAttention-2

#### Quality Ablation vs Exact FP64-Accumulated FP32 (Outlier-Heavy Q/K/V, `S=512, H=8, D=128`)

| Attention Variant | Bidir `rel_L2` | Bidir `SQNR` | Bidir `CosSim` | Causal `rel_L2` | Causal `SQNR` | Causal `CosSim` |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 FlashAttention-2** | `3.97%` | `28.01 dB` | `0.99921` | `2.83%` | `30.96 dB` | `0.99960` |
| INT8 QK (Plain) + `64×1` FP8 V | `18.83%` | `14.50 dB` | `0.98226` | `16.31%` | `15.75 dB` | `0.98671` |
| INT8 QK (`+ K-Smooth`) + `64×1` FP8 V | `6.18%` | `24.18 dB` | `0.99809` | `5.08%` | `25.88 dB` | `0.99871` |
| **INT8 QK (`+ K-Smooth + H128`) + `64×1` FP8 V** | **`4.76%`** | **`26.44 dB`** | **`0.99887`** | **`4.06%`** | **`27.83 dB`** | **`0.99918`** |
| **INT8 QK (`+ K-Smooth + H128`) + PerCh FP8 V** | **`5.07%`** | **`25.90 dB`** | **`0.99871`** | **`4.21%`** | **`27.51 dB`** | **`0.99911`** |

#### Speed vs Our BF16 FlashAttention-2 (`D = 128`, `>= 1.0 s` clock-settling warmup, 5× alternating-order trials, `median [min–max]`)

> These ratios are against our own `L11`, with constant-filled inputs and without the Q/K/V quantization time. PyTorch's AOTriton BF16 attention is ~1.5× faster than `L11`; for a full call on random data (`H24 S4096`) `L12` takes 5.06 ms and AOTriton 5.43 ms. `L19` needs 2.47 ms and is also more accurate, so prefer `int8_attention` for non-causal attention *(separate measurement)*.

| Config | BF16 FA2 (`L11`) | Sage INT8 + `64×1` BlkV | **Sage INT8 + PerChV** | Speedup vs FA2 (Med) | FP8 + PerChV |
|---|---:|---:|---:|---:|---:|
| **Bidir `H24:24, S=2048`** | `2.09 [2.08–2.12] ms (24.7 T)` | `0.97 [0.96–0.97] ms (53.2 T)` | **`0.93 [0.93–0.94] ms (55.4 T)`** | **`2.25×`** | `0.93 [0.92–0.93] ms (55.5 T)` |
| **Causal `H32:8, S=2048`** | `1.77 [1.76–1.79] ms (19.4 T)` | `0.73 [0.72–0.75] ms (46.8 T)` | **`0.72 [0.71–0.73] ms (47.6 T)`** | **`2.46×`** | `0.72 [0.71–0.72] ms (47.6 T)` |
| **Bidir `H24:24, S=4096`** | `7.69 [7.61–7.76] ms (26.8 T)` | `3.63 [3.59–3.64] ms (56.7 T)` | **`3.44 [3.44–3.50] ms (59.9 T)`** | **`2.23×`** | `3.57 [3.57–3.57] ms (57.7 T)` |
| **Causal `H32:8, S=4096`** | `6.48 [6.37–6.53] ms (21.2 T)` | `2.63 [2.62–2.65] ms (52.2 T)` | **`2.52 [2.49–2.54] ms (54.5 T)`** | **`2.57×`** | `2.51 [2.51–2.59] ms (54.8 T)` |
| **Bidir `H24:24, S=8192`** | `30.80 [30.21–31.26] ms (26.8 T)` | `14.22 [14.18–14.26] ms (58.0 T)` | **`13.71 [13.69–13.74] ms (60.1 T)`** | **`2.25×`** | `14.02 [13.98–14.03] ms (58.8 T)` |
| **Causal `H32:8, S=8192`** | `25.17 [24.92–25.74] ms (21.8 T)` | `9.89 [9.88–9.91] ms (55.6 T)` | **`9.52 [9.50–9.59] ms (57.7 T)`** | **`2.64×`** | `9.77 [9.76–9.80] ms (56.3 T)` |

*(Note: Against PyTorch ROCm 7.1's default math/unfused SDPA when experimental AOTriton is disabled, `S=4096` runs ~30×–54× faster; against our own fused BF16 FlashAttention-2 above, the settled algorithmic/quantization speedup is **2.23×–2.64×**.)*

### 5. Attention Block (`L13 7-in-1 → L12`) & DeepGEMM Fusions (`bench_qkv_sage_e2e`, `bench_deepgemm_fusions`)

| Kernel / Pipeline | Shape | Latency | Effective Perf | Reference Comparison |
|---|---|---:|---:|---|
| **`L13 (7-in-1) + L12` Bidir DiT** | `H24:24, S=4096, K=3072` | `6.387 ms` | `100.5 TFLOPS` (L13) | `2.38×` vs our BF16-FA2 pipeline (`15.196 ms`) / `1.07×` vs unfused Sage |
| **`L13 (7-in-1) + L12` Causal LLM** | `H32:8, S=4096, K=4096` | `5.157 ms` | `95.5 TFLOPS` (L13) | `2.67×` vs our BF16-FA2 pipeline (`13.787 ms`) / `1.04×` vs unfused Sage |
| **`L13 (7-in-1) + L12` Bidir DiT (2K)** | `H24:24, S=2048, K=3072` | `2.202 ms` | `105.9 TFLOPS` (L13) | `2.01×` vs our BF16-FA2 pipeline (`4.437 ms`) / `1.18×` vs unfused Sage |
| **`L13 (7-in-1) + L12` Causal LLM (2K)** | `H32:8, S=2048, K=4096` | `1.906 ms` | `101.8 TFLOPS` (L13) | `2.82×` vs our BF16-FA2 pipeline (`5.372 ms`) / `1.15×` vs unfused Sage |
| **`BASE` DeepGEMM FP8** | `4096×12288×3072` | `2.907 ms` | `106.4 TFLOPS` | `1×128 × 128×128` block-scaled |
| **`L01` DeepGEMM Bias+SiLU** | `4096×12288×3072` | `3.375 ms` | `91.6 TFLOPS` | `rel_L2 = 0.00166` |
| **`L02` DeepGEMM AdaLN+Residual** | `4096×3072×3072` | `0.906 ms` | `85.3 TFLOPS` | `rel_L2 = 0.00164` |
| **`L06` DeepGEMM SwiGLU+H128→FP8** | `4096×8192×3072` | `5.839 ms` | `70.6 TFLOPS` | Dual-GEMM, `rel_L2 = 0.0260` |
| **`L13` DeepGEMM QKV-SagePrep** | `4096×9216×3072` | `2.662 ms` | `87.1 TFLOPS` | `Q_relL2 = 0.00653, V_relL2 = 0.02515` |

### 6. Decode Kernels: `L14` Split-KV, `L15` Decode GEMV, & `L16` VAE GroupNorm+SiLU

- **`L14` GQA-Shared Split-KV FlashDecoding (`bench_flash_decoding`, `Sq=1, D=128`):**
  - `B=1, GQA 32:8, S=16K`: `0.257 ms` BF16 (`261.0 GB/s`, `22.87×`) / **`0.212 ms`** INT8-K/FP8-V (`27.79×` vs our naive single-CTA non-split BF16 reference `5.878 ms`).
  - `B=1, GQA 32:8, S=32K`: `0.524 ms` BF16 (`256.0 GB/s`, `24.75×`) / **`0.423 ms`** INT8-K/FP8-V (`30.66×` vs our naive single-CTA reference `12.976 ms`).
- **`L15` Decode GEMV (`bench_gemv_decode`, `N=12288, K=4096`):**
  - `M=1` **BF16 GEMV (100 MB, cold L3):** `0.319 ms` (`315.9 GB/s`, `1.21×` vs `smallM_32` WMMA).
  - `M=1` **DeepGEMM FP8 GEMV (50 MB, partial L3):** `0.110 ms` (`456.0 GB/s` with L3 reuse, `2.89×` vs BF16 GEMV).
  - `M=1` **NVFP4 `1×16` GEMV (28 MB, L3-resident inside 32 MB L3):** `0.047 ms` (`608.2 GB/s` L3-warm, `6.85×` vs BF16 GEMV).
  - `M=1` **Fused Dual-GEMV SwiGLU (200 / 100 / 56 MB, all > 32 MB cold L3):** `BF16 = 0.645 ms (311.9 GB/s)` | `DeepFP8 = 0.322 ms (312.3 GB/s)` | `NVFP4 = 0.185 ms (305.3 GB/s)`.
  - *Slow case (`M=8` DeepFP8 GEMV):* `0.229 ms` (`0.70×` vs `smallM_32` WMMA `0.160 ms`) — at `M >= 8`, WMMA is faster than GEMV.
- **`L16` Fused FP16/BF16 VAE `GroupNorm(G=32)+SiLU` (`bench_vae_groupnorm`):**
  - `128×128` (`C=512`): `0.760 ms → 0.058 ms` (`13.10×`, L3-resident) | `512×512` (`C=256`): `6.067 ms → 1.372 ms` (`4.42×`, `293.6 GB/s`) | `1024×1024` (`C=128`): `12.115 ms → 2.754 ms` (`4.40×`, `292.4 GB/s`, `58.5 dB` SQNR vs FP32).

### 7. Experimental: LLM & Sparse MoE Kernels (`L17 / L17b` `Inkling-2-Mini` 26.4B)

> **Experimental status:** CrimsonRT's primary focus is Diffusion (DiT + VAE). The Sparse MoE kernels (`L09`, `L10`, `L17/L17b`) and `Inkling-2-Mini` loader are provided as experimental bare-metal building blocks.

- **Real-Weights End-to-End HF Run (`python/run_inkling2.py` on RX 9060 XT 16 GB, *separate measurement*):**
  - Streams a **53.5 GB full-precision BF16** `Inkling-2-Mini` (26.4B / 3.4B active, 3× Looped Core, 128-expert Top-8) checkpoint layer-by-layer (`pread`, `< 5.1 GB` system RAM) into **`15.0 GB` VRAM** (`16.38 GB` peak, all 24 MoE layers quantized to Per-Token Four-Over-Six NVFP4 + 145 DeepGEMM FP8 linears + exact Softcapped SwiGLU `4.0 / 25.0`).
  - Measured end-to-end generation speed via `transformers` `model.generate()`: **`4.7 tok/s`** (`210 ms/tok`).

---

## Quick Start

### Install & Reproducible Benchmarks
```bash
# 1. Install PyTorch extension (auto-detects gfx1200; override with RDNA4_GPU_TARGET=gfx1201)
pip install -e . --no-build-isolation

# 2. Reproduce all 10 C++ benchmarks + PyTorch ops & save raw log (great for RX 9070 XT gfx1201 reports!)
./scripts/run_benchmarks.sh

# 3. Reproduce Qwen-Image-2.1-Turbo E2E benchmark log (requires Qwen/Qwen-Image-2.1-Turbo weights)
./scripts/run_qwen_e2e_bench.sh

# 4. Run Standalone Examples
python examples/01_qwen_image_21_turbo.py    # 1024x1024 Qwen-Image-2.1-Turbo on 16 GB VRAM
python examples/03_dropin_linear_and_sage.py
python examples/02_inkling2_mini_26b.py      # Experimental: 26.4B Inkling-2-Mini in 15 GB VRAM
```

### PyTorch / Diffusers Usage (`Qwen-Image-2.1-Turbo` on 16 GB VRAM)
```python
import gc, os
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import torch
from diffusers import QwenImage21Pipeline
import rdna4_kernels as r4

repo = "Qwen/Qwen-Image-2.1-Turbo"
prompt = "A cinematic photograph of a neon-lit cyberpunk street in Tokyo after rain, 85mm lens"

# 1. Encode prompt on CPU and free the ~17.5 GB text_encoder before using the 16 GB GPU
pipe_te = QwenImage21Pipeline.from_pretrained(repo, transformer=None, vae=None, dtype=torch.bfloat16)
with torch.no_grad():
    prompt_embeds, prompt_embeds_mask, _ = pipe_te.encode_prompt(prompt=prompt, device=torch.device("cpu"))
del pipe_te; gc.collect()

# 2. Load DiT + VAE only, optimize with CrimsonRT (defaults to BF16+L16b VAE), enable tiling, move to GPU
pipe = QwenImage21Pipeline.from_pretrained(repo, text_encoder=None, dtype=torch.bfloat16)
r4.optimize_qwen_image_21_pipeline(pipe, mode="int8")  # or "deepgemm_fp8", "nvfp4"
pipe.vae.enable_tiling()
pipe.to("cuda")

with torch.no_grad():
    image = pipe(
        prompt_embeds=prompt_embeds.to("cuda", dtype=torch.bfloat16),
        prompt_embeds_mask=prompt_embeds_mask.to("cuda") if prompt_embeds_mask is not None else None,
        width=1024, height=1024, num_inference_steps=8, use_kv_cache=True,
    ).images[0]
image.save("output_qwen21_turbo.png")
```

### Header-Only C++ Usage
```cpp
#include "rdna4/05_gemm_qk_rmsnorm_rope_hadamard.hpp"
#include "rdna4/06_gemm_swiglu_hadamard_quant.hpp"
#include "rdna4/11_flash_attention_rdna4.hpp"

// 4-in-1 QKV GEMM + QK-RMSNorm + Interleaved 3D-RoPE + Online H128 Hadamard (FP8)
rdna4::gemm_qk_rmsnorm_rope_hadamard_fp8<rdna4::RopeStyle::Interleaved, 128>(
    dX_fp8, dWqkv_fp8, dQNorm, dKNorm, dCos, dSin, dQKV_bf16,
    M, N_qkv, K, q_cols, k_cols, /*rotary_dim=*/128, /*eps=*/1e-6f, stream);
```

---

## License

MIT License, see [LICENSE](LICENSE). `18_int8_fused_gemm.hpp` and `19_int8_transposed_attention.hpp` also contain code adapted from comfy-kitchen under Apache-2.0, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
