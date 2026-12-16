# CrimsonRT — Bare-Metal HIP/ROCm Kernel Fusion & Inference Runtime for AMD RDNA 4 (`gfx1200`)

[![Hardware](https://img.shields.io/badge/Tested%20On-RX%209060%20XT%2016GB%20(gfx1200)-red)]()
[![ROCm](https://img.shields.io/badge/ROCm-7.1%2B%20%2F%20HIP%20C%2B%2B20-blue)]()
[![Fusions](https://img.shields.io/badge/Kernel%20Fusions-17%20Levels%20(L01--L17b)-brightgreen)]()
[![Release](https://img.shields.io/badge/Release-v0.1.0-orange)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**~2× faster than PyTorch ROCm AOTriton FA2 — generating 1024×1024 `Qwen/Qwen-Image-2.1-Turbo` in 8.6 seconds on a 16 GB RX 9060 XT with no CPU offload.**

**CrimsonRT** (`rdna4_kernels`) is a **header-only**, **zero-Triton** bare-metal HIP/ROCm C++20 kernel fusion library and PyTorch inference runtime built for **AMD RDNA 4**. It implements **block-scaled FP8 (`1×128 × 128×128` DeepGEMM)**, **per-token Four-Over-Six NVFP4 (`1×16`)**, **OCP MXFP8 (`ue8m0`)**, **SageAttention-2++**, and **17 levels of epilogue/mega-kernel fusions** that eliminate intermediate VRAM round-trips by aliasing GEMM LDS via `__shared__ union` and running norms, RoPE, FWHT Hadamard rotations, SwiGLU, Top-K routing, and quantization in Wave32 registers.

> **Hardware scope:** All benchmarks and accuracy numbers below were measured on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`, 32 CUs, ~320 GB/s GDDR6, 32 MB L3, ROCm 7.1/7.2)**. `gfx1201` (RX 9070 / 9070 XT) targets the same Wave32 WMMA ISA and can be selected via `RDNA4_GPU_TARGET=gfx1201`, but is **currently untested on silicon**.

---

## Comparison with Existing RDNA 4 / ROCm Stacks

| Stack / Library | Target | Engine | Block-Scaled FP8 (`1×128`) | NVFP4 (`4/6` Per-Tok) | Full-Block DiT Fusion | Native MoE Decode (`NVFP4`+`MXFP8`) | Notes |
|---|---|---|---|---|---|---|---|
| **PyTorch ROCm + AOTriton FA2** | General ROCm | AOTriton + rocBLAS | No | No | No | No | Baseline (`~1.75 s/step` on 7B DiT; BF16 DiT + VAE OOMs on 16 GB) |
| **ROCm `CK` / `AITER`** | CDNA (`gfx942`/`950`) first | ASM (CDNA) + Triton (`gfx120x`) | Triton fallback | Experimental | No | CDNA-first | Consumer `gfx1200` is secondary target |
| **`SageAttention-RDNA4` / PR #368** | `gfx1200` / `gfx1201` | HIP + Triton | No | No | Attention-only | No | Speeds up SDPA (`~1.5–3×`), typical E2E DiT step gain `~5–14%` |
| **`deepseek-ai/DeepGEMM`** | NVIDIA `SM90`/`SM100` | CUDA / PTX (TMA) | CUDA-only | Blackwell-only | Partial | CUDA-only | Does not run on AMD |
| **CrimsonRT (`v0.1.0`)** | **`gfx1200`** *(tested)* / `gfx1201` *(untested)* | **Pure HIP C++ (0 Triton)** | **`~95 TFLOPS`** | **`~71 TFLOPS`** | **Full block** (`L13→L12→MLP→L16b`) | **`L17/L17b`** | **`~2×` vs AOTriton FA2**; **`8.58 s`** `1024²` Turbo (`27.92 dB` / `0.9634 SSIM`) |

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
│   └── quant_ops.hpp                         # DeepGEMM FP8, Per-Token NVFP4 (4/6), FWHT, AdaLN-Quant & SwiGLU-Quant Ops
├── csrc/rdna4_ops.hip                        # PyTorch C++/HIP Extension (_rdna4_ops)
├── python/
│   ├── build_ext.py                          # Direct hipcc builder + kernel resource checker
│   ├── bench_qwen_image_21.py                # End-to-End Qwen-Image 2.1 DiT + VAE benchmark
│   ├── eval_qwen_image_21_turbo.py           # Real-weights 1024x1024 PSNR/SSIM/SQNR eval
│   ├── bench_inkling2_e2e.py                 # Cold-L3 Inkling-2-Mini kernel projection benchmark
│   ├── run_inkling2.py                       # Streaming BF16 -> NVFP4/MXFP8 Inkling-2-Mini runner
│   └── rdna4_kernels/                        # PyTorch/Diffusers/Transformers integrations
├── examples/                                 # Minimal runnable usage examples
├── benchmarks/                               # Reproducible C++/HIP silicon benchmark suite (10 targets)
├── CMakeLists.txt
├── pyproject.toml
└── CHANGELOG.md
```

---

## Silicon Benchmarks — AMD Radeon RX 9060 XT 16 GB (`gfx1200`)

All C++ kernel benchmarks below are reproducible directly from `benchmarks/` (`cmake -B build && cmake --build build`).

### 1. End-to-End `Qwen/Qwen-Image-2.1` & `Qwen/Qwen-Image-2.1-Turbo` (`1024×1024`)

*(PyTorch `2.13.0+rocm7.1`, Diffusers `0.44.0.dev0`, RX 9060 XT 16 GB)*

| Run | Baseline (Same Hardware) | CrimsonRT | Speedup | Quality / VRAM |
|---|---|---|---|---|
| **Full 32L 7B DiT (40-step Base, per-step)** | `~1747 ms/step` *(AOTriton FA2 BF16; OOMs w/ VAE in 16 GB)* | **`883.8 ms/step`** *(DeepFP8 + L13 + L12 + 95T MLP)* | **`1.98×`** vs AOTriton | `7.27 GB` model / `12.44 GB` peak |
| **`Qwen-Image-2.1-Turbo` (8-step, REAL WEIGHTS + REAL PROMPT)** | `~15.0 s` *(AOTriton BF16 DiT + FP16 VAE est. w/o offload)*¹ | **`8.58 s`** *(DiT `7.58 s` + FP16/L16b VAE `1.00 s`)* | **`~1.8×`** vs AOTriton¹ | **`27.92 dB PSNR` / `0.9634 SSIM`** (`Latent Cos 0.9968`), `13.0 GB` peak |
| **`Qwen-Image-2.1-Turbo` Ultra-Low VRAM (Fused Per-Token NVFP4 `4/6`)** | `~15.0 s` *(AOTriton BF16 + FP16 VAE est.)*¹ | **`12.91 s`** *(DiT `11.98 s` + VAE `0.93 s`)* | Fits 8 GB GPUs | **`4.74 GB` model**, `16.26 dB` Latent SQNR (`Cos 0.9881`), `0.8824 SSIM` |
| **`AutoencoderKLQwenImage21` VAE `1024×1024` (Real Photo Latent)** | `1121 ms` *(PyTorch FP16, `63.07 dB`)* / **OOM** *(GPU FP32)* | **`889.3 ms`** *(FP16 + 62× L16b RMSNorm+SiLU)* | **`1.26×`** vs PyTorch FP16 | **`63.12 dB PSNR` / `0.99976 SSIM`** vs CPU FP32 *(vs PyTorch BF16 `54.18 dB`)* |
| **40-step Base + Opt-in `RDNA4AdaLNCache`** | `~71.0 s` *(40 steps + VAE AOTriton est.)* | **`17.5–20.9 s`** *(cache hit = `30.3 ms`)* | **`~3.5×–4.0×`** | Opt-in first-block residual cache |

*¹ Ground-truth accuracy reference for `Qwen-Image-2.1-Turbo` was generated on this 16 GB card using exact BF16 DiT with sequential CPU offload (`51.6 s`) + exact FP32 VAE on CPU (`43.9 s`) = `95.5 s` (`11.1×` slower than our `8.58 s` GPU-resident run, primarily because BF16 DiT + FP32 VAE does not fit in 16 GB VRAM without offload). An 8-layer synthetic sanity check (`bench_qwen_image_21.py`) measures `440.1 ms → 221.0 ms` (`1.99×` vs AOTriton FA2) with `Cos 0.99999` on random weights.*

### 2. Fused vs Unfused Kernels (`L01–L11`, `benchmarks/bench_all_fusions.cpp` & `bench_advanced_fusions.cpp`)

| Level | Kernel | Shape / Config | Unfused | Fused | Speedup | Effective Perf |
|---|---|---|---:|---:|---:|---:|
| **L01** | `01_gemm_bias_act` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, GELU | `1.84 / 1.18 / 2.09 ms` | `1.60 / 0.94 / 1.72 ms` | `1.15× / 1.25× / 1.22×` | `64.6 / 109.3 / 60.0 TFLOPS` |
| **L02** | `02_gemm_adaln_residual` (BF16 / FP8 / NVFP4) | `4096×4096×4096`, AdaLN+Res | `2.75 / 1.71 / 2.65 ms` | `2.38 / 1.57 / 2.20 ms` | `1.16× / 1.09× / 1.21×` | `57.9 / 87.5 / 62.5 TFLOPS` |
| **L03** | `03_gemm_swiglu` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, SwiGLU | `3.37 / 2.03 / 3.58 ms` | `2.96 / 1.76 / 3.40 ms` | `1.14× / 1.16× / 1.05×` | `69.6 / 117.4 / 60.7 TFLOPS` |
| **L04** | `04_pre_gemm_norm_hadamard_quant` (BF16 / FP8 / NVFP4) | `4096×4096`, Res+Norm+FWHT+Quant | `1.25 / 1.22 / 1.13 ms` | `0.69 / 0.43 / 0.39 ms` | `1.81× / 2.83× / 2.87×` | `272–291 GB/s` |
| **L05** | `05_gemm_qk_rmsnorm_rope_hadamard` (BF16 / FP8) | `4096×9216×3072`, Int-RoPE+H128 | `4.52 / 3.20 ms` | `3.40 / 2.13 ms` | `1.33× / 1.50×` | `68.2 / 108.9 TFLOPS` |
| **L06** | `06_gemm_swiglu_hadamard_quant` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, SwiGLU+FWHT+Q | `3.75 / 2.46 / 4.04 ms` | `3.01 / 1.85 / 3.40 ms` | `1.25× / 1.33× / 1.19×` | `68.6 / 111.7 / 60.7 TFLOPS` |
| **L07** | `07_gemm_gated_deltanet_proj` (BF16 / FP8 / NVFP4) | `4096×6144×3072`, QKVZ+SiLU+L2+H128 | `3.06 / 2.15 / 3.22 ms` | `2.25 / 1.41 / 2.67 ms` | `1.36× / 1.53× / 1.21×` | `68.7 / 109.9 / 58.0 TFLOPS` |
| **L08** | `08_gemm_qk_norm_rope_fp8_quant` (BF16 / FP8) | `4096×9216×3072`, 5-in-1→FP8 | `5.00 / 3.60 ms` | `3.46 / 2.24 ms` | `1.44× / 1.61×` | `67.0 / 103.8 TFLOPS` |
| **L09** | `09_moe_router_topk_softmax` (FP8 `E=256`) | `4096×256×4096`, Softmax+Top8 | `0.140 ms` | `0.138 ms` | `1.01×` | `62.3 TFLOPS` (0 logit VRAM) |
| **L10** | `10_moe_grouped_expert_swiglu` (BF16 / FP8) | 64 experts, 4096 tok, `N=1024, K=2048` | `4.07 / 2.77 ms` | `2.95 / 1.40 ms` | `1.38× / 1.97×` | `11.6 / 24.4 TFLOPS` (1 launch vs 131) |
| **L11** | `11_flash_attention_rdna4` (Bidir / Causal / Long) | `H24 S=2048` / `H32:8 S=2048` / `H24 S=4096` | `4.24 / 5.21 / 13.15 ms` | `2.14 / 1.89 / 8.32 ms` | `1.99× / 2.76× / 1.58×` | `24.1 / 18.2 / 24.8 TFLOPS` |

### 3. Block-Scaled Quantization Accuracy vs Exact FP32 (`benchmarks/bench_quant_accuracy.cpp`, `M=1024, N=1024, K=3072`)

| Format | Clean Gaussian `rel_L2` | Clean `CosineSim` | 15× Outlier `rel_L2` | 15× Outlier `SQNR` | 15× Outlier `CosineSim` |
|---|---:|---:|---:|---:|---:|
| **BF16 GEMM** | `0.287%` | `0.999996` | `0.287%` | `50.84 dB` | `0.999996` |
| Per-Tensor FP8 (no block scale) | `3.751%` | `0.999296` | `3.759%` | `28.50 dB` | `0.999293` |
| **DeepGEMM `1×128` FP8** | `3.689%` | `0.999319` | `3.089%` | `30.20 dB` | `0.999523` |
| **NVFP4 `1×16` E2M1 + E4M3** | `13.41%` | `0.991005` | `13.24%` | `17.56 dB` | `0.991244` |

### 4. SageAttention-2++ (`benchmarks/bench_sage_attention.cpp`) vs Our BF16 FlashAttention-2

#### Quality Ablation vs Exact FP64-Accumulated FP32 (Outlier-Heavy Q/K/V, `S=512, H=8, D=128`)

| Attention Variant | Bidir `rel_L2` | Bidir `SQNR` | Bidir `CosSim` | Causal `rel_L2` | Causal `SQNR` | Causal `CosSim` |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 FlashAttention-2** | `3.97%` | `28.01 dB` | `0.99921` | `2.83%` | `30.96 dB` | `0.99960` |
| INT8 QK (Plain) + `64×1` FP8 V | `18.83%` | `14.50 dB` | `0.98226` | `16.31%` | `15.75 dB` | `0.98671` |
| INT8 QK (`+ K-Smooth`) + `64×1` FP8 V | `6.18%` | `24.18 dB` | `0.99809` | `5.08%` | `25.88 dB` | `0.99871` |
| **INT8 QK (`+ K-Smooth + H128`) + `64×1` FP8 V** | **`4.76%`** | **`26.44 dB`** | **`0.99887`** | **`4.06%`** | **`27.83 dB`** | **`0.99918`** |
| **INT8 QK (`+ K-Smooth + H128`) + PerCh FP8 V** | **`5.07%`** | **`25.90 dB`** | **`0.99871`** | **`4.21%`** | **`27.51 dB`** | **`0.99911`** |

#### Speed vs Our BF16 FlashAttention-2 (`D = 128`, same-run measurement)

| Config | BF16 FA2 (`L11`) | Sage INT8 + `64×1` BlkV | **Sage INT8 + PerChV** | Speedup vs FA2 | FP8 + PerChV |
|---|---:|---:|---:|---:|---:|
| **Bidir `H24:24, S=2048`** | `2.46 ms (21.0 T)` | `1.01 ms (51.3 T)` | **`0.98 ms (52.4 T)`** | **`2.50×`** | `0.97 ms (53.1 T)` |
| **Causal `H32:8, S=2048`** | `1.89 ms (18.2 T)` | `0.78 ms (44.0 T)` | **`0.75 ms (45.8 T)`** | **`2.52×`** | `0.75 ms (45.7 T)` |
| **Bidir `H24:24, S=4096`** | `8.33 ms (24.8 T)` | `3.82 ms (54.0 T)` | **`3.67 ms (56.2 T)`** | **`2.27×`** | `3.66 ms (56.3 T)` |
| **Causal `H32:8, S=4096`** | `6.99 ms (19.7 T)` | `2.74 ms (50.1 T)` | **`2.62 ms (52.4 T)`** | **`2.66×`** | `2.63 ms (52.2 T)` |
| **Bidir `H24:24, S=8192`** | `32.43 ms (25.4 T)` | `14.40 ms (57.3 T)` | **`13.73 ms (60.1 T)`** | **`2.36×`** | `13.64 ms (60.5 T)` |
| **Causal `H32:8, S=8192`** | `25.61 ms (21.5 T)` | `9.83 ms (55.9 T)` | **`9.33 ms (58.9 T)`** | **`2.75×`** | `9.57 ms (57.4 T)` |

*(Note: Against PyTorch ROCm 7.1's default math/unfused SDPA when experimental AOTriton is disabled, `S=4096` runs ~30×–54× faster; against our own fused BF16 FlashAttention-2 above, the true algorithmic/quantization speedup is **2.27×–2.75×**.)*

### 5. Attention Block (`L13 7-in-1 → L12`) & DeepGEMM Fusions (`bench_qkv_sage_e2e`, `bench_deepgemm_fusions`)

| Kernel / Pipeline | Shape | Latency | Effective Perf | Reference Comparison |
|---|---|---:|---:|---|
| **`L13 (7-in-1) + L12` Bidir DiT** | `H24:24, S=4096, K=3072` | `6.23 ms` | `108.8 TFLOPS` (L13) | `2.50×` vs our BF16-FA2 pipeline (`15.56 ms`) |
| **`L13 (7-in-1) + L12` Causal LLM** | `H32:8, S=4096, K=4096` | `5.04 ms` | `97.8 TFLOPS` (L13) | `2.70×` vs our BF16-FA2 pipeline (`13.60 ms`) |
| **`L01` DeepGEMM Bias+SiLU** | `4096×12288×3072` | `4.20 ms` | `73.7 TFLOPS` | `rel_L2 = 0.00166` |
| **`L02` DeepGEMM AdaLN+Residual** | `4096×3072×3072` | `1.06 ms` | `73.1 TFLOPS` | `rel_L2 = 0.00164` |
| **`L06` DeepGEMM SwiGLU+H128→FP8** | `4096×8192×3072` | `6.35 ms` | `65.0 TFLOPS` | `rel_L2 = 0.0260` |
| **`L13` DeepGEMM QKV-SagePrep** | `4096×9216×3072` | `2.66 ms` | `87.3 TFLOPS` | `Q=0.0065, V=0.025` |

### 6. Decode Kernels: `L14` Split-KV, `L15` Decode GEMV, & `L16` VAE GroupNorm+SiLU

- **`L14` GQA-Shared Split-KV FlashDecoding (`benchmarks/bench_flash_decoding.cpp`, `Sq=1, D=128`):**
  - `B=1, GQA 32:8, S=16K`: `0.248 ms` BF16 (`270.7 GB/s`) / **`0.208 ms`** INT8-K/FP8-V (`28.2×` vs our naive single-CTA non-split BF16 reference `5.85 ms`).
  - `B=1, GQA 32:8, S=32K`: `0.523 ms` BF16 (`256.6 GB/s`) / **`0.397 ms`** INT8-K/FP8-V (`32.9×` vs our naive single-CTA reference `13.05 ms`).
- **`L15` Decode GEMV (`benchmarks/bench_gemv_decode.cpp`, `M=1, N=12288, K=4096`):**
  - **BF16 GEMV (100 MB, cold L3):** `0.320 ms` (`315 GB/s`, `1.21×` vs `smallM_32` WMMA).
  - **DeepGEMM FP8 GEMV (50 MB, partial L3):** `0.114 ms` (`443 GB/s` effective with L3 reuse, `2.81×` vs BF16).
  - **NVFP4 `1×16` GEMV (28 MB, L3-resident inside 32 MB L3):** `0.063 ms` (`451 GB/s` L3-warm, `5.09×` vs BF16). *For cold-L3 GDDR6 bandwidth across >32 MB working sets, see Section 7 below (`256–295 GB/s`).*
- **`L16` Fused FP16 VAE `GroupNorm(G=32)+SiLU` (`benchmarks/bench_vae_groupnorm.cpp`):**
  - `128×128` (`C=512`): `0.876 ms → 0.075 ms` (`11.6×`, L3-resident) | `512×512` (`C=256`): `6.02 ms → 1.38 ms` (`4.37×`, `292 GB/s`) | `1024×1024` (`C=128`): `12.15 ms → 2.76 ms` (`4.40×`, `292 GB/s`, `58.5 dB` SQNR vs FP32).

### 7. `L17 / L17b` Native `Inkling-2-Mini` (26.4B, 3× Looped MoE) Cold-L3 Kernel Projection (`python/bench_inkling2_e2e.py`)

*(Exact `Inkling-2-Mini` layer dimensions: `hidden=2304, inter=1152, E=128, Top-8`; 24 physical layers → 48 logical layer visits = 44 NVFP4 + 4 MXFP8. Cycled across >32 MB distinct weight banks so L3 cache is cold between layers.)*

> **Important caveat:** The throughput column below is a **kernel-level backbone projection** summing only the 48 MoE + GQA projection layers (`44×NVFP4 + 4×MXFP8 + 48×AttnProj`). It excludes attention kernels, routers, norms, short convolutions, `lm_head`, and assumes 100% speculative draft acceptance for `M=4/8`. See `python/run_inkling2.py` for full end-to-end HF `generate()` inference.

| Mode (`17_inkling2_moe_nvfp4_mxfp8.hpp`) | Cold-L3 NVFP4 MoE | Cold-L3 MXFP8 MoE | GQA AttnProj | Projected 48L MoE-Only | Projected 48L MoE+AttnProj |
|---|---:|---:|---:|---:|---:|
| **`M=1` Direct (`L17`)** | `0.140 ms` (`256 GB/s`) | `0.223 ms` (`295 GB/s`) | `0.056 ms` | `7.07 ms` (`141 tok/s`) | `9.77 ms` (`102 tok/s`) |
| **`M=4` Grouped (`L17b`, 17/32 uniq)** | `0.341 ms` | `0.525 ms` | `0.087 ms` | `17.11 ms` (`234 tok/s`) | `21.29 ms` (`188 tok/s`) |
| **`M=8` Grouped (`L17b`, 32/64 uniq)** | `0.647 ms` | `0.997 ms` | `0.119 ms` | `32.47 ms` (`246 tok/s`) | `38.19 ms` (`210 tok/s`) |

---

## Quick Start

### Install & Verify
```bash
# 1. Install PyTorch extension (auto-detects gfx1200; override with RDNA4_GPU_TARGET=gfx1201)
pip install -e . --no-build-isolation

# 2. Run PyTorch op verification & benchmarks
python python/rdna4_kernels/test_ops.py
python python/bench_inkling2_e2e.py

# 3. Run Ready-to-Use Examples
python examples/01_qwen_image_21_turbo.py    # 8.6s 1024x1024 Qwen-Image-2.1-Turbo
python examples/02_inkling2_mini_26b.py     # Streaming 53.5 GB BF16 -> 15 GB VRAM Inkling-2-Mini
python examples/03_dropin_linear_and_sage.py

# 4. Build C++ Header-Only Benchmark Suite (CMake)
cmake -B build -DRDNA4_GPU_TARGET=gfx1200
cmake --build build
./build/bench_all_fusions       # L01–L06
./build/bench_advanced_fusions  # L07–L11
./build/bench_sage_attention    # L12 quality & speed vs L11 FA2
./build/bench_inkling2_moe      # L17/L17b NVFP4 + MXFP8 MoE
```

### PyTorch / Diffusers Usage (`Qwen-Image-2.1-Turbo`)
```python
import torch
from diffusers import QwenImage21Pipeline
import rdna4_kernels as r4

pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16)
r4.optimize_qwen_image_21_pipeline(pipe)  # DeepGEMM 1x128 FP8 + L13/L12 Sage + FP16/L16b VAE
pipe.to("cuda")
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

MIT License — see [LICENSE](LICENSE).
