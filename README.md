# CrimsonRT — Bare-Metal HIP/ROCm Kernel Fusion & Inference Runtime for AMD RDNA 4 (`gfx1200`)

[![Hardware](https://img.shields.io/badge/Tested%20On-RX%209060%20XT%2016GB%20(gfx1200)-red)]()
[![ROCm](https://img.shields.io/badge/ROCm-7.1%2B%20%2F%20HIP%20C%2B%2B20-blue)]()
[![Fusions](https://img.shields.io/badge/Kernel%20Fusions-17%20Levels%20(L01--L17b)-brightgreen)]()
[![Release](https://img.shields.io/badge/Release-v0.1.1-orange)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**~2× faster per DiT step than PyTorch ROCm AOTriton FA2 — generating 1024×1024 `Qwen/Qwen-Image-2.1-Turbo` in 8.58 s GPU DiT + VAE (excluding ~41–42 s CPU prompt encode) on a 16 GB RX 9060 XT with no DiT CPU offload.**

**CrimsonRT** (`rdna4_kernels`) is a **header-only**, **zero-Triton** bare-metal HIP/ROCm C++20 kernel fusion library and PyTorch inference runtime focused on accelerating **Image & Video Diffusion models (DiT + VAE)** on **AMD RDNA 4**. It implements **block-scaled FP8 (`1×128 × 128×128` DeepGEMM)**, **per-token Four-Over-Six NVFP4 (`1×16`)**, **SageAttention-2++**, and full-block epilogue/mega-kernel fusions (`L13 → L12 → MLP → L16/L16b VAE`) that eliminate intermediate VRAM round-trips by aliasing GEMM LDS via `__shared__ union` and executing norms, RoPE, FWHT Hadamard rotations, SwiGLU, and quantization in Wave32 registers.

- **Production Focus:** `Qwen-Image 2.1` / `Qwen-Image-2.1-Turbo` (Diffusers) — ComfyUI custom nodes & Video DiT (`Wan` / `LTX-2.5`) next.
- **Experimental:** Bare-metal LLM & Sparse MoE decode kernels (`L07`, `L09`, `L10`, `L14`, `L17/L17b` `Inkling-2-Mini`) — see Section 7.
- **Hardware Scope & Community Benchmarks:** All numbers below were measured on **AMD Radeon RX 9060 XT 16 GB (`gfx1200`, ROCm 7.1/7.2)**; raw unedited output is committed in [benchmarks/results/rx9060xt_gfx1200.txt](benchmarks/results/rx9060xt_gfx1200.txt). `gfx1201` (RX 9070 / 9070 XT) targets the same Wave32 WMMA ISA (`RDNA4_GPU_TARGET=gfx1201`) but is **currently untested on silicon** — **have an RX 9070 / 9070 XT?** Run `./scripts/run_benchmarks.sh` and share your log in an Issue or PR!

---

## Comparison with Existing RDNA 4 / ROCm Stacks

| Stack / Library | Target | Engine | Block-Scaled FP8 (`1×128`) | NVFP4 (`4/6` Per-Tok) | Full-Block DiT Fusion | Native MoE Decode (`NVFP4`+`MXFP8`) | Notes |
|---|---|---|---|---|---|---|---|
| **PyTorch ROCm + AOTriton FA2** | General ROCm | AOTriton + rocBLAS | No | No | No | No | Baseline (`~1.75 s/step` on 7B DiT; BF16 DiT + VAE OOMs on 16 GB) |
| **ROCm `CK` / `AITER`** | CDNA (`gfx942`/`950`) first | ASM (CDNA) + Triton (`gfx120x`) | Triton fallback | Experimental | No | CDNA-first | Consumer `gfx1200` is secondary target |
| **`SageAttention-RDNA4` / PR #368** | `gfx1200` / `gfx1201` | HIP + Triton | No | No | Attention-only | No | Speeds up SDPA (`~1.5–3×`), typical E2E DiT step gain `~5–14%` |
| **`deepseek-ai/DeepGEMM`** | NVIDIA `SM90`/`SM100` | CUDA / PTX (TMA) | CUDA-only | Blackwell-only | Partial | CUDA-only | Does not run on AMD |
| **CrimsonRT (`v0.1.1`)** | **`gfx1200`** *(tested)* / `gfx1201` *(untested)* | **Pure HIP C++ (0 Triton)** | **`~95 TFLOPS`** | **`~71 TFLOPS`** | **Full block** (`L13→L12→MLP→L16b`) | **`L17/L17b`** *(exp.)* | **`~2×` vs AOTriton FA2**; **`8.58 s`** `1024²` DiT+VAE (`27.92 dB` / `0.9634 SSIM`) |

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
├── scripts/run_benchmarks.sh                 # One-command reproducible benchmark & raw log collector (gfx1200 / gfx1201)
├── examples/                                 # Minimal runnable usage examples
├── benchmarks/                               # Reproducible C++/HIP silicon benchmark suite + raw results/ logs
├── CMakeLists.txt
├── pyproject.toml
└── CHANGELOG.md
```

---

## Silicon Benchmarks — AMD Radeon RX 9060 XT 16 GB (`gfx1200`)

All C++ kernel benchmarks below are reproducible directly via `./scripts/run_benchmarks.sh` (unedited log committed in [benchmarks/results/rx9060xt_gfx1200.txt](benchmarks/results/rx9060xt_gfx1200.txt)).

### 1. End-to-End `Qwen/Qwen-Image-2.1` & `Qwen/Qwen-Image-2.1-Turbo` (`1024×1024`)

*(PyTorch `2.13.0+rocm7.1`, Diffusers `0.44.0.dev0`, RX 9060 XT 16 GB. Because the Qwen2.5-VL `text_encoder` is ~17.5 GB in BF16, prompt encoding runs once on CPU in **41.1–42.0 s** and is freed before GPU DiT + VAE inference; GPU timings below exclude CPU prompt encode.)*

| Run | Baseline (Same Hardware) | CrimsonRT | Speedup | Quality / Measured VRAM |
|---|---|---|---|---|
| **Full 32L 7B DiT (per-step)** | `~1747 ms/step` *(AOTriton FA2 BF16; OOMs w/ VAE in 16 GB)* | **`883.8 ms/step`** *(DeepFP8 + L13 + L12 + 95T MLP)* | **`1.98×`** vs AOTriton | `7.27 GB` DiT / `12.44 GB` peak |
| **`Qwen-Image-2.1-Turbo` (8-step, warm GPU DiT + untiled FP16 VAE)**² | `~15.0 s` *(AOTriton BF16 DiT + FP16 VAE est. w/o offload)*¹ | **`8.58 s`** *(DiT `7.58 s` + FP16/L16b VAE `1.00 s`; excl. ~42 s CPU encode)* | **`~1.8×`** vs AOTriton¹ | **`27.92 dB PSNR` / `0.9634 SSIM`** (`Latent Cos 0.9968`), `12.99 GB` peak |
| **`examples/01` Clean Single-Shot (`deepgemm_fp8`, tiled BF16+L16b VAE)**³ | — | **`13.58 s`** cold GPU DiT+VAE *(+ `42.00 s` CPU prompt encode)* | Single-process, 0 offload | `7.83 GB` resident / **`13.01 GB` peak VRAM** (0 NaNs on high-contrast prompts) |
| **`Qwen-Image-2.1-Turbo` Low-VRAM (`nvfp4`, Per-Token `4/6` + H128)** | `~15.0 s` *(AOTriton BF16 + FP16 VAE est.)*¹ | **`12.91 s`** warm *(DiT `11.98 s` + untiled VAE `0.93 s`)* / `16.92 s` cold `examples/01` *(+ `41.12 s` CPU encode)* | Lower VRAM footprint | **`4.74 GB` resident / `9.86 GB` peak VRAM**, `16.26 dB` Latent SQNR (`Cos 0.9881`), `0.8824 SSIM` |
| **`AutoencoderKLQwenImage21` VAE `1024×1024` (Real Photo Latent)** | `1121 ms` *(PyTorch FP16, `63.07 dB`)* / **OOM** *(GPU FP32)* | **`889.3 ms`** *(untiled FP16 + 62× L16b; `11.74 GB` peak alone)* | **`1.26×`** vs PyTorch FP16 | **`63.12 dB PSNR` / `0.99976 SSIM`** vs CPU FP32 *(vs PyTorch BF16 `54.18 dB`)* |
| **Opt-in `RDNA4AdaLNCache` (`Qwen-Image-2.1-Turbo`, 8 steps, warm)** | `9.35 s` *(uncached warm DeepFP8 + tiled BF16/L16b VAE)* | **`7.65 s`** (`th=0.12`, `2/7` hits) / **`6.78 s`** (`th=0.30`, `3/7` hits) | **`1.22×` / `1.38×`** vs uncached | vs Uncached: **`23.97 dB` / `0.9303 SSIM`** (`th=0.12`) · **`22.99 dB` / `0.8873 SSIM`** (`th=0.30`) |

*¹ Ground-truth accuracy reference for `Qwen-Image-2.1-Turbo` was generated on this 16 GB card using exact BF16 DiT with sequential CPU offload (`51.6 s`) + exact FP32 VAE on CPU (`43.9 s`) = `95.5 s` (`11.1×` slower than our `8.58 s` GPU-resident run, primarily because BF16 DiT + FP32 VAE does not fit in 16 GB VRAM without offload). An 8-layer synthetic sanity check (`bench_qwen_image_21.py`) measures `440.1 ms → 221.0 ms` (`1.99×` vs AOTriton FA2) with `Cos 0.99999` on random weights.*
*² In `eval_qwen_image_21_turbo.py`, untiled `1024×1024` FP16 VAE runs after releasing the DiT (untiled Conv2d workspace alone peaks at `11.74 GB`).*
*³ In `examples/01_qwen_image_21_turbo.py`, enabling `pipe.vae.enable_tiling()` keeps both the DiT and VAE simultaneously resident on 16 GB VRAM (`13.01 GB` peak for FP8, `9.86 GB` peak for NVFP4), and `vae_dtype=torch.bfloat16` avoids `AutoencoderKLQwenImage21` FP16 (`>65504`) overflow on bright/high-contrast prompts.*

### 2. Fused vs Unfused Kernels (`L01–L11`, `benchmarks/bench_all_fusions.cpp` & `bench_advanced_fusions.cpp`)

| Level | Kernel | Shape / Config | Unfused | Fused | Speedup | Effective Perf |
|---|---|---|---:|---:|---:|---:|
| **L01** | `01_gemm_bias_act` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, GELU | `1.86 / 1.17 / 2.06 ms` | `1.62 / 0.96 / 1.77 ms` | `1.15× / 1.22× / 1.16×` | `63.8 / 107.1 / 58.1 TFLOPS` |
| **L02** | `02_gemm_adaln_residual` (BF16 / FP8 / NVFP4) | `4096×4096×4096`, AdaLN+Res | `2.73 / 1.71 / 2.63 ms` | `2.40 / 1.59 / 2.24 ms` | `1.14× / 1.08× / 1.17×` | `57.3 / 86.4 / 61.3 TFLOPS` |
| **L03** | `03_gemm_swiglu` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, SwiGLU | `3.37 / 2.05 / 3.64 ms` | `3.00 / 1.78 / 3.44 ms` | `1.12× / 1.16× / 1.06×` | `68.8 / 116.0 / 59.9 TFLOPS` |
| **L04** | `04_pre_gemm_norm_hadamard_quant` (BF16 / FP8 / NVFP4) | `4096×4096`, Res+Norm+FWHT+Quant | `1.25 / 1.22 / 1.13 ms` | `0.69 / 0.43 / 0.39 ms` | `1.81× / 2.84× / 2.87×` | `272–291 GB/s` |
| **L05** | `05_gemm_qk_rmsnorm_rope_hadamard` (BF16 / FP8) | `4096×9216×3072`, Int-RoPE+H128 | `4.57 / 3.23 ms` | `3.47 / 2.17 ms` | `1.32× / 1.49×` | `66.9 / 106.9 TFLOPS` |
| **L06** | `06_gemm_swiglu_hadamard_quant` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, SwiGLU+FWHT+Q | `3.82 / 2.45 / 4.16 ms` | `3.07 / 1.89 / 3.48 ms` | `1.24× / 1.30× / 1.20×` | `67.2 / 109.0 / 59.3 TFLOPS` |
| **L07** | `07_gemm_gated_deltanet_proj` (BF16 / FP8 / NVFP4) | `4096×6144×3072`, QKVZ+SiLU+L2+H128 | `3.07 / 2.17 / 3.32 ms` | `2.30 / 1.42 / 2.72 ms` | `1.34× / 1.53× / 1.22×` | `67.3 / 109.0 / 56.8 TFLOPS` |
| **L08** | `08_gemm_qk_norm_rope_fp8_quant` (BF16 / FP8) | `4096×9216×3072`, 5-in-1→FP8 | `5.02 / 3.64 ms` | `3.56 / 2.28 ms` | `1.41× / 1.60×` | `65.2 / 101.9 TFLOPS` |
| **L09** | `09_moe_router_topk_softmax` (FP8 `E=256`) | `4096×256×4096`, Softmax+Top8 | `0.131 ms` | `0.132 ms` | `0.99×` | `64.9 TFLOPS` (0 logit VRAM) |
| **L10** | `10_moe_grouped_expert_swiglu` (BF16 / FP8) | 64 experts, 4096 tok, `N=1024, K=2048` | `4.06 / 2.77 ms` | `2.99 / 1.41 ms` | `1.36× / 1.97×` | `11.5 / 24.3 TFLOPS` (1 launch vs 131) |
| **L11** | `11_flash_attention_rdna4` (Bidir / Causal / Long) | `H24 S=2048` / `H32:8 S=2048` / `H24 S=4096` | `4.18 / 5.16 / 13.05 ms` | `2.11 / 1.85 / 8.23 ms` | `1.98× / 2.80× / 1.59×` | `24.4 / 18.6 / 25.1 TFLOPS` |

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

#### Speed vs Our BF16 FlashAttention-2 (`D = 128`, `>= 1.0 s` clock-settling warmup, 5× alternating-order trials, `median [min–max]`)

| Config | BF16 FA2 (`L11`) | Sage INT8 + `64×1` BlkV | **Sage INT8 + PerChV** | Speedup vs FA2 (Med) | FP8 + PerChV |
|---|---:|---:|---:|---:|---:|
| **Bidir `H24:24, S=2048`** | `2.09 [2.08–2.12] ms (24.7 T)` | `0.97 [0.96–0.98] ms (53.2 T)` | **`0.94 [0.93–0.94] ms (55.1 T)`** | **`2.23×`** | `0.93 [0.93–0.95] ms (55.4 T)` |
| **Causal `H32:8, S=2048`** | `1.77 [1.76–1.77] ms (19.5 T)` | `0.74 [0.73–0.75] ms (46.4 T)` | **`0.72 [0.70–0.73] ms (47.6 T)`** | **`2.45×`** | `0.73 [0.72–0.73] ms (47.2 T)` |
| **Bidir `H24:24, S=4096`** | `7.71 [7.63–7.77] ms (26.8 T)` | `3.64 [3.61–3.66] ms (56.7 T)` | **`3.47 [3.44–3.50] ms (59.4 T)`** | **`2.22×`** | `3.56 [3.53–3.56] ms (57.9 T)` |
| **Causal `H32:8, S=4096`** | `6.42 [6.41–6.52] ms (21.4 T)` | `2.62 [2.62–2.67] ms (52.4 T)` | **`2.54 [2.51–2.56] ms (54.2 T)`** | **`2.53×`** | `2.53 [2.53–2.54] ms (54.3 T)` |
| **Bidir `H24:24, S=8192`** | `30.72 [30.12–31.18] ms (26.8 T)` | `14.19 [14.16–14.24] ms (58.1 T)` | **`13.70 [13.69–13.72] ms (60.2 T)`** | **`2.24×`** | `13.98 [13.97–14.00] ms (59.0 T)` |
| **Causal `H32:8, S=8192`** | `25.11 [24.83–25.54] ms (21.9 T)` | `9.89 [9.82–9.95] ms (55.6 T)` | **`9.52 [9.44–9.55] ms (57.8 T)`** | **`2.64×`** | `9.73 [9.71–9.78] ms (56.5 T)` |

*(Note: Against PyTorch ROCm 7.1's default math/unfused SDPA when experimental AOTriton is disabled, `S=4096` runs ~30×–54× faster; against our own fused BF16 FlashAttention-2 above, the settled algorithmic/quantization speedup is **2.22×–2.64×**.)*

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

### 7. Experimental: LLM & Sparse MoE Kernels (`L17 / L17b` `Inkling-2-Mini` 26.4B)

> **Experimental status:** CrimsonRT's primary focus is Diffusion (DiT + VAE). The Sparse MoE kernels (`L09`, `L10`, `L17/L17b`) and `Inkling-2-Mini` loader are provided as experimental bare-metal building blocks for LLM engines.

- **Real-Weights End-to-End HF Run (`python/run_inkling2.py` on RX 9060 XT 16 GB):**
  - Streams a **53.5 GB full-precision BF16** `Inkling-2-Mini` (26.4B / 3.4B active, 3× Looped Core, 128-expert Top-8) checkpoint layer-by-layer (`pread`, `< 5.1 GB` system RAM) into **`15.0 GB` VRAM** (`16.38 GB` peak, all 24 MoE layers quantized to Per-Token Four-Over-Six NVFP4 + 145 DeepGEMM FP8 linears + exact Softcapped SwiGLU `4.0 / 25.0`).
  - Generates coherent reasoning text end-to-end via `transformers` `model.generate()` at **`4.7 tok/s`** (`210 ms/tok` — ~95% of E2E latency is HuggingFace eager Python overhead from `causal_conv1d_update` Python fallbacks and 48 looped layers without HIP Graphs).
- **Cold-L3 Kernel-Level Backbone Projection (`python/bench_inkling2_e2e.py`, >32 MB distinct weight banks):**
  - Sums only the 48 MoE + GQA projection kernels (`44×NVFP4 + 4×MXFP8 + 48×AttnProj`); excludes attention, routers, norms, `causal_conv1d`, `lm_head`, and assumes 100% speculative draft acceptance for `M=4/8`:

| Mode (`17_inkling2_moe_nvfp4_mxfp8.hpp`) | Cold-L3 NVFP4 MoE | Cold-L3 MXFP8 MoE | GQA AttnProj | Projected 48L MoE-Only | Projected 48L MoE+AttnProj |
|---|---:|---:|---:|---:|---:|
| **`M=1` Direct (`L17`)** | `0.140 ms` (`256 GB/s`) | `0.223 ms` (`295 GB/s`) | `0.056 ms` | `7.07 ms` (`141 tok/s`) | `9.77 ms` (`102 tok/s`) |
| **`M=4` Grouped (`L17b`, 17/32 uniq)** | `0.341 ms` | `0.525 ms` | `0.087 ms` | `17.11 ms` (`234 tok/s`) | `21.29 ms` (`188 tok/s`) |
| **`M=8` Grouped (`L17b`, 32/64 uniq)** | `0.647 ms` | `0.997 ms` | `0.119 ms` | `32.47 ms` (`246 tok/s`) | `38.19 ms` (`210 tok/s`) |

---

## Quick Start

### Install & One-Command Benchmark
```bash
# 1. Install PyTorch extension (auto-detects gfx1200; override with RDNA4_GPU_TARGET=gfx1201)
pip install -e . --no-build-isolation

# 2. Reproduce full silicon benchmark suite & save raw log (great for RX 9070 XT gfx1201 reports!)
./scripts/run_benchmarks.sh

# 3. Run Standalone Examples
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

# 2. Load DiT + VAE only, optimize with CrimsonRT, enable VAE tiling, and move to GPU
pipe = QwenImage21Pipeline.from_pretrained(repo, text_encoder=None, dtype=torch.bfloat16)
r4.optimize_qwen_image_21_pipeline(pipe, mode="deepgemm_fp8", use_sage_attn=True, vae_dtype=torch.bfloat16)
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

MIT License — see [LICENSE](LICENSE).
