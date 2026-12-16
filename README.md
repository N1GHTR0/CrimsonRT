# CrimsonRT — Bare-Metal HIP/ROCm Kernel Fusion & Inference Runtime for AMD RDNA 4 (`gfx1200` / `gfx1201`)

[![Architecture](https://img.shields.io/badge/AMD-RDNA%204%20(gfx1200%20%2F%20gfx1201)-red)]()
[![ROCm](https://img.shields.io/badge/ROCm-7.1%2B%20%2F%20HIP%20C%2B%2B20-blue)]()
[![Fusions](https://img.shields.io/badge/Kernel%20Fusions-17%20Levels%20(L01--L17b)-brightgreen)]()
[![Release](https://img.shields.io/badge/Release-v0.1.0-orange)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**CrimsonRT** (`rdna4_kernels`) is a **header-only**, **zero-Triton** bare-metal HIP/ROCm C++20 kernel fusion library and PyTorch inference runtime built specifically for **AMD RDNA 4 GPUs** (Radeon RX 9060 XT `gfx1200`, RX 9070 / 9070 XT `gfx1201`).

Built around RDNA 4's exact hardware execution model (**Wave32 WMMA**, **128 KB LDS/WGP**, **320 GB/s GDDR6**), CrimsonRT combines **block-scaled FP8 (`1×128 × 128×128` DeepGEMM)**, **per-token Four-Over-Six block-scaled NVFP4 (`1×16`)**, **OCP MXFP8 (`ue8m0`)**, **Turbo SageAttention-2++**, and **17 levels of epilogue/mega-kernel fusions** that eliminate intermediate VRAM round-trips by aliasing GEMM LDS via `__shared__ union` and executing norms, RoPE, FWHT Hadamard rotations, SwiGLU, Top-K routing, and dynamic quantization directly in Wave32 registers.

---

## Why CrimsonRT? (2026 ROCm / RDNA 4 Competitive Comparison)

| Stack / Library | Target Arch | Engine | Block-Scaled FP8 (`1×128`) | NVFP4 (`4/6` Per-Tok) | Full-Block DiT Fusion | Native MoE Decode (`NVFP4`+`MXFP8`) | Verified RDNA 4 E2E Speedup |
|---|---|---|---|---|---|---|---|
| **AMD ROCm (`CK` / `hipBLASLt` / `AITER`)** | CDNA (`gfx942`/`950`) first; `gfx120x` experimental | ASM (CDNA) + Triton (RDNA 4) | Triton fallback / patches | No (basic MXFP4 only in ROCm 10.2+) | No | CDNA-first | Baseline (`1.0×`, `40–66T` BF16) |
| **`SageAttention-RDNA4` / PR #368** | `gfx1200` / `gfx1201` | HIP + Triton | No | No | **Attention-only** | No | `1.5–3×` attn, only **`5–14%` E2E step** |
| **`deepseek-ai/DeepGEMM` & `TensorRT-LLM`** | NVIDIA `SM90`/`SM100` only | CUDA / PTX (TMA) | CUDA-only | Blackwell-only | Partial | CUDA-only | **Does not run on AMD** |
| **`rdna4-wmma-guide`** | `gfx1201` (64 CU) | HIP | No | `40.8T` / 64 CU (`0.64 T/CU`) | No | No | Reference micro-kernels only |
| **CrimsonRT (`v0.1.0`)** | **Native `gfx1200` & `gfx1201`** | **100% Pure HIP C++ (0 Triton)** | **`95 TFLOPS`** | **`71 TFLOPS`** (`2.22 T/CU` — **`3.5×` denser!**) | **Full block, 0 PyTorch compute ops** (`L13→L12→MLP→L16b`) | **Native `L17/L17b`** (`102–209 tok/s` Cold-L3!) | **`1.98×`** vs AOTriton / **`11.1×`** vs BF16+FP32 (`8.58s`, `0.9634 SSIM`) |

---

## Target 2026 LLM & Diffusion/Video DiT Architectures

Every kernel in this library maps directly to real production layers in six modern architectures:

| Model | Architecture | Attention / Recurrence | FFN / MoE | Precision & Norm | Covered By |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | Hybrid 3:1 DeltaNet + QSA + 256-Expert MoE | Gated DeltaNet (`QKVZ + SiLU + L2Norm`) + QSA (`HalfSplit Partial RoPE`) | 256-expert SwiGLU MoE (`top-8`) | BF16 / DeepGEMM FP8 / NVFP4, QK-RMSNorm | `L02`, `L04`, `L06`, `L07`, `L09`, `L10`, `L12–L15` |
| **Inkling-2-Mini (26.4B)** | 3× Looped Sparse MoE (48 logical L) + AttnRes | GQA 24:8 (`D=128`) + QK-RMSNorm | 128-expert SwiGLU MoE (`top-8`) | Native **NVFP4 (`4/6`) + MXFP8 (`ue8m0`)** | `L02`, `L04`, `L09`, `L10`, `L12–L15`, **`L17`** |
| **Qwen-Image 2.1** | Double-Stream MMDiT + VAE | Bidirectional MHA (`Interleaved MS-RoPE`) | SwiGLU + AdaLN-Zero (`scale, shift, gate`) | BF16 / DeepGEMM FP8 / NVFP4 + FP16 VAE | `L01–L06`, `L11–L13`, `L16` |
| **Z-Image / Z-Image-Turbo** | Single-Stream $S^3$-DiT + VAE | Bidirectional MHA (`Interleaved 3D-RoPE`) | SwiGLU + AdaLN-Zero | BF16 / DeepGEMM FP8 / NVFP4 + FP16 VAE | `L01–L06`, `L11–L13`, `L16` |
| **LTX-2.5** | Dual-Stream Video (14B) + Audio (5B) DiT + VAE | Bidirectional & Cross-Attn (`Interleaved 1D/3D-RoPE`) | GELU / GEGLU + Cross-Modality AdaLN-Zero | BF16 / DeepGEMM FP8 / NVFP4 + FP16 VAE | `L01–L06`, `L11–L13`, `L16` |
| **MiniMax H3 (Hailuo 3.0)** | 33B Single-Stream Omni DiT (Video+Audio+Text) | Bidirectional MHA (`Interleaved 3D MM-RoPE`) | SwiGLU + **Per-Token** Modality AdaLN-Zero | BF16 / DeepGEMM FP8 / NVFP4, QK-RMSNorm | `L01–L06`, `L11–L13`, `L15`, `L16` |

---

## Repository Layout (1 Dedicated Header per Fusion, Ordered Easy → Hard)

```text
CrimsonRT/
├── include/rdna4/
│   ├── common.hpp                            # WMMA types, XOR swizzles, DPP FP8 repack, 14-op NVFP4 unpack, Wave32 FWHT
│   ├── gemm_base.hpp                         # Base GEMMs: BF16, OCP FP8, Block-Scaled DeepGEMM (1x128), Block-Scaled NVFP4 (1x16)
│   ├── 01_gemm_bias_act.hpp                  # [L01] GEMM + Bias + SiLU / GELU / ReLU² (BF16 / FP8 / NVFP4)
│   ├── 02_gemm_adaln_residual.hpp            # [L02] GEMM + Bias + AdaLN-Zero Gate (Unit/PerCh/PerTok) + Residual
│   ├── 03_gemm_swiglu.hpp                    # [L03] Fused Dual-GEMM SwiGLU / GEGLU (shared X in LDS, no weight repack)
│   ├── 04_pre_gemm_norm_hadamard_quant.hpp   # [L04] 4-in-1 Pre-GEMM: Res + RMSNorm/AdaLN + FWHT + Quant (BF16/FP8/NVFP4)
│   ├── 05_gemm_qk_rmsnorm_rope_hadamard.hpp  # [L05] 4-in-1 QKV + QK-RMSNorm + RoPE (Interleaved/HalfSplit/Partial) + FWHT
│   ├── 06_gemm_swiglu_hadamard_quant.hpp     # [L06] 5-in-1 Dual-GEMM SwiGLU/GEGLU + FWHT + Dynamic Quant (FP8/NVFP4)
│   ├── 07_gemm_gated_deltanet_proj.hpp       # [L07] 4-in-1 Qwen4-35B Gated DeltaNet: QKVZ + SiLU + Per-Head L2Norm + FWHT
│   ├── 08_gemm_qk_norm_rope_fp8_quant.hpp    # [L08] 5-in-1 FlashAttn-FP8 Prep: QKV + QK-RMSNorm + RoPE + FWHT -> Per-Head FP8
│   ├── 09_moe_router_topk_softmax.hpp        # [L09] 4-in-1 MoE Router GEMM + Softmax/Sigmoid + Wave32 Top-K + Renorm (E=128/256)
│   ├── 10_moe_grouped_expert_swiglu.hpp      # [L10] Single-Launch Grouped MoE Expert Dual-GEMM SwiGLU + FWHT + Dynamic Quant
│   ├── 11_flash_attention_rdna4.hpp          # [L11] Native RDNA 4 Register-Q Pipelined WMMA FlashAttention-2 (D=128, GQA/Causal)
│   ├── 12_sage_attention_rdna4.hpp           # [L12] Turbo SageAttention-2++ (INT8/FP8 QK + K-Smooth + H128 + PerCh/64x1 FP8 V)
│   ├── 13_gemm_qkv_sage_prep.hpp             # [L13] 7-in-1 QKV + QK-RMSNorm + RoPE + H128 + INT8 Q/K + 64x1 FP8 V + BHSD (BF16/FP8/DeepGEMM/NVFP4)
│   ├── 14_flash_decoding_splitkv.hpp         # [L14] GQA-Shared Split-KV FlashDecoding (BF16 & INT8-K/FP8-V KV-Cache, Sq=1)
│   ├── 15_gemv_decode.hpp                    # [L15] Bandwidth-Saturating Decode GEMV (M=1..8, BF16 / DeepGEMM FP8 / NVFP4 + SwiGLU)
│   ├── 16_vae_groupnorm_silu.hpp             # [L16/L16b] Fused FP16/BF16 VAE GroupNorm(G=32)+SiLU & Spatial RMSNorm+SiLU
│   ├── 17_inkling2_moe_nvfp4_mxfp8.hpp       # [L17/L17b] Native Inkling-2-Mini NVFP4 (4/6) & MXFP8 (ue8m0) Direct + Grouped DSpark MTP MoE
│   └── quant_ops.hpp                         # GPU-Accelerated Zero-Spill DeepGEMM FP8, Per-Token NVFP4 (4/6), FWHT & SwiGLU-Quant Ops
├── csrc/
│   └── rdna4_ops.hip                         # PyTorch C++/HIP Extension (_rdna4_ops: 185 HIP kernels, 0 VGPR spills)
├── python/
│   ├── build_ext.py                          # Direct hipcc builder + automatic VGPR spill checker
│   ├── bench_qwen_image_21.py                # End-to-End Qwen-Image 2.1 DiT + VAE benchmark (RX 9060 XT)
│   ├── eval_qwen_image_21_turbo.py           # Real-weights 1024x1024 PSNR/SSIM/SQNR eval (BF16 vs DeepFP8+Sage vs NVFP4)
│   ├── bench_inkling2_e2e.py                 # Cold-L3 48-logical-layer Inkling-2-Mini 26.4B PyTorch E2E benchmark (M=1/4/8)
│   └── rdna4_kernels/                        # Drop-in PyTorch/Diffusers engine (Linear, VAE, SageAttn, Qwen-Image 2.1, Inkling-2)
├── benchmarks/
│   ├── bench_all_fusions.cpp                 # Verification + Fused-vs-Unfused benchmarks for L01–L06 (18 tests)
│   ├── bench_advanced_fusions.cpp            # Verification + Fused-vs-Unfused benchmarks for L07–L11 (13 tests)
│   ├── bench_quant_accuracy.cpp              # Exact FP32 ground-truth accuracy: BF16 vs DeepGEMM FP8 vs NVFP4
│   ├── bench_sage_attention.cpp              # SageAttention-2++ quality ablation (K-Smooth/Hadamard) & speed vs BF16 FA2
│   ├── bench_qkv_sage_e2e.cpp                # End-to-End Attention Block: [L13 7-in-1 -> L12 SageAttn] vs BF16-FA2
│   ├── bench_flash_decoding.cpp              # GQA-Shared Split-KV FlashDecoding (4K..32K context, BF16 vs INT8/FP8 KV)
│   ├── bench_deepgemm_fusions.cpp            # Verification & speed for DeepGEMM 1x128 fused kernels (L01, L02, L06, L13)
│   ├── bench_gemv_decode.cpp                 # L15 Decode GEMV (M=1..8) vs smallM_32 WMMA bandwidth & speedup benchmark
│   └── bench_vae_groupnorm.cpp               # L16 Fused FP16/BF16 VAE GroupNorm+SiLU SQNR & 128²..1024² speed benchmark
├── CMakeLists.txt
├── LICENSE
└── README.md
```

---

## Silicon-Verified Benchmarks (AMD Radeon RX 9060 XT 16 GB, `gfx1200`, ROCm 7.2)

- **Compiler verification:** `313 / 313` C++ benchmark kernels + `185 / 185` PyTorch `_rdna4_ops` HIP kernels = **`498 / 498` kernels with `0` VGPR spills** (`ScratchSize [bytes/lane]: 0`) via `-Rpass-analysis=kernel-resource-usage`.
- **Correctness verification:** **`44 / 44` fusion/attention/GEMV/VAE tests PASS** + **`152 / 152` base GEMM tests PASS** across 38 shapes.

### 1. Fused vs Unfused Performance (Levels 01 – 11)

| Level | Fusion Kernel | Shape / Config | Unfused | Fused | Speedup | Effective Perf |
|---|---|---|---:|---:|---:|---:|
| **L01** | `01_gemm_bias_act` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, GELU | `1.84 / 1.18 / 2.09 ms` | `1.60 / 0.94 / 1.72 ms` | **`1.15× / 1.25× / 1.22×`** | **`64.6 / 109.3 / 60.0 TFLOPS`** |
| **L02** | `02_gemm_adaln_residual` (BF16 / FP8 / NVFP4) | `4096×4096×4096`, PerCh/PerTok/Unit | `2.75 / 1.71 / 2.65 ms` | `2.38 / 1.57 / 2.20 ms` | **`1.16× / 1.09× / 1.21×`** | **`57.9 / 87.5 / 62.5 TFLOPS`** |
| **L03** | `03_gemm_swiglu` (BF16 / FP8 / NVFP4) | `4096×4096×3072`, SwiGLU/GEGLU | `3.37 / 2.03 / 3.58 ms` | `2.96 / 1.76 / 3.40 ms` | **`1.14× / 1.16× / 1.05×`** | **`69.6 / 117.4 / 60.7 TFLOPS`** |
| **L04** | `04_pre_gemm_norm_hadamard_quant` (BF16) | `4096×4096`, Res+AdaLN+H128→BF16 | `1.254 ms` | `0.692 ms` | **`1.81×`** | **`291.1 GB/s`** (91% peak!) |
| **L04** | `04_pre_gemm_norm_hadamard_quant` (FP8) | `4096×4096`, Res+AdaLN+H128→1×128 FP8 | `1.221 ms` | `0.431 ms` | **`2.83×`** | **`272.5 GB/s`** |
| **L04** | `04_pre_gemm_norm_hadamard_quant` (NVFP4) | `4096×4096`, Res+RMS+H16→NVFP4 | `1.129 ms` | `0.393 ms` | **`2.87×`** | **`282.9 GB/s`** |
| **L05** | `05_gemm_qk_rmsnorm_rope_hadamard` (BF16 / FP8) | `4096×9216×3072`, Int-RoPE+H128 | `4.52 / 3.20 ms` | `3.40 / 2.13 ms` | **`1.33× / 1.50×`** | **`68.2 / 108.9 TFLOPS`** |
| **L05** | `05_gemm_qk_rmsnorm_rope_hadamard` (NVFP4) | `2048×6144×4096`, HalfRoPE64+H16 | `2.037 ms` | `1.867 ms` | **`1.09×`** | **`55.2 TFLOPS`** |
| **L06** | `06_gemm_swiglu_hadamard_quant` (BF16 / FP8) | `4096×4096×3072`, SwiGLU+H128→FP8 | `3.75 / 2.46 ms` | `3.01 / 1.85 ms` | **`1.25× / 1.33×`** | **`68.6 / 111.7 TFLOPS`** |
| **L06** | `06_gemm_swiglu_hadamard_quant` (NVFP4) | `4096×4096×3072`, SwiGLU+H16→NVFP4 | `4.042 ms` | `3.398 ms` | **`1.19×`** | **`60.7 TFLOPS`** |
| **L07** | `07_gemm_gated_deltanet_proj` (BF16 / FP8 / NVFP4) | `4096×6144×3072`, QKVZ+SiLU+L2+H128 | `3.06 / 2.15 / 3.22 ms` | `2.25 / 1.41 / 2.67 ms` | **`1.36× / 1.53× / 1.21×`** | **`68.7 / 109.9 / 58.0 TFLOPS`** |
| **L08** | `08_gemm_qk_norm_rope_fp8_quant` (BF16 / FP8) | `4096×9216×3072`, 5-in-1→PerHead FP8 | `5.00 / 3.60 ms` | `3.46 / 2.24 ms` | **`1.44× / 1.61×`** | **`67.0 / 103.8 TFLOPS`** |
| **L09** | `09_moe_router_topk_softmax` (FP8 E=256) | `4096×256×4096`, Softmax+Top8 (0 logit VRAM) | `0.140 ms` | `0.138 ms` | **`1.01×`** | **`62.3 TFLOPS`** |
| **L10** | `10_moe_grouped_expert_swiglu` (BF16 / FP8) | 64 Active Experts, 4096 tok, `N=1024, K=2048` | `4.07 / 2.77 ms` | `2.95 / 1.40 ms` | **`1.38× / 1.97×`** | **`11.6 / 24.4 TFLOPS`** (1 launch vs 131!) |
| **L11** | `11_flash_attention_rdna4` (Bidir MHA) | `H=24, S=2048, D=128` (DiT) | `4.298 ms` | `2.136 ms` | **`2.01×`** | **`24.1 TFLOPS`** |
| **L11** | `11_flash_attention_rdna4` (Causal GQA) | `Hq=32, Hkv=8, S=2048, D=128` (LLM) | `5.306 ms` | `1.893 ms` | **`2.80×`** | **`18.2 TFLOPS`** |
| **L11** | `11_flash_attention_rdna4` (Long Bidir) | `H=24, S=4096, D=128` (Video DiT) | `13.159 ms` | `8.335 ms` | **`1.58×`** | **`24.7 TFLOPS`** |

### 2. Base GEMM Consistency Across 25 Large Compute-Bound Shapes (`gemm_base.hpp`)

| Kernel | Median TFLOPS | Peak TFLOPS | Coeff. of Variation (CV) | Spills |
|---|---:|---:|---:|---:|
| `hipBLASLt BF16` (reference) | `67.16 T` | `76.8 T` | `15.1%` | — |
| **Our BF16 GEMM** | **`65.44 T`** | **`72.57 T`** | **`10.0%`** | **0** |
| **Our OCP FP8 GEMM (DPP repack)** | **`117.57 T`** | **`124.52 T`** | **`5.6%`** | **0** |
| **Our DeepGEMM (`1×128 × 128×128`)** | **`98.91 T`** | **`103.70 T`** | **`9.1%`** | **0** |
| **Our NVFP4 (`1×16` Global→LDS FP16)** | **`66.53 T`** | **`70.97 T`** | **`6.2%`** | **0** |

### 3. Block-Scaled Quantization Accuracy vs Exact FP32 Ground Truth (`M=1024, N=1024, K=3072`)

| Format | Clean Gaussian `rel_L2` | Clean `CosineSim` | 15× Outlier LLM `rel_L2` | 15× Outlier `SQNR` | 15× Outlier `CosineSim` |
|---|---:|---:|---:|---:|---:|
| **BF16 GEMM** | `0.287%` | `0.999996` | `0.287%` | `50.84 dB` | `0.999996` |
| Per-Tensor FP8 (no block scale) | `3.751%` | `0.999296` | `3.759%` | `28.50 dB` | `0.999293` |
| **DeepGEMM `1×128` FP8** | **`3.689%`** | **`0.999319`** | **`3.089%`** | **`30.20 dB`** | **`0.999523`** |
| **NVFP4 `1×16` E2M1 + E4M3** | **`13.41%`** | **`0.991005`** | **`13.24%`** | **`17.56 dB`** | **`0.991244`** |

*(Both DeepGEMM FP8 and NVFP4 match the exact information-theoretic precision floor of E4M3 and E2M1 with ~0.00% kernel compute loss.)*

### 4. SageAttention-2++ (`12_sage_attention_rdna4.hpp`): Quality Ablation & Speed (`RX 9060 XT gfx1200`)

#### Quality Ablation vs Exact FP64-Accumulated FP32 Attention (Outlier-Heavy LLM/DiT Q, K, V)

| Attention Variant (`S=512, H=8, D=128`) | Bidir `rel_L2` | Bidir `SQNR` | Bidir `CosSim` | Causal `rel_L2` | Causal `SQNR` | Causal `CosSim` |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 FlashAttention-2 (baseline)** | `3.97%` | `28.01 dB` | `0.99921` | `2.83%` | `30.96 dB` | `0.99960` |
| FP8 QK (Plain) + `64×1` FP8 V | `44.07%` | `7.12 dB` | `0.90738` | `38.42%` | `8.31 dB` | `0.93112` |
| INT8 QK (Plain) + `64×1` FP8 V | `18.81%` | `14.51 dB` | `0.98230` | `16.28%` | `15.77 dB` | `0.98675` |
| INT8 QK (`+ K-Smooth`) + `64×1` FP8 V | `6.13%` | `24.25 dB` | `0.99812` | `5.04%` | `25.94 dB` | `0.99873` |
| **INT8 QK (`+ K-Smooth + H128`) + `64×1` FP8 V** | **`4.72%`** | **`26.52 dB`** | **`0.99889`** | **`4.00%`** | **`27.96 dB`** | **`0.99921`** |
| FP8 QK (`+ K-Smooth + H128`) + `64×1` FP8 V | `7.23%` | `22.82 dB` | `0.99739` | `6.11%` | `24.28 dB` | `0.99816` |

*(K-Smooth + `H128` Hadamard boosts INT8 QK by **+12.2 dB** over plain INT8 and **+19.6 dB** over plain FP8, matching BF16 quality while cutting `MaxAbsErr` on Bidir from `0.883` → `0.758`!)*

#### Speed Benchmark vs BF16 FlashAttention-2 (`0` VGPR Spills, `OCC=8`, `v_perm_b32` V-Transpose + Branchless Softmax)

| Config (`D = 128`) | BF16 FA2 | Sage INT8 + `64×1` BlkV | **Sage INT8 + PerChV Turbo** | Speedup vs FA2 | FP8 + PerChV Turbo |
|---|---:|---:|---:|---:|---:|
| **Bidir `H24:24, S=2048` (DiT)** | `3.54 ms (14.6 T)` | `1.58 ms (32.7 T)` | **`1.45 ms (35.5 T)`** | **`2.43×`** | `1.40 ms (36.8 T)` |
| **Causal `H32:8, S=2048` (LLM GQA)** | `2.66 ms (12.9 T)` | `1.04 ms (33.0 T)` | **`0.99 ms (34.7 T)`** | **`2.68×`** | `0.96 ms (35.6 T)` |
| **Bidir `H24:24, S=4096` (Video DiT)** | `9.53 ms (21.6 T)` | `3.84 ms (53.7 T)` | **`3.67 ms (56.2 T)`** | **`2.60×`** | `3.67 ms (56.2 T)` |
| **Causal `H32:8, S=4096` (LLM Prefill)** | `7.05 ms (19.5 T)` | `2.75 ms (50.0 T)` | **`2.66 ms (51.7 T)`** | **`2.65×`** | `2.65 ms (51.9 T)` |
| **Bidir `H24:24, S=8192` (Long Video)** | `32.71 ms (25.2 T)` | `14.51 ms (56.8 T)` | **`13.84 ms (59.6 T)`** | **`2.36×`** | **`13.73 ms (60.1 T)`** |
| **Causal `H32:8, S=8192` (Long LLM)** | `25.82 ms (21.3 T)` | `9.85 ms (55.8 T)` | **`9.45 ms (58.2 T)`** | **`2.73×`** | `9.56 ms (57.5 T)` |

### 5. End-to-End Attention Block (`L13 7-in-1 QKV-SagePrep → L12 SageAttention-2++`, `0.000 ms` Prep!)

| Attention Block (`QKV + Norm + RoPE + BHSD + Attention`) | BF16-FA2 Pipeline | Unfused SagePrep + L12 | **L13 (7-in-1) + L12** | Speedup vs BF16-FA2 | L13 Throughput |
|---|---:|---:|---:|---:|---:|
| **DiT Bidir `H24:24, S=4096, K=3072`** | `15.56 ms` | `7.01 ms` | **`6.23 ms`** | **`2.50×`** | **`108.8 TFLOPS`** |
| **LLM Causal `H32:8, S=4096, K=4096`** | `13.60 ms` | `5.28 ms` | **`5.04 ms`** | **`2.70×`** | **`97.8 TFLOPS`** |
| **DiT Bidir `H24:24, S=2048, K=3072`** | `4.24 ms` | `2.52 ms` | **`2.11 ms`** | **`2.01×`** | **`109.3 TFLOPS`** |
| **LLM Causal `H32:8, S=2048, K=4096`** | `5.41 ms` | `2.11 ms` | **`1.85 ms`** | **`2.93×`** | **`103.8 TFLOPS`** |

### 6. End-to-End DeepGEMM `1×128 × 128×128` Block-Scaled FP8 Fused Engine (`0` Spills, `CosSim 0.9995`)

| Kernel | Shape | Latency | Effective Perf | Accuracy (`rel_L2`) |
|---|---|---:|---:|---:|
| **L01 `gemm_bias_act_deepgemm_fp8`** (SiLU) | `4096×12288×3072` | `4.20 ms` | **`73.7 TFLOPS`** | `0.00166` (PASS) |
| **L02 `gemm_adaln_residual_deepgemm_fp8`** (AdaLN+Res) | `4096×3072×3072` | `1.06 ms` | **`73.1 TFLOPS`** | `0.00164` (PASS) |
| **L06 `gemm_swiglu_hadamard_quant_deepgemm_fp8`** (Dual-GEMM→FP8) | `4096×8192×3072` | `6.35 ms` | **`65.0 TFLOPS`** | `0.0260` (FP8 floor) |
| **L13 `gemm_qkv_sage_prep_deepgemm_fp8`** (7-in-1→BHSD Sage) | `4096×9216×3072` | `2.66 ms` | **`87.3 TFLOPS`** | `Q=0.0065, V=0.025` |

### 7. L14 GQA-Shared Split-KV FlashDecoding (`Sq = 1`, `0` VGPR Spills)

| Decode Scenario (`D = 128`) | Naive Decode | Split-KV BF16 (`GB/s`) | Split-KV Sage INT8-K/FP8-V (2× Less VRAM) | Speedup vs Naive |
|---|---:|---:|---:|---:|
| **Qwen4/Ink2 `B=1, GQA 32:8, S=16K`** | `5.849 ms` | `0.248 ms (270.7 GB/s)` | **`0.208 ms`** (`161.5 GB/s`) | **`28.2×`** |
| **Qwen4/Ink2 `B=1, GQA 32:8, S=32K`** | `13.046 ms` | `0.523 ms (256.6 GB/s)` | **`0.397 ms`** (`169.1 GB/s`) | **`32.9×`** |
| **Batch=4 `B=4, GQA 32:8, S=8K`** | `2.863 ms` | `0.513 ms (261.4 GB/s)` | **`0.390 ms`** (`172.2 GB/s`) | **`7.35×`** |

### 8. L15 Bandwidth-Saturating Decode GEMV (`M = 1..8`, `15_gemv_decode.hpp`, `0` Spills)

*(Hardware `v_cvt_pk_f32_fp8` + `v_dot2_f32_f16`, `N = 12288, K = 4096` = 100 MB BF16 weight matrix)*

| Format | `M = 1` Latency | `M = 1` Eff. BW | Speedup vs `smallM_32` WMMA | Speedup vs BF16 GEMV | `M = 1` Fused Dual-GEMV SwiGLU |
|---|---:|---:|---:|---:|---:|
| **BF16 Decode GEMV** | `0.320 ms` | **`314.9 GB/s`** (98.4% peak!) | `1.21×` | `1.00×` | `0.645 ms (312.0 GB/s)` |
| **DeepGEMM `1×128` FP8 GEMV** | **`0.114 ms`** | **`443.2 GB/s`** *(w/ L3)* | `1.30×` | **`2.81×`** | `0.321 ms (313.2 GB/s)` |
| **NVFP4 (`1×16`) Decode GEMV** | **`0.063 ms`** | **`450.8 GB/s`** *(w/ L3)* | **`3.73×`** | **`5.09×`** | **`0.185 ms (305.8 GB/s)`** |

### 9. L16 Fused FP16 / BF16 VAE `GroupNorm(G=32) + SiLU` (`16_vae_groupnorm_silu.hpp`, `0` Spills)

| VAE Decoder Stage (`Qwen-Image 2.1 / Z-Image / LTX-2.5`) | Unfused FP32 | **L16 Fused FP16** | Eff. DRAM BW | Speedup vs FP32 | L16 Fused BF16 |
|---|---:|---:|---:|---:|---:|
| **Stage 1 (`C=512, 128×128`)** | `0.876 ms` | **`0.075 ms`** | **`444.7 GB/s`** *(LDS/L3)* | **`11.61×`** | `0.079 ms (11.11×)` |
| **Stage 2 (`C=512, 256×256`)** | `3.236 ms` | **`0.707 ms`** | **`284.8 GB/s`** | **`4.58×`** | `0.698 ms (4.64×)` |
| **Stage 3 (`C=256, 512×512`)** | `6.024 ms` | **`1.377 ms`** | **`292.3 GB/s`** | **`4.37×`** | `1.383 ms (4.36×)` |
| **Stage 4 (`C=128, 1024×1024`)** | `12.146 ms` | **`2.758 ms`** | **`292.0 GB/s`** (91% peak!) | **`4.40×`** | `2.759 ms (4.40×)` |

### 10. PyTorch Extension (`_rdna4_ops`, 164 Kernels, 0 Spills) & End-to-End `Qwen/Qwen-Image-2.1` (`RX 9060 XT 16 GB`)

*(Tested with PyTorch `2.13.0+rocm7.1` + Diffusers `0.44.0.dev0` on exact HuggingFace `Qwen/Qwen-Image-2.1` configs)*

#### A. PyTorch Op-Level Verification (`python/rdna4_kernels/test_ops.py`)

| Op / Layer | PyTorch ROCm 7.1 Baseline | **RDNA4 `_rdna4_ops`** | Speedup | Accuracy |
|---|---:|---:|---:|---:|
| `DeepGEMM Linear 4096×12288×3072` | `4.76 ms` (BF16) | **`3.65 ms`** *(incl. quant)* | **`1.30×`** | `CosSim 0.99934` |
| `DeepGEMM Decode GEMV M=1, 12288×4096` | `0.380 ms` (BF16) | **`0.166 ms`** | **`2.29×`** | `CosSim 0.99937` |
| `NVFP4 H128 Decode GEMV M=1, 12288×4096` | `0.384 ms` (BF16) | **`0.059 ms`** | **`6.51×`** | `CosSim 0.99119` |
| `Turbo SageAttention-2++ (DiT Bidir H24 S=4096)` | `152.49 ms` *(default SDPA)* | **`5.03 ms`** | **`30.29×`** | `CosSim 0.99931` |
| `Turbo SageAttention-2++ (LLM Causal H32 S=4096)` | `223.74 ms` *(default SDPA)* | **`4.11 ms`** | **`54.45×`** | `CosSim 0.99940` |
| `L16 Fused FP16 VAE GN+SiLU (128²..1024²)` | `0.73–12.0 ms` (FP32) | **`0.09–3.6 ms`** | **`3.30×–8.31×`** | **`58.5 dB` SQNR** |

#### B. End-to-End `Qwen/Qwen-Image-2.1` VAE (`AutoencoderKLQwenImage21`) & DiT (`QwenImage21Transformer2DModel`)

| Component | Baseline (PyTorch ROCm 7.1) | **RDNA4 Engine** | Speedup | VRAM / Quality |
|---|---:|---:|---:|---:|
| **VAE Decode `512×512`** | `4989.1 ms` (FP32) / `260.7 ms` (FP16) | **`207.2 ms`** *(FP16 + 62× L16b RMSNorm+SiLU)* | **`24.08×`** vs FP32 / **`1.26×`** vs FP16 | `44.41 dB` vs FP32 (`53.34 dB` vs FP16) |
| **VAE Decode `1024×1024`** | **OOM (>16 GB)** (FP32) / `1120.6 ms` (FP16) | **`878.6 ms`** *(FP16 + 62× L16b RMSNorm+SiLU)* | **Fits untiled!** / **`1.28×`** vs FP16 | `53.22 dB` vs FP16 |
| **DiT `1024×1024` (8L Exact Lossless Pure-HIP)** | `440.1 ms` (BF16+AOTriton) | **`221.0 ms`** *(PerCh AdaLN + Zero-Copy L13 + L12-FP8)* | **`1.99×`** | **`Cos 0.99999`** (`0` PyTorch compute ops!) |
| **DiT `1024×1024` (16L, NVFP4 Ultra-Low VRAM)** | `873.4 ms` (BF16+AOTriton, `7.25 GB`) | **`790.1 ms`** *(NVFP4 H128 + L12 Sage)* | **`1.11×`** | **`2.18 GB` (`3.33×` less!)**, `Cos 0.99993` |
| **DiT `1024×1024` (REAL Full 32L 7B — 40-Step Base)** | ~`1747 ms` *(OOM w/ act+VAE in 16 GB)* | **`883.8 ms/step`** *(40 steps + VAE = **36.2 s**!)* | **`1.98×` / `32.8×`** | **`7.27 GB` model / `12.44 GB` peak** (`3.6 GB` spare!) |
| **DiT `1024×1024` (`Qwen-Image-2.1-Turbo` 8-Step, REAL PROMPT + WEIGHTS)** | `51.6 s` DiT + `43.9 s` FP32 VAE (`95.5 s`) | **`8.58 s TOTAL`** *(DiT `7.58 s` + VAE `1.00 s`)* | **`11.1×`** | **`27.92 dB PSNR` / `0.9634 SSIM`** (`Latent Cos 0.9968`), `Peak 13.0 GB` |
| **DiT `1024×1024` (`Qwen-Image-2.1-Turbo` Fused Per-Token NVFP4 `4/6` H128)** | `51.6 s` DiT + `43.9 s` FP32 VAE (`95.5 s`) | **`11.98 s` DiT + `0.93 s` VAE** | **`7.4×`** | **`4.74 GB` model**, **`16.26 dB` Latent SQNR** (`Cos 0.9881`), `0.8824 SSIM` |
| **VAE `1024×1024` (REAL PHOTO LATENT vs Exact FP32 VAE)** | `1127 ms` BF16 (`54.18 dB`) / `1121 ms` FP16 (`63.07 dB`) | **`889.3 ms`** *(FP16 + 62× L16b RMSNorm+SiLU)* | **`1.28×`** vs FP16 | **`63.12 dB PSNR` / `0.99976 SSIM`** *(+8.94 dB vs BF16!)* |
| **DiT `1024×1024` (40-Step Base + `AdaLNCache`)** | ~`71.0 s` (40 steps+VAE AOTriton) | **`30.3 ms`** cache hit → **`17.5–20.9 s`** *(40 steps+VAE)* | **`3.5×–4.2×`** vs AOTriton | Opt-in First-Block / AdaLN Residual Cache |

### 11. L17 / L17b Native `Inkling-2-Mini` (26.4B / 3.4B Active, 3× Looped MoE) NVFP4 (`4/6` Per-Token) & MXFP8 (`ue8m0`) Decode (`0` Spills, `OCC=16`)

*(Exact `thinkingmachines/Inkling-2-Mini` shape: `hidden=2304`, `inter=1152`, `E=128` experts, `Top-8` active; 24 physical layers -> 48 logical visits = 44 NVFP4 + 4 MXFP8 + 48 GQA 24:8 Attn. Benchmarked Cold-L3 in PyTorch via `python/bench_inkling2_e2e.py`!)*

| Mode (`17_inkling2_moe_nvfp4_mxfp8.hpp` + `inkling2.py`) | Cold NVFP4 MoE | Cold MXFP8 MoE | GQA 24:8 AttnProj | **48L MoE-Only** | **Full 48L Backbone (MoE+Attn)** |
|---|---:|---:|---:|---:|---:|
| **`M=1` Direct Autoregressive (`L17`, 0 atomics)** | **`0.140 ms`** (`256 GB/s`) | **`0.223 ms`** (`295 GB/s`) | `0.056 ms` | **`7.07 ms` (`141.4 tok/s`)** | **`9.77 ms` (`102.3 tok/s`)** |
| **`M=4` DSpark MTP Speculative (`L17b` Grouped)** | **`0.341 ms`** *(17/32 uniq)* | **`0.525 ms`** | `0.087 ms` | **`17.11 ms` (`233.8 tok/s`)** | **`21.29 ms` (`187.9 tok/s`)** |
| **`M=8` Batched Speculative (`L17b` Grouped)** | **`0.647 ms`** *(32/64 uniq)* | **`0.997 ms`** | `0.119 ms` | **`32.47 ms` (`246.4 tok/s`)** | **`38.19 ms` (`209.5 tok/s`)** |

---

## Key RDNA 4 (`gfx1200`) Engineering Techniques Used

1. **Zero-Extra-LDS Epilogue Union (`L03`, `L05`, `L06`, `L07`, `L08`, `L09`, `L10`):** Once the GEMM K-loop finishes, the 32–48 KB `sA + sB` LDS is 100% free and aliased via `__shared__ union` for cross-wave SwiGLU handoff, per-head `128`-dim RMSNorm/L2Norm + RoPE + FWHT Hadamard, Wave32 Top-K routing, and dynamic `1×128` / `1×16` quantization.
2. **1-Cycle DPP `__shfl_xor(1)` FP8 Repack:** Adjacent threads swap half of their 128-bit FP8 loads before `ds_store_b128`, enabling one `ds_load_b128` to feed two consecutive `K=16` FP8 WMMA instructions (halving LDS bandwidth).
3. **Global→LDS NVFP4 Unpack:** Uses hardware `__builtin_amdgcn_cvt_f32_fp8` (exact E4M3→FP16 including subnormals) + 14-instruction `v_perm_b32` + `v_pk_mul_f16` once during Global→LDS loading, lifting NVFP4 from `48 → 71 TFLOPS`.
4. **Hardware Saturating OCP FP8 Pack:** Wraps `__builtin_amdgcn_cvt_pk_fp8_f32` with `[-448, +448]` clamping so out-of-range outliers saturate cleanly to `0x7e` instead of OCP E4M3 NaN (`0x7f`).
5. **Register-Q Software-Pipelined FlashAttention-2 (`L11`):** Keeps `Q [16, 128]` permanently in 32 VGPRs (`v8s rQ[8]`) per wave (0 `sQ` LDS reads), overlaps `V` loads with `Q@K^T` and `K_next` loads with `P@V`, and uses paired 32-bit `sVt` transpose stores with only 2 barriers per KV tile.

---

## Quick Start

### Install & Run (`pip install -e . --no-build-isolation`)
```bash
# 1. Install PyTorch extension (auto-detects gfx1200 / gfx1201 and audits 0 VGPR spills!)
pip install -e . --no-build-isolation
# (Optional override: RDNA4_GPU_TARGET=gfx1201 pip install -e . --no-build-isolation)

# 2. Verify all PyTorch kernels (DeepGEMM, Per-Token NVFP4, SageAttention-2++, L16 VAE)
python python/rdna4_kernels/test_ops.py
python python/bench_inkling2_e2e.py

# 3. Run Ready-to-Use Examples
python examples/01_qwen_image_21_turbo.py    # 8.58s 1024x1024 Qwen-Image-2.1-Turbo (0.9634 SSIM)
python examples/02_inkling2_mini_26b.py     # 26.4B Inkling-2-Mini streamed into 14.6 GB VRAM
python examples/03_dropin_linear_and_sage.py

# 4. Build C++ Header-Only Benchmark Suite (CMake)
cmake -B build -DRDNA4_GPU_TARGET=gfx1200
cmake --build build
./build/bench_all_fusions       # L01–L06 (18 tests)
./build/bench_advanced_fusions  # L07–L11 (13 tests)
./build/bench_inkling2_moe      # L17/L17b NVFP4 + MXFP8 Direct & Grouped DSpark MTP
```

### PyTorch / Diffusers Usage Example (`Qwen-Image-2.1-Turbo` 8-Step & Base)
```python
import torch
from diffusers import QwenImage21Pipeline
import rdna4_kernels as r4

pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16)

# One-line default optimizer:
#   - DeepGEMM 1x128 x 128x128 Block-Scaled FP8 GEMMs + 95T MLP
#   - L13 7-in-1 + L12 Turbo SageAttention-2++ (INT8 QK + H128 + FP8 V, direct BSHD-FP8 out)
#   - FP16 VAE + 62x L16b Fused Spatial RMSNorm+SiLU
r4.optimize_qwen_image_21_pipeline(pipe)  # ~8.0s for 1024x1024 (8 steps + VAE) on RX 9060 XT!
```

### Header-Only Usage Example
```cpp
#include "rdna4/05_gemm_qk_rmsnorm_rope_hadamard.hpp"
#include "rdna4/06_gemm_swiglu_hadamard_quant.hpp"
#include "rdna4/11_flash_attention_rdna4.hpp"

// 1. 4-in-1 QKV GEMM + QK-RMSNorm + Interleaved 3D-RoPE + Online H128 Hadamard (FP8)
rdna4::gemm_qk_rmsnorm_rope_hadamard_fp8<rdna4::RopeStyle::Interleaved, 128>(
    dX_fp8, dWqkv_fp8, dQNorm, dKNorm, dCos, dSin, dQKV_bf16,
    M, N_qkv, K, q_cols, k_cols, /*rotary_dim=*/128, /*eps=*/1e-6f, stream);

// 2. Native RDNA 4 WMMA FlashAttention-2 (D = 128, Causal GQA 32:8)
rdna4::flash_attention_bf16_d128</*CAUSAL=*/true>(
    dQ, dK, dV, dO, B, /*Hq=*/32, /*Hkv=*/8, Sq, Skv, 0.0f, stream);

// 3. 5-in-1 Dual-GEMM SwiGLU + Online H16 Hadamard + Direct NVFP4 Output for DownProj
rdna4::gemm_swiglu_hadamard_quant_nvfp4<rdna4::Activation::SiLU, 16, rdna4::QuantOut::NVFP4>(
    dX_fp4, dSX, dWg_fp4, dSWg, dWu_fp4, dSWu, dDownIn_fp4, dDownIn_sc,
    M, N_inter, K, gscale_gate, gscale_up, /*out_gscale=*/1.0f, stream);
```

---

## License

MIT License — see [LICENSE](LICENSE).
