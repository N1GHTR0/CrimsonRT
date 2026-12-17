# Third-party notices

CrimsonRT is MIT licensed (see `LICENSE`). Two headers contain code adapted from comfy-kitchen and are therefore
`MIT AND Apache-2.0`. The Apache License 2.0 text is in `LICENSES/Apache-2.0.txt`.

## comfy-kitchen

ComfyKitchen, Copyright (c) 2025 Comfy Org. All rights reserved. Apache-2.0.
This product includes software developed at NVIDIA CORPORATION.
Source: https://github.com/Comfy-Org/comfy-kitchen (v0.2.44, `comfy_kitchen/backends/hip`)

| File here | Adapted from | What was taken | What was changed |
|---|---|---|---|
| `include/rdna4/18_int8_fused_gemm.hpp` | `ops/gemm_int8.hip` | 256x256x64 block, double-buffered LDS, inline-asm loads behind `s_wait_loadcnt`, chunk swizzle, the INT8 + Hadamard-256 format | transposed accumulator, fused epilogues (SwiGLU, residual, QK-norm + RoPE + quantized Q/K/V), register-only Hadamard quantizer, contiguous A tiles |
| `include/rdna4/19_int8_transposed_attention.hpp` | `sage_attention/int8_attn.hip` | transposed score matrix, register-resident P, lazy rescaling, integer-sum normalization, biased accumulator | Hadamard-rotated V with tile scales, per-token text scales, next-tile prefetch, token-major output |

Running the text prefix apart from the image in the first denoising step follows ComfyUI's Qwen-Image 2.1 model. No
ComfyUI code (GPL-3.0) is included.
