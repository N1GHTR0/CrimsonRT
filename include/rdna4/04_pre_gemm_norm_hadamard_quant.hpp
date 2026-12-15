#pragma once
// ============================================================================
// rdna4/04_pre_gemm_norm_hadamard_quant.hpp — [Level 4 Fusion] Pre-GEMM Mega-Fusion:
//   (Residual Add +) RMSNorm / AdaLN-Modulate + Online FWHT Hadamard + Dynamic Quantize
//
// Fuses 4 memory-bound pre-GEMM operations into ONE single DRAM pass:
//   1. Optional Residual Add:  h = X + Res (optional in-place writeback to Res)
//   2. RMSNorm + Optional AdaLN Modulate:
//        y = (h / rms(h)) * gamma                  (Qwen4-35B, Inkling-2-Mini)
//        y = y * (1 + adaln_scale) + adaln_shift   (Qwen-Image 2.1, Z-Image, LTX-2.5, MiniMax H3)
//   3. Online Fast Walsh-Hadamard Transform (HAD_SIZE = 0, 16, 32, or 128) in Wave32 registers
//   4. On-the-fly Dynamic Quantization:
//        - QuantOut::BF16         -> BF16 [M, D]
//        - QuantOut::DeepGEMM_FP8 -> OCP FP8 [M, D] + FP32 scale [D/128, M] (exact DeepGEMM layout!)
//        - QuantOut::NVFP4        -> Packed E2M1 [M, D/2] + E4M3 scale [M, D/16] (exact NVFP4 layout!)
//
// Hardware mapping:
//   - 1 CTA (256 threads = 8 Wave32s) per token row m (supports any D <= 16384, D % 128 == 0)
//   - Each Wave32 owns 128 contiguous elements (4 floats/lane) = 1 DeepGEMM block = 8 NVFP4 blocks!
//   - 0 extra VRAM round-trips, 0 VGPR spills!
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

template <bool HAS_RESIDUAL, bool HAS_ADALN, int HAD_SIZE, QuantOut QOUT>
__global__ __launch_bounds__(256, 2)
void pre_gemm_norm_hadamard_quant_kernel(
    const uint16_t* __restrict__ X,          // [M, D] BF16
    uint16_t* __restrict__ residual,         // optional [M, D] BF16 (read & optionally updated)
    const uint16_t* __restrict__ gamma,      // optional [D] BF16 (nullptr -> 1.0)
    const uint16_t* __restrict__ adaln_sc,   // optional [D] or [M, D] BF16 (scale)
    const uint16_t* __restrict__ adaln_sh,   // optional [D] or [M, D] BF16 (shift)
    bool adaln_per_token,                    // true for MiniMax H3 / LTX-2.5 per-token AdaLN
    bool write_residual,
    void* __restrict__ out_data,             // BF16 [M,D] | FP8 [M,D] | FP4 [M,D/2]
    void* __restrict__ out_scale,            // nullptr    | FP32 [D/128,M] | E4M3 [M,D/16]
    int M, int D, float eps, float nvfp4_global_scale) {

    extern __shared__ float sRow[]; // D floats (e.g. 4096 -> 16KB; max 16384 -> 64KB? Use dynamic smem!)
    __shared__ float sRed[8];

    int m = blockIdx.x;
    if (m >= M) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const uint16_t* x_row = X + (size_t)m * D;
    uint16_t* r_row = HAS_RESIDUAL ? (residual + (size_t)m * D) : nullptr;

    // Pass 1: Vectorized read X (+ Residual) -> store FP32 to sRow + accumulate sum_sq
    float local_sq = 0.0f;
    for (int base = wid * 128; base < D; base += 8 * 128) {
        int col0 = base + lane * 4;
        uint64_t x4 = *reinterpret_cast<const uint64_t*>(x_row + col0);
        uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
        uint16_t rv[4];
        if constexpr (HAS_RESIDUAL) {
            uint64_t r4 = *reinterpret_cast<const uint64_t*>(r_row + col0);
            __builtin_memcpy(rv, &r4, 8);
        }
        uint16_t out_r[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float v = bf16_to_float(xv[k]);
            if constexpr (HAS_RESIDUAL) {
                v += bf16_to_float(rv[k]);
                if (write_residual) out_r[k] = float_to_bf16_rn(v);
            }
            sRow[col0 + k] = v;
            local_sq = fmaf(v, v, local_sq);
        }
        if constexpr (HAS_RESIDUAL) {
            if (write_residual) {
                uint64_t wr; __builtin_memcpy(&wr, out_r, 8);
                *reinterpret_cast<uint64_t*>(r_row + col0) = wr;
            }
        }
    }

    float wsum = wave32_sum(local_sq);
    if (lane == 0) sRed[wid] = wsum;
    __syncthreads();

    float total_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) total_sq += sRed[w];
    float inv_rms = rsqrtf(total_sq / (float)D + eps);

    const uint16_t* sc_row = (HAS_ADALN && adaln_sc) ? (adaln_per_token ? (adaln_sc + (size_t)m * D) : adaln_sc) : nullptr;
    const uint16_t* sh_row = (HAS_ADALN && adaln_sh) ? (adaln_per_token ? (adaln_sh + (size_t)m * D) : adaln_sh) : nullptr;

    // Pass 2: Per 128-element Wave32 block -> Norm/AdaLN -> FWHT Hadamard -> Quantize -> Coalesced Store
    for (int base = wid * 128; base < D; base += 8 * 128) {
        int col0 = base + lane * 4;
        float v[4];
        uint16_t gv[4], sv[4], hv[4];
        if (gamma) { uint64_t g4 = *reinterpret_cast<const uint64_t*>(gamma + col0); __builtin_memcpy(gv, &g4, 8); }
        if constexpr (HAS_ADALN) {
            if (sc_row) { uint64_t s4 = *reinterpret_cast<const uint64_t*>(sc_row + col0); __builtin_memcpy(sv, &s4, 8); }
            if (sh_row) { uint64_t h4 = *reinterpret_cast<const uint64_t*>(sh_row + col0); __builtin_memcpy(hv, &h4, 8); }
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float x = sRow[col0 + k] * inv_rms;
            if (gamma) x *= bf16_to_float(gv[k]);
            if constexpr (HAS_ADALN) {
                float sc = sc_row ? (1.0f + bf16_to_float(sv[k])) : 1.0f;
                float sh = sh_row ? bf16_to_float(hv[k]) : 0.0f;
                x = fmaf(x, sc, sh);
            }
            v[k] = x;
        }

        // Online Fast Walsh-Hadamard Transform in Wave32 registers (0 LDS!)
        wave32_fwht_4f<HAD_SIZE>(v, lane);

        if constexpr (QOUT == QuantOut::BF16) {
            uint16_t ob[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) ob[k] = float_to_bf16_rn(v[k]);
            uint64_t packed; __builtin_memcpy(&packed, ob, 8);
            uint16_t* dst = reinterpret_cast<uint16_t*>(out_data) + (size_t)m * D + col0;
            *reinterpret_cast<uint64_t*>(dst) = packed;
        } else if constexpr (QOUT == QuantOut::DeepGEMM_FP8) {
            // Exact 1x128 block scaling: 1 Wave32 = 128 elements!
            float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            float amax128 = wave32_max(lamax);
            float scale = fmaxf(amax128 * (1.0f / 448.0f), 1e-12f);
            float inv_s = 1.0f / scale;
            uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
            uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
            uint32_t packed = (uint32_t)p01 | ((uint32_t)p23 << 16);
            uint8_t* dst = reinterpret_cast<uint8_t*>(out_data) + (size_t)m * D + col0;
            *reinterpret_cast<uint32_t*>(dst) = packed;
            if (lane == 0) {
                int kb = base >> 7;
                reinterpret_cast<float*>(out_scale)[(size_t)kb * M + m] = scale;
            }
        } else {
            // Exact NVFP4 1x16 micro-block quantization: 4 adjacent lanes = 16 elements!
            float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            float amax16 = fmaxf(lamax, __shfl_xor(lamax, 1));
            amax16 = fmaxf(amax16, __shfl_xor(amax16, 2));
            float raw_sc = fmaxf(amax16 / (6.0f * nvfp4_global_scale), 1e-6f);
            uint8_t sc_e4m3 = f32_to_e4m3_rn(raw_sc);
            // Account for E4M3 scale quantization when rounding E2M1 payloads
            float eff_sc = fmaxf(e4m3_to_f32(sc_e4m3) * nvfp4_global_scale, 1e-12f);
            float inv_s = 1.0f / eff_sc;
            uint8_t n0 = f32_to_e2m1_rn(v[0] * inv_s);
            uint8_t n1 = f32_to_e2m1_rn(v[1] * inv_s);
            uint8_t n2 = f32_to_e2m1_rn(v[2] * inv_s);
            uint8_t n3 = f32_to_e2m1_rn(v[3] * inv_s);
            uint16_t packed = (uint16_t)((n0 | (n1 << 4)) | ((uint16_t)(n2 | (n3 << 4)) << 8));
            uint8_t* dst = reinterpret_cast<uint8_t*>(out_data) + (size_t)m * (D >> 1) + (col0 >> 1);
            *reinterpret_cast<uint16_t*>(dst) = packed;
            if ((lane & 3) == 0) {
                int mb = col0 >> 4;
                reinterpret_cast<uint8_t*>(out_scale)[(size_t)m * (D >> 4) + mb] = sc_e4m3;
            }
        }
    }
}

} // namespace detail

// ============================================================================
// Public API — [Level 4] Pre-GEMM (Residual+) RMSNorm/AdaLN + Hadamard + Quant
// ============================================================================
template <bool HAS_RESIDUAL, bool HAS_ADALN, int HAD_SIZE, QuantOut QOUT>
inline void pre_gemm_norm_hadamard_quant(
    const uint16_t* X, uint16_t* residual,
    const uint16_t* gamma,
    const uint16_t* adaln_scale, const uint16_t* adaln_shift,
    bool adaln_per_token, bool write_residual,
    void* out_data, void* out_scale,
    int M, int D, float eps = 1e-6f, float nvfp4_global_scale = 1.0f,
    hipStream_t stream = 0) {
    size_t smem_bytes = (size_t)D * sizeof(float);
    detail::pre_gemm_norm_hadamard_quant_kernel<HAS_RESIDUAL, HAS_ADALN, HAD_SIZE, QOUT>
        <<<M, 256, smem_bytes, stream>>>(
            X, residual, gamma, adaln_scale, adaln_shift,
            adaln_per_token, write_residual,
            out_data, out_scale, M, D, eps, nvfp4_global_scale);
}

} // namespace rdna4
