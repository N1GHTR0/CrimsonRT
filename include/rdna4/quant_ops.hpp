#pragma once
// ============================================================================
// rdna4/quant_ops.hpp — GPU-Accelerated Zero-Spill Quantization & Hadamard Ops
//   1. quantize_act_1x128_fp8    : BF16 [M, K] -> DeepGEMM FP8 [M, K] + sA [K/128, M]
//                                  (with optional online H16/H32/H64/H128 FWHT!)
//   2. quantize_weight_128x128_fp8: BF16 [N, K] -> DeepGEMM FP8 [N, K] + sB [ceil(N/128), K/128]
//                                  (with optional offline H16/H32/H64/H128 FWHT!)
//   3. quantize_nvfp4_1x16       : BF16 [M, K] -> Packed E2M1 [M, K/2] + E4M3 [M, K/16]
//                                  (with optional online/offline FWHT!)
//   4. fwht_bf16_inplace         : In-place Wave32 FWHT (H16/H32/H64/H128) on BF16 [M, K]
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

// 1 Wave32 = 1 row x 128 cols (4 elems/lane) -> 8 rows per CTA (256 th), 0 LDS, 0 spill!
template <int HAD_SIZE>
__global__ __launch_bounds__(256, 4)
void quantize_act_1x128_fp8_kernel(const uint16_t* __restrict__ X,
                                   uint8_t* __restrict__ X_fp8,
                                   float* __restrict__ scaleX, // [K/128, M]
                                   int M, int K) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb   = blockIdx.x;
    int m    = blockIdx.y * 8 + wid;
    if (m >= M) return;

    int k0 = kb * 128 + lane * 4;
    size_t off = (size_t)m * K + k0;
    uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + off);
    uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = bf16_to_float(xv[i]);

    if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);

    float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax  = wave32_max(lamax);
    float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;

    uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
    uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
    *reinterpret_cast<uint32_t*>(X_fp8 + off) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    if (lane == 0) scaleX[(size_t)kb * M + m] = scale;
}

// 1 CTA = 1 weight tile [128, 128] -> 8 Wave32s (256 th), 32KB LDS single-pass DRAM read!
template <int HAD_SIZE>
__global__ __launch_bounds__(256, 4)
void quantize_weight_128x128_fp8_kernel(const uint16_t* __restrict__ W,
                                        uint8_t* __restrict__ W_fp8,
                                        float* __restrict__ scaleW, // [ceil(N/128), K/128]
                                        int N, int K) {
    __shared__ float sMax[8];
    int nb   = blockIdx.y;
    int kb   = blockIdx.x;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0   = nb * 128;
    int k0   = kb * 128 + lane * 4;
    int nkb  = K >> 7;

    // Pass 1: find 128x128 tile amax (after optional FWHT!)
    float wmax = 0.0f;
    for (int r = wid; r < 128; r += 8) {
        int row = n0 + r;
        if (row < N) {
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(W + (size_t)row * K + k0);
            uint16_t wv[4]; __builtin_memcpy(wv, &w4, 8);
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) v[i] = bf16_to_float(wv[i]);
            if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);
            wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
    }
    wmax = wave32_max(wmax);
    if (lane == 0) sMax[wid] = wmax;
    __syncthreads();

    if (wid == 0) {
        float bm = (lane < 8) ? sMax[lane] : 0.0f;
        bm = wave32_max(bm);
        if (lane == 0) {
            float sc = fmaxf(bm * (1.0f / 448.0f), 1e-12f);
            sMax[0] = sc;
            scaleW[(size_t)nb * nkb + kb] = sc;
        }
    }
    __syncthreads();

    float inv_s = 1.0f / sMax[0];
    // Pass 2: quantize 128x128 block (hot in L1/L2 cache!)
    for (int r = wid; r < 128; r += 8) {
        int row = n0 + r;
        if (row < N) {
            size_t off = (size_t)row * K + k0;
            uint64_t w4 = *reinterpret_cast<const uint64_t*>(W + off);
            uint16_t wv[4]; __builtin_memcpy(wv, &w4, 8);
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) v[i] = bf16_to_float(wv[i]);
            if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);
            uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
            uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
            *reinterpret_cast<uint32_t*>(W_fp8 + off) = (uint32_t)p01 | ((uint32_t)p23 << 16);
        }
    }
}

// Shared Four-Over-Six (4/6) MAE-optimal E2M1 + E4M3 micro-block quantizer for 4 lanes = 16 elems
__device__ __forceinline__ void quant_nvfp4_4over6_4f(
    const float v[4], float global_scale, int lane,
    uint8_t* dst_fp4_row, uint8_t* dst_sc_row, int k0) {
    float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax16 = fmaxf(lamax, __shfl_xor(lamax, 1));
    amax16 = fmaxf(amax16, __shfl_xor(amax16, 2));

    uint8_t sc6 = f32_to_e4m3_rn(fmaxf(amax16 / (6.0f * global_scale), 1e-6f));
    float eff6  = fmaxf(e4m3_to_f32(sc6) * global_scale, 1e-12f);
    float inv6  = 1.0f / eff6;
    uint8_t n6[4];
    float mae6 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        n6[i] = f32_to_e2m1_rn(v[i] * inv6);
        mae6 += fabsf(v[i] - e2m1_to_f32(n6[i]) * eff6);
    }
    mae6 += __shfl_xor(mae6, 1);
    mae6 += __shfl_xor(mae6, 2);

    uint8_t sc4 = f32_to_e4m3_rn(fmaxf(amax16 / (4.0f * global_scale), 1e-6f));
    float eff4  = fmaxf(e4m3_to_f32(sc4) * global_scale, 1e-12f);
    float inv4  = 1.0f / eff4;
    uint8_t n4[4];
    float mae4 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        n4[i] = f32_to_e2m1_rn(v[i] * inv4);
        mae4 += fabsf(v[i] - e2m1_to_f32(n4[i]) * eff4);
    }
    mae4 += __shfl_xor(mae4, 1);
    mae4 += __shfl_xor(mae4, 2);

    bool use4 = (mae4 < mae6);
    uint8_t sc_e4m3 = use4 ? sc4 : sc6;
    uint8_t n0 = use4 ? n4[0] : n6[0];
    uint8_t n1 = use4 ? n4[1] : n6[1];
    uint8_t n2 = use4 ? n4[2] : n6[2];
    uint8_t n3 = use4 ? n4[3] : n6[3];
    uint16_t packed = (uint16_t)((n0 | (n1 << 4)) | ((uint16_t)(n2 | (n3 << 4)) << 8));
    *reinterpret_cast<uint16_t*>(dst_fp4_row + (k0 >> 1)) = packed;
    if ((lane & 3) == 0) {
        dst_sc_row[k0 >> 4] = sc_e4m3;
    }
}

// 1 Wave32 = 1 row x 128 cols -> 8 micro-blocks of 16 cols (4 adjacent lanes = 1x16 NVFP4 block!)
template <int HAD_SIZE>
__global__ __launch_bounds__(256, 4)
void quantize_nvfp4_1x16_kernel(const uint16_t* __restrict__ X,
                                uint8_t* __restrict__ X_fp4,   // [M, K/2]
                                uint8_t* __restrict__ scaleX,  // [M, K/16] E4M3
                                int M, int K, float global_scale) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb   = blockIdx.x;
    int m    = blockIdx.y * 8 + wid;
    if (m >= M) return;

    int k0 = kb * 128 + lane * 4;
    uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + (size_t)m * K + k0);
    uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = bf16_to_float(xv[i]);

    if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);

    quant_nvfp4_4over6_4f(v, global_scale, lane,
                          X_fp4 + (size_t)m * (K >> 1),
                          scaleX + (size_t)m * (K >> 4), k0);
}

// Per-Token NVFP4 Quantizer (exact Inkling-2-Mini "amax_type": "per_token" + "fouroversix_mae"!):
//   1 CTA (256 threads = 8 waves) per row m.
//   - Register-cached single-pass for K <= 4096 (0 extra DRAM reads, 0 spills!)
//   - 2-pass L2/L3-cached for K > 4096 (e.g., K = 12288)
template <int HAD_SIZE, bool REG_CACHE>
__global__ __launch_bounds__(256, 4)
void quantize_nvfp4_pertoken_1x16_kernel(
    const uint16_t* __restrict__ X,        // [M, K] BF16
    uint8_t*        __restrict__ X_fp4,    // [M, K/2]
    uint8_t*        __restrict__ scaleX,   // [M, K/16] E4M3
    float*          __restrict__ scaleTok, // [M] FP32 per-token global scale
    int M, int K) {
    __shared__ float sMax[8];
    int m = blockIdx.x;
    if (m >= M) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_kb = K >> 7; // K / 128
    size_t row_off = (size_t)m * K;
    uint8_t* dst_fp4 = X_fp4  + (size_t)m * (K >> 1);
    uint8_t* dst_sc  = scaleX + (size_t)m * (K >> 4);

    if constexpr (REG_CACHE) {
        float reg[4][4];
        float lmax = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int kb = wid + c * 8;
            if (kb < num_kb) {
                int k0 = kb * 128 + lane * 4;
                uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + row_off + k0);
                uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
                #pragma unroll
                for (int i = 0; i < 4; i++) reg[c][i] = bf16_to_float(xv[i]);
                if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(reg[c], lane);
                float cm = fmaxf(fmaxf(fabsf(reg[c][0]), fabsf(reg[c][1])),
                                 fmaxf(fabsf(reg[c][2]), fabsf(reg[c][3])));
                lmax = fmaxf(lmax, cm);
            }
        }
        float wmax = wave32_max(lmax);
        if (lane == 0) sMax[wid] = wmax;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? sMax[lane] : 0.0f;
            t = wave32_max(t);
            if (lane == 0) sMax[0] = fmaxf(t / (6.0f * 256.0f), 1e-6f);
        }
        __syncthreads();
        float tok_gs = sMax[0];
        if (threadIdx.x == 0) scaleTok[m] = tok_gs;

        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int kb = wid + c * 8;
            if (kb < num_kb) {
                quant_nvfp4_4over6_4f(reg[c], tok_gs, lane, dst_fp4, dst_sc, kb * 128 + lane * 4);
            }
        }
    } else {
        float lmax = 0.0f;
        for (int kb = wid; kb < num_kb; kb += 8) {
            int k0 = kb * 128 + lane * 4;
            uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + row_off + k0);
            uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) v[i] = bf16_to_float(xv[i]);
            if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);
            float cm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            lmax = fmaxf(lmax, cm);
        }
        float wmax = wave32_max(lmax);
        if (lane == 0) sMax[wid] = wmax;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < 8) ? sMax[lane] : 0.0f;
            t = wave32_max(t);
            if (lane == 0) sMax[0] = fmaxf(t / (6.0f * 256.0f), 1e-6f);
        }
        __syncthreads();
        float tok_gs = sMax[0];
        if (threadIdx.x == 0) scaleTok[m] = tok_gs;

        for (int kb = wid; kb < num_kb; kb += 8) {
            int k0 = kb * 128 + lane * 4;
            uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + row_off + k0);
            uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) v[i] = bf16_to_float(xv[i]);
            if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);
            quant_nvfp4_4over6_4f(v, tok_gs, lane, dst_fp4, dst_sc, k0);
        }
    }
}

// Fused SwiGLU + FWHT Hadamard + Per-Token Four-Over-Six NVFP4 Quant!
// Reads GU [M, 2*N] BF16 -> H_fp4 [M, N/2], scaleH [M, N/16], scaleTok [M] FP32.
template <int ACT_ID, int HAD_SIZE>
__global__ __launch_bounds__(256, 4)
void swiglu_quant_nvfp4_pertoken_kernel(
    const uint16_t* __restrict__ GU,       // [M, 2*N] BF16
    uint8_t*        __restrict__ H_fp4,    // [M, N/2]
    uint8_t*        __restrict__ scaleH,   // [M, N/16] E4M3
    float*          __restrict__ scaleTok, // [M] FP32
    int M, int N) {
    __shared__ float sMax[8];
    int m = blockIdx.x;
    if (m >= M) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_nb = N >> 7; // N / 128
    size_t row_off = (size_t)m * (2 * N);
    uint8_t* dst_fp4 = H_fp4  + (size_t)m * (N >> 1);
    uint8_t* dst_sc  = scaleH + (size_t)m * (N >> 4);

    auto load_act = [&](int col, float v[4]) {
        uint64_t g4 = *reinterpret_cast<const uint64_t*>(GU + row_off + col);
        uint64_t u4 = *reinterpret_cast<const uint64_t*>(GU + row_off + N + col);
        uint16_t gv[4], uv[4];
        __builtin_memcpy(gv, &g4, 8);
        __builtin_memcpy(uv, &u4, 8);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float gf = bf16_to_float(gv[i]);
            float uf = bf16_to_float(uv[i]);
            if constexpr (ACT_ID == 2) {
                float x3 = gf * gf * gf;
                v[i] = 0.5f * gf * (1.0f + tanhf(0.7978845608f * (gf + 0.044715f * x3))) * uf;
            } else {
                v[i] = (gf / (1.0f + expf(-gf))) * uf;
            }
        }
        if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);
    };

    float lmax = 0.0f;
    for (int nb = wid; nb < num_nb; nb += 8) {
        float v[4];
        load_act(nb * 128 + lane * 4, v);
        float cm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        lmax = fmaxf(lmax, cm);
    }
    float wmax = wave32_max(lmax);
    if (lane == 0) sMax[wid] = wmax;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sMax[lane] : 0.0f;
        t = wave32_max(t);
        if (lane == 0) sMax[0] = fmaxf(t / (6.0f * 256.0f), 1e-6f);
    }
    __syncthreads();
    float tok_gs = sMax[0];
    if (threadIdx.x == 0) scaleTok[m] = tok_gs;

    for (int nb = wid; nb < num_nb; nb += 8) {
        int col = nb * 128 + lane * 4;
        float v[4];
        load_act(col, v);
        quant_nvfp4_4over6_4f(v, tok_gs, lane, dst_fp4, dst_sc, col);
    }
}

// Fused Zero-Spill AdaLN LayerNorm + Optional Gated Residual + H128 + Per-Token Four-Over-Six NVFP4 Quant!
// Single-pass register-cached for K = 3072 / 4096 (0 spills, 64B LDS, OCC=16!)
template <bool HAS_RES, bool PER_TOKEN_MOD, int CHUNKS_PER_WAVE, int HAD_SIZE>
__global__ __launch_bounds__(256, 4)
void adaln_quant_nvfp4_pertoken_reg_kernel(
    const uint16_t* __restrict__ H,
    uint16_t*       __restrict__ H_out,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ mod_sc,
    uint8_t*        __restrict__ X_fp4,
    uint8_t*        __restrict__ scaleX,
    float*          __restrict__ scaleTok,
    int M, int K, float eps) {
    __shared__ float sMean[8], sVar[8], sMax[8];
    int m = blockIdx.x;
    if (m >= M) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float reg[CHUNKS_PER_WAVE][4];
    float lsum = 0.0f;
    size_t row_off = (size_t)m * K;

    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; c++) {
        int kb  = wid + c * 8;
        int col = kb * 128 + lane * 4;
        uint64_t h4 = *reinterpret_cast<const uint64_t*>(H + row_off + col);
        uint16_t hv[4]; __builtin_memcpy(hv, &h4, 8);
        if constexpr (HAS_RES) {
            uint64_t d4 = *reinterpret_cast<const uint64_t*>(delta + row_off + col);
            uint64_t g4 = *reinterpret_cast<const uint64_t*>(gate + (PER_TOKEN_MOD ? row_off : (size_t)0) + col);
            uint16_t dv[4], gv[4], out_h[4];
            __builtin_memcpy(dv, &d4, 8);
            __builtin_memcpy(gv, &g4, 8);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = fmaf(tanhf(bf16_to_float(gv[i])), bf16_to_float(dv[i]), bf16_to_float(hv[i]));
                reg[c][i] = v;
                lsum += v;
                out_h[i] = float_to_bf16_rn(v);
            }
            uint64_t packed_h; __builtin_memcpy(&packed_h, out_h, 8);
            *reinterpret_cast<uint64_t*>(H_out + row_off + col) = packed_h;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = bf16_to_float(hv[i]);
                reg[c][i] = v;
                lsum += v;
            }
        }
    }

    float wsum = wave32_sum(lsum);
    if (lane == 0) sMean[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sMean[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) sMean[0] = t / (float)K;
    }
    __syncthreads();
    float mean = sMean[0];

    float lvar = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; c++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float d = reg[c][i] - mean;
            reg[c][i] = d;
            lvar = fmaf(d, d, lvar);
        }
    }
    float wvar = wave32_sum(lvar);
    if (lane == 0) sVar[wid] = wvar;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sVar[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) sVar[0] = rsqrtf(t / (float)K + eps);
    }
    __syncthreads();
    float inv_std = sVar[0];

    float lmax = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; c++) {
        int kb  = wid + c * 8;
        int col = kb * 128 + lane * 4;
        uint64_t s4 = *reinterpret_cast<const uint64_t*>(mod_sc + (PER_TOKEN_MOD ? row_off : (size_t)0) + col);
        uint16_t sv[4]; __builtin_memcpy(sv, &s4, 8);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            reg[c][i] = reg[c][i] * inv_std * (1.0f + bf16_to_float(sv[i]));
        }
        if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(reg[c], lane);
        float cm = fmaxf(fmaxf(fabsf(reg[c][0]), fabsf(reg[c][1])),
                         fmaxf(fabsf(reg[c][2]), fabsf(reg[c][3])));
        lmax = fmaxf(lmax, cm);
    }
    float wmax = wave32_max(lmax);
    if (lane == 0) sMax[wid] = wmax;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sMax[lane] : 0.0f;
        t = wave32_max(t);
        if (lane == 0) sMax[0] = fmaxf(t / (6.0f * 256.0f), 1e-6f);
    }
    __syncthreads();
    float tok_gs = sMax[0];
    if (threadIdx.x == 0) scaleTok[m] = tok_gs;

    uint8_t* dst_fp4 = X_fp4  + (size_t)m * (K >> 1);
    uint8_t* dst_sc  = scaleX + (size_t)m * (K >> 4);
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; c++) {
        int kb = wid + c * 8;
        quant_nvfp4_4over6_4f(reg[c], tok_gs, lane, dst_fp4, dst_sc, kb * 128 + lane * 4);
    }
}

template <int HAD_SIZE>
__global__ __launch_bounds__(256, 4)
void fwht_bf16_inplace_kernel(uint16_t* __restrict__ X, int M, int K) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int kb = blockIdx.x, m = blockIdx.y * 8 + wid;
    if (m >= M) return;
    size_t off = (size_t)m * K + kb * 128 + lane * 4;
    uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + off);
    uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = bf16_to_float(xv[i]);
    wave32_fwht_4f<HAD_SIZE>(v, lane);
    #pragma unroll
    for (int i = 0; i < 4; i++) xv[i] = float_to_bf16_rn(v[i]);
    uint64_t out; __builtin_memcpy(&out, xv, 8);
    *reinterpret_cast<uint64_t*>(X + off) = out;
}

// Fused SwiGLU/GeGLU + Online FWHT Hadamard + 1x128 DeepGEMM FP8 Quant!
// Reads GU [M, 2*N] BF16 (Gate = [0..N), Up = [N..2N)), outputs H_fp8 [M, N] + scaleH [N/128, M].
// Pairs with 95-TFLOPS bare DeepGEMM [M, 2*N, K] for compute-bound DiT/prefill (M >= 512)!
template <int ACT_ID, int HAD_SIZE>
__global__ __launch_bounds__(256, 4)
void swiglu_quant_1x128_fp8_kernel(const uint16_t* __restrict__ GU,
                                   uint8_t* __restrict__ H_fp8,
                                   float* __restrict__ scaleH, // [N/128, M]
                                   int M, int N) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb   = blockIdx.x;
    int m    = blockIdx.y * 8 + wid;
    if (m >= M) return;

    int col = nb * 128 + lane * 4;
    size_t row_off = (size_t)m * (2 * N);
    uint64_t g4 = *reinterpret_cast<const uint64_t*>(GU + row_off + col);
    uint64_t u4 = *reinterpret_cast<const uint64_t*>(GU + row_off + N + col);
    uint16_t gv[4], uv[4];
    __builtin_memcpy(gv, &g4, 8);
    __builtin_memcpy(uv, &u4, 8);

    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float gf = bf16_to_float(gv[i]);
        float uf = bf16_to_float(uv[i]);
        if constexpr (ACT_ID == 2) {
            // GeGLU (tanh approx)
            float x3 = gf * gf * gf;
            float act = 0.5f * gf * (1.0f + tanhf(0.7978845608f * (gf + 0.044715f * x3)));
            v[i] = act * uf;
        } else {
            // SwiGLU: SiLU(g) * u
            v[i] = (gf / (1.0f + expf(-gf))) * uf;
        }
    }

    if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);

    float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax  = wave32_max(lamax);
    float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;

    uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
    uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
    *reinterpret_cast<uint32_t*>(H_fp8 + (size_t)m * N + col) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    if (lane == 0) scaleH[(size_t)nb * M + m] = scale;
}

// ============================================================================
// Fused Zero-Spill AdaLN LayerNorm (no affine) + Optional Gated Residual Update
// + Direct 1x128 DeepGEMM FP8 Quantization (register-cached single-pass DRAM read!)
//   - HAS_RES=false: X_fp8, scaleX = quant_fp8(LayerNorm(H) * (1 + scale))
//   - HAS_RES=true:  H += tanh(gate) * delta;  X_fp8, scaleX = quant_fp8(LayerNorm(H) * (1 + scale))
//   Supports K up to 4096 in registers (16 floats/thread = 0 spill, 64B LDS, OCC=16!)
// ============================================================================
template <bool HAS_RES, bool PER_TOKEN_MOD, int CHUNKS_PER_WAVE>
__global__ __launch_bounds__(256, 4)
void adaln_quant_1x128_fp8_reg_kernel(
    const uint16_t* __restrict__ H,       // [M, K] BF16
    uint16_t*       __restrict__ H_out,   // [M, K] BF16 (written if HAS_RES)
    const uint16_t* __restrict__ delta,   // [M, K] BF16 (when HAS_RES)
    const uint16_t* __restrict__ gate,    // [K] or [M, K] BF16 (when HAS_RES)
    const uint16_t* __restrict__ mod_sc,  // [K] or [M, K] BF16
    uint8_t*        __restrict__ X_fp8,   // [M, K] FP8
    float*          __restrict__ scaleX,  // [K/128, M] FP32
    int M, int K, float eps) {
    __shared__ float sMean[8], sVar[8];
    int m    = blockIdx.x;
    if (m >= M) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float reg[CHUNKS_PER_WAVE][4];
    float lsum = 0.0f;
    size_t row_off = (size_t)m * K;

    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; c++) {
        int kb  = wid + c * 8;
        int col = kb * 128 + lane * 4;
        uint64_t h4 = *reinterpret_cast<const uint64_t*>(H + row_off + col);
        uint16_t hv[4]; __builtin_memcpy(hv, &h4, 8);
        if constexpr (HAS_RES) {
            uint64_t d4 = *reinterpret_cast<const uint64_t*>(delta + row_off + col);
            uint64_t g4 = *reinterpret_cast<const uint64_t*>(gate + (PER_TOKEN_MOD ? row_off : (size_t)0) + col);
            uint16_t dv[4], gv[4];
            __builtin_memcpy(dv, &d4, 8);
            __builtin_memcpy(gv, &g4, 8);
            uint16_t out_h[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = fmaf(tanhf(bf16_to_float(gv[i])), bf16_to_float(dv[i]), bf16_to_float(hv[i]));
                reg[c][i] = v;
                lsum += v;
                out_h[i] = float_to_bf16_rn(v);
            }
            uint64_t packed_h; __builtin_memcpy(&packed_h, out_h, 8);
            *reinterpret_cast<uint64_t*>(H_out + row_off + col) = packed_h;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float v = bf16_to_float(hv[i]);
                reg[c][i] = v;
                lsum += v;
            }
        }
    }

    // 1. Exact mean reduction across K
    float wsum = wave32_sum(lsum);
    if (lane == 0) sMean[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sMean[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) sMean[0] = t / (float)K;
    }
    __syncthreads();
    float mean = sMean[0];

    // 2. Exact centered variance in registers (0 extra DRAM reads!)
    float lvar = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; c++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float diff = reg[c][i] - mean;
            reg[c][i] = diff;
            lvar = fmaf(diff, diff, lvar);
        }
    }
    float wvar = wave32_sum(lvar);
    if (lane == 0) sVar[wid] = wvar;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sVar[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) sVar[0] = rsqrtf(t / (float)K + eps);
    }
    __syncthreads();
    float inv_std = sVar[0];

    // 3. Modulate by (1 + scale) + 1x128 dynamic FP8 quant directly from registers!
    #pragma unroll
    for (int c = 0; c < CHUNKS_PER_WAVE; c++) {
        int kb  = wid + c * 8;
        int col = kb * 128 + lane * 4;
        uint64_t s4 = *reinterpret_cast<const uint64_t*>(mod_sc + (PER_TOKEN_MOD ? row_off : (size_t)0) + col);
        uint16_t sv[4]; __builtin_memcpy(sv, &s4, 8);
        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            y[i] = reg[c][i] * inv_std * (1.0f + bf16_to_float(sv[i]));
        }
        float lamax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
        float amax  = wave32_max(lamax);
        float sc    = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        float inv_s = 1.0f / sc;
        uint16_t p01 = f32x2_to_e4m3x2_rn(y[0] * inv_s, y[1] * inv_s);
        uint16_t p23 = f32x2_to_e4m3x2_rn(y[2] * inv_s, y[3] * inv_s);
        *reinterpret_cast<uint32_t*>(X_fp8 + row_off + col) = (uint32_t)p01 | ((uint32_t)p23 << 16);
        if (lane == 0) scaleX[(size_t)kb * M + m] = sc;
    }
}

// Fast vectorized gated residual: H_out[m, k] = H[m, k] + tanh(gate) * delta[m, k]
template <bool PER_TOKEN>
__global__ __launch_bounds__(256, 4)
void gated_residual_add_bf16_kernel(
    const uint16_t* __restrict__ H,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ gate,
    uint16_t*       __restrict__ H_out,
    int M, int K) {
    size_t idx4 = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot4 = ((size_t)M * K) >> 2;
    if (idx4 >= tot4) return;
    size_t off = idx4 << 2;
    size_t g_off = PER_TOKEN ? off : (off % (size_t)K);
    uint64_t h4 = *reinterpret_cast<const uint64_t*>(H + off);
    uint64_t d4 = *reinterpret_cast<const uint64_t*>(delta + off);
    uint64_t g4 = *reinterpret_cast<const uint64_t*>(gate + g_off);
    uint16_t hv[4], dv[4], gv[4], ov[4];
    __builtin_memcpy(hv, &h4, 8);
    __builtin_memcpy(dv, &d4, 8);
    __builtin_memcpy(gv, &g4, 8);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float v = fmaf(tanhf(bf16_to_float(gv[i])), bf16_to_float(dv[i]), bf16_to_float(hv[i]));
        ov[i] = float_to_bf16_rn(v);
    }
    uint64_t out4; __builtin_memcpy(&out4, ov, 8);
    *reinterpret_cast<uint64_t*>(H_out + off) = out4;
}

} // namespace detail

inline void quantize_act_1x128_fp8(const uint16_t* X, uint8_t* X_fp8, float* scaleX,
                                   int M, int K, int had_size = 0, hipStream_t stream = 0) {
    dim3 grid(K / 128, (M + 7) / 8);
    if      (had_size == 128) detail::quantize_act_1x128_fp8_kernel<128><<<grid, 256, 0, stream>>>(X, X_fp8, scaleX, M, K);
    else if (had_size == 64)  detail::quantize_act_1x128_fp8_kernel<64> <<<grid, 256, 0, stream>>>(X, X_fp8, scaleX, M, K);
    else if (had_size == 32)  detail::quantize_act_1x128_fp8_kernel<32> <<<grid, 256, 0, stream>>>(X, X_fp8, scaleX, M, K);
    else if (had_size == 16)  detail::quantize_act_1x128_fp8_kernel<16> <<<grid, 256, 0, stream>>>(X, X_fp8, scaleX, M, K);
    else                      detail::quantize_act_1x128_fp8_kernel<0>  <<<grid, 256, 0, stream>>>(X, X_fp8, scaleX, M, K);
}

inline void quantize_weight_128x128_fp8(const uint16_t* W, uint8_t* W_fp8, float* scaleW,
                                        int N, int K, int had_size = 0, hipStream_t stream = 0) {
    dim3 grid(K / 128, (N + 127) / 128);
    if      (had_size == 128) detail::quantize_weight_128x128_fp8_kernel<128><<<grid, 256, 0, stream>>>(W, W_fp8, scaleW, N, K);
    else if (had_size == 64)  detail::quantize_weight_128x128_fp8_kernel<64> <<<grid, 256, 0, stream>>>(W, W_fp8, scaleW, N, K);
    else if (had_size == 32)  detail::quantize_weight_128x128_fp8_kernel<32> <<<grid, 256, 0, stream>>>(W, W_fp8, scaleW, N, K);
    else if (had_size == 16)  detail::quantize_weight_128x128_fp8_kernel<16> <<<grid, 256, 0, stream>>>(W, W_fp8, scaleW, N, K);
    else                      detail::quantize_weight_128x128_fp8_kernel<0>  <<<grid, 256, 0, stream>>>(W, W_fp8, scaleW, N, K);
}

inline void quantize_nvfp4_1x16(const uint16_t* X, uint8_t* X_fp4, uint8_t* scaleX,
                                int M, int K, float global_scale, int had_size = 0, hipStream_t stream = 0) {
    dim3 grid(K / 128, (M + 7) / 8);
    if      (had_size == 128) detail::quantize_nvfp4_1x16_kernel<128><<<grid, 256, 0, stream>>>(X, X_fp4, scaleX, M, K, global_scale);
    else if (had_size == 64)  detail::quantize_nvfp4_1x16_kernel<64> <<<grid, 256, 0, stream>>>(X, X_fp4, scaleX, M, K, global_scale);
    else if (had_size == 32)  detail::quantize_nvfp4_1x16_kernel<32> <<<grid, 256, 0, stream>>>(X, X_fp4, scaleX, M, K, global_scale);
    else if (had_size == 16)  detail::quantize_nvfp4_1x16_kernel<16> <<<grid, 256, 0, stream>>>(X, X_fp4, scaleX, M, K, global_scale);
    else                      detail::quantize_nvfp4_1x16_kernel<0>  <<<grid, 256, 0, stream>>>(X, X_fp4, scaleX, M, K, global_scale);
}

inline void quantize_nvfp4_pertoken_1x16(const uint16_t* X, uint8_t* X_fp4, uint8_t* scaleX, float* scaleTok,
                                         int M, int K, int had_size = 128, hipStream_t stream = 0) {
    if (K <= 4096) {
        if (had_size == 128) detail::quantize_nvfp4_pertoken_1x16_kernel<128, true> <<<M, 256, 0, stream>>>(X, X_fp4, scaleX, scaleTok, M, K);
        else                 detail::quantize_nvfp4_pertoken_1x16_kernel<0,   true> <<<M, 256, 0, stream>>>(X, X_fp4, scaleX, scaleTok, M, K);
    } else {
        if (had_size == 128) detail::quantize_nvfp4_pertoken_1x16_kernel<128, false><<<M, 256, 0, stream>>>(X, X_fp4, scaleX, scaleTok, M, K);
        else                 detail::quantize_nvfp4_pertoken_1x16_kernel<0,   false><<<M, 256, 0, stream>>>(X, X_fp4, scaleX, scaleTok, M, K);
    }
}

inline void swiglu_quant_nvfp4_pertoken(const uint16_t* GU, uint8_t* H_fp4, uint8_t* scaleH, float* scaleTok,
                                        int M, int N, int had_size = 128, int act_id = 1, hipStream_t stream = 0) {
    if (act_id == 2) {
        if (had_size == 128) detail::swiglu_quant_nvfp4_pertoken_kernel<2, 128><<<M, 256, 0, stream>>>(GU, H_fp4, scaleH, scaleTok, M, N);
        else                 detail::swiglu_quant_nvfp4_pertoken_kernel<2, 0>  <<<M, 256, 0, stream>>>(GU, H_fp4, scaleH, scaleTok, M, N);
    } else {
        if (had_size == 128) detail::swiglu_quant_nvfp4_pertoken_kernel<1, 128><<<M, 256, 0, stream>>>(GU, H_fp4, scaleH, scaleTok, M, N);
        else                 detail::swiglu_quant_nvfp4_pertoken_kernel<1, 0>  <<<M, 256, 0, stream>>>(GU, H_fp4, scaleH, scaleTok, M, N);
    }
}

inline void adaln_quant_nvfp4_pertoken(
    const uint16_t* H, uint16_t* H_out, const uint16_t* delta, const uint16_t* gate, const uint16_t* mod_sc,
    uint8_t* X_fp4, uint8_t* scaleX, float* scaleTok,
    int M, int K, float eps, bool has_res, bool per_token_mod, int had_size = 128, hipStream_t stream = 0) {
    if (K == 4096) {
        if (had_size == 128) {
            if (has_res) {
                if (per_token_mod) detail::adaln_quant_nvfp4_pertoken_reg_kernel<true,  true,  4, 128><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
                else               detail::adaln_quant_nvfp4_pertoken_reg_kernel<true,  false, 4, 128><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
            } else {
                if (per_token_mod) detail::adaln_quant_nvfp4_pertoken_reg_kernel<false, true,  4, 128><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
                else               detail::adaln_quant_nvfp4_pertoken_reg_kernel<false, false, 4, 128><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
            }
        } else {
            if (has_res) {
                if (per_token_mod) detail::adaln_quant_nvfp4_pertoken_reg_kernel<true,  true,  4, 0><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
                else               detail::adaln_quant_nvfp4_pertoken_reg_kernel<true,  false, 4, 0><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
            } else {
                if (per_token_mod) detail::adaln_quant_nvfp4_pertoken_reg_kernel<false, true,  4, 0><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
                else               detail::adaln_quant_nvfp4_pertoken_reg_kernel<false, false, 4, 0><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp4, scaleX, scaleTok, M, K, eps);
            }
        }
    }
}

inline void fwht_bf16_inplace(uint16_t* X, int M, int K, int had_size = 128, hipStream_t stream = 0) {
    dim3 grid(K / 128, (M + 7) / 8);
    if      (had_size == 128) detail::fwht_bf16_inplace_kernel<128><<<grid, 256, 0, stream>>>(X, M, K);
    else if (had_size == 64)  detail::fwht_bf16_inplace_kernel<64> <<<grid, 256, 0, stream>>>(X, M, K);
    else if (had_size == 32)  detail::fwht_bf16_inplace_kernel<32> <<<grid, 256, 0, stream>>>(X, M, K);
    else if (had_size == 16)  detail::fwht_bf16_inplace_kernel<16> <<<grid, 256, 0, stream>>>(X, M, K);
}

inline void swiglu_quant_1x128_fp8(const uint16_t* GU, uint8_t* H_fp8, float* scaleH,
                                   int M, int N, int had_size = 128, int act_id = 1, hipStream_t stream = 0) {
    dim3 grid(N / 128, (M + 7) / 8);
    if (act_id == 2) {
        if (had_size == 128) detail::swiglu_quant_1x128_fp8_kernel<2, 128><<<grid, 256, 0, stream>>>(GU, H_fp8, scaleH, M, N);
        else                 detail::swiglu_quant_1x128_fp8_kernel<2, 0>  <<<grid, 256, 0, stream>>>(GU, H_fp8, scaleH, M, N);
    } else {
        if (had_size == 128) detail::swiglu_quant_1x128_fp8_kernel<1, 128><<<grid, 256, 0, stream>>>(GU, H_fp8, scaleH, M, N);
        else                 detail::swiglu_quant_1x128_fp8_kernel<1, 0>  <<<grid, 256, 0, stream>>>(GU, H_fp8, scaleH, M, N);
    }
}

inline void adaln_quant_1x128_fp8(
    const uint16_t* H, uint16_t* H_out, const uint16_t* delta, const uint16_t* gate, const uint16_t* mod_sc,
    uint8_t* X_fp8, float* scaleX,
    int M, int K, float eps, bool has_res, bool per_token_mod, hipStream_t stream = 0) {
    // Supports K = 3072 (3 chunks/wave) and K = 4096 (4 chunks/wave)
    if (K == 4096) {
        if (has_res) {
            if (per_token_mod) detail::adaln_quant_1x128_fp8_reg_kernel<true,  true,  4><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
            else               detail::adaln_quant_1x128_fp8_reg_kernel<true,  false, 4><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
        } else {
            if (per_token_mod) detail::adaln_quant_1x128_fp8_reg_kernel<false, true,  4><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
            else               detail::adaln_quant_1x128_fp8_reg_kernel<false, false, 4><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
        }
    } else if (K == 3072) {
        if (has_res) {
            if (per_token_mod) detail::adaln_quant_1x128_fp8_reg_kernel<true,  true,  3><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
            else               detail::adaln_quant_1x128_fp8_reg_kernel<true,  false, 3><<<M, 256, 0, stream>>>(H, H_out, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
        } else {
            if (per_token_mod) detail::adaln_quant_1x128_fp8_reg_kernel<false, true,  3><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
            else               detail::adaln_quant_1x128_fp8_reg_kernel<false, false, 3><<<M, 256, 0, stream>>>(H, nullptr, delta, gate, mod_sc, X_fp8, scaleX, M, K, eps);
        }
    }
}

inline void gated_residual_add_bf16(
    const uint16_t* H, const uint16_t* delta, const uint16_t* gate, uint16_t* H_out,
    int M, int K, bool per_token, hipStream_t stream = 0) {
    size_t tot4 = ((size_t)M * K) >> 2;
    int blocks = (int)((tot4 + 255) / 256);
    if (per_token) detail::gated_residual_add_bf16_kernel<true> <<<blocks, 256, 0, stream>>>(H, delta, gate, H_out, M, K);
    else           detail::gated_residual_add_bf16_kernel<false><<<blocks, 256, 0, stream>>>(H, delta, gate, H_out, M, K);
}

} // namespace rdna4
