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

    float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax16 = fmaxf(lamax, __shfl_xor(lamax, 1));
    amax16 = fmaxf(amax16, __shfl_xor(amax16, 2));

    float raw_sc = fmaxf(amax16 / (6.0f * global_scale), 1e-6f);
    uint8_t sc_e4m3 = f32_to_e4m3_rn(raw_sc);
    float eff_sc = fmaxf(e4m3_to_f32(sc_e4m3) * global_scale, 1e-12f);
    float inv_s = 1.0f / eff_sc;

    uint8_t n0 = f32_to_e2m1_rn(v[0] * inv_s);
    uint8_t n1 = f32_to_e2m1_rn(v[1] * inv_s);
    uint8_t n2 = f32_to_e2m1_rn(v[2] * inv_s);
    uint8_t n3 = f32_to_e2m1_rn(v[3] * inv_s);
    uint16_t packed = (uint16_t)((n0 | (n1 << 4)) | ((uint16_t)(n2 | (n3 << 4)) << 8));
    *reinterpret_cast<uint16_t*>(X_fp4 + (size_t)m * (K >> 1) + (k0 >> 1)) = packed;
    if ((lane & 3) == 0) {
        scaleX[(size_t)m * (K >> 4) + (k0 >> 4)] = sc_e4m3;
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

} // namespace rdna4
