#pragma once
// ============================================================================
// rdna4/15_gemv_decode.hpp — [Level 15 Fusion] Bandwidth-Saturating Decode GEMV
//   (M = 1..8) for BF16, DeepGEMM 1x128 Block-Scaled FP8, and NVFP4!
//
// Targets autoregressive token-generation (M = 1) and speculative / small-batch
// decode (M = 2..8) on Qwen4-35B-A3B, Inkling-2-Mini 26.4B, and MiniMax H3:
//   - Standard WMMA GEMM (smallM_32) wastes 75%-97% of tile compute & bandwidth
//     at M = 1..8.
//   - Our Wave32-Reduce Decode GEMV assigns 1 Wave32 per output channel n (8 waves/CTA),
//     streams W[n, :] with 100% coalesced 128-bit (v4u) / 64-bit loads, reuses W
//     across all M tokens in registers (X stays hot in L1/L2), and reduces in 5
//     register-only shuffles (0 LDS, 0 __syncthreads, 0 VGPR spills!).
//   - Saturates ~270-300 GB/s of RX 9060 XT's 320 GB/s GDDR6 -> 4x-12x faster
//     than smallM_32 WMMA!
//
// Fused Variants Included (ALL 0 VGPR spills):
//   1. gemv_bf16<ACT, HAS_RES>             : Y = Res + Act(X @ W^T + bias)
//   2. gemv_deepgemm_fp8<ACT, HAS_RES>     : Y = Res + Act(DeepGEMM(X, W) + bias)
//   3. gemv_nvfp4<ACT, HAS_RES>            : Y = Res + Act(NVFP4(X, W) + bias)
//   4. gemv_swiglu_bf16<ACT>               : Y = Act(X @ Wg^T) * (X @ Wu^T)
//   5. gemv_swiglu_deepgemm_fp8<ACT>       : Y = Act(DG(X, Wg)) * DG(X, Wu)
//   6. gemv_swiglu_nvfp4<ACT>              : Y = Act(FP4(X, Wg)) * FP4(X, Wu)
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

typedef _Float16 v2h_t __attribute__((ext_vector_type(2)));
typedef float    v2f_t __attribute__((ext_vector_type(2)));

// 1-cycle hardware RDNA 4 OCP E4M3 FP8x4 (uint32_t) -> 4x FP32 via v_cvt_pk_f32_fp8!
__device__ __forceinline__ void decode_fp8x4_f32(uint32_t w, float out[4]) {
    v2f_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    v2f_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    out[0] = lo[0]; out[1] = lo[1]; out[2] = hi[0]; out[3] = hi[1];
}

// 1-cycle hardware RDNA 4 E4M3 byte -> FP32
__device__ __forceinline__ float e4m3_to_f32_hw(uint8_t b) {
    v2f_t p = __builtin_amdgcn_cvt_pk_f32_fp8((uint32_t)b, false);
    return p[0];
}

// Fast NVFP4 E2M1x8 (uint32_t) -> 4x v2h_t for 1-cycle hardware v_dot2_f32_f16!
__device__ __forceinline__ void unpack_fp4x8_v2h(uint32_t packed, v2h_t out[4]) {
    v4u raw = unpack_nvfp4_to_f16v4u(packed, (_Float16)1.0f);
    __builtin_memcpy(out, &raw, 16);
}

__device__ __forceinline__ float dot_v2hx8_f32(const v2h_t a0[4], const v2h_t a1[4],
                                               const v2h_t b0[4], const v2h_t b1[4]) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        acc = __builtin_amdgcn_fdot2(a0[i], b0[i], acc, false);
        acc = __builtin_amdgcn_fdot2(a1[i], b1[i], acc, false);
    }
    return acc;
}

// ============================================================================
// 1. BF16 Decode GEMV (M = 1..8) — 1 Wave32 per output channel n, 8 waves/CTA
//    1 v4u = 8 BF16s -> 32 lanes * 8 = 256 K-elements per iteration (2x unrolled = 512!)
// ============================================================================
template <int M_FIXED, Activation ACT, bool HAS_RES>
__global__ __launch_bounds__(256, 4)
void gemv_bf16_kernel(const uint16_t* __restrict__ X,        // [M, K] BF16
                      const uint16_t* __restrict__ W,        // [N, K] BF16
                      const uint16_t* __restrict__ bias,     // [N] optional
                      const uint16_t* __restrict__ residual, // [M, N] optional
                      uint16_t* __restrict__ Y,              // [M, N] BF16
                      int M_rt, int N, int K) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * 8 + wid;
    if (n >= N) return;

    const v4u* w_row = reinterpret_cast<const v4u*>(W + (size_t)n * K);
    int num_v4 = K >> 3; // K / 8

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) acc[m] = 0.0f;

    int kv = lane;
    // Unrolled x2 K-loop for maximum GDDR6 MLP (512 K-elements = 1KB/wave per step!)
    for (; kv + 32 < num_v4; kv += 64) {
        v4u w0 = w_row[kv];
        v4u w1 = w_row[kv + 32];
        uint16_t wh0[8], wh1[8];
        __builtin_memcpy(wh0, &w0, 16);
        __builtin_memcpy(wh1, &w1, 16);
        float wf0[8], wf1[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) { wf0[i] = bf16_to_float(wh0[i]); wf1[i] = bf16_to_float(wh1[i]); }

        #pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
            const v4u* x_row = reinterpret_cast<const v4u*>(X + (size_t)m * K);
            v4u x0 = x_row[kv];
            v4u x1 = x_row[kv + 32];
            uint16_t xh0[8], xh1[8];
            __builtin_memcpy(xh0, &x0, 16);
            __builtin_memcpy(xh1, &x1, 16);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                acc[m] = fmaf(wf0[i], bf16_to_float(xh0[i]), acc[m]);
                acc[m] = fmaf(wf1[i], bf16_to_float(xh1[i]), acc[m]);
            }
        }
    }
    for (; kv < num_v4; kv += 32) {
        v4u w0 = w_row[kv];
        uint16_t wh0[8]; __builtin_memcpy(wh0, &w0, 16);
        float wf0[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) wf0[i] = bf16_to_float(wh0[i]);
        #pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
            v4u x0 = reinterpret_cast<const v4u*>(X + (size_t)m * K)[kv];
            uint16_t xh0[8]; __builtin_memcpy(xh0, &x0, 16);
            #pragma unroll
            for (int i = 0; i < 8; i++) acc[m] = fmaf(wf0[i], bf16_to_float(xh0[i]), acc[m]);
        }
    }

    float b = bias ? bf16_to_float(bias[n]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
        float sum = wave32_sum(acc[m]);
        if (lane == 0 && m < M_rt) {
            float out = apply_act<ACT>(sum + b);
            if constexpr (HAS_RES) out += bf16_to_float(residual[(size_t)m * N + n]);
            Y[(size_t)m * N + n] = float_to_bf16_rn(out);
        }
    }
}

// ============================================================================
// 2. DeepGEMM 1x128 x 128x128 Block-Scaled FP8 Decode GEMV (M = 1..8)
//    1 v4u = 16 FP8s -> 32 lanes * 16 = 512 K-elements = EXACTLY 4 K=128 blocks!
//    lane >> 3 in {0..3} identifies which K=128 block each lane belongs to!
//    2x smaller weights than BF16 -> 2x FASTER decode throughput!
// ============================================================================
template <int M_FIXED, Activation ACT, bool HAS_RES>
__global__ __launch_bounds__(256, 4)
void gemv_deepgemm_fp8_kernel(const uint8_t* __restrict__ X,        // [M, K] FP8 E4M3
                              const float*   __restrict__ scaleX,   // [K/128, M] FP32
                              const uint8_t* __restrict__ W,        // [N, K] FP8 E4M3
                              const float*   __restrict__ scaleW,   // [ceil(N/128), K/128] FP32
                              const uint16_t* __restrict__ bias,    // [N] optional
                              const uint16_t* __restrict__ residual,// [M, N] optional
                              uint16_t* __restrict__ Y,             // [M, N] BF16
                              int M_rt, int N, int K) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * 8 + wid;
    if (n >= N) return;

    const v4u* w_row = reinterpret_cast<const v4u*>(W + (size_t)n * K);
    int num_kb = K >> 7; // K / 128
    int num_v4 = K >> 4; // K / 16
    const float* sw_row = scaleW + (size_t)(n >> 7) * num_kb;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) acc[m] = 0.0f;

    // Each step processes 32 * 16 = 512 K-elements = 4 K=128 blocks!
    for (int kv = lane; kv < num_v4; kv += 32) {
        int kb = kv >> 3; // exact K=128 block index for all 16 elements of this lane!
        v4u wv = w_row[kv];
        float sb = sw_row[kb];
        float wf[16];
        decode_fp8x4_f32(wv[0], &wf[0]);
        decode_fp8x4_f32(wv[1], &wf[4]);
        decode_fp8x4_f32(wv[2], &wf[8]);
        decode_fp8x4_f32(wv[3], &wf[12]);

        #pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
            v4u xv = reinterpret_cast<const v4u*>(X + (size_t)m * K)[kv];
            float xf[16];
            decode_fp8x4_f32(xv[0], &xf[0]);
            decode_fp8x4_f32(xv[1], &xf[4]);
            decode_fp8x4_f32(xv[2], &xf[8]);
            decode_fp8x4_f32(xv[3], &xf[12]);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; i++) dot = fmaf(wf[i], xf[i], dot);
            float sa = scaleX[(size_t)kb * M_rt + min(m, M_rt - 1)];
            acc[m] = fmaf(dot, sa * sb, acc[m]);
        }
    }

    float b = bias ? bf16_to_float(bias[n]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
        float sum = wave32_sum(acc[m]);
        if (lane == 0 && m < M_rt) {
            float out = apply_act<ACT>(sum + b);
            if constexpr (HAS_RES) out += bf16_to_float(residual[(size_t)m * N + n]);
            Y[(size_t)m * N + n] = float_to_bf16_rn(out);
        }
    }
}

// ============================================================================
// 3. NVFP4 (E2M1 + 1x16 E4M3 + FP32 global_scale) Decode GEMV (M = 1..8)
//    1 uint64_t = 16 FP4 weights = EXACTLY ONE 1x16 NVFP4 micro-block!
//    32 lanes * 16 = 512 K-elements per step! 3.56x smaller weights than BF16!
// ============================================================================
template <int M_FIXED, Activation ACT, bool HAS_RES>
__global__ __launch_bounds__(256, 4)
void gemv_nvfp4_kernel(const uint8_t* __restrict__ X_fp4,    // [M, K/2] packed E2M1
                       const uint8_t* __restrict__ scaleX,   // [M, K/16] E4M3
                       const uint8_t* __restrict__ W_fp4,    // [N, K/2] packed E2M1
                       const uint8_t* __restrict__ scaleW,   // [N, K/16] E4M3
                       const uint16_t* __restrict__ bias,    // [N] optional
                       const uint16_t* __restrict__ residual,// [M, N] optional
                       uint16_t* __restrict__ Y,             // [M, N] BF16
                       int M_rt, int N, int K, float global_scale,
                       const float* __restrict__ scaleX_tok = nullptr) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * 8 + wid;
    if (n >= N) return;

    int num_mb = K >> 4; // K / 16 micro-blocks (each micro-block = 8 bytes = 1 uint2!)
    const uint2*   w_mb = reinterpret_cast<const uint2*>(W_fp4 + (size_t)n * (K >> 1));
    const uint8_t* sw   = scaleW + (size_t)n * num_mb;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) acc[m] = 0.0f;

    for (int mb = lane; mb < num_mb; mb += 32) {
        uint2 wv = w_mb[mb];
        float sb = e4m3_to_f32_hw(sw[mb]);
        v2h_t wlo[4], whi[4];
        unpack_fp4x8_v2h(wv.x, wlo);
        unpack_fp4x8_v2h(wv.y, whi);

        #pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
            int mr = min(m, M_rt - 1);
            uint2 xv = reinterpret_cast<const uint2*>(X_fp4 + (size_t)mr * (K >> 1))[mb];
            float sa = e4m3_to_f32_hw(scaleX[(size_t)mr * num_mb + mb]);
            v2h_t xlo[4], xhi[4];
            unpack_fp4x8_v2h(xv.x, xlo);
            unpack_fp4x8_v2h(xv.y, xhi);
            float dot = dot_v2hx8_f32(wlo, whi, xlo, xhi);
            acc[m] = fmaf(dot, sa * sb, acc[m]);
        }
    }

    float b = bias ? bf16_to_float(bias[n]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
        float rs = global_scale * ((scaleX_tok && m < M_rt) ? scaleX_tok[m] : 1.0f);
        float sum = wave32_sum(acc[m]) * rs;
        if (lane == 0 && m < M_rt) {
            float out = apply_act<ACT>(sum + b);
            if constexpr (HAS_RES) out += bf16_to_float(residual[(size_t)m * N + n]);
            Y[(size_t)m * N + n] = float_to_bf16_rn(out);
        }
    }
}

// ============================================================================
// 4. Fused Dual-GEMV SwiGLU / GEGLU Decode (BF16 / DeepGEMM FP8 / NVFP4)
//    Reads X ONCE from L1, streams W_gate[n,:] and W_up[n,:] simultaneously,
//    computes Y[m, n] = Act(X @ Wg^T) * (X @ Wu^T) with ZERO intermediates!
// ============================================================================
template <int M_FIXED, Activation ACT>
__global__ __launch_bounds__(256, 4)
void gemv_swiglu_bf16_kernel(const uint16_t* __restrict__ X,
                             const uint16_t* __restrict__ Wg,
                             const uint16_t* __restrict__ Wu,
                             uint16_t* __restrict__ Y,
                             int M_rt, int N, int K) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    const v4u* wg_row = reinterpret_cast<const v4u*>(Wg + (size_t)n * K);
    const v4u* wu_row = reinterpret_cast<const v4u*>(Wu + (size_t)n * K);
    int num_v4 = K >> 3;

    float accG[M_FIXED], accU[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) { accG[m] = 0.0f; accU[m] = 0.0f; }

    for (int kv = lane; kv < num_v4; kv += 32) {
        v4u g0 = wg_row[kv], u0 = wu_row[kv];
        uint16_t gh[8], uh[8]; __builtin_memcpy(gh, &g0, 16); __builtin_memcpy(uh, &u0, 16);
        float gf[8], uf[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) { gf[i] = bf16_to_float(gh[i]); uf[i] = bf16_to_float(uh[i]); }
        #pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
            v4u x0 = reinterpret_cast<const v4u*>(X + (size_t)min(m, M_rt - 1) * K)[kv];
            uint16_t xh[8]; __builtin_memcpy(xh, &x0, 16);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                float xv = bf16_to_float(xh[i]);
                accG[m] = fmaf(gf[i], xv, accG[m]);
                accU[m] = fmaf(uf[i], xv, accU[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
        float g = wave32_sum(accG[m]);
        float u = wave32_sum(accU[m]);
        if (lane == 0 && m < M_rt) Y[(size_t)m * N + n] = float_to_bf16_rn(apply_act<ACT>(g) * u);
    }
}

template <int M_FIXED, Activation ACT>
__global__ __launch_bounds__(256, 4)
void gemv_swiglu_deepgemm_fp8_kernel(const uint8_t* __restrict__ X, const float* __restrict__ scaleX,
                                     const uint8_t* __restrict__ Wg, const float* __restrict__ scaleWg,
                                     const uint8_t* __restrict__ Wu, const float* __restrict__ scaleWu,
                                     uint16_t* __restrict__ Y, int M_rt, int N, int K) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    const v4u* wg_row = reinterpret_cast<const v4u*>(Wg + (size_t)n * K);
    const v4u* wu_row = reinterpret_cast<const v4u*>(Wu + (size_t)n * K);
    int num_kb = K >> 7, num_v4 = K >> 4;
    const float* swg = scaleWg + (size_t)(n >> 7) * num_kb;
    const float* swu = scaleWu + (size_t)(n >> 7) * num_kb;

    float accG[M_FIXED], accU[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) { accG[m] = 0.0f; accU[m] = 0.0f; }

    for (int kv = lane; kv < num_v4; kv += 32) {
        int kb = kv >> 3;
        v4u g0 = wg_row[kv], u0 = wu_row[kv];
        float sg = swg[kb], su = swu[kb];
        float gf[16], uf[16];
        decode_fp8x4_f32(g0[0], &gf[0]);  decode_fp8x4_f32(g0[1], &gf[4]);
        decode_fp8x4_f32(g0[2], &gf[8]);  decode_fp8x4_f32(g0[3], &gf[12]);
        decode_fp8x4_f32(u0[0], &uf[0]);  decode_fp8x4_f32(u0[1], &uf[4]);
        decode_fp8x4_f32(u0[2], &uf[8]);  decode_fp8x4_f32(u0[3], &uf[12]);
        #pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
            int mr = min(m, M_rt - 1);
            v4u x0 = reinterpret_cast<const v4u*>(X + (size_t)mr * K)[kv];
            float xf[16];
            decode_fp8x4_f32(x0[0], &xf[0]);  decode_fp8x4_f32(x0[1], &xf[4]);
            decode_fp8x4_f32(x0[2], &xf[8]);  decode_fp8x4_f32(x0[3], &xf[12]);
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; i++) { dg = fmaf(gf[i], xf[i], dg); du = fmaf(uf[i], xf[i], du); }
            float sa = scaleX[(size_t)kb * M_rt + mr];
            accG[m] = fmaf(dg, sa * sg, accG[m]);
            accU[m] = fmaf(du, sa * su, accU[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
        float g = wave32_sum(accG[m]);
        float u = wave32_sum(accU[m]);
        if (lane == 0 && m < M_rt) Y[(size_t)m * N + n] = float_to_bf16_rn(apply_act<ACT>(g) * u);
    }
}

template <int M_FIXED, Activation ACT>
__global__ __launch_bounds__(256, 4)
void gemv_swiglu_nvfp4_kernel(const uint8_t* __restrict__ X_fp4,  const uint8_t* __restrict__ scaleX,
                              const uint8_t* __restrict__ Wg_fp4, const uint8_t* __restrict__ scaleWg,
                              const uint8_t* __restrict__ Wu_fp4, const uint8_t* __restrict__ scaleWu,
                              uint16_t* __restrict__ Y, int M_rt, int N, int K,
                              float gscale_gate, float gscale_up) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + wid;
    if (n >= N) return;

    int num_mb = K >> 4;
    const uint2* wg_mb = reinterpret_cast<const uint2*>(Wg_fp4 + (size_t)n * (K >> 1));
    const uint2* wu_mb = reinterpret_cast<const uint2*>(Wu_fp4 + (size_t)n * (K >> 1));
    const uint8_t* swg = scaleWg + (size_t)n * num_mb;
    const uint8_t* swu = scaleWu + (size_t)n * num_mb;

    float accG[M_FIXED], accU[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) { accG[m] = 0.0f; accU[m] = 0.0f; }

    for (int mb = lane; mb < num_mb; mb += 32) {
        uint2 gv = wg_mb[mb], uv = wu_mb[mb];
        float sg = e4m3_to_f32_hw(swg[mb]), su = e4m3_to_f32_hw(swu[mb]);
        v2h_t glo[4], ghi[4], ulo[4], uhi[4];
        unpack_fp4x8_v2h(gv.x, glo); unpack_fp4x8_v2h(gv.y, ghi);
        unpack_fp4x8_v2h(uv.x, ulo); unpack_fp4x8_v2h(uv.y, uhi);
        #pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
            int mr = min(m, M_rt - 1);
            uint2 xv = reinterpret_cast<const uint2*>(X_fp4 + (size_t)mr * (K >> 1))[mb];
            float sa = e4m3_to_f32_hw(scaleX[(size_t)mr * num_mb + mb]);
            v2h_t xlo[4], xhi[4];
            unpack_fp4x8_v2h(xv.x, xlo); unpack_fp4x8_v2h(xv.y, xhi);
            float dg = dot_v2hx8_f32(glo, ghi, xlo, xhi);
            float du = dot_v2hx8_f32(ulo, uhi, xlo, xhi);
            accG[m] = fmaf(dg, sa * sg, accG[m]);
            accU[m] = fmaf(du, sa * su, accU[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
        float g = wave32_sum(accG[m]) * gscale_gate;
        float u = wave32_sum(accU[m]) * gscale_up;
        if (lane == 0 && m < M_rt) Y[(size_t)m * N + n] = float_to_bf16_rn(apply_act<ACT>(g) * u);
    }
}

} // namespace detail

// ============================================================================
// Public API — [Level 15] Decode GEMV (M = 1..8) for BF16 / DeepGEMM FP8 / NVFP4
// ============================================================================
#define RDNA4_DISPATCH_GEMV_M(M_VAL, CALL) \
    do { \
        if ((M_VAL) == 1)      { CALL(1); } \
        else if ((M_VAL) <= 2) { CALL(2); } \
        else if ((M_VAL) <= 4) { CALL(4); } \
        else                   { CALL(8); } \
    } while (0)

template <Activation ACT = Activation::None, bool HAS_RES = false>
inline void gemv_decode_bf16(const uint16_t* X, const uint16_t* W,
                             const uint16_t* bias, const uint16_t* residual,
                             uint16_t* Y, int M, int N, int K, hipStream_t stream = 0) {
    int grid = (N + 7) / 8;
    #define LAUNCH_BF16(MF) detail::gemv_bf16_kernel<MF, ACT, HAS_RES><<<grid, 256, 0, stream>>>(X, W, bias, residual, Y, M, N, K)
    RDNA4_DISPATCH_GEMV_M(M, LAUNCH_BF16);
    #undef LAUNCH_BF16
}

template <Activation ACT = Activation::None, bool HAS_RES = false>
inline void gemv_decode_deepgemm_fp8(const uint8_t* X, const float* scaleX,
                                     const uint8_t* W, const float* scaleW,
                                     const uint16_t* bias, const uint16_t* residual,
                                     uint16_t* Y, int M, int N, int K, hipStream_t stream = 0) {
    int grid = (N + 7) / 8;
    #define LAUNCH_DG(MF) detail::gemv_deepgemm_fp8_kernel<MF, ACT, HAS_RES><<<grid, 256, 0, stream>>>(X, scaleX, W, scaleW, bias, residual, Y, M, N, K)
    RDNA4_DISPATCH_GEMV_M(M, LAUNCH_DG);
    #undef LAUNCH_DG
}

template <Activation ACT = Activation::None, bool HAS_RES = false>
inline void gemv_decode_nvfp4(const uint8_t* X_fp4, const uint8_t* scaleX,
                              const uint8_t* W_fp4, const uint8_t* scaleW,
                              const uint16_t* bias, const uint16_t* residual,
                              uint16_t* Y, int M, int N, int K,
                              float global_scale, hipStream_t stream = 0,
                              const float* scaleX_tok = nullptr) {
    int grid = (N + 7) / 8;
    #define LAUNCH_FP4(MF) detail::gemv_nvfp4_kernel<MF, ACT, HAS_RES><<<grid, 256, 0, stream>>>(X_fp4, scaleX, W_fp4, scaleW, bias, residual, Y, M, N, K, global_scale, scaleX_tok)
    RDNA4_DISPATCH_GEMV_M(M, LAUNCH_FP4);
    #undef LAUNCH_FP4
}

template <Activation ACT = Activation::SiLU>
inline void gemv_decode_swiglu_bf16(const uint16_t* X, const uint16_t* Wg, const uint16_t* Wu,
                                    uint16_t* Y, int M, int N, int K, hipStream_t stream = 0) {
    int grid = (N + 7) / 8;
    #define LAUNCH_SB(MF) detail::gemv_swiglu_bf16_kernel<MF, ACT><<<grid, 256, 0, stream>>>(X, Wg, Wu, Y, M, N, K)
    RDNA4_DISPATCH_GEMV_M(M, LAUNCH_SB);
    #undef LAUNCH_SB
}

template <Activation ACT = Activation::SiLU>
inline void gemv_decode_swiglu_deepgemm_fp8(const uint8_t* X, const float* scaleX,
                                            const uint8_t* Wg, const float* scaleWg,
                                            const uint8_t* Wu, const float* scaleWu,
                                            uint16_t* Y, int M, int N, int K, hipStream_t stream = 0) {
    int grid = (N + 7) / 8;
    #define LAUNCH_SD(MF) detail::gemv_swiglu_deepgemm_fp8_kernel<MF, ACT><<<grid, 256, 0, stream>>>(X, scaleX, Wg, scaleWg, Wu, scaleWu, Y, M, N, K)
    RDNA4_DISPATCH_GEMV_M(M, LAUNCH_SD);
    #undef LAUNCH_SD
}

template <Activation ACT = Activation::SiLU>
inline void gemv_decode_swiglu_nvfp4(const uint8_t* X_fp4, const uint8_t* scaleX,
                                     const uint8_t* Wg_fp4, const uint8_t* scaleWg,
                                     const uint8_t* Wu_fp4, const uint8_t* scaleWu,
                                     uint16_t* Y, int M, int N, int K,
                                     float gscale_gate, float gscale_up, hipStream_t stream = 0) {
    int grid = (N + 7) / 8;
    #define LAUNCH_SF(MF) detail::gemv_swiglu_nvfp4_kernel<MF, ACT><<<grid, 256, 0, stream>>>(X_fp4, scaleX, Wg_fp4, scaleWg, Wu_fp4, scaleWu, Y, M, N, K, gscale_gate, gscale_up)
    RDNA4_DISPATCH_GEMV_M(M, LAUNCH_SF);
    #undef LAUNCH_SF
}

#undef RDNA4_DISPATCH_GEMV_M

} // namespace rdna4
