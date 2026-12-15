#pragma once
// ============================================================================
// rdna4/07_gemm_gated_deltanet_proj.hpp — [Level 7 Fusion]
//   Gated DeltaNet 4-in-1 Input Projection Fusion (Qwen4-35B-A3B: 75% of layers!)
//
// Computes in ONE single kernel for packed [Q | K | V | Z_gate] projection:
//   1. Linear GEMM:  P = X @ W_qkvz^T (+ optional bias)   [BF16 / FP8 / NVFP4]
//   2. Activation:   SiLU(Q, K, V) and Act_Z(Z_gate)      [zero intermediate writes!]
//   3. Per-Head L2-Normalize on Q and K (head_dim = 128):
//        q <- q / sqrt(||q||_2^2 + eps) * (q_scale)
//        k <- k / sqrt(||k||_2^2 + eps) * (k_scale)
//   4. Optional Online FWHT Hadamard (HAD_SIZE = 0, 16, 32, 128) in Wave32 registers
//
// Why this is a massive win on RX 9060 XT (gfx1200):
//   - Qwen4-35B-A3B uses a 3:1 Gated DeltaNet : QSA hybrid ratio (75% DeltaNet!).
//   - Tile width BN = 128 == head_dim = 128 -> CTA-uniform Q/K/V/Z dispatch (0 divergence!).
//   - Freed 32KB LDS union (sEpi[32][132]) lets 1 Wave32 handle 1 full 128-dim head in regs!
//   - Eliminates 3 full [M, N] VRAM round-trips -> 0 extra LDS, 0 VGPR spills, 8w/SIMD!
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

template <bool SILU_ON_QKV, Activation Z_ACT, int HAD_SIZE>
__device__ __forceinline__ void deltanet_epilogue_128x128(
    float sEpi[32][132],
    v8f acc[2][4],
    int bm, int bn, int wid, int lane, int half, int idx,
    const uint16_t* __restrict__ bias,    // optional [N]
    const uint16_t* __restrict__ q_scale, // optional [128]
    const uint16_t* __restrict__ k_scale, // optional [128]
    uint16_t* __restrict__ Y,
    int M, int N, int q_cols, int k_cols, int v_cols, float eps) {

    // CTA-uniform segment classification (0 divergence across waves!)
    bool is_q  = (bn < q_cols);
    bool is_k  = (!is_q) && (bn < q_cols + k_cols);
    bool is_qk = is_q || is_k;
    bool is_v  = (!is_qk) && (bn < q_cols + k_cols + v_cols);
    bool is_z  = (!is_qk) && (!is_v);

    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int col0 = bn + lane * 4;
    if (bias && col0 + 4 <= N) {
        uint64_t b4 = *reinterpret_cast<const uint64_t*>(bias + col0);
        uint16_t bv[4]; __builtin_memcpy(bv, &b4, 8);
        #pragma unroll
        for (int k = 0; k < 4; k++) b[k] = bf16_to_float(bv[k]);
    }

    const uint16_t* sc_ptr = is_q ? q_scale : (is_k ? k_scale : nullptr);
    float sc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (is_qk && sc_ptr) {
        uint64_t s4 = *reinterpret_cast<const uint64_t*>(sc_ptr + lane * 4);
        uint16_t sv[4]; __builtin_memcpy(sv, &s4, 8);
        #pragma unroll
        for (int k = 0; k < 4; k++) sc[k] = bf16_to_float(sv[k]);
    }

    int w_m_idx = wid >> 1;
    int wn      = (wid & 1) * 64;

    #pragma unroll
    for (int pass = 0; pass < 4; pass++) {
        __syncthreads();
        if (w_m_idx == pass) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int lcol = wn + j * 16 + idx;
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        int lrow = i * 16 + half * 8 + r;
                        sEpi[lrow][lcol] = acc[i][j][r];
                    }
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int lrow = wid * 4 + rr;
            int row  = bm + pass * 32 + lrow;
            if (row < M) {
                float v[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) v[k] = sEpi[lrow][lane * 4 + k] + b[k];

                // 1) Gated DeltaNet activations
                if (is_z) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) v[k] = apply_act<Z_ACT>(v[k]);
                } else if constexpr (SILU_ON_QKV) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) v[k] = apply_act<Activation::SiLU>(v[k]);
                }

                // 2) Exact Per-Head L2 Normalization on Q and K (no /128 — true unit L2 norm!)
                if (is_qk) {
                    float lsq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
                    float inv_l2 = rsqrtf(wave32_sum(lsq) + eps);
                    #pragma unroll
                    for (int k = 0; k < 4; k++) v[k] *= (inv_l2 * sc[k]);
                }

                // 3) Optional Online FWHT Hadamard on Q/K
                if constexpr (HAD_SIZE > 0) {
                    if (is_qk) wave32_fwht_4f<HAD_SIZE>(v, lane);
                }

                // 4) Single coalesced 64-bit BF16 store
                if (col0 + 4 <= N) {
                    uint16_t ob[4];
                    #pragma unroll
                    for (int k = 0; k < 4; k++) ob[k] = float_to_bf16_rn(v[k]);
                    uint64_t packed; __builtin_memcpy(&packed, ob, 8);
                    *reinterpret_cast<uint64_t*>(Y + (size_t)row * N + col0) = packed;
                }
            }
        }
    }
}

// ---- L7-BF16: 128x128x32 dbl 8w (32KB LDS union, 0 spill, 8w/SIMD!) ----
template <bool SILU_ON_QKV, Activation Z_ACT, int HAD_SIZE, int GROUP_M = 8>
__global__ __launch_bounds__(256, 4)
void deltanet_proj_bf16_128x128x32(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ Y,
    int M, int N, int K, int q_cols, int k_cols, int v_cols, float eps) {

    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][BN][4]; } smem; // 32KB
        float sEpi[32][132];                                 // 16.9KB
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(X) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(W) + (size_t)bn * rbytes;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)rbytes + lchk * 16;
    uint32_t oA1 = (uint32_t)min(lrow0 + 64, remM) * (uint32_t)rbytes + lchk * 16;
    uint32_t oB0 = (uint32_t)min(lrow0, remN) * (uint32_t)rbytes + lchk * 16;
    uint32_t oB1 = (uint32_t)min(lrow0 + 64, remN) * (uint32_t)rbytes + lchk * 16;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);

    int ar[2], br[4], aswz[2][2], bswz[4][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        ar[i] = wm + i * 16 + idx;
        int sh = (ar[i] >> 1) & 3;
        aswz[i][0] = half ^ sh; aswz[i][1] = (2 + half) ^ sh;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        br[j] = wn + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA0 = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rA1 = *reinterpret_cast<const v4u*>(baseA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(baseB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(baseB + oB1);
        lds.smem.sA[0][lrow0][swz0] = rA0; lds.smem.sA[0][lrow0 + 64][swz1] = rA1;
        lds.smem.sB[0][lrow0][swz0] = rB0; lds.smem.sB[0][lrow0 + 64][swz1] = rB1;
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8s a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8s*>(&lds.smem.sA[buf][ar[0]][aswz[0][0]]);
        b0[0] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[0]][bswz[0][0]]);
        b0[1] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[1]][bswz[1][0]]);
        a0[1] = *reinterpret_cast<const v8s*>(&lds.smem.sA[buf][ar[1]][aswz[1][0]]);
        b0[2] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[2]][bswz[2][0]]);
        b0[3] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[3]][bswz[3][0]]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8s*>(&lds.smem.sA[buf][ar[0]][aswz[0][1]]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[0]][bswz[0][1]]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[1]][bswz[1][1]]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8s*>(&lds.smem.sA[buf][ar[1]][aswz[1][1]]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[2]][bswz[2][1]]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8s*>(&lds.smem.sB[buf][br[3]][bswz[3][1]]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[2], acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[3], acc[1][3]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1[i], b1[j], acc[i][j]);
    };

    const uint8_t *kA = baseA, *kB = baseB;
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0), rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0), rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0); compute_buf(0); __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[1][lrow0][swz0] = rA0; lds.smem.sA[1][lrow0 + 64][swz1] = rA1;
        lds.smem.sB[1][lrow0][swz0] = rB0; lds.smem.sB[1][lrow0 + 64][swz1] = rB1;
        __syncthreads();

        kA += 64; kB += 64;
        rA0 = *reinterpret_cast<const v4u*>(kA + oA0); rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        rB0 = *reinterpret_cast<const v4u*>(kB + oB0); rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0); compute_buf(1); __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[0][lrow0][swz0] = rA0; lds.smem.sA[0][lrow0 + 64][swz1] = rA1;
        lds.smem.sB[0][lrow0][swz0] = rB0; lds.smem.sB[0][lrow0 + 64][swz1] = rB1;
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0), rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0), rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0); compute_buf(cur); __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        lds.smem.sA[nxt][lrow0][swz0] = rA0; lds.smem.sA[nxt][lrow0 + 64][swz1] = rA1;
        lds.smem.sB[nxt][lrow0][swz0] = rB0; lds.smem.sB[nxt][lrow0 + 64][swz1] = rB1;
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    deltanet_epilogue_128x128<SILU_ON_QKV, Z_ACT, HAD_SIZE>(
        lds.sEpi, acc, bm, bn, wid, lane, half, idx,
        bias, q_scale, k_scale, Y, M, N, q_cols, k_cols, v_cols, eps);
}

// ---- L7-FP8: 128x128x64 dbl 8w (32KB LDS union, DPP repack, 0 spill, 8w/SIMD!) ----
template <bool SILU_ON_QKV, Activation Z_ACT, int HAD_SIZE, int GROUP_M = 8>
__global__ __launch_bounds__(256, 4)
void deltanet_proj_fp8_128x128x64(
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ Y,
    int M, int N, int K, int q_cols, int k_cols, int v_cols, float eps) {

    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][BN][4]; } smem;
        float sEpi[32][132];
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, is_odd = lchk & 1;
    const uint8_t* baseA = X + (size_t)bm * K;
    const uint8_t* baseB = W + (size_t)bn * K;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)K + lchk * 16;
    uint32_t oA1 = (uint32_t)min(lrow0 + 64, remM) * (uint32_t)K + lchk * 16;
    uint32_t oB0 = (uint32_t)min(lrow0, remN) * (uint32_t)K + lchk * 16;
    uint32_t oB1 = (uint32_t)min(lrow0 + 64, remN) * (uint32_t)K + lchk * 16;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);

    int ar[2], br[4], aswz[2][2], bswz[4][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        ar[i] = wm + i * 16 + idx;
        int sh = (ar[i] >> 1) & 3;
        aswz[i][0] = half ^ sh; aswz[i][1] = (2 + half) ^ sh;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        br[j] = wn + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA0 = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rA1 = *reinterpret_cast<const v4u*>(baseA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(baseB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(baseB + oB1);
        lds.smem.sA[0][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
        lds.smem.sA[0][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
        lds.smem.sB[0][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
        lds.smem.sB[0][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v4u a0[2], b0[4], a1[2], b1[4];
        a0[0] = lds.smem.sA[buf][ar[0]][aswz[0][0]];
        b0[0] = lds.smem.sB[buf][br[0]][bswz[0][0]];
        b0[1] = lds.smem.sB[buf][br[1]][bswz[1][0]];
        a0[1] = lds.smem.sA[buf][ar[1]][aswz[1][0]];
        b0[2] = lds.smem.sB[buf][br[2]][bswz[2][0]];
        b0[3] = lds.smem.sB[buf][br[3]][bswz[3][0]];
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[0]), acc[0][0]);
        a1[0] = lds.smem.sA[buf][ar[0]][aswz[0][1]];
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[1]), acc[0][1]);
        b1[0] = lds.smem.sB[buf][br[0]][bswz[0][1]];
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[2]), acc[0][2]);
        b1[1] = lds.smem.sB[buf][br[1]][bswz[1][1]];
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[3]), acc[0][3]);
        a1[1] = lds.smem.sA[buf][ar[1]][aswz[1][1]];
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[0]), acc[1][0]);
        b1[2] = lds.smem.sB[buf][br[2]][bswz[2][1]];
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[1]), acc[1][1]);
        b1[3] = lds.smem.sB[buf][br[3]][bswz[3][1]];
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[2]), acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[3]), acc[1][3]);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a0[i]), hi_v2i(b0[j]), acc[i][j]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a1[i]), lo_v2i(b1[j]), acc[i][j]);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a1[i]), hi_v2i(b1[j]), acc[i][j]);
    };

    const uint8_t *kA = baseA, *kB = baseB;
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0), rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0), rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0); compute_buf(0); __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[1][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
        lds.smem.sA[1][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
        lds.smem.sB[1][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
        lds.smem.sB[1][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();

        kA += 64; kB += 64;
        rA0 = *reinterpret_cast<const v4u*>(kA + oA0); rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        rB0 = *reinterpret_cast<const v4u*>(kB + oB0); rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0); compute_buf(1); __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[0][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
        lds.smem.sA[0][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
        lds.smem.sB[0][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
        lds.smem.sB[0][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0), rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0), rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0); compute_buf(cur); __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        lds.smem.sA[nxt][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
        lds.smem.sA[nxt][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
        lds.smem.sB[nxt][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
        lds.smem.sB[nxt][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    deltanet_epilogue_128x128<SILU_ON_QKV, Z_ACT, HAD_SIZE>(
        lds.sEpi, acc, bm, bn, wid, lane, half, idx,
        bias, q_scale, k_scale, Y, M, N, q_cols, k_cols, v_cols, eps);
}

// ---- L7-NVFP4: 128x128x32 dbl 8w (32KB LDS union, Global->LDS FP16, 0 spill!) ----
template <bool SILU_ON_QKV, Activation Z_ACT, int HAD_SIZE, int GROUP_M = 8>
__global__ __launch_bounds__(256, 4)
void deltanet_proj_nvfp4_128x128x32(
    const uint8_t* __restrict__ X_fp4, const uint8_t* __restrict__ sX,
    const uint8_t* __restrict__ W_fp4, const uint8_t* __restrict__ sW,
    const uint16_t* __restrict__ bias,
    const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ k_scale,
    uint16_t* __restrict__ Y,
    int M, int N, int K, float gscale,
    int q_cols, int k_cols, int v_cols, float eps) {

    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][BN][4]; } smem;
        float sEpi[32][132];
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, sc_sub = lchk >> 1;
    int rbytes = K >> 1, nmb = K >> 4;
    int rA0 = min(bm + lrow0, M - 1), rA1 = min(bm + lrow0 + 64, M - 1);
    int rB0 = min(bn + lrow0, N - 1), rB1 = min(bn + lrow0 + 64, N - 1);

    const uint32_t* pA0 = reinterpret_cast<const uint32_t*>(X_fp4 + (size_t)rA0 * rbytes) + lchk;
    const uint32_t* pA1 = reinterpret_cast<const uint32_t*>(X_fp4 + (size_t)rA1 * rbytes) + lchk;
    const uint32_t* pB0 = reinterpret_cast<const uint32_t*>(W_fp4 + (size_t)rB0 * rbytes) + lchk;
    const uint32_t* pB1 = reinterpret_cast<const uint32_t*>(W_fp4 + (size_t)rB1 * rbytes) + lchk;
    const uint8_t* pSA0 = sX + (size_t)rA0 * nmb + sc_sub;
    const uint8_t* pSA1 = sX + (size_t)rA1 * nmb + sc_sub;
    const uint8_t* pSB0 = sW + (size_t)rB0 * nmb + sc_sub;
    const uint8_t* pSB1 = sW + (size_t)rB1 * nmb + sc_sub;

    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);
    int ar0 = wm + idx, ar1 = wm + 16 + idx;
    int br0 = wn + idx, br1 = wn + 16 + idx, br2 = wn + 32 + idx, br3 = wn + 48 + idx;

    int num_k = K / BK;
    {
        uint32_t vA0 = pA0[0], vA1 = pA1[0], vB0 = pB0[0], vB1 = pB1[0];
        uint8_t sa0 = pSA0[0], sa1 = pSA1[0], sb0 = pSB0[0], sb1 = pSB1[0];
        lds.smem.sA[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        lds.smem.sA[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        lds.smem.sB[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        lds.smem.sB[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8h a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8h*>(&lds.smem.sA[buf][ar0][half ^ ((ar0 >> 1) & 3)]);
        b0[0] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br0][half ^ ((br0 >> 1) & 3)]);
        b0[1] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br1][half ^ ((br1 >> 1) & 3)]);
        a0[1] = *reinterpret_cast<const v8h*>(&lds.smem.sA[buf][ar1][half ^ ((ar1 >> 1) & 3)]);
        b0[2] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br2][half ^ ((br2 >> 1) & 3)]);
        b0[3] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br3][half ^ ((br3 >> 1) & 3)]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8h*>(&lds.smem.sA[buf][ar0][(2 + half) ^ ((ar0 >> 1) & 3)]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br0][(2 + half) ^ ((br0 >> 1) & 3)]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br1][(2 + half) ^ ((br1 >> 1) & 3)]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8h*>(&lds.smem.sA[buf][ar1][(2 + half) ^ ((ar1 >> 1) & 3)]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br2][(2 + half) ^ ((br2 >> 1) & 3)]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8h*>(&lds.smem.sB[buf][br3][(2 + half) ^ ((br3 >> 1) & 3)]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[2], acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[3], acc[1][3]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1[i], b1[j], acc[i][j]);
    };

    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA0 = pA0[o1], vA1 = pA1[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t sa0 = pSA0[s1], sa1 = pSA1[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0); compute_buf(0); __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[1][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        lds.smem.sA[1][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        lds.smem.sB[1][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        lds.smem.sB[1][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();

        int o2 = (kt + 2) * 4, s2 = (kt + 2) * 2;
        vA0 = pA0[o2]; vA1 = pA1[o2]; vB0 = pB0[o2]; vB1 = pB1[o2];
        sa0 = pSA0[s2]; sa1 = pSA1[s2]; sb0 = pSB0[s2]; sb1 = pSB1[s2];
        __builtin_amdgcn_sched_barrier(0); compute_buf(1); __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        lds.smem.sA[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        lds.smem.sB[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        lds.smem.sB[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA0 = pA0[o1], vA1 = pA1[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t sa0 = pSA0[s1], sa1 = pSA1[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0); compute_buf(cur); __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        lds.smem.sA[nxt][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        lds.smem.sA[nxt][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        lds.smem.sB[nxt][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        lds.smem.sB[nxt][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int r = 0; r < 8; r++) acc[i][j][r] *= gscale;

    deltanet_epilogue_128x128<SILU_ON_QKV, Z_ACT, HAD_SIZE>(
        lds.sEpi, acc, bm, bn, wid, lane, half, idx,
        bias, q_scale, k_scale, Y, M, N, q_cols, k_cols, v_cols, eps);
}

} // namespace detail

// ============================================================================
// Public API — [Level 7] Gated DeltaNet 4-in-1 Projection Fusion (Qwen4-35B)
// ============================================================================
template <bool SILU_ON_QKV = true, Activation Z_ACT = Activation::SiLU, int HAD_SIZE = 0>
inline void gemm_gated_deltanet_proj_bf16(
    const uint16_t* X, const uint16_t* W_qkvz,
    const uint16_t* bias, const uint16_t* q_scale, const uint16_t* k_scale,
    uint16_t* Y, int M, int N, int K,
    int q_cols, int k_cols, int v_cols, float eps = 1e-6f, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::deltanet_proj_bf16_128x128x32<SILU_ON_QKV, Z_ACT, HAD_SIZE, 8><<<grid, 256, 0, stream>>>(
        X, W_qkvz, bias, q_scale, k_scale, Y, M, N, K, q_cols, k_cols, v_cols, eps);
}

template <bool SILU_ON_QKV = true, Activation Z_ACT = Activation::SiLU, int HAD_SIZE = 0>
inline void gemm_gated_deltanet_proj_fp8(
    const uint8_t* X, const uint8_t* W_qkvz,
    const uint16_t* bias, const uint16_t* q_scale, const uint16_t* k_scale,
    uint16_t* Y, int M, int N, int K,
    int q_cols, int k_cols, int v_cols, float eps = 1e-6f, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::deltanet_proj_fp8_128x128x64<SILU_ON_QKV, Z_ACT, HAD_SIZE, 8><<<grid, 256, 0, stream>>>(
        X, W_qkvz, bias, q_scale, k_scale, Y, M, N, K, q_cols, k_cols, v_cols, eps);
}

template <bool SILU_ON_QKV = true, Activation Z_ACT = Activation::SiLU, int HAD_SIZE = 0>
inline void gemm_gated_deltanet_proj_nvfp4(
    const uint8_t* X_fp4, const uint8_t* sX,
    const uint8_t* W_fp4, const uint8_t* sW,
    const uint16_t* bias, const uint16_t* q_scale, const uint16_t* k_scale,
    uint16_t* Y, int M, int N, int K, float gscale,
    int q_cols, int k_cols, int v_cols, float eps = 1e-6f, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::deltanet_proj_nvfp4_128x128x32<SILU_ON_QKV, Z_ACT, HAD_SIZE, 8><<<grid, 256, 0, stream>>>(
        X_fp4, sX, W_fp4, sW, bias, q_scale, k_scale, Y, M, N, K, gscale, q_cols, k_cols, v_cols, eps);
}

} // namespace rdna4
