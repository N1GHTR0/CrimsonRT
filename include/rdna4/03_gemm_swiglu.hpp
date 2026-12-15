#pragma once
// ============================================================================
// rdna4/03_gemm_swiglu.hpp — [Level 3 Fusion] Dual-GEMM SwiGLU / GEGLU
//
// Computes in ONE kernel:
//   Y[m, n] = Act( (X @ W_gate^T)[m, n] ) * (X @ W_up^T)[m, n]
//   - Act = Activation::SiLU -> SwiGLU (Qwen4-35B MoE, Inkling-2-Mini MoE,
//                                       Z-Image, Qwen-Image 2.1, MiniMax H3)
//   - Act = Activation::GELU -> GEGLU  (LTX-2.5, Gemma)
//
// Key RDNA 4 (gfx1200) Zero-Spill Design:
//   - Accepts standard separate W_gate [N, K] and W_up [N, K] weights (NO repacking!)
//   - 16 waves (512 th) on 128x(128 gate + 128 up):
//       * X [128, BK] is loaded ONCE into LDS and shared by Gate & Up waves
//       * 8 waves compute Gate [128, 128], 8 sibling waves compute Up [128, 128]
//       * Same 64 acc VGPRs/wave -> 156-173 VGPRs TOTAL -> 0 SPILL, 8 waves/SIMD!
//   - Epilogue reuses the freed 48KB LDS union in two 32KB passes (i=0, i=1):
//       Gate waves deposit FP32 acc -> barrier -> Up waves fuse Act(gate)*up -> store BF16!
//   - Eliminates writing/reading the massive [M, 2*N] intermediate buffer to VRAM!
//   - Supports BF16, OCP FP8 E4M3 (DPP repack), and NVFP4 (Global->LDS FP16).
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

// Epilogue helper: Gate waves (is_up==0) stage 64x128 FP32 (32KB) into freed LDS union;
// Up waves (is_up==1) fuse Act(gate) * up and store BF16 directly to Y!
template <Activation ACT>
__device__ __forceinline__ void swiglu_epilogue_128x128(
    float sGate[64][128], // aliases freed 48KB sA+sB LDS!
    v8f acc[2][4],
    int bm, int bn, int w_m_idx, int wn, int is_up, int half, int idx,
    uint16_t* __restrict__ Y, int M, int N) {
    // 4 wave-rows (w_m_idx in 0..3): each owns 16 rows per i-pass -> 4*16 = 64 rows = 32KB!
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        __syncthreads();
        if (!is_up) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int lcol = wn + j * 16 + idx;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int lrow = w_m_idx * 16 + half * 8 + r;
                    sGate[lrow][lcol] = acc[i][j][r];
                }
            }
        }
        __syncthreads();
        if (is_up) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int lcol = wn + j * 16 + idx;
                int col = bn + lcol;
                if (col < N) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        int lrow = w_m_idx * 16 + half * 8 + r;
                        int row = bm + w_m_idx * 32 + i * 16 + half * 8 + r;
                        if (row < M) {
                            float g = sGate[lrow][lcol];
                            float u = acc[i][j][r];
                            Y[(size_t)row * N + col] = float_to_bf16_rn(apply_act<ACT>(g) * u);
                        }
                    }
                }
            }
        }
    }
}

// ---- L3-BF16: 128x(128G+128U)x32 dbl, 16w (48KB LDS union, 0 spill, 8w/SIMD!) ----
template <Activation ACT, int GROUP_M = 4>
__global__ __launch_bounds__(512, 2)
void swiglu_bf16_128x128x32_16w_dbl(const uint16_t* __restrict__ X,
                                    const uint16_t* __restrict__ W_gate,
                                    const uint16_t* __restrict__ W_up,
                                    uint16_t* __restrict__ Y,
                                    int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][2 * BN][4]; } smem; // 16KB + 32KB = 48KB
        float sGate[64][128];                                    // 32KB (reuses freed LDS!)
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    // 16 waves = 4 M-rows x (2 Gate + 2 Up)
    int w_m_idx = wid >> 2;
    int is_up   = (wid >> 1) & 1;
    int wn_out  = (wid & 1) * 64;          // 0 or 64 within [0..127]
    int wm      = w_m_idx * 32;
    int wn_b    = is_up * 128 + wn_out;    // [0..127] for Gate, [128..255] for Up!

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA  = reinterpret_cast<const uint8_t*>(X)      + (size_t)bm * rbytes;
    const uint8_t* baseBg = reinterpret_cast<const uint8_t*>(W_gate) + (size_t)bn * rbytes;
    const uint8_t* baseBu = reinterpret_cast<const uint8_t*>(W_up)   + (size_t)bn * rbytes;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)rbytes + lchk * 16;
    uint32_t oB0 = (uint32_t)min(lrow0, remN) * (uint32_t)rbytes + lchk * 16;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 128) >> 1) & 3);

    int ar[2], br[4], aswz[2][2], bswz[4][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        ar[i] = wm + i * 16 + idx;
        int sh = (ar[i] >> 1) & 3;
        aswz[i][0] = half ^ sh; aswz[i][1] = (2 + half) ^ sh;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        br[j] = wn_b + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rG = *reinterpret_cast<const v4u*>(baseBg + oB0);
        v4u rU = *reinterpret_cast<const v4u*>(baseBu + oB0);
        lds.smem.sA[0][lrow0][swz0] = rA;
        lds.smem.sB[0][lrow0][swz0] = rG;
        lds.smem.sB[0][lrow0 + 128][swz1] = rU;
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

    const uint8_t *kA = baseA, *kBg = baseBg, *kBu = baseBu;
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        kA += 64; kBg += 64; kBu += 64;
        v4u rA = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rG = *reinterpret_cast<const v4u*>(kBg + oB0);
        v4u rU = *reinterpret_cast<const v4u*>(kBu + oB0);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[1][lrow0][swz0] = rA;
        lds.smem.sB[1][lrow0][swz0] = rG;
        lds.smem.sB[1][lrow0 + 128][swz1] = rU;
        __syncthreads();

        kA += 64; kBg += 64; kBu += 64;
        rA = *reinterpret_cast<const v4u*>(kA + oA0);
        rG = *reinterpret_cast<const v4u*>(kBg + oB0);
        rU = *reinterpret_cast<const v4u*>(kBu + oB0);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[0][lrow0][swz0] = rA;
        lds.smem.sB[0][lrow0][swz0] = rG;
        lds.smem.sB[0][lrow0 + 128][swz1] = rU;
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kBg += 64; kBu += 64;
        v4u rA = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rG = *reinterpret_cast<const v4u*>(kBg + oB0);
        v4u rU = *reinterpret_cast<const v4u*>(kBu + oB0);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        lds.smem.sA[nxt][lrow0][swz0] = rA;
        lds.smem.sB[nxt][lrow0][swz0] = rG;
        lds.smem.sB[nxt][lrow0 + 128][swz1] = rU;
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    swiglu_epilogue_128x128<ACT>(lds.sGate, acc, bm, bn, w_m_idx, wn_out, is_up, half, idx, Y, M, N);
}

// ---- L3-FP8: 128x(128G+128U)x64 dbl, 16w (48KB LDS union, DPP repack, 0 spill, 8w/SIMD -> 130+ TFLOPS!) ----
template <Activation ACT, int GROUP_M = 4>
__global__ __launch_bounds__(512, 2)
void swiglu_fp8_128x128x64_16w_dbl(const uint8_t* __restrict__ X,
                                   const uint8_t* __restrict__ W_gate,
                                   const uint8_t* __restrict__ W_up,
                                   uint16_t* __restrict__ Y,
                                   int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][2 * BN][4]; } smem; // 48KB
        float sGate[64][128];                                    // 32KB
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int w_m_idx = wid >> 2;
    int is_up   = (wid >> 1) & 1;
    int wn_out  = (wid & 1) * 64;
    int wm      = w_m_idx * 32;
    int wn_b    = is_up * 128 + wn_out;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, is_odd = lchk & 1;
    const uint8_t* baseA  = X      + (size_t)bm * K;
    const uint8_t* baseBg = W_gate + (size_t)bn * K;
    const uint8_t* baseBu = W_up   + (size_t)bn * K;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)K + lchk * 16;
    uint32_t oB0 = (uint32_t)min(lrow0, remN) * (uint32_t)K + lchk * 16;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 128) >> 1) & 3);

    int ar[2], br[4], aswz[2][2], bswz[4][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        ar[i] = wm + i * 16 + idx;
        int sh = (ar[i] >> 1) & 3;
        aswz[i][0] = half ^ sh; aswz[i][1] = (2 + half) ^ sh;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        br[j] = wn_b + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rG = *reinterpret_cast<const v4u*>(baseBg + oB0);
        v4u rU = *reinterpret_cast<const v4u*>(baseBu + oB0);
        lds.smem.sA[0][lrow0][swz0]       = fp8_repack_x1(rA, is_odd);
        lds.smem.sB[0][lrow0][swz0]       = fp8_repack_x1(rG, is_odd);
        lds.smem.sB[0][lrow0 + 128][swz1] = fp8_repack_x1(rU, is_odd);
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

    const uint8_t *kA = baseA, *kBg = baseBg, *kBu = baseBu;
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        kA += 64; kBg += 64; kBu += 64;
        v4u rA = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rG = *reinterpret_cast<const v4u*>(kBg + oB0);
        v4u rU = *reinterpret_cast<const v4u*>(kBu + oB0);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[1][lrow0][swz0]       = fp8_repack_x1(rA, is_odd);
        lds.smem.sB[1][lrow0][swz0]       = fp8_repack_x1(rG, is_odd);
        lds.smem.sB[1][lrow0 + 128][swz1] = fp8_repack_x1(rU, is_odd);
        __syncthreads();

        kA += 64; kBg += 64; kBu += 64;
        rA = *reinterpret_cast<const v4u*>(kA + oA0);
        rG = *reinterpret_cast<const v4u*>(kBg + oB0);
        rU = *reinterpret_cast<const v4u*>(kBu + oB0);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[0][lrow0][swz0]       = fp8_repack_x1(rA, is_odd);
        lds.smem.sB[0][lrow0][swz0]       = fp8_repack_x1(rG, is_odd);
        lds.smem.sB[0][lrow0 + 128][swz1] = fp8_repack_x1(rU, is_odd);
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kBg += 64; kBu += 64;
        v4u rA = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rG = *reinterpret_cast<const v4u*>(kBg + oB0);
        v4u rU = *reinterpret_cast<const v4u*>(kBu + oB0);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        lds.smem.sA[nxt][lrow0][swz0]       = fp8_repack_x1(rA, is_odd);
        lds.smem.sB[nxt][lrow0][swz0]       = fp8_repack_x1(rG, is_odd);
        lds.smem.sB[nxt][lrow0 + 128][swz1] = fp8_repack_x1(rU, is_odd);
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    swiglu_epilogue_128x128<ACT>(lds.sGate, acc, bm, bn, w_m_idx, wn_out, is_up, half, idx, Y, M, N);
}

// ---- L3-NVFP4: 128x(128G+128U)x32 dbl, 16w (48KB LDS union, Global->LDS FP16, 0 spill, 8w/SIMD!) ----
template <Activation ACT, int GROUP_M = 4>
__global__ __launch_bounds__(512, 2)
void swiglu_nvfp4_128x128x32_16w_dbl(const uint8_t* __restrict__ X_fp4,
                                     const uint8_t* __restrict__ sX,
                                     const uint8_t* __restrict__ Wg_fp4,
                                     const uint8_t* __restrict__ sWg,
                                     const uint8_t* __restrict__ Wu_fp4,
                                     const uint8_t* __restrict__ sWu,
                                     uint16_t* __restrict__ Y,
                                     int M, int N, int K,
                                     float gscale_gate, float gscale_up) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][2 * BN][4]; } smem;
        float sGate[64][128];
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int w_m_idx = wid >> 2;
    int is_up   = (wid >> 1) & 1;
    int wn_out  = (wid & 1) * 64;
    int wm      = w_m_idx * 32;
    int wn_b    = is_up * 128 + wn_out;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, sc_sub = lchk >> 1;
    int rbytes = K >> 1, nmb = K >> 4;
    int rA = min(bm + lrow0, M - 1);
    int rB = min(bn + lrow0, N - 1);

    const uint32_t* pA  = reinterpret_cast<const uint32_t*>(X_fp4  + (size_t)rA * rbytes) + lchk;
    const uint32_t* pBg = reinterpret_cast<const uint32_t*>(Wg_fp4 + (size_t)rB * rbytes) + lchk;
    const uint32_t* pBu = reinterpret_cast<const uint32_t*>(Wu_fp4 + (size_t)rB * rbytes) + lchk;
    const uint8_t* pSA  = sX  + (size_t)rA * nmb + sc_sub;
    const uint8_t* pSBg = sWg + (size_t)rB * nmb + sc_sub;
    const uint8_t* pSBu = sWu + (size_t)rB * nmb + sc_sub;

    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 128) >> 1) & 3);

    int ar0 = wm + idx, ar1 = wm + 16 + idx;
    int br0 = wn_b + idx, br1 = wn_b + 16 + idx, br2 = wn_b + 32 + idx, br3 = wn_b + 48 + idx;

    int num_k = K / BK;
    {
        uint32_t vA = pA[0], vG = pBg[0], vU = pBu[0];
        uint8_t s0 = pSA[0], sg = pSBg[0], su = pSBu[0];
        lds.smem.sA[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA, e4m3_to_f16_hw(s0));
        lds.smem.sB[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vG, e4m3_to_f16_hw(sg));
        lds.smem.sB[0][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vU, e4m3_to_f16_hw(su));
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
        uint32_t vA = pA[o1], vG = pBg[o1], vU = pBu[o1];
        uint8_t s0 = pSA[s1], sg = pSBg[s1], su = pSBu[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[1][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA, e4m3_to_f16_hw(s0));
        lds.smem.sB[1][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vG, e4m3_to_f16_hw(sg));
        lds.smem.sB[1][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vU, e4m3_to_f16_hw(su));
        __syncthreads();

        int o2 = (kt + 2) * 4, s2 = (kt + 2) * 2;
        vA = pA[o2]; vG = pBg[o2]; vU = pBu[o2];
        s0 = pSA[s2]; sg = pSBg[s2]; su = pSBu[s2];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        lds.smem.sA[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA, e4m3_to_f16_hw(s0));
        lds.smem.sB[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vG, e4m3_to_f16_hw(sg));
        lds.smem.sB[0][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vU, e4m3_to_f16_hw(su));
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA = pA[o1], vG = pBg[o1], vU = pBu[o1];
        uint8_t s0 = pSA[s1], sg = pSBg[s1], su = pSBu[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        lds.smem.sA[nxt][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA, e4m3_to_f16_hw(s0));
        lds.smem.sB[nxt][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vG, e4m3_to_f16_hw(sg));
        lds.smem.sB[nxt][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vU, e4m3_to_f16_hw(su));
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    float gs = is_up ? gscale_up : gscale_gate;
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int r = 0; r < 8; r++) acc[i][j][r] *= gs;

    swiglu_epilogue_128x128<ACT>(lds.sGate, acc, bm, bn, w_m_idx, wn_out, is_up, half, idx, Y, M, N);
}

} // namespace detail

// ============================================================================
// Public API — [Level 3] Fused Dual-GEMM SwiGLU (SiLU) / GEGLU (GELU)
// ============================================================================
template <Activation ACT = Activation::SiLU>
inline void gemm_swiglu_bf16(const uint16_t* X, const uint16_t* W_gate, const uint16_t* W_up,
                             uint16_t* Y, int M, int N, int K, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::swiglu_bf16_128x128x32_16w_dbl<ACT, 4><<<grid, 512, 0, stream>>>(X, W_gate, W_up, Y, M, N, K);
}

template <Activation ACT = Activation::SiLU>
inline void gemm_swiglu_fp8(const uint8_t* X, const uint8_t* W_gate, const uint8_t* W_up,
                            uint16_t* Y, int M, int N, int K, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::swiglu_fp8_128x128x64_16w_dbl<ACT, 4><<<grid, 512, 0, stream>>>(X, W_gate, W_up, Y, M, N, K);
}

template <Activation ACT = Activation::SiLU>
inline void gemm_swiglu_nvfp4(const uint8_t* X_fp4, const uint8_t* sX,
                              const uint8_t* Wg_fp4, const uint8_t* sWg,
                              const uint8_t* Wu_fp4, const uint8_t* sWu,
                              uint16_t* Y, int M, int N, int K,
                              float gscale_gate, float gscale_up, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::swiglu_nvfp4_128x128x32_16w_dbl<ACT, 4><<<grid, 512, 0, stream>>>(
        X_fp4, sX, Wg_fp4, sWg, Wu_fp4, sWu, Y, M, N, K, gscale_gate, gscale_up);
}

} // namespace rdna4
