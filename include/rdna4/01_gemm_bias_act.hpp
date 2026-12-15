#pragma once
// ============================================================================
// rdna4/01_gemm_bias_act.hpp — [Level 1 Fusion] GEMM + Bias + Activation
//
// Computes:  Y[m, n] = Act( (A @ B^T)[m, n] + bias[n] )
//   - Activations: SiLU, GELU (tanh), ReLU^2, None
//   - Formats:     BF16, OCP FP8 E4M3 (DPP repack), NVFP4 (Global->LDS FP16)
//   - Target models: LTX-2.5 (GELU FFN), Qwen-Image 2.1, Z-Image, MiniMax H3
//
// Fusion advantage:
//   Bias load (1 per column, reused across 8 rows) + FP32 activation execute
//   in-register before BF16 cast -> 0 extra VRAM round-trips, 0 VGPR spills!
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

// Reusable zero-spill BF16 128x128x32 dbl (8w/SIMD) & 128x128x128 sgl core with custom epilogue!
template <int GROUP_M, typename EpilogueFn>
__global__ __launch_bounds__(256, 4)
void bf16_128x128x32_epilogue_kernel(const uint16_t* __restrict__ A,
                                     const uint16_t* __restrict__ B,
                                     int M, int N, int K,
                                     EpilogueFn epilogue) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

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
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(A) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(B) + (size_t)bn * rbytes;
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
        sA[0][lrow0][swz0] = rA0; sA[0][lrow0 + 64][swz1] = rA1;
        sB[0][lrow0][swz0] = rB0; sB[0][lrow0 + 64][swz1] = rB1;
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8s a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8s*>(&sA[buf][ar[0]][aswz[0][0]]);
        b0[0] = *reinterpret_cast<const v8s*>(&sB[buf][br[0]][bswz[0][0]]);
        b0[1] = *reinterpret_cast<const v8s*>(&sB[buf][br[1]][bswz[1][0]]);
        a0[1] = *reinterpret_cast<const v8s*>(&sA[buf][ar[1]][aswz[1][0]]);
        b0[2] = *reinterpret_cast<const v8s*>(&sB[buf][br[2]][bswz[2][0]]);
        b0[3] = *reinterpret_cast<const v8s*>(&sB[buf][br[3]][bswz[3][0]]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8s*>(&sA[buf][ar[0]][aswz[0][1]]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8s*>(&sB[buf][br[0]][bswz[0][1]]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8s*>(&sB[buf][br[1]][bswz[1][1]]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8s*>(&sA[buf][ar[1]][aswz[1][1]]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8s*>(&sB[buf][br[2]][bswz[2][1]]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8s*>(&sB[buf][br[3]][bswz[3][1]]);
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
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        sA[1][lrow0][swz0] = rA0; sA[1][lrow0 + 64][swz1] = rA1;
        sB[1][lrow0][swz0] = rB0; sB[1][lrow0 + 64][swz1] = rB1;
        __syncthreads();

        kA += 64; kB += 64;
        rA0 = *reinterpret_cast<const v4u*>(kA + oA0); rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        rB0 = *reinterpret_cast<const v4u*>(kB + oB0); rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        sA[0][lrow0][swz0] = rA0; sA[0][lrow0 + 64][swz1] = rA1;
        sB[0][lrow0][swz0] = rB0; sB[0][lrow0 + 64][swz1] = rB1;
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0), rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0), rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        sA[nxt][lrow0][swz0] = rA0; sA[nxt][lrow0 + 64][swz1] = rA1;
        sB[nxt][lrow0][swz0] = rB0; sB[nxt][lrow0 + 64][swz1] = rB1;
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    epilogue(acc, bm + wm, bn + wn, half, idx, M, N);
}

// Reusable zero-spill BF16 128x128x128 sgl core (for Po2 K = 2048/4096/5120/8192/16384)
template <int GROUP_M, typename EpilogueFn>
__global__ __launch_bounds__(256, 2)
void bf16_128x128x128_epilogue_kernel(const uint16_t* __restrict__ A,
                                      const uint16_t* __restrict__ B,
                                      int M, int N, int K,
                                      EpilogueFn epilogue) {
    constexpr int BM = 128, BN = 128, BK = 128;
    __shared__ v4u sA[BM][16];
    __shared__ v4u sB[BN][16];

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

    int lrow0 = tid >> 4, lchk = tid & 15;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(A) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(B) + (size_t)bn * rbytes;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA[8], oB[8]; int swz[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int row = lrow0 + r * 16;
        oA[r] = (uint32_t)min(row, remM) * (uint32_t)rbytes + lchk * 16;
        oB[r] = (uint32_t)min(row, remN) * (uint32_t)rbytes + lchk * 16;
        swz[r] = lchk ^ (row & 7);
    }

    int ar[2], br[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) ar[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) br[j] = wn + j * 16 + idx;

    int num_k = K / BK;
    {
        v4u rA[8], rB[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) rA[r] = *reinterpret_cast<const v4u*>(baseA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) rB[r] = *reinterpret_cast<const v4u*>(baseB + oB[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) sA[lrow0 + r * 16][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 8; r++) sB[lrow0 + r * 16][swz[r]] = rB[r];
    }
    __syncthreads();

    auto compute_tile = [&]() {
        v8s a_cur[2], b_cur[4], a_nxt[2], b_nxt[4];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = *reinterpret_cast<const v8s*>(&sA[ar[i]][half ^ (ar[i] & 7)]);
        #pragma unroll
        for (int j = 0; j < 4; j++) b_cur[j] = *reinterpret_cast<const v8s*>(&sB[br[j]][half ^ (br[j] & 7)]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            int chk = (kk + 1) * 2 + half;
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[0], acc[0][0]);
            if (kk < 7) a_nxt[0] = *reinterpret_cast<const v8s*>(&sA[ar[0]][chk ^ (ar[0] & 7)]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[1], acc[0][1]);
            if (kk < 7) b_nxt[0] = *reinterpret_cast<const v8s*>(&sB[br[0]][chk ^ (br[0] & 7)]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[2], acc[0][2]);
            if (kk < 7) b_nxt[1] = *reinterpret_cast<const v8s*>(&sB[br[1]][chk ^ (br[1] & 7)]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[3], acc[0][3]);
            if (kk < 7) a_nxt[1] = *reinterpret_cast<const v8s*>(&sA[ar[1]][chk ^ (ar[1] & 7)]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[0], acc[1][0]);
            if (kk < 7) b_nxt[2] = *reinterpret_cast<const v8s*>(&sB[br[2]][chk ^ (br[2] & 7)]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[1], acc[1][1]);
            if (kk < 7) b_nxt[3] = *reinterpret_cast<const v8s*>(&sB[br[3]][chk ^ (br[3] & 7)]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[2], acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[3], acc[1][3]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
            }
        }
    };

    const uint8_t *kA = baseA, *kB = baseB;
    for (int kt = 0; kt < num_k - 1; kt++) {
        v4u rA[8], rB[8];
        kA += 256; kB += 256;
        #pragma unroll
        for (int r = 0; r < 8; r++) rA[r] = *reinterpret_cast<const v4u*>(kA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) rB[r] = *reinterpret_cast<const v4u*>(kB + oB[r]);
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; r++) sA[lrow0 + r * 16][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 8; r++) sB[lrow0 + r * 16][swz[r]] = rB[r];
        __syncthreads();
    }
    compute_tile();

    epilogue(acc, bm + wm, bn + wn, half, idx, M, N);
}

// Reusable zero-spill FP8 128x256x64 dbl (16w, 8w/SIMD, DPP repack -> 125-140 TFLOPS!) with custom epilogue!
template <int GROUP_M, typename EpilogueFn>
__global__ __launch_bounds__(512, 2)
void fp8_128x256x64_epilogue_kernel(const uint8_t* __restrict__ A,
                                    const uint8_t* __restrict__ B,
                                    int M, int N, int K,
                                    EpilogueFn epilogue) {
    constexpr int BM = 128, BN = 256, BK = 64;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 2) * 32, wn = (wid & 3) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, is_odd = lchk & 1;
    const uint8_t* baseA = A + (size_t)bm * K;
    const uint8_t* baseB = B + (size_t)bn * K;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)K + lchk * 16;
    uint32_t oB0 = (uint32_t)min(lrow0, remN) * (uint32_t)K + lchk * 16;
    uint32_t oB1 = (uint32_t)min(lrow0 + 128, remN) * (uint32_t)K + lchk * 16;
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
        br[j] = wn + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA0 = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rB0 = *reinterpret_cast<const v4u*>(baseB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(baseB + oB1);
        sA[0][lrow0][swz0]       = fp8_repack_x1(rA0, is_odd);
        sB[0][lrow0][swz0]       = fp8_repack_x1(rB0, is_odd);
        sB[0][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v4u a0[2], b0[4], a1[2], b1[4];
        a0[0] = sA[buf][ar[0]][aswz[0][0]];
        b0[0] = sB[buf][br[0]][bswz[0][0]];
        b0[1] = sB[buf][br[1]][bswz[1][0]];
        a0[1] = sA[buf][ar[1]][aswz[1][0]];
        b0[2] = sB[buf][br[2]][bswz[2][0]];
        b0[3] = sB[buf][br[3]][bswz[3][0]];
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[0]), acc[0][0]);
        a1[0] = sA[buf][ar[0]][aswz[0][1]];
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[1]), acc[0][1]);
        b1[0] = sB[buf][br[0]][bswz[0][1]];
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[2]), acc[0][2]);
        b1[1] = sB[buf][br[1]][bswz[1][1]];
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[3]), acc[0][3]);
        a1[1] = sA[buf][ar[1]][aswz[1][1]];
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[0]), acc[1][0]);
        b1[2] = sB[buf][br[2]][bswz[2][1]];
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[1]), acc[1][1]);
        b1[3] = sB[buf][br[3]][bswz[3][1]];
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
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0), rB0 = *reinterpret_cast<const v4u*>(kB + oB0), rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        sA[1][lrow0][swz0] = fp8_repack_x1(rA0, is_odd);
        sB[1][lrow0][swz0] = fp8_repack_x1(rB0, is_odd);
        sB[1][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();

        kA += 64; kB += 64;
        rA0 = *reinterpret_cast<const v4u*>(kA + oA0); rB0 = *reinterpret_cast<const v4u*>(kB + oB0); rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        sA[0][lrow0][swz0] = fp8_repack_x1(rA0, is_odd);
        sB[0][lrow0][swz0] = fp8_repack_x1(rB0, is_odd);
        sB[0][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0), rB0 = *reinterpret_cast<const v4u*>(kB + oB0), rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        sA[nxt][lrow0][swz0] = fp8_repack_x1(rA0, is_odd);
        sB[nxt][lrow0][swz0] = fp8_repack_x1(rB0, is_odd);
        sB[nxt][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    epilogue(acc, bm + wm, bn + wn, half, idx, M, N);
}

// Reusable zero-spill NVFP4 128x256x32 dbl (16w, 8w/SIMD, Global->LDS FP16 -> 67-70 TFLOPS!)
template <int GROUP_M, typename EpilogueFn>
__global__ __launch_bounds__(512, 2)
void nvfp4_128x256x32_epilogue_kernel(const uint8_t* __restrict__ A,
                                      const uint8_t* __restrict__ B,
                                      const uint8_t* __restrict__ sA_sc,
                                      const uint8_t* __restrict__ sB_sc,
                                      int M, int N, int K,
                                      float gscale,
                                      EpilogueFn epilogue) {
    constexpr int BM = 128, BN = 256, BK = 32;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 2) * 32, wn = (wid & 3) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, sc_sub = lchk >> 1;
    int rbytes = K >> 1, nmb = K >> 4;
    int rA = min(bm + lrow0, M - 1);
    int rB0 = min(bn + lrow0, N - 1);
    int rB1 = min(bn + lrow0 + 128, N - 1);

    const uint32_t* pA  = reinterpret_cast<const uint32_t*>(A + (size_t)rA * rbytes) + lchk;
    const uint32_t* pB0 = reinterpret_cast<const uint32_t*>(B + (size_t)rB0 * rbytes) + lchk;
    const uint32_t* pB1 = reinterpret_cast<const uint32_t*>(B + (size_t)rB1 * rbytes) + lchk;
    const uint8_t* pSA  = sA_sc + (size_t)rA * nmb + sc_sub;
    const uint8_t* pSB0 = sB_sc + (size_t)rB0 * nmb + sc_sub;
    const uint8_t* pSB1 = sB_sc + (size_t)rB1 * nmb + sc_sub;

    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 128) >> 1) & 3);
    int ar0 = wm + idx, ar1 = wm + 16 + idx;
    int br0 = wn + idx, br1 = wn + 16 + idx, br2 = wn + 32 + idx, br3 = wn + 48 + idx;

    int num_k = K / BK;
    {
        uint32_t vA = pA[0], vB0 = pB0[0], vB1 = pB1[0];
        uint8_t s0 = pSA[0], sb0 = pSB0[0], sb1 = pSB1[0];
        sA[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[0][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8h a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8h*>(&sA[buf][ar0][half ^ ((ar0 >> 1) & 3)]);
        b0[0] = *reinterpret_cast<const v8h*>(&sB[buf][br0][half ^ ((br0 >> 1) & 3)]);
        b0[1] = *reinterpret_cast<const v8h*>(&sB[buf][br1][half ^ ((br1 >> 1) & 3)]);
        a0[1] = *reinterpret_cast<const v8h*>(&sA[buf][ar1][half ^ ((ar1 >> 1) & 3)]);
        b0[2] = *reinterpret_cast<const v8h*>(&sB[buf][br2][half ^ ((br2 >> 1) & 3)]);
        b0[3] = *reinterpret_cast<const v8h*>(&sB[buf][br3][half ^ ((br3 >> 1) & 3)]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8h*>(&sA[buf][ar0][(2 + half) ^ ((ar0 >> 1) & 3)]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8h*>(&sB[buf][br0][(2 + half) ^ ((br0 >> 1) & 3)]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8h*>(&sB[buf][br1][(2 + half) ^ ((br1 >> 1) & 3)]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8h*>(&sA[buf][ar1][(2 + half) ^ ((ar1 >> 1) & 3)]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8h*>(&sB[buf][br2][(2 + half) ^ ((br2 >> 1) & 3)]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8h*>(&sB[buf][br3][(2 + half) ^ ((br3 >> 1) & 3)]);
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
        uint32_t vA = pA[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t s0 = pSA[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        sA[1][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[1][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[1][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();

        int o2 = (kt + 2) * 4, s2 = (kt + 2) * 2;
        vA = pA[o2]; vB0 = pB0[o2]; vB1 = pB1[o2];
        s0 = pSA[s2]; sb0 = pSB0[s2]; sb1 = pSB1[s2];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        sA[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[0][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA = pA[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t s0 = pSA[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        sA[nxt][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[nxt][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[nxt][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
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

    epilogue(acc, bm + wm, bn + wn, half, idx, M, N);
}

// Reusable zero-spill DeepGEMM 1x128 x 128x128 Block-Scaled FP8 (128x128x64 dbl, 8w, 32.5KB LDS, 0 spill -> ~100+ TFLOPS!)
template <int GROUP_M, typename EpilogueFn>
__global__ __launch_bounds__(256, 3)
void deepgemm_128x128x64_epilogue_kernel(const uint8_t* __restrict__ A,
                                         const uint8_t* __restrict__ B,
                                         const float* __restrict__ scaleA, // [K/128, M]
                                         const float* __restrict__ scaleB, // [ceil(N/128), K/128]
                                         int M, int N, int K,
                                         EpilogueFn epilogue) {
    constexpr int BM = 128, BN = 128;
    __shared__ v4u   sA[2][BM][4];
    __shared__ v4u   sB[2][BN][4];
    __shared__ float sSA[BM];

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
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);

    const v4u* gA0 = reinterpret_cast<const v4u*>(A + (size_t)min(bm + lrow0,      M - 1) * K) + lchk;
    const v4u* gA1 = reinterpret_cast<const v4u*>(A + (size_t)min(bm + lrow0 + 64, M - 1) * K) + lchk;
    const v4u* gB0 = reinterpret_cast<const v4u*>(B + (size_t)min(bn + lrow0,      N - 1) * K) + lchk;
    const v4u* gB1 = reinterpret_cast<const v4u*>(B + (size_t)min(bn + lrow0 + 64, N - 1) * K) + lchk;

    int num_kb = K >> 7;
    const float* gSB = scaleB + (size_t)tn * num_kb;

    {
        v4u rA0 = gA0[0], rA1 = gA1[0], rB0 = gB0[0], rB1 = gB1[0];
        sA[0][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
        sA[0][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
        sB[0][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
        sB[0][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
    }
    __syncthreads();

    auto compute_buf = [&](int buf, v8f (&tile_acc)[2][4]) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int chk = p * 2 + half;
            v4u b[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) { int rb = wn + j * 16 + idx; b[j] = sB[buf][rb][chk ^ ((rb >> 1) & 3)]; }
            {
                int r0 = wm + idx;
                v4u a0 = sA[buf][r0][chk ^ ((r0 >> 1) & 3)];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0), lo_v2i(b[j]), tile_acc[0][j]);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a0), hi_v2i(b[j]), tile_acc[0][j]);
            }
            {
                int r1 = wm + 16 + idx;
                v4u a1 = sA[buf][r1][chk ^ ((r1 >> 1) & 3)];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a1), lo_v2i(b[j]), tile_acc[1][j]);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a1), hi_v2i(b[j]), tile_acc[1][j]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    for (int kb = 0; kb < num_kb; kb++) {
        bool prefetch_next = (kb + 1 < num_kb);
        v8f tile_acc[2][4];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) tile_acc[i][j] = {0,0,0,0,0,0,0,0};

        {
            int off1 = kb * 8 + 4;
            v4u rA0 = gA0[off1], rA1 = gA1[off1], rB0 = gB0[off1], rB1 = gB1[off1];
            if (tid < BM) sSA[tid] = scaleA[(size_t)kb * M + min(bm + tid, M - 1)];
            __builtin_amdgcn_sched_barrier(0);
            compute_buf(0, tile_acc);
            __builtin_amdgcn_sched_barrier(0);
            sA[1][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
            sA[1][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
            sB[1][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
            sB[1][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
            __syncthreads();
        }
        {
            v4u rA0, rA1, rB0, rB1;
            if (prefetch_next) {
                int off2 = (kb + 1) * 8;
                rA0 = gA0[off2]; rA1 = gA1[off2]; rB0 = gB0[off2]; rB1 = gB1[off2];
            }
            __builtin_amdgcn_sched_barrier(0);
            compute_buf(1, tile_acc);
            __builtin_amdgcn_sched_barrier(0);
            float sb = gSB[kb];
            int sr = wm + half * 8;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float s0 = sSA[sr + r] * sb;
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[0][j][r] = fmaf(tile_acc[0][j][r], s0, acc[0][j][r]);
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float s1 = sSA[sr + 16 + r] * sb;
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[1][j][r] = fmaf(tile_acc[1][j][r], s1, acc[1][j][r]);
            }
            __builtin_amdgcn_sched_barrier(0);
            if (prefetch_next) {
                sA[0][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
                sA[0][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
                sB[0][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
                sB[0][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
                __syncthreads();
            }
        }
    }

    epilogue(acc, bm + wm, bn + wn, half, idx, M, N);
}

template <Activation ACT>
struct BiasActEpilogue {
    const uint16_t* bias; // optional nullptr
    uint16_t* C;

    __device__ __forceinline__ void operator()(v8f acc[2][4], int row_base, int col_base,
                                               int half, int idx, int M, int N) const {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = col_base + j * 16 + idx;
            if (col < N) {
                float b = bias ? bf16_to_float(bias[col]) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        int row = row_base + i * 16 + half * 8 + r;
                        if (row < M) {
                            float v = apply_act<ACT>(acc[i][j][r] + b);
                            C[(size_t)row * N + col] = float_to_bf16_rn(v);
                        }
                    }
                }
            }
        }
    }
};

} // namespace detail

// ============================================================================
// Public API — [Level 1] Fused GEMM + Bias + Activation (BF16 / FP8 / NVFP4)
// ============================================================================
template <Activation ACT>
inline void gemm_bias_act_bf16(const uint16_t* A, const uint16_t* B,
                               const uint16_t* bias, uint16_t* C,
                               int M, int N, int K, hipStream_t stream = 0) {
    detail::BiasActEpilogue<ACT> epi{bias, C};
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    if (K % 128 == 0 && ((K % 2048 == 0) || (K % 5120 == 0) || (M <= 512))) {
        detail::bf16_128x128x128_epilogue_kernel<4><<<grid, 256, 0, stream>>>(A, B, M, N, K, epi);
    } else {
        detail::bf16_128x128x32_epilogue_kernel<8><<<grid, 256, 0, stream>>>(A, B, M, N, K, epi);
    }
}

template <Activation ACT>
inline void gemm_bias_act_fp8(const uint8_t* A, const uint8_t* B,
                              const uint16_t* bias, uint16_t* C,
                              int M, int N, int K, hipStream_t stream = 0) {
    detail::BiasActEpilogue<ACT> epi{bias, C};
    dim3 grid((N + 255) / 256, (M + 127) / 128);
    detail::fp8_128x256x64_epilogue_kernel<8><<<grid, 512, 0, stream>>>(A, B, M, N, K, epi);
}

template <Activation ACT>
inline void gemm_bias_act_deepgemm_fp8(const uint8_t* A, const uint8_t* B,
                                       const float* scaleA, const float* scaleB,
                                       const uint16_t* bias, uint16_t* C,
                                       int M, int N, int K, hipStream_t stream = 0) {
    detail::BiasActEpilogue<ACT> epi{bias, C};
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::deepgemm_128x128x64_epilogue_kernel<8><<<grid, 256, 0, stream>>>(
        A, B, scaleA, scaleB, M, N, K, epi);
}

template <Activation ACT>
inline void gemm_bias_act_nvfp4(const uint8_t* A_fp4, const uint8_t* B_fp4,
                                const uint8_t* scaleA, const uint8_t* scaleB,
                                const uint16_t* bias, uint16_t* C,
                                int M, int N, int K, float global_scale,
                                hipStream_t stream = 0) {
    detail::BiasActEpilogue<ACT> epi{bias, C};
    dim3 grid((N + 255) / 256, (M + 127) / 128);
    detail::nvfp4_128x256x32_epilogue_kernel<4><<<grid, 512, 0, stream>>>(
        A_fp4, B_fp4, scaleA, scaleB, M, N, K, global_scale, epi);
}

} // namespace rdna4
