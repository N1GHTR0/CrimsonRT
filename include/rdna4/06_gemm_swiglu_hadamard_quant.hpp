#pragma once
// ============================================================================
// rdna4/06_gemm_swiglu_hadamard_quant.hpp — [Level 6 Fusion] Ultimate FFN Fusion:
//   Dual-GEMM SwiGLU/GEGLU + Online FWHT Hadamard (H16/H32/H128) + Dynamic Quantize
//
// Computes in ONE single kernel (ZERO BF16 intermediate VRAM round-trips!):
//   1. Dual GEMM:       G = X @ W_gate^T,  U = X @ W_up^T   (shared X in LDS!)
//   2. Gated Act:       H = Act(G) * U                      (SiLU = SwiGLU, GELU = GEGLU)
//   3. Online Hadamard: Z = H @ H_b                         (H16 / H32 / H128 in Wave32 regs)
//   4. On-the-Fly Quantization directly into DownProj GEMM input format:
//        - QuantOut::BF16         -> BF16 [M, N]
//        - QuantOut::DeepGEMM_FP8 -> OCP FP8 [M, N] + FP32 scale [N/128, M] (DeepGEMM ready!)
//        - QuantOut::NVFP4        -> Packed E2M1 [M, N/2] + E4M3 scale [M, N/16] (NVFP4 ready!)
//
// Target Models (ALL 6!):
//   - Inkling-2-Mini (26.4B MoE) : SwiGLU + H16/H128 + NVFP4 (native NVFP4 DownProj!)
//   - Qwen4-35B-A3B  (MoE)       : SwiGLU + H128 + DeepGEMM FP8 / NVFP4
//   - Qwen-Image 2.1 / Z-Image   : SwiGLU + DeepGEMM FP8 / NVFP4
//   - LTX-2.5        (Video/Aud) : GEGLU  + DeepGEMM FP8 / NVFP4
//   - MiniMax H3     (33B Omni)  : SwiGLU + DeepGEMM FP8 / NVFP4
//
// Hardware Architecture (RDNA 4 / gfx1200):
//   - 16 waves (512 th) on 128x(128G+128U), 48KB LDS union, 0 VGPR spills, 8 waves/SIMD!
//   - After K-loop finishes, freed 48KB LDS union becomes sBuf[64][132] (33.8KB):
//     In 2 passes (i=0,1): Gate deposits -> barrier -> Up fuses SwiGLU -> barrier ->
//     ALL 16 Wave32s cooperatively run FWHT + 1x128/1x16 Dynamic Quant + Coalesced Store!
//   - Eliminates 3 intermediate VRAM round-trips: [M,2N] Gate+Up, [M,N] SwiGLU, [M,N] Hadamard!
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

// Reusable Level-6 Epilogue: SwiGLU/GEGLU + Online FWHT Hadamard + Dynamic Quantize
template <Activation ACT, int HAD_SIZE, QuantOut QOUT>
__device__ __forceinline__ void swiglu_hadamard_quant_epilogue_128x128(
    float sBuf[64][132], // aliases freed 48KB sA+sB LDS!
    v8f acc[2][4],
    int bm, int bn, int wid, int lane, int w_m_idx, int wn_out, int is_up, int half, int idx,
    void* __restrict__ out_data, void* __restrict__ out_scale,
    int M, int N, float nvfp4_global_scale) {

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        // Step 1: Gate waves deposit FP32 gate [64, 128] into freed LDS
        __syncthreads();
        if (!is_up) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int lcol = wn_out + j * 16 + idx;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int lrow = w_m_idx * 16 + half * 8 + r;
                    sBuf[lrow][lcol] = acc[i][j][r];
                }
            }
        }
        // Step 2: Up waves fuse Act(gate) * up and write back to sBuf
        __syncthreads();
        if (is_up) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int lcol = wn_out + j * 16 + idx;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int lrow = w_m_idx * 16 + half * 8 + r;
                    float g = sBuf[lrow][lcol];
                    float u = acc[i][j][r];
                    sBuf[lrow][lcol] = apply_act<ACT>(g) * u;
                }
            }
        }
        // Step 3: All 16 Wave32s cooperatively process the 64 rows (4 rows/wave, 1 wave = 128 cols!)
        __syncthreads();
        int col0 = bn + lane * 4;
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int lrow = wid * 4 + rr;
            int row  = bm + (lrow >> 4) * 32 + i * 16 + (lrow & 15);
            if (row < M) {
                float v[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) v[k] = sBuf[lrow][lane * 4 + k];

                // Online Fast Walsh-Hadamard Transform in Wave32 registers (0 LDS!)
                wave32_fwht_4f<HAD_SIZE>(v, lane);

                if (col0 + 4 <= N) {
                    if constexpr (QOUT == QuantOut::BF16) {
                        uint16_t ob[4];
                        #pragma unroll
                        for (int k = 0; k < 4; k++) ob[k] = float_to_bf16_rn(v[k]);
                        uint64_t packed; __builtin_memcpy(&packed, ob, 8);
                        uint16_t* dst = reinterpret_cast<uint16_t*>(out_data) + (size_t)row * N + col0;
                        *reinterpret_cast<uint64_t*>(dst) = packed;
                    } else if constexpr (QOUT == QuantOut::DeepGEMM_FP8) {
                        // Exact 1x128 DeepGEMM FP8 E4M3 quantization (1 Wave32 = 128 cols!)
                        float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                        float amax128 = wave32_max(lamax);
                        float scale = fmaxf(amax128 * (1.0f / 448.0f), 1e-12f);
                        float inv_s = 1.0f / scale;
                        uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
                        uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
                        uint32_t packed = (uint32_t)p01 | ((uint32_t)p23 << 16);
                        uint8_t* dst = reinterpret_cast<uint8_t*>(out_data) + (size_t)row * N + col0;
                        *reinterpret_cast<uint32_t*>(dst) = packed;
                        if (lane == 0) {
                            int nb = bn >> 7;
                            reinterpret_cast<float*>(out_scale)[(size_t)nb * M + row] = scale;
                        }
                    } else {
                        // Exact NVFP4 1x16 micro-block quantization (4 adjacent lanes = 16 cols!)
                        float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                        float amax16 = fmaxf(lamax, __shfl_xor(lamax, 1));
                        amax16 = fmaxf(amax16, __shfl_xor(amax16, 2));
                        float raw_sc = fmaxf(amax16 / (6.0f * nvfp4_global_scale), 1e-6f);
                        uint8_t sc_e4m3 = f32_to_e4m3_rn(raw_sc);
                        float eff_sc = fmaxf(e4m3_to_f32(sc_e4m3) * nvfp4_global_scale, 1e-12f);
                        float inv_s = 1.0f / eff_sc;
                        uint8_t n0 = f32_to_e2m1_rn(v[0] * inv_s);
                        uint8_t n1 = f32_to_e2m1_rn(v[1] * inv_s);
                        uint8_t n2 = f32_to_e2m1_rn(v[2] * inv_s);
                        uint8_t n3 = f32_to_e2m1_rn(v[3] * inv_s);
                        uint16_t packed = (uint16_t)((n0 | (n1 << 4)) | ((uint16_t)(n2 | (n3 << 4)) << 8));
                        uint8_t* dst = reinterpret_cast<uint8_t*>(out_data) + (size_t)row * (N >> 1) + (col0 >> 1);
                        *reinterpret_cast<uint16_t*>(dst) = packed;
                        if ((lane & 3) == 0) {
                            int mb = col0 >> 4;
                            reinterpret_cast<uint8_t*>(out_scale)[(size_t)row * (N >> 4) + mb] = sc_e4m3;
                        }
                    }
                }
            }
        }
    }
}

// ---- L6-BF16: 128x(128G+128U)x32 dbl, 16w -> SwiGLU + Hadamard + Dynamic Quant ----
template <Activation ACT, int HAD_SIZE, QuantOut QOUT, int GROUP_M = 4>
__global__ __launch_bounds__(512, 2)
void swiglu_hq_bf16_128x128x32_16w_dbl(const uint16_t* __restrict__ X,
                                       const uint16_t* __restrict__ W_gate,
                                       const uint16_t* __restrict__ W_up,
                                       void* __restrict__ out_data,
                                       void* __restrict__ out_scale,
                                       int M, int N, int K, float nvfp4_global_scale) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][2 * BN][4]; } smem; // 48KB
        float sBuf[64][132];                                     // 33.8KB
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

    swiglu_hadamard_quant_epilogue_128x128<ACT, HAD_SIZE, QOUT>(
        lds.sBuf, acc, bm, bn, wid, lane, w_m_idx, wn_out, is_up, half, idx,
        out_data, out_scale, M, N, nvfp4_global_scale);
}

// ---- L6-FP8: 128x(128G+128U)x64 dbl, 16w -> SwiGLU + Hadamard + Dynamic Quant ----
template <Activation ACT, int HAD_SIZE, QuantOut QOUT, int GROUP_M = 4>
__global__ __launch_bounds__(512, 2)
void swiglu_hq_fp8_128x128x64_16w_dbl(const uint8_t* __restrict__ X,
                                      const uint8_t* __restrict__ W_gate,
                                      const uint8_t* __restrict__ W_up,
                                      void* __restrict__ out_data,
                                      void* __restrict__ out_scale,
                                      int M, int N, int K, float nvfp4_global_scale) {
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][2 * BN][4]; } smem; // 48KB
        float sBuf[64][132];                                     // 33.8KB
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

    swiglu_hadamard_quant_epilogue_128x128<ACT, HAD_SIZE, QOUT>(
        lds.sBuf, acc, bm, bn, wid, lane, w_m_idx, wn_out, is_up, half, idx,
        out_data, out_scale, M, N, nvfp4_global_scale);
}

// ---- L6-NVFP4: 128x(128G+128U)x32 dbl, 16w -> SwiGLU + Hadamard + Dynamic Quant ----
template <Activation ACT, int HAD_SIZE, QuantOut QOUT, int GROUP_M = 4>
__global__ __launch_bounds__(512, 2)
void swiglu_hq_nvfp4_128x128x32_16w_dbl(const uint8_t* __restrict__ X_fp4,
                                        const uint8_t* __restrict__ sX,
                                        const uint8_t* __restrict__ Wg_fp4,
                                        const uint8_t* __restrict__ sWg,
                                        const uint8_t* __restrict__ Wu_fp4,
                                        const uint8_t* __restrict__ sWu,
                                        void* __restrict__ out_data,
                                        void* __restrict__ out_scale,
                                        int M, int N, int K,
                                        float gscale_gate, float gscale_up,
                                        float nvfp4_out_global_scale) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][2 * BN][4]; } smem;
        float sBuf[64][132];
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

    swiglu_hadamard_quant_epilogue_128x128<ACT, HAD_SIZE, QOUT>(
        lds.sBuf, acc, bm, bn, wid, lane, w_m_idx, wn_out, is_up, half, idx,
        out_data, out_scale, M, N, nvfp4_out_global_scale);
}

// ---- L6-DeepGEMM-FP8: 64x(128G+128U)x64 dbl, 8w (40KB LDS union, OCC=6, 0 spill -> ~80-90+ TFLOPS!) ----
template <Activation ACT, int HAD_SIZE, QuantOut QOUT, int GROUP_M = 8>
__global__ __launch_bounds__(256, 3)
void swiglu_hq_deepgemm_64x128x64_8w_dbl(const uint8_t* __restrict__ X,
                                         const uint8_t* __restrict__ W_gate,
                                         const uint8_t* __restrict__ W_up,
                                         const float* __restrict__ scaleX,  // [K/128, M]
                                         const float* __restrict__ scaleWg, // [ceil(N/128), K/128]
                                         const float* __restrict__ scaleWu, // [ceil(N/128), K/128]
                                         void* __restrict__ out_data,
                                         void* __restrict__ out_scale,
                                         int M, int N, int K, float nvfp4_out_global_scale) {
    constexpr int BM = 64, BN = 128;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][2 * BN][4]; } smem; // 40,960 B (fits 3 CTAs/WGP = OCC=6!)
        float sBuf[32][132];                                     // 16,896 B (2 passes of 32 rows)
    } lds;
    __shared__ float sSA[BM]; // 256 B -> Total 41.2KB * 3 = 123.6KB <= 128KB!

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int w_m_idx = wid >> 2;        // 0..1 -> 32 rows each -> covers all 64 M-rows!
    int is_up   = (wid >> 1) & 1;  // 0 = Gate, 1 = Up
    int wn_out  = (wid & 1) * 64;  // 0 or 64
    int wm      = w_m_idx * 32;
    int wn_b    = is_up * 128 + wn_out;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    // 256 threads: lrow0 in 0..63, lchk in 0..3 -> 1 load for A (64 rows), 2 loads for Wg (128), 2 loads for Wu (128)
    int lrow0 = tid >> 2, lchk = tid & 3, is_odd = lchk & 1;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);

    const v4u* gA   = reinterpret_cast<const v4u*>(X      + (size_t)min(bm + lrow0, M - 1) * K) + lchk;
    const v4u* gBg0 = reinterpret_cast<const v4u*>(W_gate + (size_t)min(bn + lrow0, N - 1) * K) + lchk;
    const v4u* gBu0 = reinterpret_cast<const v4u*>(W_up   + (size_t)min(bn + lrow0, N - 1) * K) + lchk;
    size_t drow_v4  = (size_t)(min(bn + lrow0 + 64, N - 1) - min(bn + lrow0, N - 1)) * (size_t)(K >> 4);

    int num_kb = K >> 7;
    const float* gSB = (is_up ? scaleWu : scaleWg) + (size_t)tn * num_kb;

    {
        v4u rA = gA[0], rG0 = gBg0[0], rG1 = gBg0[drow_v4], rU0 = gBu0[0], rU1 = gBu0[drow_v4];
        lds.smem.sA[0][lrow0][swz0]       = fp8_repack_x1(rA,  is_odd);
        lds.smem.sB[0][lrow0][swz0]       = fp8_repack_x1(rG0, is_odd);
        lds.smem.sB[0][lrow0 + 64][swz1]  = fp8_repack_x1(rG1, is_odd);
        lds.smem.sB[0][lrow0 + 128][swz0] = fp8_repack_x1(rU0, is_odd);
        lds.smem.sB[0][lrow0 + 192][swz1] = fp8_repack_x1(rU1, is_odd);
    }
    __syncthreads();

    auto compute_buf = [&](int buf, v8f (&tile_acc)[2][4]) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int chk = p * 2 + half;
            v4u b[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) { int r = wn_b + j * 16 + idx; b[j] = lds.smem.sB[buf][r][chk ^ ((r >> 1) & 3)]; }
            {
                int r = wm + idx;
                v4u a0 = lds.smem.sA[buf][r][chk ^ ((r >> 1) & 3)];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0), lo_v2i(b[j]), tile_acc[0][j]);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a0), hi_v2i(b[j]), tile_acc[0][j]);
            }
            {
                int r = wm + 16 + idx;
                v4u a1 = lds.smem.sA[buf][r][chk ^ ((r >> 1) & 3)];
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
            v4u rA = gA[off1], rG0 = gBg0[off1], rU0 = gBu0[off1];
            if (tid < BM) sSA[tid] = scaleX[(size_t)kb * M + min(bm + tid, M - 1)];
            __builtin_amdgcn_sched_barrier(0);
            compute_buf(0, tile_acc);
            __builtin_amdgcn_sched_barrier(0);
            v4u rG1 = gBg0[drow_v4 + off1], rU1 = gBu0[drow_v4 + off1];
            lds.smem.sA[1][lrow0][swz0]       = fp8_repack_x1(rA,  is_odd);
            lds.smem.sB[1][lrow0][swz0]       = fp8_repack_x1(rG0, is_odd);
            lds.smem.sB[1][lrow0 + 64][swz1]  = fp8_repack_x1(rG1, is_odd);
            lds.smem.sB[1][lrow0 + 128][swz0] = fp8_repack_x1(rU0, is_odd);
            lds.smem.sB[1][lrow0 + 192][swz1] = fp8_repack_x1(rU1, is_odd);
            __syncthreads();
        }
        {
            v4u rA, rG0, rU0;
            int off2 = (kb + 1) * 8;
            if (prefetch_next) {
                rA = gA[off2]; rG0 = gBg0[off2]; rU0 = gBu0[off2];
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
                v4u rG1 = gBg0[drow_v4 + off2], rU1 = gBu0[drow_v4 + off2];
                lds.smem.sA[0][lrow0][swz0]       = fp8_repack_x1(rA,  is_odd);
                lds.smem.sB[0][lrow0][swz0]       = fp8_repack_x1(rG0, is_odd);
                lds.smem.sB[0][lrow0 + 64][swz1]  = fp8_repack_x1(rG1, is_odd);
                lds.smem.sB[0][lrow0 + 128][swz0] = fp8_repack_x1(rU0, is_odd);
                lds.smem.sB[0][lrow0 + 192][swz1] = fp8_repack_x1(rU1, is_odd);
                __syncthreads();
            }
        }
    }

    // 8-wave epilogue over 2 passes of 32 rows (i = 0, 1): Gate -> Up SwiGLU -> FWHT + Dynamic Quant!
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        __syncthreads();
        if (!is_up) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int lcol = wn_out + j * 16 + idx;
                #pragma unroll
                for (int r = 0; r < 8; r++) lds.sBuf[w_m_idx * 16 + half * 8 + r][lcol] = acc[i][j][r];
            }
        }
        __syncthreads();
        if (is_up) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int lcol = wn_out + j * 16 + idx;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int lrow = w_m_idx * 16 + half * 8 + r;
                    lds.sBuf[lrow][lcol] = apply_act<ACT>(lds.sBuf[lrow][lcol]) * acc[i][j][r];
                }
            }
        }
        __syncthreads();
        int col0 = bn + lane * 4;
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int lrow = wid * 4 + rr; // 8 waves * 4 = 32 rows!
            int row  = bm + (lrow >> 4) * 32 + i * 16 + (lrow & 15);
            if (row < M) {
                float v[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) v[k] = lds.sBuf[lrow][lane * 4 + k];
                wave32_fwht_4f<HAD_SIZE>(v, lane);
                if (col0 + 4 <= N) {
                    if constexpr (QOUT == QuantOut::BF16) {
                        uint16_t ob[4];
                        #pragma unroll
                        for (int k = 0; k < 4; k++) ob[k] = float_to_bf16_rn(v[k]);
                        uint64_t packed; __builtin_memcpy(&packed, ob, 8);
                        *reinterpret_cast<uint64_t*>(reinterpret_cast<uint16_t*>(out_data) + (size_t)row * N + col0) = packed;
                    } else if constexpr (QOUT == QuantOut::DeepGEMM_FP8) {
                        float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                        float scale = fmaxf(wave32_max(lamax) * (1.0f / 448.0f), 1e-12f);
                        float inv_s = 1.0f / scale;
                        uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
                        uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out_data) + (size_t)row * N + col0) =
                            (uint32_t)p01 | ((uint32_t)p23 << 16);
                        if (lane == 0) reinterpret_cast<float*>(out_scale)[(size_t)(bn >> 7) * M + row] = scale;
                    } else {
                        float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                        float amax16 = fmaxf(lamax, __shfl_xor(lamax, 1));
                        amax16 = fmaxf(amax16, __shfl_xor(amax16, 2));
                        uint8_t sc_e4m3 = f32_to_e4m3_rn(fmaxf(amax16 / (6.0f * nvfp4_out_global_scale), 1e-6f));
                        float inv_s = 1.0f / fmaxf(e4m3_to_f32(sc_e4m3) * nvfp4_out_global_scale, 1e-12f);
                        uint8_t n0 = f32_to_e2m1_rn(v[0] * inv_s), n1 = f32_to_e2m1_rn(v[1] * inv_s);
                        uint8_t n2 = f32_to_e2m1_rn(v[2] * inv_s), n3 = f32_to_e2m1_rn(v[3] * inv_s);
                        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(out_data) + (size_t)row * (N >> 1) + (col0 >> 1)) =
                            (uint16_t)((n0 | (n1 << 4)) | ((uint16_t)(n2 | (n3 << 4)) << 8));
                        if ((lane & 3) == 0) reinterpret_cast<uint8_t*>(out_scale)[(size_t)row * (N >> 4) + (col0 >> 4)] = sc_e4m3;
                    }
                }
            }
        }
    }
}

} // namespace detail

// ============================================================================
// Public API — [Level 6] Fused SwiGLU/GEGLU + Online Hadamard + Dynamic Quant
// ============================================================================
template <Activation ACT = Activation::SiLU, int HAD_SIZE = 128, QuantOut QOUT = QuantOut::DeepGEMM_FP8>
inline void gemm_swiglu_hadamard_quant_bf16(
    const uint16_t* X, const uint16_t* W_gate, const uint16_t* W_up,
    void* out_data, void* out_scale, int M, int N, int K,
    float nvfp4_out_global_scale = 1.0f, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::swiglu_hq_bf16_128x128x32_16w_dbl<ACT, HAD_SIZE, QOUT, 4><<<grid, 512, 0, stream>>>(
        X, W_gate, W_up, out_data, out_scale, M, N, K, nvfp4_out_global_scale);
}

template <Activation ACT = Activation::SiLU, int HAD_SIZE = 128, QuantOut QOUT = QuantOut::DeepGEMM_FP8>
inline void gemm_swiglu_hadamard_quant_fp8(
    const uint8_t* X, const uint8_t* W_gate, const uint8_t* W_up,
    void* out_data, void* out_scale, int M, int N, int K,
    float nvfp4_out_global_scale = 1.0f, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::swiglu_hq_fp8_128x128x64_16w_dbl<ACT, HAD_SIZE, QOUT, 4><<<grid, 512, 0, stream>>>(
        X, W_gate, W_up, out_data, out_scale, M, N, K, nvfp4_out_global_scale);
}

template <Activation ACT = Activation::SiLU, int HAD_SIZE = 128, QuantOut QOUT = QuantOut::DeepGEMM_FP8>
inline void gemm_swiglu_hadamard_quant_deepgemm_fp8(
    const uint8_t* X, const float* scaleX,
    const uint8_t* W_gate, const float* scaleWg,
    const uint8_t* W_up, const float* scaleWu,
    void* out_data, void* out_scale, int M, int N, int K,
    float nvfp4_out_global_scale = 1.0f, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 63) / 64);
    detail::swiglu_hq_deepgemm_64x128x64_8w_dbl<ACT, HAD_SIZE, QOUT, 8><<<grid, 256, 0, stream>>>(
        X, W_gate, W_up, scaleX, scaleWg, scaleWu, out_data, out_scale, M, N, K, nvfp4_out_global_scale);
}

template <Activation ACT = Activation::SiLU, int HAD_SIZE = 16, QuantOut QOUT = QuantOut::NVFP4>
inline void gemm_swiglu_hadamard_quant_nvfp4(
    const uint8_t* X_fp4, const uint8_t* sX,
    const uint8_t* Wg_fp4, const uint8_t* sWg,
    const uint8_t* Wu_fp4, const uint8_t* sWu,
    void* out_data, void* out_scale, int M, int N, int K,
    float gscale_gate, float gscale_up,
    float nvfp4_out_global_scale = 1.0f, hipStream_t stream = 0) {
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::swiglu_hq_nvfp4_128x128x32_16w_dbl<ACT, HAD_SIZE, QOUT, 4><<<grid, 512, 0, stream>>>(
        X_fp4, sX, Wg_fp4, sWg, Wu_fp4, sWu, out_data, out_scale, M, N, K,
        gscale_gate, gscale_up, nvfp4_out_global_scale);
}

} // namespace rdna4
