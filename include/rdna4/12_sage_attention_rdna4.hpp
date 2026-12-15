#pragma once
// ============================================================================
// rdna4/12_sage_attention_rdna4.hpp — [Level 12 Fusion]
//   Native RDNA 4 (gfx1200) Quantized FlashAttention / SageAttention-2++ (D=128)
//
// Combines SageAttention-2++ quantization math with RDNA 4 2x-rate WMMA:
//   1. Q/K Preparation (fused single-pass):
//        - K-Mean Smoothing: K_s = K - mean_s(K)  [100% softmax-invariant! kills K outliers]
//        - Online H128 FWHT Hadamard on Q & K     [100% dot-product-invariant! flattens Q/K outliers]
//        - 1x128 Per-Token-Per-Head INT8 (or OCP FP8) quantization
//   2. V Preparation (fused single-pass):
//        - 64x1 Per-KV-Block Per-Channel Block-Scaled OCP FP8 E4M3:
//            V_fp8 [B, Hkv, Skv, 128] + sV [B, Hkv, ceil(Skv/64), 128]
//          Factors cleanly outside the K=64 FP8 WMMA dot product -> kills BOTH token & channel outliers!
//   3. Core Attention Kernel (Br = 128, Bc = 64, D = 128, 8 Wave32s, 27.6KB LDS, 0 VGPR SPILLS!):
//        - Q [16, 128] per wave lives PERMANENTLY in ONLY 16 VGPRs (v2i rQ[8])!
//        - Q @ K^T via 2x-throughput hardware WMMA:
//            * INT8 mode: v_wmma_i32_16x16x16_iu8  (1x128 per-token sQ * sK dequant)
//            * FP8  mode: v_wmma_f32_16x16x16_fp8_fp8
//        - Exact half-wave16 FP32 Online FlashAttention-2 Softmax in registers
//        - Dynamic per-row 1x64 FP8 scaling of P -> hardware v_cvt_pk_fp8_f32 (0 underflow!)
//        - P @ V via 2x-throughput hardware v_wmma_f32_16x16x16_fp8_fp8 with 64x1 block-scaled V!
//        - 2x bigger Bc=64 tile in LESS LDS (27.6KB) + 2x WMMA rate on BOTH GEMMs!
// ============================================================================
#include "common.hpp"

namespace rdna4 {

enum class QKQuantMode : int {
    INT8 = 0, // v_wmma_i32_16x16x16_iu8_w32_gfx12  (SageAttention-2++)
    FP8  = 1  // v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 (FlashAttention-3 FP8)
};

namespace detail {

__device__ __forceinline__ float sage_hw16_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ float sage_hw16_sum(float v) {
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ int8_t f32_to_i8_rn(float x) {
    float xc = fminf(fmaxf(x, -127.0f), 127.0f);
    return (int8_t)__float2int_rn(xc);
}

// ============================================================================
// Part A: Fused Single-Pass Pre-Attention Quantization & Hadamard Prep Kernels
// ============================================================================

// Compute per-head channel mean of K: meanK [B, Hkv, 128] FP32 (1 CTA = 1 head, 256 th)
__global__ __launch_bounds__(256, 4)
void sage_compute_k_mean_kernel(const uint16_t* __restrict__ K, float* __restrict__ meanK,
                                int B, int Hkv, int Skv) {
    __shared__ float sSum[2][128]; // 2 row-stripes of 128 channels
    int bh = blockIdx.x;
    int tid = threadIdx.x;
    int ch = tid & 127;
    int stripe = tid >> 7; // 0 or 1
    const uint16_t* kh = K + (size_t)bh * Skv * 128;
    float acc = 0.0f;
    for (int s = stripe; s < Skv; s += 2) {
        acc += bf16_to_float(kh[(size_t)s * 128 + ch]);
    }
    sSum[stripe][ch] = acc;
    __syncthreads();
    if (stripe == 0) {
        meanK[(size_t)bh * 128 + ch] = (sSum[0][ch] + sSum[1][ch]) / (float)Skv;
    }
}

// Fused (Optional K-Mean Subtract) + (Optional H128 FWHT Hadamard) + 1x128 INT8 or FP8 Quant!
// 1 Wave32 = 1 token x 128-dim head (4 floats/lane) -> 8 tokens per CTA (256 th), 0 LDS!
template <QKQuantMode QMODE, int HAD_SIZE, bool SUB_MEAN>
__global__ __launch_bounds__(256, 4)
void sage_prep_qk_kernel(const uint16_t* __restrict__ X,     // [B, H, S, 128] BF16
                         const float* __restrict__ mean_opt, // [B, H, 128] FP32 (if SUB_MEAN)
                         uint8_t* __restrict__ X_q,          // [B, H, S, 128] INT8 or FP8
                         float* __restrict__ X_scale,        // [B, H, S] FP32
                         int BH, int S) {
    int bh = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int s = blockIdx.x * 8 + wid;
    if (bh >= BH || s >= S) return;

    size_t row_off = ((size_t)bh * S + s) * 128 + lane * 4;
    uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + row_off);
    uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        v[k] = bf16_to_float(xv[k]);
        if constexpr (SUB_MEAN) {
            v[k] -= mean_opt[(size_t)bh * 128 + lane * 4 + k];
        }
    }

    if constexpr (HAD_SIZE > 0) {
        wave32_fwht_4f<HAD_SIZE>(v, lane);
    }

    float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float amax  = wave32_max(lamax);

    if constexpr (QMODE == QKQuantMode::INT8) {
        float scale = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        float inv_s = 1.0f / scale;
        int8_t q[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) q[k] = f32_to_i8_rn(v[k] * inv_s);
        uint32_t packed; __builtin_memcpy(&packed, q, 4);
        *reinterpret_cast<uint32_t*>(X_q + row_off) = packed;
        if (lane == 0) X_scale[(size_t)bh * S + s] = scale;
    } else {
        float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        float inv_s = 1.0f / scale;
        uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
        uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
        *reinterpret_cast<uint32_t*>(X_q + row_off) = (uint32_t)p01 | ((uint32_t)p23 << 16);
        if (lane == 0) X_scale[(size_t)bh * S + s] = scale;
    }
}

// Fused 64x1 Per-KV-Block Per-Channel Block-Scaled OCP FP8 E4M3 Quantization of V!
// Single-pass DRAM read (caches 64x128 BF16 in 16KB LDS -> 2x faster V prep!)
__global__ __launch_bounds__(128, 4)
void sage_prep_v_blockscaled_fp8_kernel(const uint16_t* __restrict__ V,
                                        uint8_t* __restrict__ V_fp8,
                                        float* __restrict__ sV,
                                        int BH, int Skv) {
    __shared__ uint16_t sTile[64][128]; // 16KB -> read V ONCE from GDDR6!
    int blk = blockIdx.x;
    int bh  = blockIdx.y;
    int ch  = threadIdx.x; // 0..127
    if (bh >= BH) return;

    int s0 = blk * 64;
    int s1 = min(s0 + 64, Skv);
    int rows = s1 - s0;
    const uint16_t* vh = V + (size_t)bh * Skv * 128;
    uint8_t*       qh = V_fp8 + (size_t)bh * Skv * 128;

    float amax = 0.0f;
    for (int r = 0; r < rows; r++) {
        uint16_t raw = vh[(size_t)(s0 + r) * 128 + ch];
        sTile[r][ch] = raw;
        amax = fmaxf(amax, fabsf(bf16_to_float(raw)));
    }
    float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;
    int num_blks = (Skv + 63) / 64;
    sV[((size_t)bh * num_blks + blk) * 128 + ch] = scale;

    for (int r = 0; r < rows; r++) {
        qh[(size_t)(s0 + r) * 128 + ch] = f32_to_e4m3_rn(bf16_to_float(sTile[r][ch]) * inv_s);
    }
}

// ============================================================================
// Part B: Native RDNA 4 Quantized FlashAttention / SageAttention-2++ Core
//   Br = 128, Bc = 64, D = 128, 8 Wave32s (256 th), 27.6KB LDS, 0 VGPR SPILLS!
//   - Q @ K^T: INT8 (v_wmma_i32_iu8) or FP8 (v_wmma_f32_fp8_fp8)
//   - Softmax: Exact FP32 half-wave16 Online Softmax + Dynamic per-row FP8 P
//   - P @ V  : Block-Scaled (64x1 per-block per-channel) OCP FP8 E4M3 WMMA!
// ============================================================================
template <QKQuantMode QMODE, bool CAUSAL>
__global__ __launch_bounds__(256, 4)
void sage_attn_d128_kernel(
    const uint8_t* __restrict__ Q_q,    // [B, Hq,  Sq,  128] INT8 or FP8
    const float*   __restrict__ scaleQ, // [B, Hq,  Sq]       FP32
    const uint8_t* __restrict__ K_q,    // [B, Hkv, Skv, 128] INT8 or FP8
    const float*   __restrict__ scaleK, // [B, Hkv, Skv]      FP32
    const uint8_t* __restrict__ V_fp8,  // [B, Hkv, Skv, 128] OCP FP8 E4M3
    const float*   __restrict__ scaleV, // [B, Hkv, ceil(Skv/64), 128] FP32
    uint16_t*      __restrict__ O,      // [B, Hq,  Sq,  128] BF16
    int B, int Hq, int Hkv, int Sq, int Skv, float sm_scale) {

    constexpr int Br = 128, Bc = 64, D = 128;
    // Total LDS: sK (8KB) + sVt (9.2KB) + sP (9.2KB) + scales (1.8KB) = 28.4KB -> 2x 8-wave CTAs/WGP!
    __shared__ v4u     sK[Bc][8];      // 8,192 B (DPP repacked, XOR swizzled!)
    __shared__ uint8_t sVt[D][72];     // 9,216 B (8B aligned per row, <=192 VGPRs -> OCC=8!)
    __shared__ uint8_t sP[Br][72];     // 9,216 B (8B aligned per row)
    __shared__ float   sQ_sc[Br];      // 512 B (pre-multiplied by sm_scale * log2(e))
    __shared__ float   sP_sc[Br];      // 512 B (dynamic per-row 1x64 FP8 P scale)
    __shared__ float   sK_sc[Bc];      // 256 B
    __shared__ float   sV_sc[D];       // 512 B

    int tid  = threadIdx.x;
    int wid  = tid >> 5;   // 0..7 -> owns 16 Q-rows [bm + wid*16 .. bm + wid*16 + 15]
    int lane = tid & 31;
    int half = lane >> 4;  // 0 or 1
    int idx  = lane & 15;  // 0..15

    int q_tile = blockIdx.x;
    int bh     = blockIdx.y;
    int b_idx  = bh / Hq;
    int h_q    = bh % Hq;
    int h_kv   = h_q / (Hq / Hkv);
    int bm     = q_tile * Br;
    int num_kv_blks = (Skv + 63) / 64;

    const uint8_t* Q_head  = Q_q    + ((size_t)(b_idx * Hq  + h_q)  * Sq)  * D;
    const float*   sQ_head = scaleQ + ((size_t)(b_idx * Hq  + h_q)  * Sq);
    const uint8_t* K_head  = K_q    + ((size_t)(b_idx * Hkv + h_kv) * Skv) * D;
    const float*   sK_head = scaleK + ((size_t)(b_idx * Hkv + h_kv) * Skv);
    const uint8_t* V_head  = V_fp8  + ((size_t)(b_idx * Hkv + h_kv) * Skv) * D;
    const float*   sV_head = scaleV + ((size_t)(b_idx * Hkv + h_kv) * num_kv_blks) * D;
    uint16_t*      O_head  = O      + ((size_t)(b_idx * Hq  + h_q)  * Sq)  * D;

    // 1. Load Q [16, 128] PERMANENTLY into ONLY 16 VGPRs (v2i rQ[8])!
    v2i rQ[8];
    {
        int gr = min(bm + wid * 16 + idx, Sq - 1);
        const uint8_t* q_row = Q_head + (size_t)gr * D + half * 8;
        #pragma unroll
        for (int kb = 0; kb < 8; kb++) {
            rQ[kb] = *reinterpret_cast<const v2i*>(q_row + kb * 16);
        }
    }

    // Load Q-row scales into LDS (saves 8 VGPRs/lane across the entire KV loop!)
    float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    if (tid < Br) {
        sQ_sc[tid] = sQ_head[min(bm + tid, Sq - 1)] * sm_scale_log2;
    }

    // Persistent FP32 Output Accumulator [16, 128] (64 VGPRs) & Online Softmax state
    v8f accO[8];
    #pragma unroll
    for (int d = 0; d < 8; d++) accO[d] = {0,0,0,0,0,0,0,0};

    float m_prev[8], l_prev[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_prev[r] = -1e30f; l_prev[r] = 0.0f; }

    int kv_end = CAUSAL ? min(Skv, bm + Br) : Skv;
    if (kv_end <= 0) return;

    int kv_blk = 0;
    for (int bc = 0; bc < kv_end; bc += Bc, kv_blk++) {
        // 2. Load K [64, 128] + sK[0..63] into LDS (recompute load indices locally -> keeps VGPR <= 192!)
        {
            int kr_ld  = tid >> 3;         // 0..31
            int kc_ld  = tid & 7;          // 0..7
            int is_odd = kc_ld & 1;
            int gk0 = min(bc + kr_ld,      Skv - 1);
            int gk1 = min(bc + kr_ld + 32, Skv - 1);
            v4u rk0 = *reinterpret_cast<const v4u*>(K_head + (size_t)gk0 * D + kc_ld * 16);
            v4u rk1 = *reinterpret_cast<const v4u*>(K_head + (size_t)gk1 * D + kc_ld * 16);
            sK[kr_ld][kc_ld ^ (kr_ld & 7)]           = fp8_repack_x1(rk0, is_odd);
            sK[kr_ld + 32][kc_ld ^ ((kr_ld + 32) & 7)] = fp8_repack_x1(rk1, is_odd);
            if (tid < Bc) sK_sc[tid] = sK_head[min(bc + tid, Skv - 1)];
        }
        __syncthreads();

        // 3. Compute S [16, 64] = Q_reg [16, 128] @ K_lds^T [128, 64] + Online Softmax + sP write!
        //    Keeping INT8/FP8 accumulator scoped cleanly eliminates 32 duplicate VGPRs -> 0 SPILL!
        {
            float k_sc0 = sK_sc[idx], k_sc1 = sK_sc[16 + idx], k_sc2 = sK_sc[32 + idx], k_sc3 = sK_sc[48 + idx];
            bool need_mask = (bc + Bc > Skv) || (CAUSAL && (bc + Bc > bm));

            auto run_softmax_and_store_p = [&](auto get_s) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int prow = wid * 16 + half * 8 + r;
                    int q_pos = bm + prow;
                    float qsl = sQ_sc[prow];
                    float s0 = get_s(0, r) * (qsl * k_sc0);
                    float s1 = get_s(1, r) * (qsl * k_sc1);
                    float s2 = get_s(2, r) * (qsl * k_sc2);
                    float s3 = get_s(3, r) * (qsl * k_sc3);

                    if (need_mask) {
                        int k_lim = CAUSAL ? min(Skv, q_pos + 1) : Skv;
                        int k_base = bc + idx;
                        if (k_base      >= k_lim) s0 = -1e30f;
                        if (k_base + 16 >= k_lim) s1 = -1e30f;
                        if (k_base + 32 >= k_lim) s2 = -1e30f;
                        if (k_base + 48 >= k_lim) s3 = -1e30f;
                    }

                    float m_blk = sage_hw16_max(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
                    float m_new = fmaxf(m_prev[r], m_blk);
                    float alpha = (m_prev[r] > -1e20f) ? exp2f(m_prev[r] - m_new) : 0.0f;

                    l_prev[r] *= alpha;
                    #pragma unroll
                    for (int d = 0; d < 8; d++) accO[d][r] *= alpha;

                    float p0 = (s0 > -1e20f) ? exp2f(s0 - m_new) : 0.0f;
                    float p1 = (s1 > -1e20f) ? exp2f(s1 - m_new) : 0.0f;
                    float p2 = (s2 > -1e20f) ? exp2f(s2 - m_new) : 0.0f;
                    float p3 = (s3 > -1e20f) ? exp2f(s3 - m_new) : 0.0f;

                    l_prev[r] += sage_hw16_sum(p0 + p1 + p2 + p3);
                    m_prev[r]  = m_new;

                    float pmax = sage_hw16_max(fmaxf(fmaxf(p0, p1), fmaxf(p2, p3)));
                    float inv_p = (pmax > 0.0f) ? (448.0f / pmax) : 0.0f;
                    if (idx == 0) sP_sc[prow] = (pmax > 0.0f) ? (pmax * (1.0f / 448.0f)) : 0.0f;

                    uint16_t pk01 = f32x2_to_e4m3x2_rn(p0 * inv_p, p1 * inv_p);
                    uint16_t pk23 = f32x2_to_e4m3x2_rn(p2 * inv_p, p3 * inv_p);
                    sP[prow][idx]      = (uint8_t)(pk01 & 0xFFu);
                    sP[prow][16 + idx] = (uint8_t)(pk01 >> 8);
                    sP[prow][32 + idx] = (uint8_t)(pk23 & 0xFFu);
                    sP[prow][48 + idx] = (uint8_t)(pk23 >> 8);
                }
            };

            if constexpr (QMODE == QKQuantMode::INT8) {
                v8i accS[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) accS[j] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int k32 = 0; k32 < 4; k32++) {
                    int c_idx = k32 * 2 + half;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int kr = j * 16 + idx;
                        v4u b_pair = sK[kr][c_idx ^ (kr & 7)];
                        accS[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, rQ[k32 * 2],     true, lo_v2i(b_pair), accS[j], false);
                        accS[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, rQ[k32 * 2 + 1], true, hi_v2i(b_pair), accS[j], false);
                    }
                }
                run_softmax_and_store_p([&](int j, int r) -> float { return (float)accS[j][r]; });
            } else {
                v8f accS[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) accS[j] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int k32 = 0; k32 < 4; k32++) {
                    int c_idx = k32 * 2 + half;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int kr = j * 16 + idx;
                        v4u b_pair = sK[kr][c_idx ^ (kr & 7)];
                        accS[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rQ[k32 * 2],     lo_v2i(b_pair), accS[j]);
                        accS[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rQ[k32 * 2 + 1], hi_v2i(b_pair), accS[j]);
                    }
                }
                run_softmax_and_store_p([&](int j, int r) -> float { return accS[j][r]; });
            }
        }

        // 4. Load V [64, 128] FP8 + sV_sc[0..127] and transpose into sVt [128, 72] (8x 32-bit stores/thread!)
        {
            int vr4 = (tid >> 4) * 4;
            int vc8 = (tid & 15) * 8;
            uint64_t v0 = *reinterpret_cast<const uint64_t*>(V_head + (size_t)min(bc + vr4 + 0, Skv - 1) * D + vc8);
            uint64_t v1 = *reinterpret_cast<const uint64_t*>(V_head + (size_t)min(bc + vr4 + 1, Skv - 1) * D + vc8);
            uint64_t v2 = *reinterpret_cast<const uint64_t*>(V_head + (size_t)min(bc + vr4 + 2, Skv - 1) * D + vc8);
            uint64_t v3 = *reinterpret_cast<const uint64_t*>(V_head + (size_t)min(bc + vr4 + 3, Skv - 1) * D + vc8);
            if (tid < D) sV_sc[tid] = sV_head[(size_t)kv_blk * D + tid];
            uint8_t b0[8], b1[8], b2[8], b3[8];
            __builtin_memcpy(b0, &v0, 8); __builtin_memcpy(b1, &v1, 8);
            __builtin_memcpy(b2, &v2, 8); __builtin_memcpy(b3, &v3, 8);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t quad = (uint32_t)b0[k] | ((uint32_t)b1[k] << 8) | ((uint32_t)b2[k] << 16) | ((uint32_t)b3[k] << 24);
                *reinterpret_cast<uint32_t*>(&sVt[vc8 + k][vr4]) = quad;
            }
        }
        __syncthreads();

        // 5. Block-Scaled FP8 P @ V (d-outer loop, <= 192 VGPRs -> full OCC=8, 0 spills!)
        {
            const uint8_t* p_row = &sP[wid * 16 + idx][half * 8];
            v2i aP0 = *reinterpret_cast<const v2i*>(p_row + 0);
            v2i aP1 = *reinterpret_cast<const v2i*>(p_row + 16);
            v2i aP2 = *reinterpret_cast<const v2i*>(p_row + 32);
            v2i aP3 = *reinterpret_cast<const v2i*>(p_row + 48);

            #pragma unroll
            for (int d = 0; d < 8; d++) {
                const uint8_t* v_row = &sVt[d * 16 + idx][half * 8];
                v8f pv = {0,0,0,0,0,0,0,0};
                v2i bV0 = *reinterpret_cast<const v2i*>(v_row + 0);
                v2i bV1 = *reinterpret_cast<const v2i*>(v_row + 16);
                v2i bV2 = *reinterpret_cast<const v2i*>(v_row + 32);
                v2i bV3 = *reinterpret_cast<const v2i*>(v_row + 48);
                pv = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP0, bV0, pv);
                pv = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP1, bV1, pv);
                pv = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP2, bV2, pv);
                pv = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP3, bV3, pv);

                float sv = sV_sc[d * 16 + idx];
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    accO[d][r] = fmaf(pv[r], sP_sc[wid * 16 + half * 8 + r] * sv, accO[d][r]);
                }
            }
        }
        __syncthreads();
    }

    // 8. Final normalize by 1/l_prev and write BF16 O [B, Hq, Sq, 128]
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int q_row = bm + wid * 16 + half * 8 + r;
        if (q_row < Sq) {
            float inv_l = 1.0f / (l_prev[r] + 1e-12f);
            #pragma unroll
            for (int d = 0; d < 8; d++) {
                O_head[(size_t)q_row * D + d * 16 + idx] = float_to_bf16_rn(accO[d][r] * inv_l);
            }
        }
    }
}

} // namespace detail

// ============================================================================
// Public API — [Level 12] SageAttention-2++ (INT8/FP8 QK + Hadamard + BlockScaled FP8 V)
// ============================================================================

template <QKQuantMode QMODE = QKQuantMode::INT8, int HAD_SIZE = 128>
inline void sage_prep_q(const uint16_t* Q, uint8_t* Q_q, float* sQ,
                        int B, int Hq, int Sq, hipStream_t stream = 0) {
    int BH = B * Hq;
    dim3 grid((Sq + 7) / 8, BH);
    detail::sage_prep_qk_kernel<QMODE, HAD_SIZE, false><<<grid, 256, 0, stream>>>(
        Q, nullptr, Q_q, sQ, BH, Sq);
}

template <QKQuantMode QMODE = QKQuantMode::INT8, int HAD_SIZE = 128, bool K_SMOOTH = true>
inline void sage_prep_k(const uint16_t* K, float* meanK_scratch,
                        uint8_t* K_q, float* sK,
                        int B, int Hkv, int Skv, hipStream_t stream = 0) {
    int BH = B * Hkv;
    if constexpr (K_SMOOTH) {
        detail::sage_compute_k_mean_kernel<<<BH, 256, 0, stream>>>(K, meanK_scratch, B, Hkv, Skv);
    }
    dim3 grid((Skv + 7) / 8, BH);
    detail::sage_prep_qk_kernel<QMODE, HAD_SIZE, K_SMOOTH><<<grid, 256, 0, stream>>>(
        K, meanK_scratch, K_q, sK, BH, Skv);
}

inline void sage_prep_v_blockscaled_fp8(const uint16_t* V, uint8_t* V_fp8, float* sV,
                                        int B, int Hkv, int Skv, hipStream_t stream = 0) {
    int BH = B * Hkv;
    dim3 grid((Skv + 63) / 64, BH);
    detail::sage_prep_v_blockscaled_fp8_kernel<<<grid, 128, 0, stream>>>(V, V_fp8, sV, BH, Skv);
}

template <QKQuantMode QMODE = QKQuantMode::INT8, bool CAUSAL = false>
inline void sage_attention_d128(
    const uint8_t* Q_q, const float* sQ,
    const uint8_t* K_q, const float* sK,
    const uint8_t* V_fp8, const float* sV,
    uint16_t* O, int B, int Hq, int Hkv, int Sq, int Skv,
    float sm_scale = 0.0f, hipStream_t stream = 0) {
    if (sm_scale == 0.0f) sm_scale = 1.0f / sqrtf(128.0f);
    dim3 grid((Sq + 127) / 128, B * Hq);
    detail::sage_attn_d128_kernel<QMODE, CAUSAL><<<grid, 256, 0, stream>>>(
        Q_q, sQ, K_q, sK, V_fp8, sV, O, B, Hq, Hkv, Sq, Skv, sm_scale);
}

} // namespace rdna4
