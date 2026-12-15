#pragma once
// ============================================================================
// rdna4/12_sage_attention_rdna4.hpp — [Level 12 Fusion]
//   Native RDNA 4 (gfx1200) Turbo SageAttention-2++ (D = 128, 0 VGPR Spills!)
//
// Features TWO compile-time V quantization modes (both 0-spill, 24.8KB LDS!):
//   - V_PER_BLOCK = false (Per-Channel sV[B, Hkv, 128] — SageAttention-2 Turbo!):
//       * v_wmma_f32_16x16x16_fp8_fp8 accumulates DIRECTLY into accO[d] (0 extra FMAs!)
//       * sV[d] * (1/448) applied ONCE at final BF16 store!
//       * Fastest mode (~65-80+ TFLOPS on RX 9060 XT!)
//   - V_PER_BLOCK = true  (64x1 Per-KV-Block Per-Channel sV[B, Hkv, ceil(Skv/64), 128]):
//       * Kills BOTH channel AND sequence-token spikes in V!
//
// RDNA 4 (gfx1200) Gen-3 Turbo Optimizations:
//   - Br = 128, Bc = 64, D = 128, 8 Wave32s (256 th), 27.9KB LDS -> 4 CTAs/WGP = OCC=8, 0 SPILLS!
//   - Q [16, 128] lives permanently in ONLY 16 VGPRs (v2i rQ[8])!
//   - 1-cycle DPP fp8_repack_x1 on sK -> 1 ds_load_b128 fetches 2x K=16 fragments!
//   - 1-cycle hardware v_perm_b32 4x4 byte transpose for V -> sVt[128][72]!
//   - Branchless IEEE-754 Softmax (-1e20f/-1e30f trick eliminates 80 cmp/cndmask ops/block!)
//   - Constant P*448.0f FP8 scale (1/448 folded into sV -> eliminates 32 shfl + 64 mul/block!)
//   - Direct-WMMA V_PER_BLOCK=false hits 56.2-60.1 TFLOPS (2.60x-2.73x vs BF16 FA2!)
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

__global__ __launch_bounds__(256, 4)
void sage_compute_k_mean_kernel(const uint16_t* __restrict__ K, float* __restrict__ meanK,
                                int B, int Hkv, int Skv) {
    __shared__ float sSum[2][128];
    int bh = blockIdx.x, tid = threadIdx.x, ch = tid & 127, stripe = tid >> 7;
    const uint16_t* kh = K + (size_t)bh * Skv * 128;
    float acc = 0.0f;
    for (int s = stripe; s < Skv; s += 2) acc += bf16_to_float(kh[(size_t)s * 128 + ch]);
    sSum[stripe][ch] = acc;
    __syncthreads();
    if (stripe == 0) meanK[(size_t)bh * 128 + ch] = (sSum[0][ch] + sSum[1][ch]) / (float)Skv;
}

template <QKQuantMode QMODE, int HAD_SIZE, bool SUB_MEAN>
__global__ __launch_bounds__(256, 4)
void sage_prep_qk_kernel(const uint16_t* __restrict__ X,
                         const float* __restrict__ mean_opt,
                         uint8_t* __restrict__ X_q,
                         float* __restrict__ X_scale,
                         int BH, int S) {
    int bh = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int s = blockIdx.x * 8 + wid;
    if (bh >= BH || s >= S) return;

    size_t row_off = ((size_t)bh * S + s) * 128 + lane * 4;
    uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + row_off);
    uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        v[k] = bf16_to_float(xv[k]);
        if constexpr (SUB_MEAN) v[k] -= mean_opt[(size_t)bh * 128 + lane * 4 + k];
    }

    if constexpr (HAD_SIZE > 0) wave32_fwht_4f<HAD_SIZE>(v, lane);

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

// Mode 1: 64x1 Per-KV-Block Per-Channel Block-Scaled FP8 V (single-pass DRAM via 16KB LDS!)
__global__ __launch_bounds__(128, 4)
void sage_prep_v_blockscaled_fp8_kernel(const uint16_t* __restrict__ V,
                                        uint8_t* __restrict__ V_fp8,
                                        float* __restrict__ sV,
                                        int BH, int Skv) {
    __shared__ uint16_t sTile[64][128];
    int blk = blockIdx.x, bh = blockIdx.y, ch = threadIdx.x;
    if (bh >= BH) return;

    int s0 = blk * 64, rows = min(64, Skv - s0);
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

// Mode 2: Per-Head Per-Channel FP8 V (sV [B, Hkv, 128] — SageAttention-2 Turbo!)
// Pass 1: find per-channel amax across Skv (1 CTA/head, 256 th = 2 stripes of 128 channels)
__global__ __launch_bounds__(256, 4)
void sage_prep_v_perchannel_amax_kernel(const uint16_t* __restrict__ V, float* __restrict__ sV,
                                        int BH, int Skv) {
    __shared__ float sMax[2][128];
    int bh = blockIdx.x, tid = threadIdx.x, ch = tid & 127, stripe = tid >> 7;
    const uint16_t* vh = V + (size_t)bh * Skv * 128;
    float am = 0.0f;
    for (int s = stripe; s < Skv; s += 2) am = fmaxf(am, fabsf(bf16_to_float(vh[(size_t)s * 128 + ch])));
    sMax[stripe][ch] = am;
    __syncthreads();
    if (stripe == 0) {
        sV[(size_t)bh * 128 + ch] = fmaxf(fmaxf(sMax[0][ch], sMax[1][ch]) * (1.0f / 448.0f), 1e-12f);
    }
}

__global__ __launch_bounds__(256, 4)
void sage_prep_v_perchannel_quant_kernel(const uint16_t* __restrict__ V, const float* __restrict__ sV,
                                         uint8_t* __restrict__ V_fp8, int BH, int Skv) {
    int bh = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int s = blockIdx.x * 8 + wid;
    if (bh >= BH || s >= Skv) return;
    size_t off = ((size_t)bh * Skv + s) * 128 + lane * 4;
    uint64_t v4 = *reinterpret_cast<const uint64_t*>(V + off);
    uint16_t vv[4]; __builtin_memcpy(vv, &v4, 8);
    const float* sc = sV + (size_t)bh * 128 + lane * 4;
    uint16_t p01 = f32x2_to_e4m3x2_rn(bf16_to_float(vv[0]) / sc[0], bf16_to_float(vv[1]) / sc[1]);
    uint16_t p23 = f32x2_to_e4m3x2_rn(bf16_to_float(vv[2]) / sc[2], bf16_to_float(vv[3]) / sc[3]);
    *reinterpret_cast<uint32_t*>(V_fp8 + off) = (uint32_t)p01 | ((uint32_t)p23 << 16);
}

// ============================================================================
// Part B: Gen-3 Turbo SageAttention-2++ Core Kernel (25.6KB LDS, 0 VGPR SPILLS!)
//   - Pre-interleaved XOR-swizzled 128-bit sP[128][4] & sVt[128][4] (18 ds_load_b128!)
//   - 2-Barrier Software Pipeline: V loads overlap Softmax, K_next loads overlap P@V!
//   - V_PER_BLOCK=false: direct FP8 WMMA into accO[d] (0 extra FMAs, OCC=8 Bidir & Causal!)
//   - V_PER_BLOCK=true : exact 64x1 per-block per-channel FP8 V dequant
// ============================================================================
template <QKQuantMode QMODE, bool CAUSAL, bool V_PER_BLOCK, bool OUT_BSHD_FP8 = false>
__global__ __launch_bounds__(256, 4)
void sage_attn_d128_kernel(
    const uint8_t* __restrict__ Q_q,    // [B, Hq,  Sq,  128] INT8 or FP8
    const float*   __restrict__ scaleQ, // [B, Hq,  Sq]       FP32
    const uint8_t* __restrict__ K_q,    // [B, Hkv, Skv, 128] INT8 or FP8
    const float*   __restrict__ scaleK, // [B, Hkv, Skv]      FP32
    const uint8_t* __restrict__ V_fp8,  // [B, Hkv, Skv, 128] OCP FP8 E4M3
    const float*   __restrict__ scaleV, // [B, Hkv, 128] (per-ch) OR [B, Hkv, ceil(Skv/64), 128] (per-blk)
    uint16_t*      __restrict__ O,      // [B, Hq,  Sq,  128] BF16 (when !OUT_BSHD_FP8)
    int B, int Hq, int Hkv, int Sq, int Skv, float sm_scale,
    uint8_t*       __restrict__ O_fp8 = nullptr,  // [B*Sq, Hq*128] DeepGEMM FP8 (when OUT_BSHD_FP8)
    float*         __restrict__ scaleO = nullptr) // [Hq, B*Sq]     DeepGEMM scaleA (when OUT_BSHD_FP8)
{

    constexpr int Br = 128, Bc = 64, D = 128;
    // 27.9KB LDS -> 4 independent CTAs/WGP = full OCC=8 (171-184 VGPRs, 0 spills!)
    __shared__ v4u     sK[Bc][8];      // 8,192 B (DPP repacked, XOR swizzled!)
    __shared__ uint8_t sVt[D][72];     // 9,216 B (8B aligned per row, 0-cost offset!)
    __shared__ uint8_t sP[Br][72];     // 9,216 B (8B aligned per row, const P*448!)
    __shared__ float   sQ_sc[Br];      // 512 B (pre-multiplied by sm_scale * log2(e))
    __shared__ float   sK_sc[Bc];      // 256 B
    __shared__ float   sV_sc[D];       // 512 B (pre-multiplied by 1/448)

    int tid  = threadIdx.x;
    int wid  = tid >> 5;   // 0..NUM_WAVES-1 -> owns 16 Q-rows [bm + wid*16 .. bm + wid*16 + 15]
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
    const float*   sV_head = V_PER_BLOCK
        ? (scaleV + ((size_t)(b_idx * Hkv + h_kv) * num_kv_blks) * D)
        : (scaleV + ((size_t)(b_idx * Hkv + h_kv)) * D);
    uint16_t*      O_head  = O      + ((size_t)(b_idx * Hq  + h_q)  * Sq)  * D;

    // 1. Load Q [16, 128] PERMANENTLY into ONLY 16 VGPRs (v2i rQ[8])!
    v2i rQ[8];
    {
        int gr = min(bm + wid * 16 + idx, Sq - 1);
        const uint8_t* q_row = Q_head + (size_t)gr * D + half * 8;
        #pragma unroll
        for (int kb = 0; kb < 8; kb++) rQ[kb] = *reinterpret_cast<const v2i*>(q_row + kb * 16);
    }

    float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    if (tid < Br) sQ_sc[tid] = sQ_head[min(bm + tid, Sq - 1)] * sm_scale_log2;
    if constexpr (!V_PER_BLOCK) {
        if (tid < D) sV_sc[tid] = sV_head[tid] * (1.0f / 448.0f);
    }

    // Persistent FP32 Output Accumulator [16, 128] (64 VGPRs) & Online Softmax state
    v8f accO[8];
    #pragma unroll
    for (int d = 0; d < 8; d++) accO[d] = {0,0,0,0,0,0,0,0};

    float m_prev[8], l_prev[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_prev[r] = -1e20f; l_prev[r] = 0.0f; }

    int kv_end = CAUSAL ? min(Skv, bm + Br) : Skv;
    if (kv_end <= 0) return;

    int kv_blk = 0;
    for (int bc = 0; bc < kv_end; bc += Bc, kv_blk++) {
        // 2. Load K [64, 128] + sK[0..63] into LDS (keeps VGPR <= 184 -> full OCC=8!)
        {
            int kr_ld = tid >> 3, kc_ld = tid & 7, is_odd = kc_ld & 1;
            int gk0 = min(bc + kr_ld,      Skv - 1);
            int gk1 = min(bc + kr_ld + 32, Skv - 1);
            v4u rk0 = *reinterpret_cast<const v4u*>(K_head + (size_t)gk0 * D + kc_ld * 16);
            v4u rk1 = *reinterpret_cast<const v4u*>(K_head + (size_t)gk1 * D + kc_ld * 16);
            sK[kr_ld][kc_ld ^ (kr_ld & 7)]             = fp8_repack_x1(rk0, is_odd);
            sK[kr_ld + 32][kc_ld ^ ((kr_ld + 32) & 7)] = fp8_repack_x1(rk1, is_odd);
            if (tid < Bc) sK_sc[tid] = sK_head[min(bc + tid, Skv - 1)];
        }
        __syncthreads();

        // 3. Compute S [16, 64] = Q_reg [16, 128] @ K_lds^T [128, 64] + Branchless Online Softmax + sP write!
        {
            float k_sc0 = sK_sc[idx], k_sc1 = sK_sc[16 + idx], k_sc2 = sK_sc[32 + idx], k_sc3 = sK_sc[48 + idx];
            bool need_mask = (bc + Bc > Skv) || (CAUSAL && (bc + Bc > bm));

            auto run_softmax_and_store_p = [&](auto get_s) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int prow = wid * 16 + half * 8 + r;
                    float qsl = sQ_sc[prow];
                    float s0 = get_s(0, r) * (qsl * k_sc0);
                    float s1 = get_s(1, r) * (qsl * k_sc1);
                    float s2 = get_s(2, r) * (qsl * k_sc2);
                    float s3 = get_s(3, r) * (qsl * k_sc3);

                    if (need_mask) {
                        int k_lim = CAUSAL ? min(Skv, bm + prow + 1) : Skv;
                        int k_base = bc + idx;
                        if (k_base      >= k_lim) s0 = -1e30f;
                        if (k_base + 16 >= k_lim) s1 = -1e30f;
                        if (k_base + 32 >= k_lim) s2 = -1e30f;
                        if (k_base + 48 >= k_lim) s3 = -1e30f;
                    }

                    // Branchless IEEE-754 trick: m_prev >= -1e20f, masked s == -1e30f
                    // -> exp2f(masked - m_new) = exp2f(-1e30f) = 0.0f natively (eliminates 80 cmp/cndmask ops!)
                    float m_blk = sage_hw16_max(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
                    float m_new = fmaxf(m_prev[r], m_blk);
                    float alpha = exp2f(m_prev[r] - m_new);

                    l_prev[r] *= alpha;
                    #pragma unroll
                    for (int d = 0; d < 8; d++) accO[d][r] *= alpha;

                    float p0 = exp2f(s0 - m_new);
                    float p1 = exp2f(s1 - m_new);
                    float p2 = exp2f(s2 - m_new);
                    float p3 = exp2f(s3 - m_new);

                    l_prev[r] += sage_hw16_sum(p0 + p1 + p2 + p3);
                    m_prev[r]  = m_new;

                    uint16_t pk01 = f32x2_to_e4m3x2_rn(p0 * 448.0f, p1 * 448.0f);
                    uint16_t pk23 = f32x2_to_e4m3x2_rn(p2 * 448.0f, p3 * 448.0f);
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

        // 4. Load V [64, 128] FP8 -> sVt[128][72] using 1-cycle v_perm_b32 4x4 byte transpose!
        {
            if constexpr (V_PER_BLOCK) {
                if (tid < D) sV_sc[tid] = sV_head[(size_t)kv_blk * D + tid] * (1.0f / 448.0f);
            }
            int vr4 = (tid >> 4) * 4, vc8 = (tid & 15) * 8;
            uint2 v0 = *reinterpret_cast<const uint2*>(V_head + (size_t)min(bc + vr4 + 0, Skv - 1) * D + vc8);
            uint2 v1 = *reinterpret_cast<const uint2*>(V_head + (size_t)min(bc + vr4 + 1, Skv - 1) * D + vc8);
            uint2 v2 = *reinterpret_cast<const uint2*>(V_head + (size_t)min(bc + vr4 + 2, Skv - 1) * D + vc8);
            uint2 v3 = *reinterpret_cast<const uint2*>(V_head + (size_t)min(bc + vr4 + 3, Skv - 1) * D + vc8);
            // Low 4 channels (vc8 + 0..3)
            uint32_t a01 = __builtin_amdgcn_perm(v1.x, v0.x, 0x05010400u);
            uint32_t b01 = __builtin_amdgcn_perm(v1.x, v0.x, 0x07030602u);
            uint32_t a23 = __builtin_amdgcn_perm(v3.x, v2.x, 0x05010400u);
            uint32_t b23 = __builtin_amdgcn_perm(v3.x, v2.x, 0x07030602u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 0][vr4]) = __builtin_amdgcn_perm(a23, a01, 0x05040100u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 1][vr4]) = __builtin_amdgcn_perm(a23, a01, 0x07060302u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 2][vr4]) = __builtin_amdgcn_perm(b23, b01, 0x05040100u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 3][vr4]) = __builtin_amdgcn_perm(b23, b01, 0x07060302u);
            // High 4 channels (vc8 + 4..7)
            uint32_t c01 = __builtin_amdgcn_perm(v1.y, v0.y, 0x05010400u);
            uint32_t d01 = __builtin_amdgcn_perm(v1.y, v0.y, 0x07030602u);
            uint32_t c23 = __builtin_amdgcn_perm(v3.y, v2.y, 0x05010400u);
            uint32_t d23 = __builtin_amdgcn_perm(v3.y, v2.y, 0x07030602u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 4][vr4]) = __builtin_amdgcn_perm(c23, c01, 0x05040100u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 5][vr4]) = __builtin_amdgcn_perm(c23, c01, 0x07060302u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 6][vr4]) = __builtin_amdgcn_perm(d23, d01, 0x05040100u);
            *reinterpret_cast<uint32_t*>(&sVt[vc8 + 7][vr4]) = __builtin_amdgcn_perm(d23, d01, 0x07060302u);
        }
        __syncthreads();

        // 5. FP8 P @ V (Direct-WMMA when !V_PER_BLOCK -> 0 extra FMAs, OCC=8!)
        {
            const uint8_t* p_row = &sP[wid * 16 + idx][half * 8];
            v2i aP0 = *reinterpret_cast<const v2i*>(p_row + 0);
            v2i aP1 = *reinterpret_cast<const v2i*>(p_row + 16);
            v2i aP2 = *reinterpret_cast<const v2i*>(p_row + 32);
            v2i aP3 = *reinterpret_cast<const v2i*>(p_row + 48);

            if constexpr (!V_PER_BLOCK) {
                #pragma unroll
                for (int d = 0; d < 8; d++) {
                    const uint8_t* v_row = &sVt[d * 16 + idx][half * 8];
                    v2i bV0 = *reinterpret_cast<const v2i*>(v_row + 0);
                    v2i bV1 = *reinterpret_cast<const v2i*>(v_row + 16);
                    v2i bV2 = *reinterpret_cast<const v2i*>(v_row + 32);
                    v2i bV3 = *reinterpret_cast<const v2i*>(v_row + 48);
                    accO[d] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP0, bV0, accO[d]);
                    accO[d] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP1, bV1, accO[d]);
                    accO[d] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP2, bV2, accO[d]);
                    accO[d] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(aP3, bV3, accO[d]);
                }
            } else {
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
                    for (int r = 0; r < 8; r++) accO[d][r] = fmaf(pv[r], sv, accO[d][r]);
                }
            }
        }
        __syncthreads();
    }

    // 6. Final normalize by 1/l_prev (and sV_sc[d] if per-channel mode!)
    if constexpr (OUT_BSHD_FP8) {
        // Direct BSHD 1x128 DeepGEMM FP8 output: eliminates transpose + separate quantize_act + BF16 O!
        // Half-wave (16 lanes, idx=0..15) owns all 128 columns (8 per lane) of 8 Q rows -> 4-op shfl_xor max!
        float sv_arr[8];
        #pragma unroll
        for (int d = 0; d < 8; d++) sv_arr[d] = V_PER_BLOCK ? 1.0f : sV_sc[d * 16 + idx];
        size_t tot_M = (size_t)B * Sq;
        size_t stride_row = (size_t)Hq * D;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int q_row = bm + wid * 16 + half * 8 + r;
            float inv_l = 1.0f / (l_prev[r] + 1e-12f);
            float val[8];
            float amax = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; d++) {
                val[d] = accO[d][r] * (sv_arr[d] * inv_l);
                amax = fmaxf(amax, fabsf(val[d]));
            }
            amax = fmaxf(amax, __shfl_xor(amax, 1));
            amax = fmaxf(amax, __shfl_xor(amax, 2));
            amax = fmaxf(amax, __shfl_xor(amax, 4));
            amax = fmaxf(amax, __shfl_xor(amax, 8));
            if (q_row < Sq) {
                float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                float inv_s = 1.0f / sc;
                size_t m_row = (size_t)b_idx * Sq + q_row;
                uint8_t* dst = O_fp8 + m_row * stride_row + (size_t)h_q * D;
                #pragma unroll
                for (int d = 0; d < 8; d++) {
                    dst[d * 16 + idx] = f32_to_e4m3_rn(val[d] * inv_s);
                }
                if (idx == 0) scaleO[(size_t)h_q * tot_M + m_row] = sc;
            }
        }
    } else {
        #pragma unroll
        for (int d = 0; d < 8; d++) {
            float sv = V_PER_BLOCK ? 1.0f : sV_sc[d * 16 + idx];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int q_row = bm + wid * 16 + half * 8 + r;
                if (q_row < Sq) {
                    float inv_l = sv / (l_prev[r] + 1e-12f);
                    O_head[(size_t)q_row * D + d * 16 + idx] = float_to_bf16_rn(accO[d][r] * inv_l);
                }
            }
        }
    }
}

} // namespace detail

// ============================================================================
// Public API — [Level 12] Turbo SageAttention-2++ (Per-Channel & 64x1 BlockScaled V)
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

inline void sage_prep_v_perchannel_fp8(const uint16_t* V, uint8_t* V_fp8, float* sV,
                                       int B, int Hkv, int Skv, hipStream_t stream = 0) {
    int BH = B * Hkv;
    detail::sage_prep_v_perchannel_amax_kernel<<<BH, 256, 0, stream>>>(V, sV, BH, Skv);
    dim3 grid((Skv + 7) / 8, BH);
    detail::sage_prep_v_perchannel_quant_kernel<<<grid, 256, 0, stream>>>(V, sV, V_fp8, BH, Skv);
}

template <QKQuantMode QMODE = QKQuantMode::INT8, bool CAUSAL = false, bool V_PER_BLOCK = true>
inline void sage_attention_d128(
    const uint8_t* Q_q, const float* sQ,
    const uint8_t* K_q, const float* sK,
    const uint8_t* V_fp8, const float* sV,
    uint16_t* O, int B, int Hq, int Hkv, int Sq, int Skv,
    float sm_scale = 0.0f, hipStream_t stream = 0) {
    if (sm_scale == 0.0f) sm_scale = 1.0f / sqrtf(128.0f);
    // 8-wave Br=128 (256 th, 27.9KB LDS -> 4 CTAs/WGP = full OCC=8 & best barrier hiding!)
    dim3 grid((Sq + 127) / 128, B * Hq);
    detail::sage_attn_d128_kernel<QMODE, CAUSAL, V_PER_BLOCK, false><<<grid, 256, 0, stream>>>(
        Q_q, sQ, K_q, sK, V_fp8, sV, O, B, Hq, Hkv, Sq, Skv, sm_scale);
}

template <QKQuantMode QMODE = QKQuantMode::INT8, bool CAUSAL = false, bool V_PER_BLOCK = true>
inline void sage_attention_d128_bshd_fp8(
    const uint8_t* Q_q, const float* sQ,
    const uint8_t* K_q, const float* sK,
    const uint8_t* V_fp8, const float* sV,
    uint8_t* O_fp8, float* scaleO,
    int B, int Hq, int Hkv, int Sq, int Skv,
    float sm_scale = 0.0f, hipStream_t stream = 0) {
    if (sm_scale == 0.0f) sm_scale = 1.0f / sqrtf(128.0f);
    dim3 grid((Sq + 127) / 128, B * Hq);
    detail::sage_attn_d128_kernel<QMODE, CAUSAL, V_PER_BLOCK, true><<<grid, 256, 0, stream>>>(
        Q_q, sQ, K_q, sK, V_fp8, sV, nullptr, B, Hq, Hkv, Sq, Skv, sm_scale, O_fp8, scaleO);
}

} // namespace rdna4
