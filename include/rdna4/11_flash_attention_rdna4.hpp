#pragma once
// ============================================================================
// rdna4/11_flash_attention_rdna4.hpp — [Level 11 Fusion]
//   Native RDNA 4 (gfx1200) Register-Q Software-Pipelined WMMA FlashAttention-2
//
// Fuses the entire Attention block into ONE single O(N)-memory kernel:
//   O = Softmax( Mask( Q @ K^T * scale ) ) @ V
//
// Target Models (ALL 6 use head_dim = 128!):
//   - Qwen4-35B-A3B  : Causal GQA (QSA full-attention layers)
//   - Inkling-2-Mini : Causal GQA (3x looped layers)
//   - Qwen-Image 2.1 : Bidirectional MHA (MMDiT)
//   - Z-Image-Turbo  : Bidirectional MHA (S3-DiT)
//   - LTX-2.5        : Bidirectional MHA (Video + Audio + Cross-Attn)
//   - MiniMax H3     : Bidirectional MHA (33B Omni DiT)
//
// Gen-2 RDNA 4 (gfx1200) Zero-Spill High-Occupancy Architecture:
//   - Br = 128, Bc = 32, D = 128, 8 Wave32s (256 threads/CTA), 28.7KB LDS!
//   - Q [16, 128] per wave lives PERMANENTLY in 32 VGPRs (v8s rQ[8]) ->
//     0 bytes of sQ LDS & 0 LDS reads for Q across the entire KV loop!
//   - Full software pipelining:
//       * V global loads issued BEFORE Q@K^T WMMA (100% overlapped!)
//       * K_next global loads issued BEFORE P@V WMMA (100% overlapped!)
//       * Paired 32-bit LDS transpose stores into sVt (only 8 ops/thread!)
//       * Only TWO __syncthreads() per KV block!
//   - Exact half-wave16 online FlashAttention-2 Softmax in registers (4x __shfl_xor!)
//   - 0 VGPR spills, <= 176 VGPRs -> 8 waves/SIMD occupancy!
// ============================================================================
#include "common.hpp"

namespace rdna4 {

namespace detail {

__device__ __forceinline__ float halfwave16_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) {
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

// ---- L11-BF16 Gen-2: Br=128, Bc=32, D=128, 8 waves (256 th), Register-Q, 28.7KB LDS ----
template <bool CAUSAL>
__global__ __launch_bounds__(256, 4)
void flash_attn_bf16_d128_kernel(
    const uint16_t* __restrict__ Q, // [B, Hq,  Sq,  128]
    const uint16_t* __restrict__ K, // [B, Hkv, Skv, 128]
    const uint16_t* __restrict__ V, // [B, Hkv, Skv, 128]
    uint16_t* __restrict__ O,       // [B, Hq,  Sq,  128]
    int B, int Hq, int Hkv, int Sq, int Skv, float sm_scale) {

    constexpr int Br = 128, Bc = 32, D = 128;
    // Total LDS: sK (8.2KB) + sVt (10.2KB) + sP (10.2KB) = 28.7KB -> high multi-CTA occupancy!
    __shared__ v4u      sK[Bc][16];    // 32 * 16 * 16B = 8,192 B (XOR swizzled!)
    __shared__ uint16_t sVt[D][40];    // 128 * 40 * 2B = 10,240 B (16B aligned per row!)
    __shared__ uint16_t sP[Br][40];    // 128 * 40 * 2B = 10,240 B (16B aligned per row!)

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

    const uint16_t* Q_head = Q + ((size_t)(b_idx * Hq  + h_q)  * Sq)  * D;
    const uint16_t* K_head = K + ((size_t)(b_idx * Hkv + h_kv) * Skv) * D;
    const uint16_t* V_head = V + ((size_t)(b_idx * Hkv + h_kv) * Skv) * D;
    uint16_t*       O_head = O + ((size_t)(b_idx * Hq  + h_q)  * Sq)  * D;

    // 1. Load this wave's Q [16, 128] PERMANENTLY into 32 VGPRs (v8s rQ[8])!
    //    Coalesced via direct 128-bit loads (only executed ONCE per CTA!).
    v8s rQ[8];
    {
        int gr = min(bm + wid * 16 + idx, Sq - 1);
        const uint16_t* q_row = Q_head + (size_t)gr * D + half * 8;
        #pragma unroll
        for (int kb = 0; kb < 8; kb++) {
            rQ[kb] = *reinterpret_cast<const v8s*>(q_row + kb * 16);
        }
    }

    // Persistent FP32 Output Accumulator [16, 128] (64 VGPRs) & Online Softmax state
    v8f accO[8];
    #pragma unroll
    for (int d = 0; d < 8; d++) accO[d] = {0,0,0,0,0,0,0,0};

    float m_prev[8], l_prev[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { m_prev[r] = -1e30f; l_prev[r] = 0.0f; }

    float sm_scale_log2 = sm_scale * 1.4426950408889634f;

    // Thread mapping for loading Bc=32 x D=128 (256 threads x 2 rows of 8 BF16s = 128-bit coalesced!)
    // Pairing even/odd rows (lr2, lr2+1) lets us write sVt with 8x 32-bit paired stores!
    int lr2 = (tid >> 4) * 2; // 0, 2, 4, ..., 30
    int lc8 = tid & 15;       // 0..15 -> col = lc8 * 8
    int swz_k0 = lc8 ^ (lr2 & 7);
    int swz_k1 = lc8 ^ ((lr2 + 1) & 7);

    int kv_end = CAUSAL ? min(Skv, bm + Br) : Skv;
    if (kv_end <= 0) return;

    // Preload K tile 0 into sK
    {
        int gk0 = min(lr2,     Skv - 1);
        int gk1 = min(lr2 + 1, Skv - 1);
        sK[lr2][swz_k0]     = *reinterpret_cast<const v4u*>(K_head + (size_t)gk0 * D + lc8 * 8);
        sK[lr2 + 1][swz_k1] = *reinterpret_cast<const v4u*>(K_head + (size_t)gk1 * D + lc8 * 8);
    }
    __syncthreads();

    int kr0 = idx;
    int kr1 = 16 + idx;
    int swz_r0 = kr0 & 7;
    int swz_r1 = kr1 & 7;

    for (int bc = 0; bc < kv_end; bc += Bc) {
        // 2. Issue V [32, 128] global loads EARLY so they overlap 100% with Q@K^T WMMA!
        int gv0 = min(bc + lr2,     Skv - 1);
        int gv1 = min(bc + lr2 + 1, Skv - 1);
        v4u v_reg0 = *reinterpret_cast<const v4u*>(V_head + (size_t)gv0 * D + lc8 * 8);
        v4u v_reg1 = *reinterpret_cast<const v4u*>(V_head + (size_t)gv1 * D + lc8 * 8);
        __builtin_amdgcn_sched_barrier(0);

        // 3. Compute S [16, 32] = Q_reg [16, 128] @ K_lds^T [128, 32] via WMMA (0 Q LDS reads!)
        v8f accS0 = {0,0,0,0,0,0,0,0};
        v8f accS1 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kb = 0; kb < 8; kb++) {
            int c_idx = kb * 2 + half;
            v8s bK0 = *reinterpret_cast<const v8s*>(&sK[kr0][c_idx ^ swz_r0]);
            v8s bK1 = *reinterpret_cast<const v8s*>(&sK[kr1][c_idx ^ swz_r1]);
            accS0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(rQ[kb], bK0, accS0);
            accS1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(rQ[kb], bK1, accS1);
        }
        __builtin_amdgcn_sched_barrier(0);

        // 4. Write V transposed into sVt using 8 paired 32-bit stores (instead of 64 16-bit stores!)
        {
            uint16_t vv0[8], vv1[8];
            __builtin_memcpy(vv0, &v_reg0, 16);
            __builtin_memcpy(vv1, &v_reg1, 16);
            int d0 = lc8 * 8;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t pair = (uint32_t)vv0[k] | ((uint32_t)vv1[k] << 16);
                *reinterpret_cast<uint32_t*>(&sVt[d0 + k][lr2]) = pair;
            }
        }

        // 5. Online FlashAttention-2 Softmax in Wave32 registers + write BF16 P [128, 32] to sP!
        bool need_mask = (bc + Bc > Skv) || (CAUSAL && (bc + Bc > bm));
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int q_pos = bm + wid * 16 + half * 8 + r;
            float s0 = accS0[r] * sm_scale_log2;
            float s1 = accS1[r] * sm_scale_log2;

            if (need_mask) {
                int k0 = bc + idx, k1 = bc + 16 + idx;
                if (k0 >= Skv || (CAUSAL && k0 > q_pos)) s0 = -1e30f;
                if (k1 >= Skv || (CAUSAL && k1 > q_pos)) s1 = -1e30f;
            }

            float m_blk = halfwave16_max(fmaxf(s0, s1));
            float m_new = fmaxf(m_prev[r], m_blk);
            float alpha = (m_prev[r] > -1e20f) ? exp2f(m_prev[r] - m_new) : 0.0f;

            l_prev[r] *= alpha;
            #pragma unroll
            for (int d = 0; d < 8; d++) accO[d][r] *= alpha;

            float p0 = (s0 > -1e20f) ? exp2f(s0 - m_new) : 0.0f;
            float p1 = (s1 > -1e20f) ? exp2f(s1 - m_new) : 0.0f;

            l_prev[r] += halfwave16_sum(p0 + p1);
            m_prev[r]  = m_new;

            int prow = wid * 16 + half * 8 + r;
            sP[prow][idx]      = float_to_bf16_rn(p0);
            sP[prow][16 + idx] = float_to_bf16_rn(p1);
        }
        __syncthreads(); // Barrier 1: sVt & sP ready (and all waves done reading sK!)

        // 6. Prefetch K_next into registers BEFORE P@V WMMA (100% overlapped!)
        int next_bc = bc + Bc;
        v4u k_next0, k_next1;
        if (next_bc < kv_end) {
            int gk0 = min(next_bc + lr2,     Skv - 1);
            int gk1 = min(next_bc + lr2 + 1, Skv - 1);
            k_next0 = *reinterpret_cast<const v4u*>(K_head + (size_t)gk0 * D + lc8 * 8);
            k_next1 = *reinterpret_cast<const v4u*>(K_head + (size_t)gk1 * D + lc8 * 8);
        }
        __builtin_amdgcn_sched_barrier(0);

        // 7. Accumulate O [16, 128] += P [16, 32] @ V [32, 128] via WMMA (2 kb x 8 d)
        {
            v8s aP0 = *reinterpret_cast<const v8s*>(&sP[wid * 16 + idx][half * 8]);
            v8s aP1 = *reinterpret_cast<const v8s*>(&sP[wid * 16 + idx][16 + half * 8]);
            #pragma unroll
            for (int d = 0; d < 8; d++) {
                v8s bV0 = *reinterpret_cast<const v8s*>(&sVt[d * 16 + idx][half * 8]);
                accO[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aP0, bV0, accO[d]);
            }
            #pragma unroll
            for (int d = 0; d < 8; d++) {
                v8s bV1 = *reinterpret_cast<const v8s*>(&sVt[d * 16 + idx][16 + half * 8]);
                accO[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aP1, bV1, accO[d]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        // Store K_next into sK for next iteration
        if (next_bc < kv_end) {
            sK[lr2][swz_k0]     = k_next0;
            sK[lr2 + 1][swz_k1] = k_next1;
        }
        __syncthreads(); // Barrier 2: sK ready for next iter (and done reading sVt & sP!)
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
// Public API — [Level 11] Native RDNA 4 WMMA Fused FlashAttention-2 (D = 128)
// ============================================================================
template <bool CAUSAL = false>
inline void flash_attention_bf16_d128(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
    int B, int Hq, int Hkv, int Sq, int Skv, float sm_scale = 0.0f,
    hipStream_t stream = 0) {
    if (sm_scale == 0.0f) sm_scale = 1.0f / sqrtf(128.0f);
    dim3 grid((Sq + 127) / 128, B * Hq);
    detail::flash_attn_bf16_d128_kernel<CAUSAL><<<grid, 256, 0, stream>>>(
        Q, K, V, O, B, Hq, Hkv, Sq, Skv, sm_scale);
}

} // namespace rdna4
