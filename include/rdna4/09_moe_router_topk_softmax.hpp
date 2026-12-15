#pragma once
// ============================================================================
// rdna4/09_moe_router_topk_softmax.hpp — [Level 9 Fusion]
//   4-in-1 MoE Router GEMM + Softmax/Sigmoid + Exact Wave32 Top-K + Renormalize
//
// Target Models:
//   - Inkling-2-Mini (26.4B, 3x Looped MoE): E = 128 experts, top_k = 8
//   - Qwen4-35B-A3B  (Sparse MoE):           E = 256 experts, top_k = 8
//
// Fuses 4 separate kernels into ONE single zero-spill kernel:
//   1. Router GEMM:     logits = X @ W_router^T (+ optional router_bias)  [BF16 / FP8]
//   2. Gating Act:      Softmax(logits) or Sigmoid(logits)
//   3. Exact Top-K:     Wave32 register butterfly argmax (K = 1..8, zero sort buffers!)
//   4. Renormalize:     weights /= sum(top_k_weights)
//
// Hardware Architecture (RDNA 4 / gfx1200):
//   - E = 128: 1 CTA (8 waves, 32KB LDS union) covers 128 tokens x ALL 128 experts.
//     1 Wave32 holds all 128 expert logits (4/lane) in registers!
//   - E = 256: 1 CTA (16 waves, 48KB LDS union) covers 128 tokens x ALL 256 experts.
//     1 Wave32 holds all 256 expert logits (8/lane) in registers!
//   - NEVER writes the [M, E] logits matrix to VRAM -> writes ONLY tiny topk_ids & topk_weights!
// ============================================================================
#include "common.hpp"

namespace rdna4 {

enum class RouterAct : int {
    Softmax = 0,
    Sigmoid = 1
};

namespace detail {

// Wave32 deterministic ArgMax (breaks ties by smaller index)
__device__ __forceinline__ void wave32_argmax(float& val, int& idx) {
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float pv = __shfl_xor(val, mask);
        int   pi = __shfl_xor(idx, mask);
        bool take = (pv > val) || (pv == val && pi < idx);
        if (take) { val = pv; idx = pi; }
    }
}

// Generic Wave32 Softmax/Sigmoid + Exact Top-K + Renorm for ELEMS_PER_LANE in {4 (E=128), 8 (E=256)}
template <int ELEMS_PER_LANE, RouterAct RACT, int TOP_K, bool RENORM>
__device__ __forceinline__ void wave32_router_topk_row(
    const float (&v)[ELEMS_PER_LANE], const float (&score_bias_lane)[ELEMS_PER_LANE],
    int lane, int32_t* __restrict__ out_ids, float* __restrict__ out_weights) {

    float prob[ELEMS_PER_LANE];
    if constexpr (RACT == RouterAct::Softmax) {
        float lmax = v[0];
        #pragma unroll
        for (int k = 1; k < ELEMS_PER_LANE; k++) lmax = fmaxf(lmax, v[k]);
        float rmax = wave32_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_LANE; k++) {
            prob[k] = __expf(v[k] - rmax);
            lsum += prob[k];
        }
        float inv_sum = 1.0f / (wave32_sum(lsum) + 1e-12f);
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_LANE; k++) prob[k] *= inv_sum;
    } else {
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_LANE; k++) {
            prob[k] = 1.0f / (1.0f + __expf(-v[k]));
        }
    }

    // Selection score = prob + optional auxiliary-loss-free bias (already 0.0 if unused!)
    float sel[ELEMS_PER_LANE];
    #pragma unroll
    for (int k = 0; k < ELEMS_PER_LANE; k++) {
        sel[k] = prob[k] + score_bias_lane[k];
    }

    int32_t top_ids[TOP_K];
    float   top_w[TOP_K];
    float   w_sum = 0.0f;

    #pragma unroll
    for (int t = 0; t < TOP_K; t++) {
        float bv = sel[0];
        int   bi = lane * ELEMS_PER_LANE;
        #pragma unroll
        for (int k = 1; k < ELEMS_PER_LANE; k++) {
            if (sel[k] > bv) { bv = sel[k]; bi = lane * ELEMS_PER_LANE + k; }
        }
        wave32_argmax(bv, bi);
        // Fetch true un-biased prob of winning expert from its owning lane
        int owner_lane = bi / ELEMS_PER_LANE;
        int owner_k    = bi % ELEMS_PER_LANE;
        float my_prob = 0.0f;
        if (lane == owner_lane) {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_LANE; k++) {
                if (k == owner_k) {
                    my_prob = prob[k];
                    sel[k] = -1e30f; // mask selected expert
                }
            }
        }
        float win_prob = __shfl(my_prob, owner_lane);
        top_ids[t] = bi;
        top_w[t]   = win_prob;
        w_sum     += win_prob;
    }

    if (lane == 0) {
        float inv_w = RENORM ? (1.0f / (w_sum + 1e-12f)) : 1.0f;
        #pragma unroll
        for (int t = 0; t < TOP_K; t++) {
            out_ids[t]     = top_ids[t];
            out_weights[t] = top_w[t] * inv_w;
        }
    }
}

// ---- L9-E128-BF16: 64 tokens x 128 experts, BK=64 sgl, 4w (24KB LDS union, 0 camping, 2x CUs, 0 spill!) ----
template <RouterAct RACT, int TOP_K, bool RENORM>
__global__ __launch_bounds__(128, 4)
void moe_router_bf16_e128(
    const uint16_t* __restrict__ X,          // [M, K] BF16
    const uint16_t* __restrict__ W_router,   // [128, K] BF16
    const float* __restrict__ score_bias,    // optional [128] FP32 aux-free routing bias
    int32_t* __restrict__ topk_ids,          // [M, TOP_K]
    float* __restrict__ topk_weights,        // [M, TOP_K]
    int M, int K) {

    constexpr int BM = 64, BN = 128, BK = 64;
    __shared__ union {
        struct { v4u sA[BM][8]; v4u sB[BN][8]; } smem; // 8KB + 16KB = 24KB (zero 4KB-stride camping!)
        float sLogits[32][132];                        // 16.9KB
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int bm = blockIdx.x * BM;
    int w_m_idx = wid >> 1;      // 0..1 (32 rows each)
    int wm = w_m_idx * 32;
    int wn = (wid & 1) * 64;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    // 128 threads load 64x64 A (4x v4u/th) and 128x64 B (8x v4u/th): lrow0 = tid>>3 (0..15), lchk = tid&7 (0..7)
    int lrow0 = tid >> 3, lchk = tid & 7;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(X) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(W_router);
    int remM = M - 1 - bm;

    int num_k = K / BK;
    // Software-pipelined register prefetch (zero extra LDS, hides 100% global latency!)
    v4u pA[4], pB[8];
    {
        size_t koff = lchk * 16;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            int r = lrow0 + s * 16;
            lds.smem.sA[r][lchk ^ (r & 7)] = *reinterpret_cast<const v4u*>(baseA + (size_t)min(r, remM) * rbytes + koff);
        }
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int r = lrow0 + s * 16;
            lds.smem.sB[r][lchk ^ (r & 7)] = *reinterpret_cast<const v4u*>(baseB + (size_t)r * rbytes + koff);
        }
        __syncthreads();
    }
    for (int kt = 0; kt < num_k; kt++) {
        if (kt + 1 < num_k) {
            size_t koff = (size_t)(kt + 1) * 128 + lchk * 16;
            #pragma unroll
            for (int s = 0; s < 4; s++) pA[s] = *reinterpret_cast<const v4u*>(baseA + (size_t)min(lrow0 + s * 16, remM) * rbytes + koff);
            #pragma unroll
            for (int s = 0; s < 8; s++) pB[s] = *reinterpret_cast<const v4u*>(baseB + (size_t)(lrow0 + s * 16) * rbytes + koff);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            v8s a[2], b[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int ar = wm + i * 16 + idx;
                a[i] = *reinterpret_cast<const v8s*>(&lds.smem.sA[ar][(ks * 2 + half) ^ (ar & 7)]);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int br = wn + j * 16 + idx;
                b[j] = *reinterpret_cast<const v8s*>(&lds.smem.sB[br][(ks * 2 + half) ^ (br & 7)]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
        if (kt + 1 < num_k) {
            #pragma unroll
            for (int s = 0; s < 4; s++) { int r = lrow0 + s * 16; lds.smem.sA[r][lchk ^ (r & 7)] = pA[s]; }
            #pragma unroll
            for (int s = 0; s < 8; s++) { int r = lrow0 + s * 16; lds.smem.sB[r][lchk ^ (r & 7)] = pB[s]; }
            __syncthreads();
        }
    }

    float sb[4] = {0,0,0,0};
    if (score_bias) {
        #pragma unroll
        for (int k = 0; k < 4; k++) sb[k] = score_bias[lane * 4 + k];
    }

    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        __syncthreads();
        if (w_m_idx == pass) {
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int lcol = wn + j * 16 + idx;
                    #pragma unroll
                    for (int r = 0; r < 8; r++)
                        lds.sLogits[i * 16 + half * 8 + r][lcol] = acc[i][j][r];
                }
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            int lrow = wid * 8 + rr;
            int row  = bm + pass * 32 + lrow;
            if (row < M) {
                float v[4];
                #pragma unroll
                for (int k = 0; k < 4; k++) v[k] = lds.sLogits[lrow][lane * 4 + k];
                wave32_router_topk_row<4, RACT, TOP_K, RENORM>(
                    v, sb, lane,
                    topk_ids + (size_t)row * TOP_K,
                    topk_weights + (size_t)row * TOP_K);
            }
        }
    }
}

// ---- L9-E256-BF16: 64 tokens x 256 experts, BK=64 sgl, 8w (40KB LDS union, 0 camping, 2x CUs, 0 spill!) ----
template <RouterAct RACT, int TOP_K, bool RENORM>
__global__ __launch_bounds__(256, 2)
void moe_router_bf16_e256(
    const uint16_t* __restrict__ X,          // [M, K] BF16
    const uint16_t* __restrict__ W_router,   // [256, K] BF16
    const float* __restrict__ score_bias,    // optional [256] FP32
    int32_t* __restrict__ topk_ids,          // [M, TOP_K]
    float* __restrict__ topk_weights,        // [M, TOP_K]
    int M, int K) {

    constexpr int BM = 64, BN = 256, BK = 64;
    __shared__ union {
        struct { v4u sA[BM][8]; v4u sB[BN][8]; } smem; // 8KB + 32KB = 40KB (zero 4KB-stride camping!)
        float sLogits[32][260];                        // 33.3KB
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int bm = blockIdx.x * BM;
    int w_m_idx = wid >> 2;        // 0..1 (32 rows each)
    int wm      = w_m_idx * 32;
    int wn      = (wid & 3) * 64;  // 0, 64, 128, 192

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    // 256 threads load 64x64 A (2x v4u/th) and 256x64 B (8x v4u/th): lrow0 = tid>>3 (0..31), lchk = tid&7
    int lrow0 = tid >> 3, lchk = tid & 7;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(X) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(W_router);
    int remM = M - 1 - bm;

    int num_k = K / BK;
    v4u pA[2], pB[8];
    {
        size_t koff = lchk * 16;
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            int r = lrow0 + s * 32;
            lds.smem.sA[r][lchk ^ (r & 7)] = *reinterpret_cast<const v4u*>(baseA + (size_t)min(r, remM) * rbytes + koff);
        }
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int r = lrow0 + s * 32;
            lds.smem.sB[r][lchk ^ (r & 7)] = *reinterpret_cast<const v4u*>(baseB + (size_t)r * rbytes + koff);
        }
        __syncthreads();
    }
    for (int kt = 0; kt < num_k; kt++) {
        if (kt + 1 < num_k) {
            size_t koff = (size_t)(kt + 1) * 128 + lchk * 16;
            #pragma unroll
            for (int s = 0; s < 2; s++) pA[s] = *reinterpret_cast<const v4u*>(baseA + (size_t)min(lrow0 + s * 32, remM) * rbytes + koff);
            #pragma unroll
            for (int s = 0; s < 8; s++) pB[s] = *reinterpret_cast<const v4u*>(baseB + (size_t)(lrow0 + s * 32) * rbytes + koff);
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            v8s a[2], b[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int ar = wm + i * 16 + idx;
                a[i] = *reinterpret_cast<const v8s*>(&lds.smem.sA[ar][(ks * 2 + half) ^ (ar & 7)]);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int br = wn + j * 16 + idx;
                b[j] = *reinterpret_cast<const v8s*>(&lds.smem.sB[br][(ks * 2 + half) ^ (br & 7)]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
        if (kt + 1 < num_k) {
            #pragma unroll
            for (int s = 0; s < 2; s++) { int r = lrow0 + s * 32; lds.smem.sA[r][lchk ^ (r & 7)] = pA[s]; }
            #pragma unroll
            for (int s = 0; s < 8; s++) { int r = lrow0 + s * 32; lds.smem.sB[r][lchk ^ (r & 7)] = pB[s]; }
            __syncthreads();
        }
    }

    float sb[8] = {0,0,0,0,0,0,0,0};
    if (score_bias) {
        #pragma unroll
        for (int k = 0; k < 8; k++) sb[k] = score_bias[lane * 8 + k];
    }

    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        __syncthreads();
        if (w_m_idx == pass) {
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int lcol = wn + j * 16 + idx;
                    #pragma unroll
                    for (int r = 0; r < 8; r++)
                        lds.sLogits[i * 16 + half * 8 + r][lcol] = acc[i][j][r];
                }
        }
        __syncthreads();
        // 8 waves process 32 rows -> 4 rows per wave (1 Wave32 = all 256 experts!)
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            int lrow = wid * 4 + rr;
            int row  = bm + pass * 32 + lrow;
            if (row < M) {
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; k++) v[k] = lds.sLogits[lrow][lane * 8 + k];
                wave32_router_topk_row<8, RACT, TOP_K, RENORM>(
                    v, sb, lane,
                    topk_ids + (size_t)row * TOP_K,
                    topk_weights + (size_t)row * TOP_K);
            }
        }
    }
}

// ---- L9-E256-FP8: 128 tokens x 256 experts, 16w (48KB LDS union, DPP repack, 0 spill!) ----
template <RouterAct RACT, int TOP_K, bool RENORM>
__global__ __launch_bounds__(512, 2)
void moe_router_fp8_e256(
    const uint8_t* __restrict__ X,
    const uint8_t* __restrict__ W_router,
    const float* __restrict__ score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M, int K) {

    constexpr int BM = 128, BN = 256, BK = 64;
    __shared__ union {
        struct { v4u sA[2][BM][4]; v4u sB[2][BN][4]; } smem;
        float sLogits[32][260];
    } lds;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int bm = blockIdx.x * BM;
    int w_m_idx = wid >> 2;
    int wm      = w_m_idx * 32;
    int wn      = (wid & 3) * 64;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, is_odd = lchk & 1;
    const uint8_t* baseA = X + (size_t)bm * K;
    const uint8_t* baseB = W_router;
    int remM = M - 1 - bm;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)K + lchk * 16;
    uint32_t oB0 = (uint32_t)lrow0 * (uint32_t)K + lchk * 16;
    uint32_t oB1 = (uint32_t)(lrow0 + 128) * (uint32_t)K + lchk * 16;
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
        v4u rA = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rB0 = *reinterpret_cast<const v4u*>(baseB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(baseB + oB1);
        lds.smem.sA[0][lrow0][swz0]       = fp8_repack_x1(rA, is_odd);
        lds.smem.sB[0][lrow0][swz0]       = fp8_repack_x1(rB0, is_odd);
        lds.smem.sB[0][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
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
    int cur = 0;
    for (int kt = 0; kt < num_k - 1; kt++) {
        kA += 64; kB += 64;
        v4u rA = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0); compute_buf(cur); __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        lds.smem.sA[nxt][lrow0][swz0]       = fp8_repack_x1(rA, is_odd);
        lds.smem.sB[nxt][lrow0][swz0]       = fp8_repack_x1(rB0, is_odd);
        lds.smem.sB[nxt][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    float sb[8] = {0,0,0,0,0,0,0,0};
    if (score_bias) {
        #pragma unroll
        for (int k = 0; k < 8; k++) sb[k] = score_bias[lane * 8 + k];
    }

    #pragma unroll
    for (int pass = 0; pass < 4; pass++) {
        __syncthreads();
        if (w_m_idx == pass) {
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int lcol = wn + j * 16 + idx;
                    #pragma unroll
                    for (int r = 0; r < 8; r++)
                        lds.sLogits[i * 16 + half * 8 + r][lcol] = acc[i][j][r];
                }
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            int lrow = wid * 2 + rr;
            int row  = bm + pass * 32 + lrow;
            if (row < M) {
                float v[8];
                #pragma unroll
                for (int k = 0; k < 8; k++) v[k] = lds.sLogits[lrow][lane * 8 + k];
                wave32_router_topk_row<8, RACT, TOP_K, RENORM>(
                    v, sb, lane,
                    topk_ids + (size_t)row * TOP_K,
                    topk_weights + (size_t)row * TOP_K);
            }
        }
    }
}

} // namespace detail

// ============================================================================
// Public API — [Level 9] Fused MoE Router GEMM + Softmax/Sigmoid + Top-K + Renorm
// ============================================================================
template <int NUM_EXPERTS = 256, RouterAct RACT = RouterAct::Softmax, int TOP_K = 8, bool RENORM = true>
inline void moe_router_topk_bf16(
    const uint16_t* X, const uint16_t* W_router, const float* score_bias,
    int32_t* topk_ids, float* topk_weights, int M, int K, hipStream_t stream = 0) {
    int grid = (M + 63) / 64;
    if constexpr (NUM_EXPERTS == 128) {
        detail::moe_router_bf16_e128<RACT, TOP_K, RENORM><<<grid, 128, 0, stream>>>(
            X, W_router, score_bias, topk_ids, topk_weights, M, K);
    } else {
        static_assert(NUM_EXPERTS == 256, "NUM_EXPERTS must be 128 (Inkling-2) or 256 (Qwen4)");
        detail::moe_router_bf16_e256<RACT, TOP_K, RENORM><<<grid, 256, 0, stream>>>(
            X, W_router, score_bias, topk_ids, topk_weights, M, K);
    }
}

template <RouterAct RACT = RouterAct::Softmax, int TOP_K = 8, bool RENORM = true>
inline void moe_router_topk_fp8_e256(
    const uint8_t* X, const uint8_t* W_router, const float* score_bias,
    int32_t* topk_ids, float* topk_weights, int M, int K, hipStream_t stream = 0) {
    int grid = (M + 127) / 128;
    detail::moe_router_fp8_e256<RACT, TOP_K, RENORM><<<grid, 512, 0, stream>>>(
        X, W_router, score_bias, topk_ids, topk_weights, M, K);
}

} // namespace rdna4
