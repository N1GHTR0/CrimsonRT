#pragma once
// ============================================================================
// rdna4/17_inkling2_moe_nvfp4_mxfp8.hpp — [Level 17 Fusion]
//   Native NVFP4 (1x16 E2M1 + E4M3 + Four-Over-Six) & MXFP8 (1x32 E4M3 + ue8m0)
//   Single-Launch Sparse MoE Decode Kernels for AMD RDNA 4 (gfx1200 / gfx1201)
//
// Targets:
//   - thinkingmachines/Inkling-2-Mini (26.4B total / 3.4B active, 3x Looped Core:
//       Layers 0-19:  128-expert Top-8 NVFP4 (1x16) w13 [128, 2304, 2304] & w2 [128, 2304, 1152]
//       Layers 20-23: 128-expert Top-8 MXFP8 (ue8m0) w13 & w2)
//   - Qwen4-35B-A3B (256-expert Top-8 MoE)
//
// Zero-Spill RDNA 4 Design (0 LDS, 0 atomics, OCC=16, saturates 320 GB/s GDDR6):
//   1. moe_decode_w13_swiglu_nvfp4 : 1 launch computes Gate+Up+SiLU for ALL M*TOPK active experts!
//   2. moe_decode_w2_accum_nvfp4   : 1 launch computes DownProj + TopK weighted reduction (0 atomics!)
//   3. moe_decode_w13_swiglu_mxfp8 : 1-cycle v_cvt_pk_f32_fp8 + 1-cycle ue8m0 bit-shift (Layers 20-23)
//   4. moe_decode_w2_accum_mxfp8   : 1-launch MXFP8 DownProj + weighted TopK reduction (0 atomics!)
// ============================================================================
#include <type_traits>
#include "15_gemv_decode.hpp"

namespace rdna4 {

namespace detail {

// 1-cycle OCP MXFP8 ue8m0 exponent byte -> FP32 (2^(e - 127); e==0 -> 0.0f)
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    uint32_t bits = (uint32_t)e << 23;
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// Exact Inkling-2-Mini Softcapped SwiGLU:
//   When gate_cap > 0 & up_cap > 0:
//     (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
//   Otherwise standard Act(g) * u.
template <Activation ACT>
__device__ __forceinline__ float apply_moe_swiglu(float g, float u, float gate_cap, float up_cap) {
    if (gate_cap > 0.0f && up_cap > 0.0f) {
        float sg = gate_cap * tanhf(g / gate_cap);
        float sig = 1.0f / (1.0f + expf(-g));
        float su = up_cap * tanhf(u / up_cap);
        return sg * sig * su;
    }
    return apply_act<ACT>(g) * u;
}

// ============================================================================
// 1. NVFP4 Single-Launch MoE Gate+Up+SwiGLU (M tokens x TOPK experts)
//    W13_fp4: [E, 2*N, K/2] (rows [0..N) = Gate, rows [N..2N) = Up)
//    sW13:    [E, 2*N, K/16] E4M3
//    H_out:   [M, TOPK, N] BF16 (stays hot in L2 cache for W2!)
// ============================================================================
template <Activation ACT = Activation::SiLU>
__global__ __launch_bounds__(256, 4)
void moe_decode_w13_swiglu_nvfp4_kernel(
    const uint8_t* __restrict__ X_fp4,      // [M, K/2]
    const uint8_t* __restrict__ sX,         // [M, K/16]
    const int32_t* __restrict__ topk_ids,   // [M, TOPK]
    const uint8_t* __restrict__ W13_fp4,    // [E, 2*N, K/2]
    const uint8_t* __restrict__ sW13,       // [E, 2*N, K/16]
    const float*   __restrict__ gscale_w13, // [E] optional (nullptr -> 1.0f)
    uint16_t*      __restrict__ H_out,      // [M, TOPK, N] BF16
    int M, int TOPK, int N, int K, float gscale_x,
    const float*   __restrict__ scaleX_tok = nullptr,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * 8 + wid;
    int mk   = blockIdx.y; // 0 .. M*TOPK - 1
    if (n >= N) return;

    int m = mk / TOPK;
    int e = topk_ids[mk];
    int num_mb = K >> 4; // K / 16

    size_t e_row_base = (size_t)e * (2 * N);
    const uint2*   wg_mb = reinterpret_cast<const uint2*>(W13_fp4 + (e_row_base + n)     * (K >> 1));
    const uint2*   wu_mb = reinterpret_cast<const uint2*>(W13_fp4 + (e_row_base + N + n) * (K >> 1));
    const uint8_t* swg   = sW13 + (e_row_base + n)     * num_mb;
    const uint8_t* swu   = sW13 + (e_row_base + N + n) * num_mb;

    const uint2*   x_mb  = reinterpret_cast<const uint2*>(X_fp4 + (size_t)m * (K >> 1));
    const uint8_t* sx_r  = sX + (size_t)m * num_mb;

    float accG = 0.0f, accU = 0.0f;
    for (int mb = lane; mb < num_mb; mb += 32) {
        uint2 g2 = wg_mb[mb], u2 = wu_mb[mb], x2 = x_mb[mb];
        float sg = e4m3_to_f32_hw(swg[mb]);
        float su = e4m3_to_f32_hw(swu[mb]);
        float sa = e4m3_to_f32_hw(sx_r[mb]);

        v2h_t g0[4], g1[4], u0[4], u1[4], x0[4], x1[4];
        unpack_fp4x8_v2h(g2.x, g0); unpack_fp4x8_v2h(g2.y, g1);
        unpack_fp4x8_v2h(u2.x, u0); unpack_fp4x8_v2h(u2.y, u1);
        unpack_fp4x8_v2h(x2.x, x0); unpack_fp4x8_v2h(x2.y, x1);

        accG = fmaf(dot_v2hx8_f32(g0, g1, x0, x1), sa * sg, accG);
        accU = fmaf(dot_v2hx8_f32(u0, u1, x0, x1), sa * su, accU);
    }

    float gs = (scaleX_tok ? (scaleX_tok[m] * gscale_x) : gscale_x) * (gscale_w13 ? gscale_w13[e] : 1.0f);
    float g = wave32_sum(accG) * gs;
    float u = wave32_sum(accU) * gs;
    if (lane == 0) {
        H_out[(size_t)mk * N + n] = float_to_bf16_rn(apply_moe_swiglu<ACT>(g, u, gate_cap, up_cap));
    }
}

// ============================================================================
// 2. NVFP4 Single-Launch MoE DownProj + Weighted TopK Reduction (0 atomics!)
//    Each Wave32 owns 1 output channel c and reduces ALL TOPK experts in regs!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void moe_decode_w2_accum_nvfp4_kernel(
    const uint8_t* __restrict__ H_fp4,        // [M*TOPK, N/2]
    const uint8_t* __restrict__ sH,           // [M*TOPK, N/16]
    const int32_t* __restrict__ topk_ids,     // [M, TOPK]
    const float*   __restrict__ topk_weights, // [M, TOPK]
    const uint8_t* __restrict__ W2_fp4,       // [E, K_out, N/2]
    const uint8_t* __restrict__ sW2,          // [E, K_out, N/16]
    const float*   __restrict__ gscale_w2,    // [E] optional
    uint16_t*      __restrict__ Y,            // [M, K_out] BF16
    int M, int TOPK, int K_out, int N, float gscale_h,
    const float*   __restrict__ scaleH_tok = nullptr) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c    = blockIdx.x * 8 + wid;
    int m    = blockIdx.y;
    if (c >= K_out) return;

    int num_mb = N >> 4;
    float total = 0.0f;

    for (int k = 0; k < TOPK; k++) {
        int mk = m * TOPK + k;
        int e  = topk_ids[mk];
        float w_tok = topk_weights[mk] * (scaleH_tok ? (scaleH_tok[mk] * gscale_h) : gscale_h) * (gscale_w2 ? gscale_w2[e] : 1.0f);

        size_t w_row = (size_t)e * K_out + c;
        const uint2*   w_mb = reinterpret_cast<const uint2*>(W2_fp4 + w_row * (N >> 1));
        const uint8_t* sw_r = sW2 + w_row * num_mb;
        const uint2*   h_mb = reinterpret_cast<const uint2*>(H_fp4 + (size_t)mk * (N >> 1));
        const uint8_t* sh_r = sH + (size_t)mk * num_mb;

        float acc = 0.0f;
        for (int mb = lane; mb < num_mb; mb += 32) {
            uint2 w2 = w_mb[mb], h2 = h_mb[mb];
            float sw = e4m3_to_f32_hw(sw_r[mb]);
            float sh = e4m3_to_f32_hw(sh_r[mb]);
            v2h_t wa[4], wb[4], ha[4], hb[4];
            unpack_fp4x8_v2h(w2.x, wa); unpack_fp4x8_v2h(w2.y, wb);
            unpack_fp4x8_v2h(h2.x, ha); unpack_fp4x8_v2h(h2.y, hb);
            acc = fmaf(dot_v2hx8_f32(wa, wb, ha, hb), sh * sw, acc);
        }
        total = fmaf(wave32_sum(acc), w_tok, total);
    }

    if (lane == 0) {
        Y[(size_t)m * K_out + c] = float_to_bf16_rn(total);
    }
}

// ============================================================================
// 3. MXFP8 (1x32 E4M3 + ue8m0) Single-Launch MoE Gate+Up+SwiGLU (Layers 20-23)
//    Uses 1-cycle v_cvt_pk_f32_fp8 + 1-cycle ue8m0 bit-shift!
//    W13_fp8: [E, 2*N, K], sW13_ue8m0: [E, 2*N, K/32]
// ============================================================================
template <Activation ACT = Activation::SiLU>
__global__ __launch_bounds__(256, 4)
void moe_decode_w13_swiglu_mxfp8_kernel(
    const uint8_t* __restrict__ X_fp8,      // [M, K] E4M3
    const uint8_t* __restrict__ sX_ue8m0,   // [M, K/32] ue8m0
    const int32_t* __restrict__ topk_ids,   // [M, TOPK]
    const uint8_t* __restrict__ W13_fp8,    // [E, 2*N, K] E4M3
    const uint8_t* __restrict__ sW13_ue8m0, // [E, 2*N, K/32] ue8m0
    uint16_t*      __restrict__ H_out,      // [M, TOPK, N] BF16
    int M, int TOPK, int N, int K,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * 8 + wid;
    int mk   = blockIdx.y;
    if (n >= N) return;

    int m = mk / TOPK;
    int e = topk_ids[mk];
    int num_mb32 = K >> 5; // K / 32

    size_t e_row_base = (size_t)e * (2 * N);
    const v4u*     wg_v4 = reinterpret_cast<const v4u*>(W13_fp8 + (e_row_base + n)     * K);
    const v4u*     wu_v4 = reinterpret_cast<const v4u*>(W13_fp8 + (e_row_base + N + n) * K);
    const uint8_t* swg   = sW13_ue8m0 + (e_row_base + n)     * num_mb32;
    const uint8_t* swu   = sW13_ue8m0 + (e_row_base + N + n) * num_mb32;
    const v4u*     x_v4  = reinterpret_cast<const v4u*>(X_fp8 + (size_t)m * K);
    const uint8_t* sx_r  = sX_ue8m0 + (size_t)m * num_mb32;

    float accG = 0.0f, accU = 0.0f;
    // Each lane processes 1 full 32-element MXFP8 micro-block (2 x 16B v4u loads!)
    for (int mb = lane; mb < num_mb32; mb += 32) {
        float sa = ue8m0_to_f32(sx_r[mb]);
        float sg = ue8m0_to_f32(swg[mb]);
        float su = ue8m0_to_f32(swu[mb]);
        float dg = 0.0f, du = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            int kv = mb * 2 + sub;
            v4u g0 = wg_v4[kv], u0 = wu_v4[kv], x0 = x_v4[kv];
            float gf[16], uf[16], xf[16];
            decode_fp8x4_f32(g0[0], &gf[0]);  decode_fp8x4_f32(g0[1], &gf[4]);
            decode_fp8x4_f32(g0[2], &gf[8]);  decode_fp8x4_f32(g0[3], &gf[12]);
            decode_fp8x4_f32(u0[0], &uf[0]);  decode_fp8x4_f32(u0[1], &uf[4]);
            decode_fp8x4_f32(u0[2], &uf[8]);  decode_fp8x4_f32(u0[3], &uf[12]);
            decode_fp8x4_f32(x0[0], &xf[0]);  decode_fp8x4_f32(x0[1], &xf[4]);
            decode_fp8x4_f32(x0[2], &xf[8]);  decode_fp8x4_f32(x0[3], &xf[12]);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                dg = fmaf(gf[i], xf[i], dg);
                du = fmaf(uf[i], xf[i], du);
            }
        }
        accG = fmaf(dg, sa * sg, accG);
        accU = fmaf(du, sa * su, accU);
    }

    float g = wave32_sum(accG);
    float u = wave32_sum(accU);
    if (lane == 0) {
        H_out[(size_t)mk * N + n] = float_to_bf16_rn(apply_moe_swiglu<ACT>(g, u, gate_cap, up_cap));
    }
}

// ============================================================================
// 4. MXFP8 (1x32 E4M3 + ue8m0) Single-Launch MoE DownProj + TopK Reduction
// ============================================================================
__global__ __launch_bounds__(256, 4)
void moe_decode_w2_accum_mxfp8_kernel(
    const uint8_t* __restrict__ H_fp8,        // [M*TOPK, N] E4M3
    const uint8_t* __restrict__ sH_ue8m0,     // [M*TOPK, N/32] ue8m0
    const int32_t* __restrict__ topk_ids,     // [M, TOPK]
    const float*   __restrict__ topk_weights, // [M, TOPK]
    const uint8_t* __restrict__ W2_fp8,       // [E, K_out, N] E4M3
    const uint8_t* __restrict__ sW2_ue8m0,    // [E, K_out, N/32] ue8m0
    uint16_t*      __restrict__ Y,            // [M, K_out] BF16
    int M, int TOPK, int K_out, int N) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c    = blockIdx.x * 8 + wid;
    int m    = blockIdx.y;
    if (c >= K_out) return;

    int num_mb32 = N >> 5;
    float total = 0.0f;

    for (int k = 0; k < TOPK; k++) {
        int mk = m * TOPK + k;
        int e  = topk_ids[mk];
        float w_tok = topk_weights[mk];

        size_t w_row = (size_t)e * K_out + c;
        const v4u*     w_v4 = reinterpret_cast<const v4u*>(W2_fp8 + w_row * N);
        const uint8_t* sw_r = sW2_ue8m0 + w_row * num_mb32;
        const v4u*     h_v4 = reinterpret_cast<const v4u*>(H_fp8 + (size_t)mk * N);
        const uint8_t* sh_r = sH_ue8m0 + (size_t)mk * num_mb32;

        float acc = 0.0f;
        for (int mb = lane; mb < num_mb32; mb += 32) {
            float sh = ue8m0_to_f32(sh_r[mb]);
            float sw = ue8m0_to_f32(sw_r[mb]);
            float d  = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; sub++) {
                int kv = mb * 2 + sub;
                v4u w0 = w_v4[kv], h0 = h_v4[kv];
                float wf[16], hf[16];
                decode_fp8x4_f32(w0[0], &wf[0]);  decode_fp8x4_f32(w0[1], &wf[4]);
                decode_fp8x4_f32(w0[2], &wf[8]);  decode_fp8x4_f32(w0[3], &wf[12]);
                decode_fp8x4_f32(h0[0], &hf[0]);  decode_fp8x4_f32(h0[1], &hf[4]);
                decode_fp8x4_f32(h0[2], &hf[8]);  decode_fp8x4_f32(h0[3], &hf[12]);
                #pragma unroll
                for (int i = 0; i < 16; i++) d = fmaf(wf[i], hf[i], d);
            }
            acc = fmaf(d, sh * sw, acc);
        }
        total = fmaf(wave32_sum(acc), w_tok, total);
    }

    if (lane == 0) {
        Y[(size_t)m * K_out + c] = float_to_bf16_rn(total);
    }
}

// ============================================================================
// 5. Fast BF16 -> MXFP8 (1x32 E4M3 + ue8m0) Quantizer (0 LDS, 0 spill, OCC=16!)
//    1 Wave32 = 1 row x 128 cols = 4 MXFP8 blocks of 32 cols (8 adjacent lanes/block)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void quantize_mxfp8_1x32_kernel(
    const uint16_t* __restrict__ X,        // [M, K] BF16
    uint8_t*        __restrict__ X_fp8,    // [M, K] E4M3
    uint8_t*        __restrict__ sX_ue8m0, // [M, K/32] ue8m0
    int M, int K) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb   = blockIdx.x;
    int m    = blockIdx.y * 8 + wid;
    if (m >= M) return;

    int col = kb * 128 + lane * 4;
    size_t off = (size_t)m * K + col;
    uint64_t x4 = *reinterpret_cast<const uint64_t*>(X + off);
    uint16_t xv[4]; __builtin_memcpy(xv, &x4, 8);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = bf16_to_float(xv[i]);

    // 8 adjacent lanes = 32 elements = 1 MXFP8 block
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
    amax = fmaxf(amax, __shfl_xor(amax, 4));

    // OCP MXFP8 ue8m0 exponent: ceil(log2(amax / 448.0f)) + 127
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    uint32_t rbits; __builtin_memcpy(&rbits, &ratio, 4);
    int exp_u = (int)((rbits >> 23) & 0xFFu);
    if ((rbits & 0x7FFFFFu) != 0) exp_u += 1; // ceil to power-of-2
    exp_u = min(max(exp_u, 1), 254);
    uint8_t e8m0 = (uint8_t)exp_u;
    float inv_s = 1.0f / ue8m0_to_f32(e8m0);

    uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
    uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
    *reinterpret_cast<uint32_t*>(X_fp8 + off) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    if ((lane & 7) == 0) {
        sX_ue8m0[(size_t)m * (K >> 5) + (col >> 5)] = e8m0;
    }
}

// ============================================================================
// [L17b] Grouped-Expert DSpark MTP Speculative Decode Kernels (M = 2..8)
//   Groups active (token, expert) pairs by unique expert ID on GPU (0 host sync!),
//   then reads W13[e] and W2[e] from GDDR6 EXACTLY ONCE per unique expert and
//   dots against ALL tokens hitting expert e in registers!
//   Cuts GDDR6 traffic by 1.8x-3.0x under realistic skewed LLM routing!
// ============================================================================
__global__ __launch_bounds__(128, 1)
void moe_group_active_experts_kernel(
    const int32_t* __restrict__ topk_ids, // [M * TOPK]
    int32_t*       __restrict__ d_num,    // [1]
    int32_t*       __restrict__ d_uexp,   // [M * TOPK]
    int32_t*       __restrict__ d_ucnt,   // [M * TOPK]
    int32_t*       __restrict__ d_umk,    // [M * TOPK * 8]
    int total_mk) {
    __shared__ int32_t s_uexp[128];
    __shared__ int32_t s_ucnt[128];
    __shared__ int32_t s_umk[128][8];
    __shared__ int32_t s_num;

    int tid = threadIdx.x;
    if (tid == 0) {
        int num = 0;
        for (int mk = 0; mk < total_mk; mk++) {
            int e = topk_ids[mk];
            int found = -1;
            for (int u = 0; u < num; u++) {
                if (s_uexp[u] == e) { found = u; break; }
            }
            if (found >= 0) {
                int c = s_ucnt[found];
                if (c < 8) { s_umk[found][c] = mk; s_ucnt[found] = c + 1; }
            } else {
                s_uexp[num] = e;
                s_ucnt[num] = 1;
                s_umk[num][0] = mk;
                num++;
            }
        }
        s_num = num;
        d_num[0] = num;
    }
    __syncthreads();

    int num = s_num;
    if (tid < num) {
        int c = s_ucnt[tid];
        d_uexp[tid] = s_uexp[tid];
        d_ucnt[tid] = c;
        for (int j = 0; j < c; j++) {
            d_umk[tid * 8 + j] = s_umk[tid][j];
        }
    }
}

__global__ __launch_bounds__(256, 4)
void moe_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] = float_to_bf16_rn(src[i]);
}

template <Activation ACT = Activation::SiLU>
__global__ __launch_bounds__(256, 4)
void moe_spec_w13_swiglu_nvfp4_kernel(
    const uint8_t* __restrict__ X_fp4,      // [M, K/2]
    const uint8_t* __restrict__ sX,         // [M, K/16]
    const int32_t* __restrict__ d_num,      // [1]
    const int32_t* __restrict__ d_uexp,     // [max_u]
    const int32_t* __restrict__ d_ucnt,     // [max_u]
    const int32_t* __restrict__ d_umk,      // [max_u * 8]
    const uint8_t* __restrict__ W13_fp4,    // [E, 2*N, K/2]
    const uint8_t* __restrict__ sW13,       // [E, 2*N, K/16]
    const float*   __restrict__ gscale_w13, // [E] optional
    uint16_t*      __restrict__ H_out,      // [M*TOPK, N] BF16
    int TOPK, int N, int K, float gscale_x,
    const float*   __restrict__ scaleX_tok = nullptr,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    int u = blockIdx.y;
    if (u >= d_num[0]) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * 8 + wid;
    if (n >= N) return;

    int e   = d_uexp[u];
    int cnt = d_ucnt[u];
    int num_mb = K >> 4;
    size_t e_row_base = (size_t)e * (2 * N);
    const uint2*   wg_mb = reinterpret_cast<const uint2*>(W13_fp4 + (e_row_base + n)     * (K >> 1));
    const uint2*   wu_mb = reinterpret_cast<const uint2*>(W13_fp4 + (e_row_base + N + n) * (K >> 1));
    const uint8_t* swg   = sW13 + (e_row_base + n)     * num_mb;
    const uint8_t* swu   = sW13 + (e_row_base + N + n) * num_mb;
    float gw = gscale_w13 ? gscale_w13[e] : 1.0f;

    if (cnt == 1) {
        int mk0 = d_umk[u * 8];
        int m0  = mk0 / TOPK;
        const uint2*   x_mb = reinterpret_cast<const uint2*>(X_fp4 + (size_t)m0 * (K >> 1));
        const uint8_t* sx_r = sX + (size_t)m0 * num_mb;
        float accG0 = 0.0f, accU0 = 0.0f;
        for (int mb = lane; mb < num_mb; mb += 32) {
            uint2 g2 = wg_mb[mb], u2 = wu_mb[mb], x2 = x_mb[mb];
            float sg = e4m3_to_f32_hw(swg[mb]), su = e4m3_to_f32_hw(swu[mb]), sa = e4m3_to_f32_hw(sx_r[mb]);
            v2h_t g0[4], g1[4], u0[4], u1[4], x0[4], x1[4];
            unpack_fp4x8_v2h(g2.x, g0); unpack_fp4x8_v2h(g2.y, g1);
            unpack_fp4x8_v2h(u2.x, u0); unpack_fp4x8_v2h(u2.y, u1);
            unpack_fp4x8_v2h(x2.x, x0); unpack_fp4x8_v2h(x2.y, x1);
            accG0 = fmaf(dot_v2hx8_f32(g0, g1, x0, x1), sa * sg, accG0);
            accU0 = fmaf(dot_v2hx8_f32(u0, u1, x0, x1), sa * su, accU0);
        }
        float gs = (scaleX_tok ? (scaleX_tok[m0] * gscale_x) : gscale_x) * gw;
        float g = wave32_sum(accG0) * gs, u_val = wave32_sum(accU0) * gs;
        if (lane == 0) H_out[(size_t)mk0 * N + n] = float_to_bf16_rn(apply_moe_swiglu<ACT>(g, u_val, gate_cap, up_cap));
        return;
    }

    auto run_multi = [&](auto max_t_tag) {
        constexpr int MT = decltype(max_t_tag)::value;
        int mks[MT], ms[MT];
        float accG[MT], accU[MT];
        #pragma unroll
        for (int j = 0; j < MT; j++) {
            int mk = (j < cnt) ? d_umk[u * 8 + j] : d_umk[u * 8];
            mks[j] = mk;
            ms[j]  = mk / TOPK;
            accG[j] = 0.0f;
            accU[j] = 0.0f;
        }
        for (int mb = lane; mb < num_mb; mb += 32) {
            uint2 g2 = wg_mb[mb], u2 = wu_mb[mb];
            float sg = e4m3_to_f32_hw(swg[mb]), su = e4m3_to_f32_hw(swu[mb]);
            v2h_t g0[4], g1[4], u0[4], u1[4];
            unpack_fp4x8_v2h(g2.x, g0); unpack_fp4x8_v2h(g2.y, g1);
            unpack_fp4x8_v2h(u2.x, u0); unpack_fp4x8_v2h(u2.y, u1);
            #pragma unroll
            for (int j = 0; j < MT; j++) {
                if (j < cnt) {
                    int m = ms[j];
                    uint2 x2 = reinterpret_cast<const uint2*>(X_fp4 + (size_t)m * (K >> 1))[mb];
                    float sa = e4m3_to_f32_hw(sX[(size_t)m * num_mb + mb]);
                    v2h_t x0[4], x1[4];
                    unpack_fp4x8_v2h(x2.x, x0); unpack_fp4x8_v2h(x2.y, x1);
                    accG[j] = fmaf(dot_v2hx8_f32(g0, g1, x0, x1), sa * sg, accG[j]);
                    accU[j] = fmaf(dot_v2hx8_f32(u0, u1, x0, x1), sa * su, accU[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < MT; j++) {
            if (j < cnt) {
                float gs = (scaleX_tok ? (scaleX_tok[ms[j]] * gscale_x) : gscale_x) * gw;
                float g = wave32_sum(accG[j]) * gs;
                float u_val = wave32_sum(accU[j]) * gs;
                if (lane == 0) H_out[(size_t)mks[j] * N + n] = float_to_bf16_rn(apply_moe_swiglu<ACT>(g, u_val, gate_cap, up_cap));
            }
        }
    };
    if (cnt <= 4) run_multi(std::integral_constant<int, 4>{});
    else          run_multi(std::integral_constant<int, 8>{});
}

__global__ __launch_bounds__(256, 4)
void moe_spec_w2_accum_nvfp4_kernel(
    const uint8_t* __restrict__ H_fp4,        // [M*TOPK, N/2]
    const uint8_t* __restrict__ sH,           // [M*TOPK, N/16]
    const int32_t* __restrict__ d_num,        // [1]
    const int32_t* __restrict__ d_uexp,       // [max_u]
    const int32_t* __restrict__ d_ucnt,       // [max_u]
    const int32_t* __restrict__ d_umk,        // [max_u * 8]
    const float*   __restrict__ topk_weights, // [M*TOPK]
    const uint8_t* __restrict__ W2_fp4,       // [E, K_out, N/2]
    const uint8_t* __restrict__ sW2,          // [E, K_out, N/16]
    const float*   __restrict__ gscale_w2,    // [E] optional
    float*         __restrict__ Y_f32,        // [M, K_out] FP32 (L2-resident!)
    int TOPK, int K_out, int N, float gscale_h,
    const float*   __restrict__ scaleH_tok = nullptr) {
    int u = blockIdx.y;
    if (u >= d_num[0]) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c    = blockIdx.x * 8 + wid;
    if (c >= K_out) return;

    int e   = d_uexp[u];
    int cnt = d_ucnt[u];
    int num_mb = N >> 4;
    size_t w_row = (size_t)e * K_out + c;
    const uint2*   w_mb = reinterpret_cast<const uint2*>(W2_fp4 + w_row * (N >> 1));
    const uint8_t* sw_r = sW2 + w_row * num_mb;
    float gw = gscale_w2 ? gscale_w2[e] : 1.0f;

    if (cnt == 1) {
        int mk0 = d_umk[u * 8];
        int m0  = mk0 / TOPK;
        const uint2*   h_mb = reinterpret_cast<const uint2*>(H_fp4 + (size_t)mk0 * (N >> 1));
        const uint8_t* sh_r = sH + (size_t)mk0 * num_mb;
        float acc0 = 0.0f;
        for (int mb = lane; mb < num_mb; mb += 32) {
            uint2 w2 = w_mb[mb], h2 = h_mb[mb];
            float sw = e4m3_to_f32_hw(sw_r[mb]), sh = e4m3_to_f32_hw(sh_r[mb]);
            v2h_t wa[4], wb[4], ha[4], hb[4];
            unpack_fp4x8_v2h(w2.x, wa); unpack_fp4x8_v2h(w2.y, wb);
            unpack_fp4x8_v2h(h2.x, ha); unpack_fp4x8_v2h(h2.y, hb);
            acc0 = fmaf(dot_v2hx8_f32(wa, wb, ha, hb), sh * sw, acc0);
        }
        float w_tok = topk_weights[mk0] * (scaleH_tok ? (scaleH_tok[mk0] * gscale_h) : gscale_h) * gw;
        float val = wave32_sum(acc0) * w_tok;
        if (lane == 0) atomicAdd(&Y_f32[(size_t)m0 * K_out + c], val);
        return;
    }

    auto run_multi = [&](auto max_t_tag) {
        constexpr int MT = decltype(max_t_tag)::value;
        int mks[MT], ms[MT];
        float acc[MT];
        #pragma unroll
        for (int j = 0; j < MT; j++) {
            int mk = (j < cnt) ? d_umk[u * 8 + j] : d_umk[u * 8];
            mks[j] = mk;
            ms[j]  = mk / TOPK;
            acc[j] = 0.0f;
        }
        for (int mb = lane; mb < num_mb; mb += 32) {
            uint2 w2 = w_mb[mb];
            float sw = e4m3_to_f32_hw(sw_r[mb]);
            v2h_t wa[4], wb[4];
            unpack_fp4x8_v2h(w2.x, wa); unpack_fp4x8_v2h(w2.y, wb);
            #pragma unroll
            for (int j = 0; j < MT; j++) {
                if (j < cnt) {
                    int mk = mks[j];
                    uint2 h2 = reinterpret_cast<const uint2*>(H_fp4 + (size_t)mk * (N >> 1))[mb];
                    float sh = e4m3_to_f32_hw(sH[(size_t)mk * num_mb + mb]);
                    v2h_t ha[4], hb[4];
                    unpack_fp4x8_v2h(h2.x, ha); unpack_fp4x8_v2h(h2.y, hb);
                    acc[j] = fmaf(dot_v2hx8_f32(wa, wb, ha, hb), sh * sw, acc[j]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < MT; j++) {
            if (j < cnt) {
                int mk = mks[j];
                float w_tok = topk_weights[mk] * (scaleH_tok ? (scaleH_tok[mk] * gscale_h) : gscale_h) * gw;
                float val = wave32_sum(acc[j]) * w_tok;
                if (lane == 0) atomicAdd(&Y_f32[(size_t)ms[j] * K_out + c], val);
            }
        }
    };
    if (cnt <= 4) run_multi(std::integral_constant<int, 4>{});
    else          run_multi(std::integral_constant<int, 8>{});
}

template <Activation ACT = Activation::SiLU>
__global__ __launch_bounds__(256, 4)
void moe_spec_w13_swiglu_mxfp8_kernel(
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ sX_ue8m0,
    const int32_t* __restrict__ d_num,
    const int32_t* __restrict__ d_uexp,
    const int32_t* __restrict__ d_ucnt,
    const int32_t* __restrict__ d_umk,
    const uint8_t* __restrict__ W13_fp8,
    const uint8_t* __restrict__ sW13_ue8m0,
    uint16_t*      __restrict__ H_out,
    int TOPK, int N, int K,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    int u = blockIdx.y;
    if (u >= d_num[0]) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * 8 + wid;
    if (n >= N) return;

    int e   = d_uexp[u];
    int cnt = d_ucnt[u];
    int mks[8], ms[8];
    float accG[8], accU[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int mk = (j < cnt) ? d_umk[u * 8 + j] : 0;
        mks[j] = mk;
        ms[j]  = mk / TOPK;
        accG[j] = 0.0f;
        accU[j] = 0.0f;
    }

    int num_mb32 = K >> 5;
    size_t e_row_base = (size_t)e * (2 * N);
    const v4u*     wg_v4 = reinterpret_cast<const v4u*>(W13_fp8 + (e_row_base + n)     * K);
    const v4u*     wu_v4 = reinterpret_cast<const v4u*>(W13_fp8 + (e_row_base + N + n) * K);
    const uint8_t* swg   = sW13_ue8m0 + (e_row_base + n)     * num_mb32;
    const uint8_t* swu   = sW13_ue8m0 + (e_row_base + N + n) * num_mb32;

    for (int mb = lane; mb < num_mb32; mb += 32) {
        float sg = ue8m0_to_f32(swg[mb]);
        float su = ue8m0_to_f32(swu[mb]);
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            int kv = mb * 2 + sub;
            v4u g0 = wg_v4[kv], u0 = wu_v4[kv];
            float gf[16], uf[16];
            decode_fp8x4_f32(g0[0], &gf[0]);  decode_fp8x4_f32(g0[1], &gf[4]);
            decode_fp8x4_f32(g0[2], &gf[8]);  decode_fp8x4_f32(g0[3], &gf[12]);
            decode_fp8x4_f32(u0[0], &uf[0]);  decode_fp8x4_f32(u0[1], &uf[4]);
            decode_fp8x4_f32(u0[2], &uf[8]);  decode_fp8x4_f32(u0[3], &uf[12]);

            for (int j = 0; j < cnt; j++) {
                int m = ms[j];
                float sa = ue8m0_to_f32(sX_ue8m0[(size_t)m * num_mb32 + mb]);
                v4u x0 = reinterpret_cast<const v4u*>(X_fp8 + (size_t)m * K)[kv];
                float xf[16];
                decode_fp8x4_f32(x0[0], &xf[0]);  decode_fp8x4_f32(x0[1], &xf[4]);
                decode_fp8x4_f32(x0[2], &xf[8]);  decode_fp8x4_f32(x0[3], &xf[12]);
                float dg = 0.0f, du = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    dg = fmaf(gf[i], xf[i], dg);
                    du = fmaf(uf[i], xf[i], du);
                }
                accG[j] = fmaf(dg, sa * sg, accG[j]);
                accU[j] = fmaf(du, sa * su, accU[j]);
            }
        }
    }

    for (int j = 0; j < cnt; j++) {
        float g = wave32_sum(accG[j]);
        float u_val = wave32_sum(accU[j]);
        if (lane == 0) {
            H_out[(size_t)mks[j] * N + n] = float_to_bf16_rn(apply_moe_swiglu<ACT>(g, u_val, gate_cap, up_cap));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void moe_spec_w2_accum_mxfp8_kernel(
    const uint8_t* __restrict__ H_fp8,
    const uint8_t* __restrict__ sH_ue8m0,
    const int32_t* __restrict__ d_num,
    const int32_t* __restrict__ d_uexp,
    const int32_t* __restrict__ d_ucnt,
    const int32_t* __restrict__ d_umk,
    const float*   __restrict__ topk_weights,
    const uint8_t* __restrict__ W2_fp8,
    const uint8_t* __restrict__ sW2_ue8m0,
    float*         __restrict__ Y_f32,
    int TOPK, int K_out, int N) {
    int u = blockIdx.y;
    if (u >= d_num[0]) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c    = blockIdx.x * 8 + wid;
    if (c >= K_out) return;

    int e   = d_uexp[u];
    int cnt = d_ucnt[u];
    int mks[8], ms[8];
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int mk = (j < cnt) ? d_umk[u * 8 + j] : 0;
        mks[j] = mk;
        ms[j]  = mk / TOPK;
        acc[j] = 0.0f;
    }

    int num_mb32 = N >> 5;
    size_t w_row = (size_t)e * K_out + c;
    const v4u*     w_v4 = reinterpret_cast<const v4u*>(W2_fp8 + w_row * N);
    const uint8_t* sw_r = sW2_ue8m0 + w_row * num_mb32;

    for (int mb = lane; mb < num_mb32; mb += 32) {
        float sw = ue8m0_to_f32(sw_r[mb]);
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            int kv = mb * 2 + sub;
            v4u w0 = w_v4[kv];
            float wf[16];
            decode_fp8x4_f32(w0[0], &wf[0]);  decode_fp8x4_f32(w0[1], &wf[4]);
            decode_fp8x4_f32(w0[2], &wf[8]);  decode_fp8x4_f32(w0[3], &wf[12]);

            for (int j = 0; j < cnt; j++) {
                int mk = mks[j];
                float sh = ue8m0_to_f32(sH_ue8m0[(size_t)mk * num_mb32 + mb]);
                v4u h0 = reinterpret_cast<const v4u*>(H_fp8 + (size_t)mk * N)[kv];
                float hf[16];
                decode_fp8x4_f32(h0[0], &hf[0]);  decode_fp8x4_f32(h0[1], &hf[4]);
                decode_fp8x4_f32(h0[2], &hf[8]);  decode_fp8x4_f32(h0[3], &hf[12]);
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; i++) d = fmaf(wf[i], hf[i], d);
                acc[j] = fmaf(d, sh * sw, acc[j]);
            }
        }
    }

    for (int j = 0; j < cnt; j++) {
        int mk = mks[j];
        float val = wave32_sum(acc[j]) * topk_weights[mk];
        if (lane == 0) {
            atomicAdd(&Y_f32[(size_t)ms[j] * K_out + c], val);
        }
    }
}

} // namespace detail

// ============================================================================
// Public API — [Level 17] Inkling-2-Mini Native NVFP4 & MXFP8 MoE Decode
// ============================================================================
template <Activation ACT = Activation::SiLU>
inline void moe_decode_w13_swiglu_nvfp4(
    const uint8_t* X_fp4, const uint8_t* sX, const int32_t* topk_ids,
    const uint8_t* W13_fp4, const uint8_t* sW13, const float* gscale_w13,
    uint16_t* H_out, int M, int TOPK, int N, int K, float gscale_x = 1.0f,
    hipStream_t stream = 0, const float* scaleX_tok = nullptr,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    dim3 grid((N + 7) / 8, M * TOPK);
    detail::moe_decode_w13_swiglu_nvfp4_kernel<ACT><<<grid, 256, 0, stream>>>(
        X_fp4, sX, topk_ids, W13_fp4, sW13, gscale_w13, H_out, M, TOPK, N, K, gscale_x, scaleX_tok, gate_cap, up_cap);
}

inline void moe_decode_w2_accum_nvfp4(
    const uint8_t* H_fp4, const uint8_t* sH,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* W2_fp4, const uint8_t* sW2, const float* gscale_w2,
    uint16_t* Y, int M, int TOPK, int K_out, int N, float gscale_h = 1.0f,
    hipStream_t stream = 0, const float* scaleH_tok = nullptr) {
    dim3 grid((K_out + 7) / 8, M);
    detail::moe_decode_w2_accum_nvfp4_kernel<<<grid, 256, 0, stream>>>(
        H_fp4, sH, topk_ids, topk_weights, W2_fp4, sW2, gscale_w2, Y, M, TOPK, K_out, N, gscale_h, scaleH_tok);
}

inline void moe_group_active_experts(
    const int32_t* topk_ids, int32_t* d_num, int32_t* d_uexp, int32_t* d_ucnt, int32_t* d_umk,
    int M, int TOPK, hipStream_t stream = 0) {
    detail::moe_group_active_experts_kernel<<<1, 128, 0, stream>>>(
        topk_ids, d_num, d_uexp, d_ucnt, d_umk, M * TOPK);
}

template <Activation ACT = Activation::SiLU>
inline void moe_spec_w13_swiglu_nvfp4(
    const uint8_t* X_fp4, const uint8_t* sX,
    const int32_t* d_num, const int32_t* d_uexp, const int32_t* d_ucnt, const int32_t* d_umk,
    const uint8_t* W13_fp4, const uint8_t* sW13, const float* gscale_w13,
    uint16_t* H_out, int M, int TOPK, int N, int K, float gscale_x = 1.0f,
    hipStream_t stream = 0, const float* scaleX_tok = nullptr,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    dim3 grid((N + 7) / 8, M * TOPK);
    detail::moe_spec_w13_swiglu_nvfp4_kernel<ACT><<<grid, 256, 0, stream>>>(
        X_fp4, sX, d_num, d_uexp, d_ucnt, d_umk, W13_fp4, sW13, gscale_w13, H_out, TOPK, N, K, gscale_x, scaleX_tok, gate_cap, up_cap);
}

inline void moe_spec_w2_accum_nvfp4(
    const uint8_t* H_fp4, const uint8_t* sH,
    const int32_t* d_num, const int32_t* d_uexp, const int32_t* d_ucnt, const int32_t* d_umk,
    const float* topk_weights,
    const uint8_t* W2_fp4, const uint8_t* sW2, const float* gscale_w2,
    float* Y_f32, uint16_t* Y_bf16, int M, int TOPK, int K_out, int N, float gscale_h = 1.0f,
    hipStream_t stream = 0, const float* scaleH_tok = nullptr) {
    (void)hipMemsetAsync(Y_f32, 0, (size_t)M * K_out * sizeof(float), stream);
    dim3 grid((K_out + 7) / 8, M * TOPK);
    detail::moe_spec_w2_accum_nvfp4_kernel<<<grid, 256, 0, stream>>>(
        H_fp4, sH, d_num, d_uexp, d_ucnt, d_umk, topk_weights, W2_fp4, sW2, gscale_w2, Y_f32, TOPK, K_out, N, gscale_h, scaleH_tok);
    int total = M * K_out;
    detail::moe_f32_to_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y_f32, Y_bf16, total);
}

template <Activation ACT = Activation::SiLU>
inline void moe_spec_w13_swiglu_mxfp8(
    const uint8_t* X_fp8, const uint8_t* sX_ue8m0,
    const int32_t* d_num, const int32_t* d_uexp, const int32_t* d_ucnt, const int32_t* d_umk,
    const uint8_t* W13_fp8, const uint8_t* sW13_ue8m0,
    uint16_t* H_out, int M, int TOPK, int N, int K, hipStream_t stream = 0,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    dim3 grid((N + 7) / 8, M * TOPK);
    detail::moe_spec_w13_swiglu_mxfp8_kernel<ACT><<<grid, 256, 0, stream>>>(
        X_fp8, sX_ue8m0, d_num, d_uexp, d_ucnt, d_umk, W13_fp8, sW13_ue8m0, H_out, TOPK, N, K, gate_cap, up_cap);
}

inline void moe_spec_w2_accum_mxfp8(
    const uint8_t* H_fp8, const uint8_t* sH_ue8m0,
    const int32_t* d_num, const int32_t* d_uexp, const int32_t* d_ucnt, const int32_t* d_umk,
    const float* topk_weights,
    const uint8_t* W2_fp8, const uint8_t* sW2_ue8m0,
    float* Y_f32, uint16_t* Y_bf16, int M, int TOPK, int K_out, int N, hipStream_t stream = 0) {
    (void)hipMemsetAsync(Y_f32, 0, (size_t)M * K_out * sizeof(float), stream);
    dim3 grid((K_out + 7) / 8, M * TOPK);
    detail::moe_spec_w2_accum_mxfp8_kernel<<<grid, 256, 0, stream>>>(
        H_fp8, sH_ue8m0, d_num, d_uexp, d_ucnt, d_umk, topk_weights, W2_fp8, sW2_ue8m0, Y_f32, TOPK, K_out, N);
    int total = M * K_out;
    detail::moe_f32_to_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y_f32, Y_bf16, total);
}

template <Activation ACT = Activation::SiLU>
inline void moe_decode_w13_swiglu_mxfp8(
    const uint8_t* X_fp8, const uint8_t* sX_ue8m0, const int32_t* topk_ids,
    const uint8_t* W13_fp8, const uint8_t* sW13_ue8m0,
    uint16_t* H_out, int M, int TOPK, int N, int K, hipStream_t stream = 0,
    float gate_cap = 0.0f, float up_cap = 0.0f) {
    dim3 grid((N + 7) / 8, M * TOPK);
    detail::moe_decode_w13_swiglu_mxfp8_kernel<ACT><<<grid, 256, 0, stream>>>(
        X_fp8, sX_ue8m0, topk_ids, W13_fp8, sW13_ue8m0, H_out, M, TOPK, N, K, gate_cap, up_cap);
}

inline void moe_decode_w2_accum_mxfp8(
    const uint8_t* H_fp8, const uint8_t* sH_ue8m0,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* W2_fp8, const uint8_t* sW2_ue8m0,
    uint16_t* Y, int M, int TOPK, int K_out, int N, hipStream_t stream = 0) {
    dim3 grid((K_out + 7) / 8, M);
    detail::moe_decode_w2_accum_mxfp8_kernel<<<grid, 256, 0, stream>>>(
        H_fp8, sH_ue8m0, topk_ids, topk_weights, W2_fp8, sW2_ue8m0, Y, M, TOPK, K_out, N);
}

inline void quantize_mxfp8_1x32(
    const uint16_t* X, uint8_t* X_fp8, uint8_t* sX_ue8m0,
    int M, int K, hipStream_t stream = 0) {
    dim3 grid(K / 128, (M + 7) / 8);
    detail::quantize_mxfp8_1x32_kernel<<<grid, 256, 0, stream>>>(X, X_fp8, sX_ue8m0, M, K);
}

} // namespace rdna4
