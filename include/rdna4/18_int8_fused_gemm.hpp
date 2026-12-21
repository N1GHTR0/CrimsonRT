#pragma once
// ============================================================================
// rdna4/18_int8_fused_gemm.hpp — [L18] INT8 + Hadamard-256 GEMM with the consumer fused into the epilogue
//
// Operands: activations INT8 with one scale per row, weights INT8 with one scale per output channel, both rotated by an
// orthonormal H256 along K and stored as [rows / 256][K / 64][256][64], so each K step is one contiguous 16 KiB run.
//
// Adapted from comfy-kitchen's hip/ops/gemm_int8.hip: the 256x256x64 block, double-buffered LDS, loads kept in flight
// behind an explicit s_wait_loadcnt, and the XOR swizzle of 16-byte chunks.
//
// Changes made here:
//   - C^T = W @ A^T: a lane owns one token and eight adjacent output channels. SwiGLU, the gated residual, QK-RMSNorm,
//     RoPE and the Hadamard rotation then run on register values; only row sums and maxima cross waves.
//   - Q, K and V leave the GEMM as INT8 attention operands; the [M, 3 * H * 128] BF16 tensor is never written.
//   - The activation quantizer does its 256-point Hadamard in registers (8 values x 32 lanes), without LDS stages.
// ============================================================================
// SPDX-License-Identifier: MIT AND Apache-2.0
// Contains code adapted from comfy-kitchen (https://github.com/Comfy-Org/comfy-kitchen),
// Copyright (c) 2025 Comfy Org, Apache-2.0. See THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt.
#include <hip/hip_runtime.h>
#include <type_traits>
#include "gemm_base.hpp"
#include "common.hpp"

namespace rdna4 {
namespace int8 {
using namespace rocm_gemm;
typedef int v8i __attribute__((ext_vector_type(8)));
template <int V>
using IC = std::integral_constant<int, V>;
constexpr int BM = 256, BN = 256, BK = 64, TILE = BM * BK;

// Value held by lane ^ MASK.
template <int MASK>
__device__ __forceinline__ float lane_xor(float x) {
    const int i = __float_as_int(x);
    int r;
    if constexpr (MASK == 1)
        r = __builtin_amdgcn_update_dpp(0, i, 0xB1, 0xF, 0xF, true);
    else if constexpr (MASK == 2)
        r = __builtin_amdgcn_update_dpp(0, i, 0x4E, 0xF, 0xF, true);
    else if constexpr (MASK == 4)
        r = __builtin_amdgcn_mov_dpp8(i, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 0 << 12 | 1 << 15 | 2 << 18 | 3 << 21);
    else if constexpr (MASK == 8)
        r = __builtin_amdgcn_update_dpp(0, i, 0x128, 0xF, 0xF, true);  // row_ror:8
    else
        r = __builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false);
    return __int_as_float(r);
}
template <int MASK>
__device__ __forceinline__ void butterfly(float* v, int lane) {
    const float s = (lane & MASK) ? -1.0f : 1.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = fmaf(v[k], s, lane_xor<MASK>(v[k]));
}
__device__ __forceinline__ float wave_max(float m) {
    m = fmaxf(m, lane_xor<1>(m));
    m = fmaxf(m, lane_xor<2>(m));
    m = fmaxf(m, lane_xor<4>(m));
    m = fmaxf(m, lane_xor<8>(m));
    return fmaxf(m, lane_xor<16>(m));
}

__device__ __forceinline__ void unpack_bf16x8(const v4u& x, float* t) {
#pragma unroll
    for (int c = 0; c < 4; c++) {
        t[2 * c] = __uint_as_float(x[c] << 16);
        t[2 * c + 1] = __uint_as_float(x[c] & 0xffff0000u);
    }
}
__device__ __forceinline__ void unpack_bf16x4(const uint2& x, float* t) {
    t[0] = __uint_as_float(x.x << 16);
    t[1] = __uint_as_float(x.x & 0xffff0000u);
    t[2] = __uint_as_float(x.y << 16);
    t[3] = __uint_as_float(x.y & 0xffff0000u);
}
__device__ __forceinline__ float wave_sum(float m) {
    m += lane_xor<1>(m);
    m += lane_xor<2>(m);
    m += lane_xor<4>(m);
    m += lane_xor<8>(m);
    return m + lane_xor<16>(m);
}
__device__ __forceinline__ uint32_t pack_i8x4(const float* v, float inv) {
    return ((uint32_t)__float2int_rn(v[0] * inv) & 255u) | ((uint32_t)__float2int_rn(v[1] * inv) & 255u) << 8 |
           ((uint32_t)__float2int_rn(v[2] * inv) & 255u) << 16 | ((uint32_t)__float2int_rn(v[3] * inv) & 255u) << 24;
}
__device__ __forceinline__ void had256(float* t, int lane) {  // unnormalized
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (!(i & h)) {
                float a = t[i], b = t[i | h];
                t[i] = a + b;
                t[i | h] = a - b;
            }
    butterfly<1>(t, lane);
    butterfly<2>(t, lane);
    butterfly<4>(t, lane);
    butterfly<8>(t, lane);
    butterfly<16>(t, lane);
}
// Shared tail of every activation quantizer: row absmax over 8 waves, INT8, A in [M/256][K/64][256][64] order.
template <int P>
__device__ __forceinline__ void quantize_row(float (&v)[P][8], float* sm, uint8_t* A, float* sA, int row, int K) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, G = K / 256;
    float m = 0.0f;
#pragma unroll
    for (int p = 0; p < P; p++)
#pragma unroll
        for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(v[p][i]));
    m = wave_max(m);
    if (lane == 0) sm[wid] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, sm[i]);
    m = fmaxf(m, 1e-12f);
    const float inv = 127.0f / m;
    if (threadIdx.x == 0) sA[row] = m * (1.0f / (127.0f * 16.0f));
    uint8_t* base = A + (size_t)(row / BM) * BM * K + (row % BM) * BK;
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int g = wid + p * 8;
        if (g >= G) break;
        const int c = g * 256 + lane * 8;
        *reinterpret_cast<uint2*>(base + (size_t)(c / BK) * TILE + c % BK) =
            uint2{pack_i8x4(v[p], inv), pack_i8x4(v[p] + 4, inv)};
    }
}
// H256 -> INT8 with one scale per row
template <int P>
__global__ __launch_bounds__(256) void quantize_act_kernel(const uint16_t* __restrict__ X, uint8_t* __restrict__ A,
                                                           float* __restrict__ sA, int K) {
    __shared__ float sm[8];
    const int row = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, G = K / 256;
    float v[P][8];
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int g = wid + p * 8;
        v4u x = {0, 0, 0, 0};
        if (g < G) x = *reinterpret_cast<const v4u*>(X + (size_t)row * K + g * 256 + lane * 8);
        unpack_bf16x8(x, v[p]);
        had256(v[p], lane);
    }
    quantize_row<P>(v, sm, A, sA, row, K);
}

// LayerNorm * (1 + scale) -> H256 -> INT8. K = P * 2048, one row per workgroup, all in registers.
template <int P>
__global__ __launch_bounds__(256) void adaln_quantize_kernel(const uint16_t* __restrict__ H,
                                                             const uint16_t* __restrict__ sc, uint8_t* __restrict__ A,
                                                             float* __restrict__ sA, int K, float eps) {
    __shared__ float s0[8], s1[8], s2[8];
    const int row = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[P][8], a = 0.0f;
    const size_t ro = (size_t)row * K;
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int c = (wid + p * 8) * 256 + lane * 8;
        unpack_bf16x8(*reinterpret_cast<const v4u*>(H + ro + c), v[p]);
#pragma unroll
        for (int i = 0; i < 8; i++) a += v[p][i];
    }
    a = wave_sum(a);
    if (lane == 0) s0[wid] = a;
    __syncthreads();
    float mean = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) mean += s0[i];
    mean /= (float)K;
    a = 0.0f;
#pragma unroll
    for (int p = 0; p < P; p++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
            v[p][i] -= mean;
            a = fmaf(v[p][i], v[p][i], a);
        }
    a = wave_sum(a);
    if (lane == 0) s1[wid] = a;
    __syncthreads();
    float var = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) var += s1[i];
    const float is = rsqrtf(var / (float)K + eps);
#pragma unroll
    for (int p = 0; p < P; p++) {
        float g[8];
        unpack_bf16x8(*reinterpret_cast<const v4u*>(sc + (wid + p * 8) * 256 + lane * 8), g);
#pragma unroll
        for (int i = 0; i < 8; i++) v[p][i] *= is * (1.0f + g[i]);
        had256(v[p], lane);
    }
    quantize_row<P>(v, s2, A, sA, row, K);
}

__device__ __forceinline__ void load_f32x8(const float* p, float* g) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    g[0] = a.x, g[1] = a.y, g[2] = a.z, g[3] = a.w, g[4] = b.x, g[5] = b.y, g[6] = b.z, g[7] = b.w;
}
// Sum over the workgroup of a value every lane holds; s is 8 floats of LDS.
__device__ __forceinline__ float row_sum(float a, float* s) {
    a = wave_sum(a);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = a;
    __syncthreads();
    a = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) a += s[i];
    return a;
}
// RMSNorm(H) * mul -> H256 -> INT8. mul [K] FP32 holds the norm weight times (1 + scale). Any K = 256 * G, G <= 8 * P.
template <int P>
__global__ __launch_bounds__(256) void rms_quantize_kernel(const uint16_t* __restrict__ H,
                                                           const float* __restrict__ mul, uint8_t* __restrict__ A,
                                                           float* __restrict__ sA, int K, float eps) {
    __shared__ float s0[8], s1[8];
    const int row = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, G = K / 256;
    float v[P][8], a = 0.0f;
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int g = wid + p * 8;
        v4u x = {0, 0, 0, 0};
        if (g < G) x = *reinterpret_cast<const v4u*>(H + (size_t)row * K + g * 256 + lane * 8);
        unpack_bf16x8(x, v[p]);
#pragma unroll
        for (int i = 0; i < 8; i++) a = fmaf(v[p][i], v[p][i], a);
    }
    const float is = rsqrtf(row_sum(a, s0) / (float)K + eps);
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int g = wid + p * 8;
        if (g < G) {
            float m[8];
            load_f32x8(mul + g * 256 + lane * 8, m);
#pragma unroll
            for (int i = 0; i < 8; i++) v[p][i] *= is * m[i];
        }
        had256(v[p], lane);
    }
    quantize_row<P>(v, s1, A, sA, row, K);
}
// Post-norm residual, then the next pre-norm: X = X + coef * RMSNorm(D), stored as BF16 in place. With A given, also
// RMSNorm(X) * mul -> H256 -> INT8 from the rounded X. coef [K] FP32 holds the norm weight times tanh(gate).
template <int P>
__global__ __launch_bounds__(256) void resnorm_quantize_kernel(uint16_t* __restrict__ X, const uint16_t* __restrict__ D,
                                                               const float* __restrict__ coef,
                                                               const float* __restrict__ mul, uint8_t* __restrict__ A,
                                                               float* __restrict__ sA, int K, float eps) {
    __shared__ float s0[8], s1[8], s2[8];
    const int row = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, G = K / 256;
    float v[P][8], d[P][8], a = 0.0f;
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int g = wid + p * 8;
        v4u x = {0, 0, 0, 0};
        if (g < G) x = *reinterpret_cast<const v4u*>(D + (size_t)row * K + g * 256 + lane * 8);
        unpack_bf16x8(x, d[p]);
#pragma unroll
        for (int i = 0; i < 8; i++) a = fmaf(d[p][i], d[p][i], a);
    }
    float is = rsqrtf(row_sum(a, s0) / (float)K + eps);
    a = 0.0f;
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int g = wid + p * 8;
#pragma unroll
        for (int i = 0; i < 8; i++) v[p][i] = 0.0f;
        if (g < G) {
            uint16_t* xp = X + (size_t)row * K + g * 256 + lane * 8;
            float c[8];
            unpack_bf16x8(*reinterpret_cast<const v4u*>(xp), v[p]);
            load_f32x8(coef + g * 256 + lane * 8, c);
            uint16_t o[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                o[i] = float_to_bf16_rn(fmaf(d[p][i] * is, c[i], v[p][i]));
                v[p][i] = __uint_as_float((uint32_t)o[i] << 16);
                a = fmaf(v[p][i], v[p][i], a);
            }
            v4u q;
            __builtin_memcpy(&q, o, 16);
            *reinterpret_cast<v4u*>(xp) = q;
        }
    }
    if (!A) return;
    is = rsqrtf(row_sum(a, s1) / (float)K + eps);
#pragma unroll
    for (int p = 0; p < P; p++) {
        const int g = wid + p * 8;
        if (g < G) {
            float m[8];
            load_f32x8(mul + g * 256 + lane * 8, m);
#pragma unroll
            for (int i = 0; i < 8; i++) v[p][i] *= is * m[i];
        }
        had256(v[p], lane);
    }
    quantize_row<P>(v, s2, A, sA, row, K);
}

// 256x256x64 INT8 GEMM with the consumer fused into the epilogue. TR computes C^T = W @ A^T: a lane then owns one token
// and eight adjacent output channels, so SwiGLU, QK-norm, RoPE and the Hadamard stay in registers. V keeps C = A @ W^T:
// one channel and eight adjacent tokens, which is the transposed order attention reads. Only row sums and maxima cross
// waves, through LDS that the GEMM no longer needs.
enum Epi { BF = 0, SWI = 1, QK = 2, VT = 3, RES = 4 };
struct GemmFusion {
    const uint16_t *qw, *kw;
    const float *ct, *st;
    uint8_t *Q, *K, *V;
    float *sQ, *sK, *sV;
    int H;
    float eps;
    const uint16_t *h, *g;
};
template <int E>
__global__ __launch_bounds__(1024, 8) void gemm_fused_kernel(const uint8_t* __restrict__ A,
                                                             const uint8_t* __restrict__ B, uint16_t* __restrict__ C,
                                                             const float* __restrict__ sA, const float* __restrict__ sB,
                                                             int M, int N, int K, GemmFusion fz) {
    constexpr bool TR = E == BF || E == SWI || E == QK || E == RES;
    __shared__ __align__(16) uint8_t sm[4 * TILE];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, r = lane & 15, wm = (wid >> 2) * 32,
              wn = (wid & 3) * 64, nk = K / BK;
    int tm, tn;
    cta_swizzle_snake((int)gridDim.y, (int)gridDim.x, 4, tm, tn);
    const int m0 = tm * BM, n0 = tn * BN;
    const bool live = m0 + wm < M;
    const uint8_t* As = A + (size_t)tm * BM * K + tid * 16;
    const uint8_t* Bs = B + (size_t)tn * BN * K + tid * 16;
    const int sr = tid >> 2, soff = sr * BK + (((tid & 3) ^ ((sr >> 2) & 3)) << 4);
    const uint32_t lo = (sr >> 1) & 1 ? 8u : 0u, hi = 8u - lo;
    v8i acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
        }
    uint4 ra, rb;
    auto gl = [](const uint8_t* p) {
        uint4 v;
        asm volatile("global_load_b128 %0, %1, off" : "=v"(v) : "v"(p) : "memory");
        return v;
    };
    auto issue = [&](int k) { ra = gl(As + (size_t)k * TILE); };
    auto issueb = [&](int k) { rb = gl(Bs + (size_t)k * TILE); };
    auto put = [lo, hi, soff, base = sm](auto cnt, int buf, const uint4& v) {
        const uint32_t d = (uint32_t)reinterpret_cast<size_t>(base + buf * TILE + soff);
        const uint2 x = make_uint2(v.x, v.y), y = make_uint2(v.z, v.w);
        asm volatile("s_wait_loadcnt %4\n\tds_store_b64 %0, %2\n\tds_store_b64 %1, %3"
                     :
                     : "v"(d + lo), "v"(d + hi), "v"(x), "v"(y), "i"(decltype(cnt)::value)
                     : "memory");
    };
    auto bar = [] {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    };
    auto drain = [&] {
        asm volatile("s_wait_loadcnt 0x0" ::"v"(ra.x), "v"(ra.y), "v"(ra.z), "v"(ra.w), "v"(rb.x), "v"(rb.y), "v"(rb.z),
                     "v"(rb.w)
                     : "memory");
    };
    const int fsw = (r >> 2) & 3, fh = 8 * (((r >> 1) & 1) ^ half);
    v2i af[4][2], bf[4][4];
    auto frags = [&](int buf, int s) {
        const int k = ((s ^ fsw) << 4) + fh;
#pragma unroll
        for (int i = 0; i < 2; i++)
            af[s][i] = *reinterpret_cast<const v2i*>(sm + buf * TILE + (wm + i * 16 + r) * BK + k);
#pragma unroll
        for (int j = 0; j < 4; j++)
            bf[s][j] = *reinterpret_cast<const v2i*>(sm + (2 + buf) * TILE + (wn + j * 16 + r) * BK + k);
    };
    auto mma = [&](int s) {
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = TR ? __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, bf[s][j], true, af[s][i],
                                                                                  acc[i][j], false)
                               : __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af[s][i], true, bf[s][j],
                                                                                  acc[i][j], false);
    };
    issue(0);
    issueb(0);
    put(IC<1>{}, 0, ra);
    put(IC<0>{}, 2, rb);
    issue(1);
    issueb(1);
    bar();
    if (live) {
        frags(0, 0);
        frags(0, 1);
        frags(0, 2);
    }
    auto step = [&](int t, auto bufc, auto on) {
        constexpr int b = decltype(bufc)::value, nb = b ^ 1;
        constexpr bool ON = decltype(on)::value;
        const int nx = min(t + 2, nk - 1);
        __builtin_amdgcn_sched_barrier(0);
        put(IC<1>{}, nb, ra);
        issue(nx);
        put(IC<1>{}, 2 + nb, rb);
        issueb(nx);
        if constexpr (ON) {
            frags(b, 3);
            mma(0);
        }
        __builtin_amdgcn_sched_barrier(0);
        bar();
        if constexpr (ON) {
            frags(nb, 0);
            mma(1);
            __builtin_amdgcn_sched_barrier(0);
            frags(nb, 1);
            mma(2);
            __builtin_amdgcn_sched_barrier(0);
            frags(nb, 2);
            mma(3);
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto loop = [&](auto on) {
        for (int t = 0; t < nk; t += 2) {
            step(t, IC<0>{}, on);
            step(t + 1, IC<1>{}, on);
        }
    };
    drain();
    if (live)
        loop(std::true_type{});
    else
        loop(std::false_type{});
    drain();

    if constexpr (E == BF || E == SWI || E == RES) {
        if (!live) return;
        constexpr int NJ = E == SWI ? 2 : 4;
        const int N2 = E == SWI ? N / 2 : N, c0 = E == SWI ? (n0 + wn) / 2 : n0 + wn;
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const float* b0 = sB + n0 + wn + j * 16 + half * 8;
            float gt[8];
            if constexpr (E == RES) {
                unpack_bf16x8(*reinterpret_cast<const v4u*>(fz.g + c0 + j * 16 + half * 8), gt);
#pragma unroll
                for (int e = 0; e < 8; e++) gt[e] = tanhf(gt[e]);
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int tk = m0 + wm + i * 16 + r;
                const float sa = sA[min(tk, M - 1)];
                uint16_t o[8];
                float y[8];
                if constexpr (E == RES)
                    unpack_bf16x8(
                        *reinterpret_cast<const v4u*>(fz.h + (size_t)min(tk, M - 1) * N + c0 + j * 16 + half * 8), y);
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    float x = (float)acc[i][j][e] * (sa * b0[e]);
                    if constexpr (E == SWI) x = x / (1.0f + expf(-x)) * ((float)acc[i][j + 2][e] * (sa * b0[32 + e]));
                    if constexpr (E == RES) x = fmaf(gt[e], x, y[e]);  // residual + tanh(gate) * delta
                    o[e] = float_to_bf16_rn(x);
                }
                v4u q;
                __builtin_memcpy(&q, o, 16);
                if (tk < M) *reinterpret_cast<v4u*>(C + (size_t)tk * N2 + c0 + j * 16 + half * 8) = q;
            }
        }
    } else {
        float* red = reinterpret_cast<float*>(sm);
        const int H = fz.H, hw = wn >> 7, hb = (wn >> 6) & 1, head = (n0 >> 7) + hw;
        if constexpr (E == QK) {  // N = [Q heads | K heads] * 128
            const bool isk = head >= H;
            const int h = isk ? head - H : head;
            float x[2][4][8];
            float ss[2] = {0, 0};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float* b0 = sB + n0 + wn + j * 16 + half * 8;
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int e = 0; e < 8; e++) {
                        x[i][j][e] = (float)acc[i][j][e] * b0[e];
                        ss[i] = fmaf(x[i][j][e], x[i][j][e], ss[i]);
                    }  // the token scale cancels in RMSNorm, except in eps
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 2; i++) {
                ss[i] += lane_xor<16>(ss[i]);
                if (lane < 16) red[(wm + i * 16 + r) * 4 + (wn >> 6)] = ss[i];
            }
            __syncthreads();
            float mx[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int lr = wm + i * 16 + r, tk = min(m0 + lr, M - 1);
                const float sa = sA[tk],
                            ir = sa *
                                 rsqrtf((ss[i] + red[lr * 4 + ((wn >> 6) ^ 1)]) * sa * sa * (1.0f / 128.0f) + fz.eps);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int ch = hb * 64 + j * 16 + half * 8;
                    float g[8];
                    const v4u w = *reinterpret_cast<const v4u*>((isk ? fz.kw : fz.qw) + ch);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        g[2 * c] = __uint_as_float(w[c] << 16);
                        g[2 * c + 1] = __uint_as_float(w[c] & 0xffff0000u);
                    }
                    const float4 cs = *reinterpret_cast<const float4*>(fz.ct + (size_t)tk * 64 + ch / 2),
                                 sn = *reinterpret_cast<const float4*>(fz.st + (size_t)tk * 64 + ch / 2);
                    const float cv[4] = {cs.x, cs.y, cs.z, cs.w}, sv[4] = {sn.x, sn.y, sn.z, sn.w};
                    float* y = x[i][j];
#pragma unroll
                    for (int p = 0; p < 4; p++) {
                        const float a = y[2 * p] * ir * g[2 * p], b = y[2 * p + 1] * ir * g[2 * p + 1];
                        y[2 * p] = a * cv[p] - b * sv[p];
                        y[2 * p + 1] = b * cv[p] + a * sv[p];
                    }
#pragma unroll
                    for (int q = 1; q < 8; q <<= 1)
#pragma unroll
                        for (int e = 0; e < 8; e++)
                            if (!(e & q)) {
                                const float a = y[e], b = y[e | q];
                                y[e] = a + b;
                                y[e | q] = a - b;
                            }
                    butterfly<16>(y, lane);
                }
                float m = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const float a = x[i][0][e] + x[i][1][e], b = x[i][0][e] - x[i][1][e], c = x[i][2][e] + x[i][3][e],
                                d = x[i][2][e] - x[i][3][e];
                    x[i][0][e] = a + c;
                    x[i][2][e] = a - c;
                    x[i][1][e] = b + d;
                    x[i][3][e] = b - d;
                    m = fmaxf(m, fmaxf(fmaxf(fabsf(x[i][0][e]), fabsf(x[i][1][e])),
                                       fmaxf(fabsf(x[i][2][e]), fabsf(x[i][3][e]))));
                }
                m = fmaxf(m, lane_xor<16>(m));
                if (isk) {
                    if (m0 + lr >= M) m = 0.0f;
                    m = fmaxf(m, lane_xor<1>(m));
                    m = fmaxf(m, lane_xor<2>(m));
                    m = fmaxf(m, lane_xor<4>(m));
                    m = fmaxf(m, lane_xor<8>(m));
                }
                mx[i] = m;
                if (lane < 16) red[1024 + lr * 4 + (wn >> 6)] = m;
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int lr = wm + i * 16 + r, tk = m0 + lr;
                const float m = fmaxf(fmaxf(mx[i], red[1024 + lr * 4 + ((wn >> 6) ^ 1)]), 1e-12f), inv = 127.0f / m;
                if (tk >= M) continue;
                uint8_t* o = (isk ? fz.K : fz.Q) + ((size_t)h * M + tk) * 128 + hb * 64 + half * 8;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    uint32_t q[2] = {0, 0};
#pragma unroll
                    for (int e = 0; e < 8; e++)
                        q[e >> 2] |= ((uint32_t)__float2int_rn(x[i][j][e] * inv) & 255u) << (8 * (e & 3));
                    *reinterpret_cast<uint2*>(o + j * 16) = uint2{q[0], q[1]};
                }
                if (hb == 0 && lane < 16) {
                    if (!isk)
                        fz.sQ[(size_t)h * M + tk] = m * (0.125f / 127.0f);
                    else if (r == 0)
                        fz.sK[(size_t)h * (M / 16) + tk / 16] = m * (0.125f / 127.0f);
                }
            }
        } else {  // VT
            float x[2][4][8], m = 0.0f;
            const int t0 = m0 + wm + half * 8;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float b = sB[n0 + wn + j * 16 + r];
#pragma unroll
                for (int i = 0; i < 2; i++) {
#pragma unroll
                    for (int e = 0; e < 8; e++) {
                        const int tk = t0 + i * 16 + e;
                        x[i][j][e] = tk < M ? (float)acc[i][j][e] * (sA[min(tk, M - 1)] * b) : 0.0f;
                    }
                    butterfly<1>(x[i][j], lane);
                    butterfly<2>(x[i][j], lane);
                    butterfly<4>(x[i][j], lane);
                    butterfly<8>(x[i][j], lane);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const float a = x[i][0][e] + x[i][1][e], b = x[i][0][e] - x[i][1][e], c = x[i][2][e] + x[i][3][e],
                                d = x[i][2][e] - x[i][3][e];
                    x[i][0][e] = a + c;
                    x[i][2][e] = a - c;
                    x[i][1][e] = b + d;
                    x[i][3][e] = b - d;
                    m = fmaxf(m, fmaxf(fmaxf(fabsf(x[i][0][e]), fabsf(x[i][1][e])),
                                       fmaxf(fabsf(x[i][2][e]), fabsf(x[i][3][e]))));
                }
            __syncthreads();
            m = wave_max(m);
            if (lane == 0) red[wid] = m;
            __syncthreads();
            const int mg = wm >> 6, w0 = mg * 8 + hw * 2;
            m = fmaxf(fmaxf(fmaxf(red[w0], red[w0 + 1]), fmaxf(red[w0 + 4], red[w0 + 5])), 1e-12f);
            const float inv = 127.0f / m;
#pragma unroll
            for (int i = 0; i < 2; i++)
                if (t0 + i * 16 < M)
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        uint32_t q[2] = {0, 0};
#pragma unroll
                        for (int e = 0; e < 8; e++)
                            q[e >> 2] |= ((uint32_t)__float2int_rn(x[i][j][e] * inv) & 255u) << (8 * (e & 3));
                        *reinterpret_cast<uint2*>(fz.V + ((size_t)head * 128 + hb * 64 + j * 16 + r) * M + t0 +
                                                  i * 16) = uint2{q[0], q[1]};
                    }
            if (lane == 0 && hb == 0 && !(wm & 32) && m0 + wm < M)
                fz.sV[(size_t)head * (M / 64) + (m0 + wm) / 64] = m * (0.125f / 127.0f);
        }
    }
}

}  // namespace int8

inline dim3 int8_gemm_grid(int M, int N) { return dim3(N / int8::BN, (M + int8::BM - 1) / int8::BM); }

// X [M, K] BF16 -> A [ceil(M / 256) * 256, K] INT8, sA [M]. K must be a multiple of 256, at most 16384. Returns false
// otherwise.
inline bool int8_quantize_act(const uint16_t* X, uint8_t* A, float* sA, int M, int K, hipStream_t stream = 0) {
    if (K % 256 || K > 16384) return false;
    switch ((K / 256 + 7) / 8) {
#define RDNA4_Q(P)                                                        \
    case P:                                                               \
        int8::quantize_act_kernel<P><<<M, 256, 0, stream>>>(X, A, sA, K); \
        return true;
        RDNA4_Q(1) RDNA4_Q(2) RDNA4_Q(3) RDNA4_Q(4) RDNA4_Q(5) RDNA4_Q(6) RDNA4_Q(7) RDNA4_Q(8)
#undef RDNA4_Q
    }
    return false;
}
// LayerNorm(H) * (1 + scale) -> INT8, K = 4096
inline void int8_adaln_quantize_k4096(const uint16_t* H, const uint16_t* scale, uint8_t* A, float* sA, int M, float eps,
                                      hipStream_t stream = 0) {
    int8::adaln_quantize_kernel<2><<<M, 256, 0, stream>>>(H, scale, A, sA, 4096, eps);
}
// RMSNorm(H) * mul -> INT8. H [M, K] BF16, mul [K] FP32. K must be a multiple of 256, at most 8192.
inline bool int8_rms_quantize(const uint16_t* H, const float* mul, uint8_t* A, float* sA, int M, int K, float eps,
                              hipStream_t stream = 0) {
    if (K % 256 || K > 8192) return false;
    switch ((K / 256 + 7) / 8) {
#define RDNA4_Q(P)                                                                  \
    case P:                                                                         \
        int8::rms_quantize_kernel<P><<<M, 256, 0, stream>>>(H, mul, A, sA, K, eps); \
        return true;
        RDNA4_Q(1) RDNA4_Q(2) RDNA4_Q(3) RDNA4_Q(4)
#undef RDNA4_Q
    }
    return false;
}
// X [M, K] BF16 += coef * RMSNorm(D) in place; with A given, RMSNorm(X) * mul -> INT8 as well (A, sA as above).
inline bool int8_resnorm_quantize(uint16_t* X, const uint16_t* D, const float* coef, const float* mul, uint8_t* A,
                                  float* sA, int M, int K, float eps, hipStream_t stream = 0) {
    if (K % 256 || K > 8192) return false;
    switch ((K / 256 + 7) / 8) {
#define RDNA4_Q(P)                                                                               \
    case P:                                                                                      \
        int8::resnorm_quantize_kernel<P><<<M, 256, 0, stream>>>(X, D, coef, mul, A, sA, K, eps); \
        return true;
        RDNA4_Q(1) RDNA4_Q(2) RDNA4_Q(3) RDNA4_Q(4)
#undef RDNA4_Q
    }
    return false;
}
// C [M, N] BF16
inline void int8_gemm(const uint8_t* A, const float* sA, const uint8_t* W, const float* sW, uint16_t* C, int M, int N,
                      int K, hipStream_t stream = 0) {
    int8::gemm_fused_kernel<int8::BF>
        <<<int8_gemm_grid(M, N), 1024, 0, stream>>>(A, W, C, sA, sW, M, N, K, int8::GemmFusion{});
}
// W rows ordered [32 gate, 32 up, 32 gate, ...]; H [M, N / 2] = SiLU(gate) * up
inline void int8_gemm_swiglu(const uint8_t* A, const float* sA, const uint8_t* W, const float* sW, uint16_t* H, int M,
                             int N, int K, hipStream_t stream = 0) {
    int8::gemm_fused_kernel<int8::SWI>
        <<<int8_gemm_grid(M, N), 1024, 0, stream>>>(A, W, H, sA, sW, M, N, K, int8::GemmFusion{});
}
// out [M, N] = residual + tanh(gate) * (A @ W^T)
inline void int8_gemm_residual(const uint8_t* A, const float* sA, const uint8_t* W, const float* sW,
                               const uint16_t* residual, const uint16_t* gate, uint16_t* out, int M, int N, int K,
                               hipStream_t stream = 0) {
    int8::GemmFusion f{};
    f.h = residual;
    f.g = gate;
    int8::gemm_fused_kernel<int8::RES><<<int8_gemm_grid(M, N), 1024, 0, stream>>>(A, W, out, sA, sW, M, N, K, f);
}
// [Wq | Wk] and Wv -> operands of int8_attention: QK-RMSNorm, interleaved RoPE, rotation and INT8 quantization inside
// the GEMM. M must be a multiple of 64. Q, Kq [H, M, 128]; V [H, 128, M]; sQ [H, M]; sK [H, M / 16]; sV [H, M / 64];
// cos, sin [M, 64].
inline void int8_gemm_qkv(const uint8_t* A, const float* sA, const uint8_t* Wqk, const float* sWqk, const uint8_t* Wv,
                          const float* sWv, const uint16_t* q_norm, const uint16_t* k_norm, const float* cos_t,
                          const float* sin_t, uint8_t* Q, float* sQ, uint8_t* Kq, float* sK, uint8_t* V, float* sV,
                          int H, int M, int K, float eps, hipStream_t stream = 0) {
    int8::GemmFusion f{q_norm, k_norm, cos_t, sin_t, Q, Kq, V, sQ, sK, sV, H, eps, nullptr, nullptr};
    const int N = H * 128;
    int8::gemm_fused_kernel<int8::QK>
        <<<int8_gemm_grid(M, 2 * N), 1024, 0, stream>>>(A, Wqk, nullptr, sA, sWqk, M, 2 * N, K, f);
    int8::gemm_fused_kernel<int8::VT><<<int8_gemm_grid(M, N), 1024, 0, stream>>>(A, Wv, nullptr, sA, sWv, M, N, K, f);
}
}  // namespace rdna4
