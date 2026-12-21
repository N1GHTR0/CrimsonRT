#pragma once
// ============================================================================
// rdna4/19_int8_transposed_attention.hpp — [L19] INT8 attention with a transposed score matrix (non-causal, D = 128)
//
// Adapted from comfy-kitchen's hip/sage_attention/int8_attn.hip: S^T = K @ Q^T gives a lane one query and eight keys,
// so the online softmax needs a single lane exchange, P feeds the second MMA straight from registers, the running
// output is rescaled only when the maximum rises, and normalization uses the sum of the quantized probabilities.
//
// Changes made here:
//   - V is rotated with a Hadamard and gets one scale per 64-token tile, folded into the tile's softmax scale.
//     The output is rotated back in registers. No statistics over the whole sequence are needed.
//   - Text keys are a separate operand with one V scale per token, folded into the score in the log2 domain.
//     Attention-sink tokens have values far smaller than their neighbours; a shared scale rounds them away
//     (15 % output error in block 0 of Qwen-Image-2.1-Turbo with per-channel scales, 0.9 % here).
//   - Text probabilities are 16 bits wide, as two bytes that each go through the MMA. With the V scale folded in
//     they span the range of those scales: at 8 bits the caption rows of Z-Image-Turbo were off by 5.6 %, now 1.1 %.
//   - The next key tile is loaded while the current one is computed.
// ============================================================================
// SPDX-License-Identifier: MIT AND Apache-2.0
// Contains code adapted from comfy-kitchen (https://github.com/Comfy-Org/comfy-kitchen),
// Copyright (c) 2025 Comfy Org, Apache-2.0. See THIRD_PARTY_NOTICES.md and LICENSES/Apache-2.0.txt.
#include "18_int8_fused_gemm.hpp"

namespace rdna4 {
namespace int8 {
constexpr int D = 128, BQ = 128, AK = 64, SK = D + 8, SV = AK + 8;
constexpr float kL2E = 1.4426950408889634f, kOff = 7.9943534f /* exp2 -> 255 */, kHead = 8.0f, kMin = -50000.0f;

// H64 on each half of the head -> INT8 for 16 tokens of one head. Scale per token (Q) or per 16 tokens (K). Rows past S
// are written as zeros.
template <bool GROUP>
__global__ __launch_bounds__(512) void quantize_qk_kernel(const uint16_t* __restrict__ X, size_t sH, size_t sS,
                                                          uint8_t* __restrict__ O, float* __restrict__ sO, int S,
                                                          int SP) {
    __shared__ float sm[16];
    const int h = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, s = blockIdx.x * 16 + wid;
    float v[4] = {0, 0, 0, 0};
    if (s < S) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(X + h * sH + s * sS + lane * 4), v);
    }
    rdna4::wave32_fwht_4f<64>(v, lane);
    float m = wave_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    if constexpr (GROUP) {
        if (lane == 0) sm[wid] = m;
        __syncthreads();
        m = wave_max(lane < 16 ? sm[lane] : 0.0f);
    }
    m = fmaxf(m, 1e-12f);
    if (s < SP) *reinterpret_cast<uint32_t*>(O + ((size_t)h * SP + s) * D + lane * 4) = pack_i8x4(v, 127.0f / m);
    if constexpr (GROUP) {
        if (threadIdx.x == 0) sO[(size_t)h * ((SP + 15) / 16) + blockIdx.x] = m * (1.0f / 127.0f);
    } else if (lane == 0 && s < SP)
        sO[(size_t)h * SP + s] = m * (1.0f / 127.0f);
}
// V: H64 on each half of the head -> INT8, stored transposed [H, 128, SP]. TOK = false: one scale per 64-token tile.
// TOK = true: one per token, written as log2(scale) [H, SP] then 1 / scale [H, SP]; used for text, whose attention-sink
// tokens have V two orders below their neighbours.
template <bool TOK>
__global__ __launch_bounds__(256) void quantize_v_kernel(const uint16_t* __restrict__ V, size_t sH, size_t sS,
                                                         uint8_t* __restrict__ Vt, float* __restrict__ sv, int H, int S,
                                                         int SP) {
    __shared__ uint32_t t[D][AK / 4];
    __shared__ float sm[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, h = blockIdx.y, kb = blockIdx.x * AK;
    float v[8][4], m[8], a = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; r++) {
        const int s = kb + wid * 8 + r;
        uint2 x = {0, 0};
        if (s < S) x = *reinterpret_cast<const uint2*>(V + h * sH + s * sS + lane * 4);
        unpack_bf16x4(x, v[r]);
        rdna4::wave32_fwht_4f<64>(v[r], lane);
        const float q = fmaxf(fmaxf(fabsf(v[r][0]), fabsf(v[r][1])), fmaxf(fabsf(v[r][2]), fabsf(v[r][3])));
        m[r] = q;
        a = fmaxf(a, q);
    }
    if constexpr (TOK) {
#pragma unroll
        for (int r = 0; r < 8; r++) {
            const float sc = fmaxf(wave_max(m[r]), 1e-12f) * (1.0f / 127.0f);
            const int s = kb + wid * 8 + r;
            m[r] = 1.0f / sc;
            if (lane == 0) {
                sv[(size_t)h * SP + s] = s < S ? log2f(sc) : -1e30f;
                sv[(size_t)(H + h) * SP + s] = s < S ? m[r] : 0.0f;
            }
        }
    } else {
        a = wave_max(a);
        if (lane == 0) sm[wid] = a;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) a = fmaxf(a, sm[i]);
        a = fmaxf(a, 1e-12f);
        if (tid == 0) sv[(size_t)h * (SP / AK) + blockIdx.x] = a * (1.0f / 127.0f);
#pragma unroll
        for (int r = 0; r < 8; r++) m[r] = 127.0f / a;
    }
#pragma unroll
    for (int g = 0; g < 2; g++)
#pragma unroll
        for (int c = 0; c < 4; c++) {
            uint32_t p = 0;
#pragma unroll
            for (int r = 0; r < 4; r++)
                p |= ((uint32_t)__float2int_rn(v[g * 4 + r][c] * m[g * 4 + r]) & 255u) << (8 * r);
            t[lane * 4 + c][wid * 2 + g] = p;
        }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < D * 4; i += 256) {
        int d = i >> 2, u = i & 3;
        *reinterpret_cast<v4u*>(Vt + ((size_t)h * D + d) * SP + kb + u * 16) =
            v4u{t[d][u * 4], t[d][u * 4 + 1], t[d][u * 4 + 2], t[d][u * 4 + 3]};
    }
}
__device__ __forceinline__ v2i frag(const uint8_t* p) { return *reinterpret_cast<const v2i*>(p); }
// Keys: M image tokens (a multiple of 64) followed by T text tokens padded to TP. Output head stride oH, token stride
// oS (elements).
__global__ __launch_bounds__(256) void attention_kernel(const uint8_t* __restrict__ Q, const float* __restrict__ sQ,
                                                        const uint8_t* __restrict__ K, const float* __restrict__ sK,
                                                        const uint8_t* __restrict__ Vt, const float* __restrict__ sV,
                                                        const uint8_t* __restrict__ K2, const float* __restrict__ sK2,
                                                        const uint8_t* __restrict__ V2, const float* __restrict__ sV2,
                                                        uint16_t* __restrict__ O, size_t oH, size_t oS, int H, int Sq,
                                                        int M, int TP, float sm) {
    __shared__ __align__(16) uint8_t lk[AK * SK];
    __shared__ __align__(16) uint8_t lv[D * SV];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, h8 = (lane >> 4) * 8, r = lane & 15, h = blockIdx.y,
              qi = blockIdx.x * BQ + wid * 16 + r, qc = min(qi, Sq - 1);
    const uint8_t* Qr = Q + ((size_t)h * Sq + qc) * D + h8;
    v2i qf[8];
#pragma unroll
    for (int i = 0; i < 8; i++) qf[i] = frag(Qr + i * 16);
    const float qs = sQ[(size_t)h * Sq + qc] * sm * kL2E;
    float acc[8][8], m_run = kMin, d_run = 0.0f, o_bias = 0.0f;
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[d][e] = 0.0f;
    constexpr int kI = 0x4b400000;
    constexpr float kF = 12582912.0f;
    v8i init = {kI, kI, kI, kI, kI, kI, kI, kI};
    asm volatile("" : "+v"(init));
    const int kr0 = tid >> 3, ku = (tid & 7) * 16, vr0 = tid >> 2, vu = (tid & 3) * 16, nimg = M / AK,
              iters = nimg + TP / AK;
    v4u rk[2], rv[2];
    auto fetch = [&](int it) {
        const bool im = it < nimg;
        const int t = im ? it : it - nimg, S = im ? M : TP;
        const uint8_t* kp = (im ? K : K2) + ((size_t)h * S + t * AK) * D;
        const uint8_t* vp = (im ? Vt : V2) + (size_t)h * D * S + t * AK;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            rk[i] = *reinterpret_cast<const v4u*>(kp + (kr0 + i * 32) * D + ku);
            rv[i] = *reinterpret_cast<const v4u*>(vp + (size_t)(vr0 + i * 64) * S + vu);
        }
    };
    auto stg = [&]() {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            uint2* a = reinterpret_cast<uint2*>(lk + (kr0 + i * 32) * SK + ku);
            a[0] = uint2{rk[i][0], rk[i][1]};
            a[1] = uint2{rk[i][2], rk[i][3]};
            uint2* b = reinterpret_cast<uint2*>(lv + (vr0 + i * 64) * SV + vu);
            b[0] = uint2{rv[i][0], rv[i][1]};
            b[1] = uint2{rv[i][2], rv[i][3]};
        }
    };
    auto body = [&](int it, auto tokc) {
        constexpr bool TOK = decltype(tokc)::value;
        const int t = TOK ? it - nimg : it;
        const float* skp = TOK ? sK2 + (size_t)h * (TP / 16) + t * 4 : sK + (size_t)h * (M / 16) + t * 4;
        const float* lp = sV2 + (size_t)h * TP + t * AK + h8;
        const float* ip = lp + (size_t)H * TP;
        float ks[4], x[TOK ? 4 : 1][8];
        v8i s[4];
#pragma unroll
        for (int j = 0; j < 4; j++) ks[j] = skp[j] * qs;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            s[j] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; i++)
                s[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, frag(lk + (j * 16 + r) * SK + i * 16 + h8), true, qf[i], s[j], false);
            if (j & 1) __builtin_amdgcn_sched_barrier(0);
        }
        float tm = kMin;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if constexpr (TOK) {
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    x[j][e] = fmaf((float)s[j][e], ks[j], lp[j * 16 + e]);
                    tm = fmaxf(tm, x[j][e]);
                }
            } else {
                int mx = s[j][0];
#pragma unroll
                for (int e = 1; e < 8; e++) mx = max(mx, (int)s[j][e]);
                tm = fmaxf(tm, (float)mx * ks[j]);
            }
        }
        tm = fmaxf(tm, lane_xor<16>(tm)) - kOff;
        const bool up = tm > m_run;
        const float nm = up ? tm + kHead : m_run;
        if (__any(up)) {
            float a = __builtin_amdgcn_exp2f(m_run - nm);
            d_run *= a;
            o_bias *= a;
#pragma unroll
            for (int d = 0; d < 8; d++)
#pragma unroll
                for (int e = 0; e < 8; e++) acc[d][e] *= a;
        }
        const float ts = __builtin_amdgcn_exp2f(tm - nm);
        m_run = nm;
        // Text: probabilities carry the V scale of their token, which spans two orders of magnitude inside one tile.
        // They are kept at 16 bits, as a high and a low byte that each go through the MMA.
        v2i pf[4], pl[TOK ? 4 : 1];
        uint32_t sum = 0;
        float fs = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint32_t lo = 0, hi = 0, lo2 = 0, hi2 = 0;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                float p = __builtin_amdgcn_exp2f(TOK ? x[TOK ? j : 0][e] - tm : fmaf((float)s[j][e], ks[j], -tm));
                if constexpr (TOK) {
                    const float w = rintf(p * 256.0f);
                    fs = fmaf(w, ip[j * 16 + e], fs);
                    p = floorf(w * (1.0f / 256.0f));
                    const float b = fmaf(p, -256.0f, w);
                    if (e < 4)
                        lo2 = __builtin_amdgcn_cvt_pk_u8_f32(b, e, lo2);
                    else
                        hi2 = __builtin_amdgcn_cvt_pk_u8_f32(b, e - 4, hi2);
                }
                if (e < 4)
                    lo = __builtin_amdgcn_cvt_pk_u8_f32(p, e, lo);
                else
                    hi = __builtin_amdgcn_cvt_pk_u8_f32(p, e - 4, hi);
            }
            pf[j] = v2i{(int)lo, (int)hi};
            if constexpr (TOK) pl[j] = v2i{(int)lo2, (int)hi2};
            if constexpr (!TOK) sum = __builtin_amdgcn_sad_u8(hi, 0, __builtin_amdgcn_sad_u8(lo, 0, sum));
        }
        d_run = fmaf(TOK ? fs * (1.0f / 256.0f) : (float)sum, ts, d_run);
        const float tv = TOK ? ts : ts * sV[(size_t)h * nimg + it];
#pragma unroll
        for (int d = 0; d < 8; d++) {
            v8i o = init;
#pragma unroll
            for (int j = 0; j < 4; j++)
                o = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, frag(lv + (d * 16 + r) * SV + j * 16 + h8),
                                                                     false, pf[j], o, false);
#pragma unroll
            for (int e = 0; e < 8; e++) acc[d][e] = fmaf(__int_as_float(o[e]), tv, acc[d][e]);
            if constexpr (TOK) {
                o = init;
#pragma unroll
                for (int j = 0; j < 4; j++)
                    o = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, frag(lv + (d * 16 + r) * SV + j * 16 + h8), false, pl[j], o, false);
#pragma unroll
                for (int e = 0; e < 8; e++) acc[d][e] = fmaf(__int_as_float(o[e]), tv * (1.0f / 256.0f), acc[d][e]);
            }
            if (d & 1) __builtin_amdgcn_sched_barrier(0);
        }
        o_bias = fmaf(kF, TOK ? tv * (257.0f / 256.0f) : tv, o_bias);
        if (TOK || (it & 7) == 7 || it == nimg - 1) {
#pragma unroll
            for (int d = 0; d < 8; d++)
#pragma unroll
                for (int e = 0; e < 8; e++) acc[d][e] -= o_bias;
            o_bias = 0.0f;
        }
    };
    fetch(0);
    auto step = [&](int it, auto tokc) {
        __syncthreads();
        stg();
        __syncthreads();
        if (it + 1 < iters) fetch(it + 1);
        __builtin_amdgcn_sched_barrier(0);
        body(it, tokc);
    };
    for (int it = 0; it < nimg; it++) step(it, std::false_type{});
    for (int it = nimg; it < iters; it++) step(it, std::true_type{});
    d_run += lane_xor<16>(d_run);
    if (qi >= Sq) return;
    const float inv = 0.125f / d_run, sg = h8 ? -1.0f : 1.0f;
    uint16_t* Or = O + h * oH + qi * oS;
#pragma unroll
    for (int d = 0; d < 8; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const float y = acc[d][e] * inv;
            acc[d][e] = fmaf(y, sg, lane_xor<16>(y));
        }
#pragma unroll
    for (int b = 1; b < 8; b <<= 1)
#pragma unroll
        for (int d = 0; d < 8; d++)
#pragma unroll
            for (int e = 0; e < 8; e++)
                if (!(e & b)) {
                    float y = acc[d][e], z = acc[d][e | b];
                    acc[d][e] = y + z;
                    acc[d][e | b] = y - z;
                }
#pragma unroll
    for (int b = 1; b < 4; b <<= 1)
#pragma unroll
        for (int d = 0; d < 8; d++)
            if (!(d & b))
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    float y = acc[d][e], z = acc[d | b][e];
                    acc[d][e] = y + z;
                    acc[d | b][e] = y - z;
                }
#pragma unroll
    for (int d = 0; d < 8; d++) {
        uint16_t o[8];
#pragma unroll
        for (int e = 0; e < 8; e++) o[e] = float_to_bf16_rn(acc[d][e]);
        v4u p;
        __builtin_memcpy(&p, o, 16);
        *reinterpret_cast<v4u*>(Or + d * 16 + h8) = p;
    }
}

}  // namespace int8

// BF16 q [H, S, 128], already normalized and rotated by RoPE -> Q [H, S, 128], sQ [H, S]
inline void int8_attention_prep_q(const uint16_t* q, uint8_t* Q, float* sQ, int H, int S, hipStream_t stream = 0) {
    int8::quantize_qk_kernel<false><<<dim3((S + 15) / 16, H), 512, 0, stream>>>(q, (size_t)S * 128, 128, Q, sQ, S, S);
}
// BF16 k, v [H, S, 128] -> K [H, SP, 128], sK [H, SP / 16], V [H, 128, SP], SP = S rounded up to 64.
// per_token: sV [2 * H, SP] (text operand). Otherwise sV [H, SP / 64] and S must be a multiple of 64 (image operand).
inline void int8_attention_prep_kv(const uint16_t* k, const uint16_t* v, uint8_t* K, float* sK, uint8_t* V, float* sV,
                                   int H, int S, bool per_token, hipStream_t stream = 0) {
    const int SP = (S + 63) / 64 * 64;
    const size_t sH = (size_t)S * 128;
    int8::quantize_qk_kernel<true><<<dim3(SP / 16, H), 512, 0, stream>>>(k, sH, 128, K, sK, S, SP);
    if (per_token)
        int8::quantize_v_kernel<true><<<dim3(SP / 64, H), 256, 0, stream>>>(v, sH, 128, V, sV, H, S, SP);
    else
        int8::quantize_v_kernel<false><<<dim3(SP / 64, H), 256, 0, stream>>>(v, sH, 128, V, sV, H, S, SP);
}
// Q attends to M image keys (K, sK, V, sV) and TP padded text keys (K2, sK2, V2, sV2); either set may be empty.
// O BF16: [S, H * 128] when token_major, else [H, S, 128].
inline void int8_attention(const uint8_t* Q, const float* sQ, const uint8_t* K, const float* sK, const uint8_t* V,
                           const float* sV, const uint8_t* K2, const float* sK2, const uint8_t* V2, const float* sV2,
                           uint16_t* O, int H, int S, int M, int TP, bool token_major, hipStream_t stream = 0) {
    int8::attention_kernel<<<dim3((S + 127) / 128, H), 256, 0, stream>>>(
        Q, sQ, K, sK, V, sV, K2, sK2, V2, sV2, O, token_major ? 128 : (size_t)S * 128,
        token_major ? (size_t)H * 128 : 128, H, S, M, TP, 0.08838834764831845f);
}
}  // namespace rdna4
