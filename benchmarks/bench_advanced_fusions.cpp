// ============================================================================
// bench_advanced_fusions.cpp — Verification & Fused-vs-Unfused Benchmark Suite
// for Advanced Mega-Fusions Levels 7 through 11 on AMD RDNA 4 (gfx1200)
//
// Tests:
//   L07: 07_gemm_gated_deltanet_proj.hpp     (Qwen4-35B Gated DeltaNet 4-in-1)
//   L08: 08_gemm_qk_norm_rope_fp8_quant.hpp  (5-in-1 FlashAttn-FP8 QKV Prep)
//   L09: 09_moe_router_topk_softmax.hpp      (4-in-1 MoE Router GEMM+Top-K)
//   L10: 10_moe_grouped_expert_swiglu.hpp    (Single-Launch Grouped MoE SwiGLU)
//   L11: 11_flash_attention_rdna4.hpp        (Native RDNA 4 WMMA FlashAttn-2)
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

#include "rdna4/gemm_base.hpp"
#include "rdna4/07_gemm_gated_deltanet_proj.hpp"
#include "rdna4/08_gemm_qk_norm_rope_fp8_quant.hpp"
#include "rdna4/09_moe_router_topk_softmax.hpp"
#include "rdna4/10_moe_grouped_expert_swiglu.hpp"
#include "rdna4/11_flash_attention_rdna4.hpp"

#define HIP_CHECK(x) do { hipError_t err_ = (x); if (err_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); exit(1); } } while(0)

using namespace rdna4;

// ---- Host helpers ----
static inline uint16_t host_f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
static inline float host_bf162f(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f; memcpy(&f, &u, 4); return f;
}
static inline float host_e4m3_to_f(uint8_t x) {
    int s = (x >> 7) & 1, e = (x >> 3) & 15, m = x & 7;
    if (e == 15 && m == 7) return 0.0f;
    float v = (e == 0) ? ldexpf((float)m / 8.0f, -6) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return s ? -v : v;
}
static inline uint8_t host_f_to_e4m3(float f) {
    if (f == 0.0f) return 0;
    uint8_t s = (f < 0) ? 0x80 : 0;
    float af = fabsf(f); if (af > 448.0f) af = 448.0f;
    uint8_t best = 0; float best_err = 1e30f;
    for (int code = 0; code < 127; code++) {
        float val = host_e4m3_to_f((uint8_t)code);
        float err = fabsf(val - af);
        if (err < best_err) { best_err = err; best = (uint8_t)code; }
    }
    return s | best;
}
static inline uint8_t host_f_to_e2m1(float x) {
    uint8_t s = (x < 0.0f) ? 8u : 0u; float ax = fabsf(x);
    uint8_t c = (ax < 0.25f) ? 0 : (ax < 0.75f) ? 1 : (ax < 1.25f) ? 2 : (ax < 1.75f) ? 3
              : (ax < 2.50f) ? 4 : (ax < 3.50f) ? 5 : (ax < 5.00f) ? 6 : 7;
    return s | c;
}
static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}
static inline float rand_u(uint32_t& s, float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32(s) & 0xFFFFFFu) / 16777216.0f);
}

template <typename Fn>
double bench_ms(Fn&& fn, int warmup = 3, int iters = 15) {
    for (int i = 0; i < warmup; i++) fn();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> times(iters);
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
    for (int i = 0; i < iters; i++) {
        HIP_CHECK(hipEventRecord(s));
        fn();
        HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e));
        HIP_CHECK(hipEventElapsedTime(&times[i], s, e));
    }
    HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
    std::sort(times.begin(), times.end());
    return (double)times[iters / 2];
}

static double calc_rel_l2_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double fa = host_bf162f(a[i]), fb = host_bf162f(b[i]);
        double d = fa - fb; num += d * d; den += fb * fb;
    }
    return sqrt(num / (den + 1e-30));
}
static double calc_rel_l2_f32(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i]; num += d * d; den += (double)b[i] * (double)b[i];
    }
    return sqrt(num / (den + 1e-30));
}
static void dequant_fp8_1x128(const uint8_t* data, const float* scale, float* out, int M, int N) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            out[(size_t)m * N + n] = host_e4m3_to_f(data[(size_t)m * N + n]) * scale[(size_t)(n >> 7) * M + m];
}

// ============================================================================
// Standalone Unfused Baseline Kernels for L07..L11
// ============================================================================
__global__ void unfused_bias_silu(uint16_t* X, const uint16_t* bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)M * N) {
        int col = (int)(idx % N);
        float v = bf16_to_float(X[idx]) + (bias ? bf16_to_float(bias[col]) : 0.0f);
        X[idx] = float_to_bf16_rn(apply_act<Activation::SiLU>(v));
    }
}

__global__ void unfused_qk_l2norm(uint16_t* X, const uint16_t* qsc, const uint16_t* ksc,
                                  int M, int N, int q_cols, int k_cols, float eps) {
    int m = blockIdx.y, head = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int bn = head * 128;
    if (m >= M || bn >= q_cols + k_cols) return;
    const uint16_t* sc = (bn < q_cols) ? qsc : ksc;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * N + bn + lane * 4 + k]);
    float inv = rsqrtf(wave32_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]) + eps);
    for (int k = 0; k < 4; k++) {
        float s = sc ? bf16_to_float(sc[lane * 4 + k]) : 1.0f;
        X[(size_t)m * N + bn + lane * 4 + k] = float_to_bf16_rn(v[k] * inv * s);
    }
}

__global__ void unfused_qk_rmsnorm(uint16_t* X, const uint16_t* qw, const uint16_t* kw,
                                   int M, int N, int q_cols, int k_cols, float eps) {
    int m = blockIdx.y, head = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int bn = head * 128;
    if (m >= M || bn >= q_cols + k_cols) return;
    const uint16_t* w = (bn < q_cols) ? qw : kw;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * N + bn + lane * 4 + k]);
    float inv = rsqrtf(wave32_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]) * (1.0f / 128.0f) + eps);
    for (int k = 0; k < 4; k++) {
        float g = w ? bf16_to_float(w[lane * 4 + k]) : 1.0f;
        X[(size_t)m * N + bn + lane * 4 + k] = float_to_bf16_rn(v[k] * inv * g);
    }
}

__global__ void unfused_rope_interleaved(uint16_t* X, const float* ct, const float* st,
                                         int M, int N, int q_cols, int k_cols) {
    int m = blockIdx.y, head = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int bn = head * 128;
    if (m >= M || bn >= q_cols + k_cols) return;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * N + bn + lane * 4 + k]);
    const float* cr = ct + (size_t)m * 64, *sr = st + (size_t)m * 64;
    int p0 = lane * 2;
    { float c = cr[p0], s = sr[p0], x0 = v[0], x1 = v[1]; v[0] = fmaf(x0, c, -x1 * s); v[1] = fmaf(x1, c, x0 * s); }
    { float c = cr[p0+1], s = sr[p0+1], x2 = v[2], x3 = v[3]; v[2] = fmaf(x2, c, -x3 * s); v[3] = fmaf(x3, c, x2 * s); }
    for (int k = 0; k < 4; k++) X[(size_t)m * N + bn + lane * 4 + k] = float_to_bf16_rn(v[k]);
}

template <int HAD_SIZE>
__global__ void unfused_fwht(const uint16_t* X, uint16_t* Y, int M, int N, int active_cols) {
    int m = blockIdx.y, blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int col0 = blk * 128 + lane * 4;
    if (m >= M || col0 >= N) return;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * N + col0 + k]);
    if (blk * 128 < active_cols) wave32_fwht_4f<HAD_SIZE>(v, lane);
    for (int k = 0; k < 4; k++) Y[(size_t)m * N + col0 + k] = float_to_bf16_rn(v[k]);
}

__global__ void unfused_quant_fp8_1x128(const uint16_t* X, uint8_t* out_fp8, float* out_scale, int M, int N) {
    int m = blockIdx.y, blk = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int col0 = blk * 128 + lane * 4;
    if (m >= M || col0 >= N) return;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * N + col0 + k]);
    float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float scale = fmaxf(wave32_max(lamax) * (1.0f / 448.0f), 1e-12f);
    float inv_s = 1.0f / scale;
    uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
    uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
    *reinterpret_cast<uint32_t*>(out_fp8 + (size_t)m * N + col0) = (uint32_t)p01 | ((uint32_t)p23 << 16);
    if (lane == 0) out_scale[(size_t)blk * M + m] = scale;
}

template <int ELEMS_PER_LANE, RouterAct RACT, int TOP_K>
__global__ void unfused_router_act_topk(const uint16_t* logits, const float* bias,
                                        int32_t* ids, float* weights, int M, int E) {
    int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= M) return;
    float v[ELEMS_PER_LANE], sb[ELEMS_PER_LANE];
    for (int k = 0; k < ELEMS_PER_LANE; k++) {
        v[k]  = bf16_to_float(logits[(size_t)m * E + lane * ELEMS_PER_LANE + k]);
        sb[k] = bias ? bias[lane * ELEMS_PER_LANE + k] : 0.0f;
    }
    rdna4::detail::wave32_router_topk_row<ELEMS_PER_LANE, RACT, TOP_K, true>(
        v, sb, lane, ids + (size_t)m * TOP_K, weights + (size_t)m * TOP_K);
}

__global__ void unfused_swiglu(const uint16_t* G, const uint16_t* U, uint16_t* Y, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)M * N) {
        Y[idx] = float_to_bf16_rn(apply_act<Activation::SiLU>(bf16_to_float(G[idx])) * bf16_to_float(U[idx]));
    }
}

// Unfused Attention baselines: Scale+Mask+Softmax on materialized [S, S] BF16 + V transpose
template <bool CAUSAL>
__global__ void unfused_attn_softmax_bf16(uint16_t* S_mat, int S, float sm_scale) {
    __shared__ float sRed[8];
    int row = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint16_t* sr = S_mat + (size_t)row * S;
    float lmax = -1e30f;
    for (int c = tid; c < S; c += 256) {
        float v = (CAUSAL && c > row) ? -1e30f : (bf16_to_float(sr[c]) * sm_scale);
        lmax = fmaxf(lmax, v);
    }
    float wm = wave32_max(lmax);
    if (lane == 0) sRed[wid] = wm;
    __syncthreads();
    float rmax = sRed[0]; for (int w = 1; w < 8; w++) rmax = fmaxf(rmax, sRed[w]);
    float lsum = 0.0f;
    for (int c = tid; c < S; c += 256) {
        float v = (CAUSAL && c > row) ? -1e30f : (bf16_to_float(sr[c]) * sm_scale);
        lsum += (v > -1e20f) ? __expf(v - rmax) : 0.0f;
    }
    float ws = wave32_sum(lsum);
    if (lane == 0) sRed[wid] = ws;
    __syncthreads();
    float rsum = 0.0f; for (int w = 0; w < 8; w++) rsum += sRed[w];
    float inv = 1.0f / (rsum + 1e-12f);
    for (int c = tid; c < S; c += 256) {
        float v = (CAUSAL && c > row) ? -1e30f : (bf16_to_float(sr[c]) * sm_scale);
        float p = (v > -1e20f) ? (__expf(v - rmax) * inv) : 0.0f;
        sr[c] = float_to_bf16_rn(p);
    }
}

__global__ void transpose_sd_to_ds(const uint16_t* V, uint16_t* Vt, int S, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < S * D) {
        int s = idx / D, d = idx % D;
        Vt[(size_t)d * S + s] = V[idx];
    }
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("====================================================================================================\n");
    printf("  rdna4_kernels — Advanced Mega-Fusion Suite (Levels 7..11) on %s (%s)\n",
           prop.name, prop.gcnArchName);
    printf("====================================================================================================\n\n");

    int total_pass = 0, total_tests = 0;
    auto record = [&](const char* name, double rel_l2, double tol, double unfused_ms, double fused_ms,
                      double eff_metric, const char* unit) {
        bool ok = (rel_l2 < tol) && !std::isnan(rel_l2);
        total_tests++; if (ok) total_pass++;
        printf("  %-44s | relL2=%.5f [%s] | Unfused=%6.3f ms | Fused=%6.3f ms | %4.2fx | %6.2f %s\n",
               name, rel_l2, ok ? "PASS" : "FAIL", unfused_ms, fused_ms,
               unfused_ms / fused_ms, eff_metric, unit);
    };

    const int MAX_M = 4096, MAX_N = 9216, MAX_K = 4096;
    uint32_t rng = 0x2026BEEFu;

    std::vector<uint16_t> hA_bf16((size_t)MAX_M * MAX_K), hB_bf16((size_t)MAX_N * MAX_K);
    std::vector<uint8_t>  hA_fp8((size_t)MAX_M * MAX_K),  hB_fp8((size_t)MAX_N * MAX_K);
    std::vector<uint8_t>  hA_fp4((size_t)MAX_M * (MAX_K/2)), hSA((size_t)MAX_M * (MAX_K/16));
    std::vector<uint8_t>  hB_fp4((size_t)MAX_N * (MAX_K/2)), hSB((size_t)MAX_N * (MAX_K/16));
    std::vector<uint16_t> hBias(MAX_N), hQN(128), hKN(128);
    std::vector<float>    hCos((size_t)MAX_M * 64), hSin((size_t)MAX_M * 64), hRouterBias(256);

    for (size_t i = 0; i < hA_bf16.size(); i++) { float v = rand_u(rng, -0.35f, 0.35f); hA_bf16[i] = host_f2bf16(v); hA_fp8[i] = host_f_to_e4m3(v); }
    for (size_t i = 0; i < hB_bf16.size(); i++) { float v = rand_u(rng, -0.35f, 0.35f); hB_bf16[i] = host_f2bf16(v); hB_fp8[i] = host_f_to_e4m3(v); }
    for (size_t i = 0; i < hA_fp4.size(); i++) hA_fp4[i] = host_f_to_e2m1(rand_u(rng,-3,3)) | (host_f_to_e2m1(rand_u(rng,-3,3)) << 4);
    for (size_t i = 0; i < hB_fp4.size(); i++) hB_fp4[i] = host_f_to_e2m1(rand_u(rng,-3,3)) | (host_f_to_e2m1(rand_u(rng,-3,3)) << 4);
    for (size_t i = 0; i < hSA.size(); i++) hSA[i] = host_f_to_e4m3(rand_u(rng, 0.08f, 0.25f));
    for (size_t i = 0; i < hSB.size(); i++) hSB[i] = host_f_to_e4m3(rand_u(rng, 0.08f, 0.25f));
    for (size_t i = 0; i < hBias.size(); i++) hBias[i] = host_f2bf16(rand_u(rng, -0.3f, 0.3f));
    for (int i = 0; i < 128; i++) { hQN[i] = host_f2bf16(rand_u(rng, 0.8f, 1.2f)); hKN[i] = host_f2bf16(rand_u(rng, 0.8f, 1.2f)); }
    for (int i = 0; i < 256; i++) hRouterBias[i] = rand_u(rng, -0.05f, 0.05f);
    for (int m = 0; m < MAX_M; m++)
        for (int p = 0; p < 64; p++) {
            float th = (float)(m + 1) * powf(10000.0f, -2.0f * p / 128.0f);
            hCos[(size_t)m * 64 + p] = cosf(th); hSin[(size_t)m * 64 + p] = sinf(th);
        }

    uint16_t *dA_bf16, *dB_bf16, *dBias, *dQN, *dKN, *dOutF, *dOutU, *dTmp1, *dTmp2;
    uint8_t  *dA_fp8, *dB_fp8, *dA_fp4, *dSA, *dB_fp4, *dSB, *dFP8_F, *dFP8_U;
    float    *dCos, *dSin, *dRBias, *dSc_F, *dSc_U, *dW_F, *dW_U;
    int32_t  *dIds_F, *dIds_U;

    HIP_CHECK(hipMalloc(&dA_bf16, hA_bf16.size()*2)); HIP_CHECK(hipMalloc(&dB_bf16, hB_bf16.size()*2));
    HIP_CHECK(hipMalloc(&dA_fp8,  hA_fp8.size()));    HIP_CHECK(hipMalloc(&dB_fp8,  hB_fp8.size()));
    HIP_CHECK(hipMalloc(&dA_fp4,  hA_fp4.size()));    HIP_CHECK(hipMalloc(&dSA,     hSA.size()));
    HIP_CHECK(hipMalloc(&dB_fp4,  hB_fp4.size()));    HIP_CHECK(hipMalloc(&dSB,     hSB.size()));
    HIP_CHECK(hipMalloc(&dBias,   hBias.size()*2));   HIP_CHECK(hipMalloc(&dQN, 256)); HIP_CHECK(hipMalloc(&dKN, 256));
    HIP_CHECK(hipMalloc(&dCos,    hCos.size()*4));    HIP_CHECK(hipMalloc(&dSin, hSin.size()*4));
    HIP_CHECK(hipMalloc(&dRBias,  256*4));
    HIP_CHECK(hipMalloc(&dOutF,   (size_t)MAX_M*MAX_N*2)); HIP_CHECK(hipMalloc(&dOutU, (size_t)MAX_M*MAX_N*2));
    HIP_CHECK(hipMalloc(&dTmp1,   (size_t)MAX_M*MAX_N*2)); HIP_CHECK(hipMalloc(&dTmp2, (size_t)MAX_M*MAX_N*2));
    HIP_CHECK(hipMalloc(&dFP8_F,  (size_t)MAX_M*MAX_N));   HIP_CHECK(hipMalloc(&dFP8_U,(size_t)MAX_M*MAX_N));
    HIP_CHECK(hipMalloc(&dSc_F,   (size_t)MAX_M*(MAX_N/128)*4)); HIP_CHECK(hipMalloc(&dSc_U,(size_t)MAX_M*(MAX_N/128)*4));
    HIP_CHECK(hipMalloc(&dIds_F,  MAX_M*8*4)); HIP_CHECK(hipMalloc(&dIds_U, MAX_M*8*4));
    HIP_CHECK(hipMalloc(&dW_F,    MAX_M*8*4)); HIP_CHECK(hipMalloc(&dW_U,   MAX_M*8*4));

    HIP_CHECK(hipMemcpy(dA_bf16, hA_bf16.data(), hA_bf16.size()*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB_bf16, hB_bf16.data(), hB_bf16.size()*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA_fp8,  hA_fp8.data(),  hA_fp8.size(),    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB_fp8,  hB_fp8.data(),  hB_fp8.size(),    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA_fp4,  hA_fp4.data(),  hA_fp4.size(),    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSA,     hSA.data(),     hSA.size(),       hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB_fp4,  hB_fp4.data(),  hB_fp4.size(),    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSB,     hSB.data(),     hSB.size(),       hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dBias,   hBias.data(),   hBias.size()*2,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dQN,     hQN.data(),     256,              hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dKN,     hKN.data(),     256,              hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dCos,    hCos.data(),    hCos.size()*4,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSin,    hSin.data(),    hSin.size()*4,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dRBias,  hRouterBias.data(), 256*4,        hipMemcpyHostToDevice));

    std::vector<uint16_t> hOutF((size_t)MAX_M * MAX_N), hOutU((size_t)MAX_M * MAX_N);

    // ========================================================================
    // LEVEL 7: Gated DeltaNet 4-in-1 Projection (Qwen4-35B-A3B — 75% of layers!)
    // ========================================================================
    printf("--- [Level 7] 07_gemm_gated_deltanet_proj.hpp (Qwen4-35B: 4096 x 6144 x 3072) ---\n");
    {
        int M = 4096, N = 6144, K = 3072, q_cols = 1024, k_cols = 1024, v_cols = 2048;
        double flops = 2.0 * M * N * K;
        int blk = ((size_t)M * N + 255) / 256;
        dim3 g_qk(((q_cols + k_cols) / 128 + 7) / 8, M);
        dim3 g_all((N / 128 + 7) / 8, M);

        // BF16: GEMM + Bias + SiLU(Q,K,V,Z) + L2Norm(Q,K) + H128(Q,K)
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16, dTmp1, M, N, K);
            unfused_bias_silu<<<blk, 256>>>(dTmp1, dBias, M, N);
            unfused_qk_l2norm<<<g_qk, 256>>>(dTmp1, dQN, dKN, M, N, q_cols, k_cols, 1e-6f);
            unfused_fwht<128><<<g_all, 256>>>(dTmp1, dOutU, M, N, q_cols + k_cols);
        });
        double f_ms = bench_ms([&]{
            gemm_gated_deltanet_proj_bf16<true, Activation::SiLU, 128>(
                dA_bf16, dB_bf16, dBias, dQN, dKN, dOutF, M, N, K, q_cols, k_cols, v_cols, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutF, (size_t)M*N*2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutU, (size_t)M*N*2, hipMemcpyDeviceToHost));
        record("L7-BF16  DeltaNet QKVZ+SiLU+L2+H128", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M*N),
               1e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // FP8
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8, dTmp1, M, N, K);
            unfused_bias_silu<<<blk, 256>>>(dTmp1, dBias, M, N);
            unfused_qk_l2norm<<<g_qk, 256>>>(dTmp1, dQN, dKN, M, N, q_cols, k_cols, 1e-6f);
            unfused_fwht<128><<<g_all, 256>>>(dTmp1, dOutU, M, N, q_cols + k_cols);
        });
        f_ms = bench_ms([&]{
            gemm_gated_deltanet_proj_fp8<true, Activation::SiLU, 128>(
                dA_fp8, dB_fp8, dBias, dQN, dKN, dOutF, M, N, K, q_cols, k_cols, v_cols, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutF, (size_t)M*N*2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutU, (size_t)M*N*2, hipMemcpyDeviceToHost));
        record("L7-FP8   DeltaNet QKVZ+SiLU+L2+H128", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M*N),
               1e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // NVFP4
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_nvfp4(dA_fp4, dB_fp4, dSA, dSB, dTmp1, M, N, K, 1.0f);
            unfused_bias_silu<<<blk, 256>>>(dTmp1, dBias, M, N);
            unfused_qk_l2norm<<<g_qk, 256>>>(dTmp1, dQN, dKN, M, N, q_cols, k_cols, 1e-6f);
            unfused_fwht<128><<<g_all, 256>>>(dTmp1, dOutU, M, N, q_cols + k_cols);
        });
        f_ms = bench_ms([&]{
            gemm_gated_deltanet_proj_nvfp4<true, Activation::SiLU, 128>(
                dA_fp4, dSA, dB_fp4, dSB, dBias, dQN, dKN, dOutF, M, N, K, 1.0f, q_cols, k_cols, v_cols, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutF, (size_t)M*N*2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutU, (size_t)M*N*2, hipMemcpyDeviceToHost));
        record("L7-NVFP4 DeltaNet QKVZ+SiLU+L2+H128", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M*N),
               1e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");
    }

    // ========================================================================
    // LEVEL 8: 5-in-1 FlashAttention-FP8 / SageAttention QKV Prep
    // ========================================================================
    printf("\n--- [Level 8] 08_gemm_qk_norm_rope_fp8_quant.hpp (5-in-1 QKV->FP8, 4096 x 9216 x 3072) ---\n");
    {
        int M = 4096, N = 9216, K = 3072, q_cols = 3072, k_cols = 3072;
        double flops = 2.0 * M * N * K;
        dim3 g_qk(((q_cols + k_cols) / 128 + 7) / 8, M);
        dim3 g_all((N / 128 + 7) / 8, M);
        std::vector<uint8_t> hQF((size_t)M*N), hQU((size_t)M*N);
        std::vector<float>   hSF((size_t)M*(N/128)), hSU((size_t)M*(N/128)), hDF((size_t)M*N), hDU((size_t)M*N);

        // BF16 -> 5-in-1 -> Per-Head FP8
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16, dTmp1, M, N, K);
            unfused_qk_rmsnorm<<<g_qk, 256>>>(dTmp1, dQN, dKN, M, N, q_cols, k_cols, 1e-6f);
            unfused_rope_interleaved<<<g_qk, 256>>>(dTmp1, dCos, dSin, M, N, q_cols, k_cols);
            unfused_fwht<128><<<g_all, 256>>>(dTmp1, dTmp2, M, N, q_cols + k_cols);
            unfused_quant_fp8_1x128<<<g_all, 256>>>(dTmp2, dFP8_U, dSc_U, M, N);
        });
        double f_ms = bench_ms([&]{
            gemm_qk_norm_rope_fp8_quant_bf16<RopeStyle::Interleaved, 128>(
                dA_bf16, dB_bf16, dQN, dKN, dCos, dSin, dFP8_F, dSc_F, M, N, K, q_cols, k_cols, 128, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hQF.data(), dFP8_F, hQF.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hQU.data(), dFP8_U, hQU.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSF.data(), dSc_F,  hSF.size()*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSU.data(), dSc_U,  hSU.size()*4, hipMemcpyDeviceToHost));
        dequant_fp8_1x128(hQF.data(), hSF.data(), hDF.data(), M, N);
        dequant_fp8_1x128(hQU.data(), hSU.data(), hDU.data(), M, N);
        record("L8-BF16  5-in-1 QKV+RMS+RoPE+H128->FP8", calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)M*N),
               2e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // FP8 -> 5-in-1 -> Per-Head FP8
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8, dTmp1, M, N, K);
            unfused_qk_rmsnorm<<<g_qk, 256>>>(dTmp1, dQN, dKN, M, N, q_cols, k_cols, 1e-6f);
            unfused_rope_interleaved<<<g_qk, 256>>>(dTmp1, dCos, dSin, M, N, q_cols, k_cols);
            unfused_fwht<128><<<g_all, 256>>>(dTmp1, dTmp2, M, N, q_cols + k_cols);
            unfused_quant_fp8_1x128<<<g_all, 256>>>(dTmp2, dFP8_U, dSc_U, M, N);
        });
        f_ms = bench_ms([&]{
            gemm_qk_norm_rope_fp8_quant_fp8<RopeStyle::Interleaved, 128>(
                dA_fp8, dB_fp8, dQN, dKN, dCos, dSin, dFP8_F, dSc_F, M, N, K, q_cols, k_cols, 128, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hQF.data(), dFP8_F, hQF.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hQU.data(), dFP8_U, hQU.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSF.data(), dSc_F,  hSF.size()*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSU.data(), dSc_U,  hSU.size()*4, hipMemcpyDeviceToHost));
        dequant_fp8_1x128(hQF.data(), hSF.data(), hDF.data(), M, N);
        dequant_fp8_1x128(hQU.data(), hSU.data(), hDU.data(), M, N);
        record("L8-FP8   5-in-1 QKV+RMS+RoPE+H128->FP8", calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)M*N),
               2e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");
    }

    // ========================================================================
    // LEVEL 9: 4-in-1 MoE Router GEMM + Softmax/Sigmoid + Top-K + Renorm
    // ========================================================================
    printf("\n--- [Level 9] 09_moe_router_topk_softmax.hpp (Inkling-2 E=128 & Qwen4 E=256, Top-8) ---\n");
    {
        std::vector<int32_t> hIF(MAX_M*8), hIU(MAX_M*8);
        std::vector<float>   hWF(MAX_M*8), hWU(MAX_M*8);

        // Inkling-2-Mini: M=4096, E=128, K=3072, Sigmoid + AuxBias + Top-8 + Renorm
        int M = 4096, E1 = 128, K1 = 3072;
        double flops1 = 2.0 * M * E1 * K1;
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16, dTmp1, M, E1, K1);
            unfused_router_act_topk<4, RouterAct::Sigmoid, 8><<<(M+7)/8, 256>>>(dTmp1, dRBias, dIds_U, dW_U, M, E1);
        });
        double f_ms = bench_ms([&]{
            moe_router_topk_bf16<128, RouterAct::Sigmoid, 8, true>(dA_bf16, dB_bf16, dRBias, dIds_F, dW_F, M, K1);
        });
        HIP_CHECK(hipMemcpy(hIF.data(), dIds_F, M*8*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hIU.data(), dIds_U, M*8*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hWF.data(), dW_F,   M*8*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hWU.data(), dW_U,   M*8*4, hipMemcpyDeviceToHost));
        record("L9-BF16  Router E=128 Sigmoid+Top8", calc_rel_l2_f32(hWF.data(), hWU.data(), M*8),
               5e-3, u_ms, f_ms, flops1 / (f_ms * 1e9), "TFLOPS");

        // Qwen4-35B-A3B: M=4096, E=256, K=4096, Softmax + Top-8 + Renorm (BF16 & FP8)
        int E2 = 256, K2 = 4096;
        double flops2 = 2.0 * M * E2 * K2;
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16, dTmp1, M, E2, K2);
            unfused_router_act_topk<8, RouterAct::Softmax, 8><<<(M+7)/8, 256>>>(dTmp1, nullptr, dIds_U, dW_U, M, E2);
        });
        f_ms = bench_ms([&]{
            moe_router_topk_bf16<256, RouterAct::Softmax, 8, true>(dA_bf16, dB_bf16, nullptr, dIds_F, dW_F, M, K2);
        });
        HIP_CHECK(hipMemcpy(hWF.data(), dW_F, M*8*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hWU.data(), dW_U, M*8*4, hipMemcpyDeviceToHost));
        record("L9-BF16  Router E=256 Softmax+Top8", calc_rel_l2_f32(hWF.data(), hWU.data(), M*8),
               1e-2, u_ms, f_ms, flops2 / (f_ms * 1e9), "TFLOPS");

        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8, dTmp1, M, E2, K2);
            unfused_router_act_topk<8, RouterAct::Softmax, 8><<<(M+7)/8, 256>>>(dTmp1, nullptr, dIds_U, dW_U, M, E2);
        });
        f_ms = bench_ms([&]{
            moe_router_topk_fp8_e256<RouterAct::Softmax, 8, true>(dA_fp8, dB_fp8, nullptr, dIds_F, dW_F, M, K2);
        });
        HIP_CHECK(hipMemcpy(hWF.data(), dW_F, M*8*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hWU.data(), dW_U, M*8*4, hipMemcpyDeviceToHost));
        record("L9-FP8   Router E=256 Softmax+Top8", calc_rel_l2_f32(hWF.data(), hWU.data(), M*8),
               1e-2, u_ms, f_ms, flops2 / (f_ms * 1e9), "TFLOPS");
    }

    // ========================================================================
    // LEVEL 10: Single-Launch Grouped MoE Expert Dual-GEMM SwiGLU + H128 + FP8
    // ========================================================================
    printf("\n--- [Level 10] 10_moe_grouped_expert_swiglu.hpp (64 Active Experts, 4096 tok, N=1024, K=2048) ---\n");
    {
        // Realistic Qwen4-35B / Inkling-2-Mini MoE layer: 64 active experts, total 4096 routed tokens (avg 64 tok/expert)
        int E_act = 64, N_e = 1024, K_e = 2048;
        std::vector<int> offsets(E_act + 1, 0);
        for (int e = 0; e < E_act; e++) {
            // Varying realistic token counts per expert: 32..96 (avg 64 -> total 4096 tokens!)
            int cnt = 32 + ((e * 17) % 65);
            offsets[e + 1] = offsets[e] + cnt;
        }
        int tot_tok = offsets[E_act];
        auto h_tiles64  = build_moe_tile_schedule(offsets.data(), E_act, N_e, 64);
        auto h_tiles128 = build_moe_tile_schedule(offsets.data(), E_act, N_e, 128);
        MoeTileDesc *d_tiles64, *d_tiles128;
        HIP_CHECK(hipMalloc(&d_tiles64,  h_tiles64.size()  * sizeof(MoeTileDesc)));
        HIP_CHECK(hipMalloc(&d_tiles128, h_tiles128.size() * sizeof(MoeTileDesc)));
        HIP_CHECK(hipMemcpy(d_tiles64,  h_tiles64.data(),  h_tiles64.size()  * sizeof(MoeTileDesc), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tiles128, h_tiles128.data(), h_tiles128.size() * sizeof(MoeTileDesc), hipMemcpyHostToDevice));

        // Allocate expert weights [E_act, N_e, K_e] in BF16 and FP8
        size_t w_elems = (size_t)E_act * N_e * K_e; // 64*1024*2048 = 134M elems (268MB BF16, 134MB FP8)
        uint16_t *dWg_bf16, *dWu_bf16;
        uint8_t  *dWg_fp8,  *dWu_fp8;
        HIP_CHECK(hipMalloc(&dWg_bf16, w_elems * 2)); HIP_CHECK(hipMalloc(&dWu_bf16, w_elems * 2));
        HIP_CHECK(hipMalloc(&dWg_fp8,  w_elems));     HIP_CHECK(hipMalloc(&dWu_fp8,  w_elems));
        // Fill cleanly from dB_bf16 / dB_fp8 via tiled D2D copy
        size_t chunk = (size_t)N_e * K_e;
        for (int e = 0; e < E_act; e++) {
            size_t src_off = (size_t)((e % 4) * 128) * K_e;
            HIP_CHECK(hipMemcpy(dWg_bf16 + (size_t)e * chunk, dB_bf16 + src_off, chunk * 2, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(dWu_bf16 + (size_t)e * chunk, dB_bf16 + src_off + 64 * K_e, chunk * 2, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(dWg_fp8  + (size_t)e * chunk, dB_fp8  + src_off, chunk, hipMemcpyDeviceToDevice));
            HIP_CHECK(hipMemcpy(dWu_fp8  + (size_t)e * chunk, dB_fp8  + src_off + 64 * K_e, chunk, hipMemcpyDeviceToDevice));
        }

        double flops = 4.0 * tot_tok * N_e * K_e;
        std::vector<uint8_t> hQF((size_t)tot_tok * N_e), hQU((size_t)tot_tok * N_e);
        std::vector<float>   hSF((size_t)tot_tok * (N_e/128)), hSU((size_t)tot_tok * (N_e/128));
        std::vector<float>   hDF((size_t)tot_tok * N_e), hDU((size_t)tot_tok * N_e);

        // BF16 Grouped vs 64x5 = 320 separate launches!
        double u_ms = bench_ms([&]{
            for (int e = 0; e < E_act; e++) {
                int st = offsets[e], cnt = offsets[e+1] - st;
                rocm_gemm::gemm_bf16(dA_bf16 + (size_t)st*K_e, dWg_bf16 + (size_t)e*chunk, dTmp1 + (size_t)st*N_e, cnt, N_e, K_e);
                rocm_gemm::gemm_bf16(dA_bf16 + (size_t)st*K_e, dWu_bf16 + (size_t)e*chunk, dTmp2 + (size_t)st*N_e, cnt, N_e, K_e);
            }
            int blk = ((size_t)tot_tok * N_e + 255) / 256;
            dim3 gb((N_e/128 + 7)/8, tot_tok);
            unfused_swiglu<<<blk, 256>>>(dTmp1, dTmp2, dOutU, tot_tok, N_e);
            unfused_fwht<128><<<gb, 256>>>(dOutU, dTmp1, tot_tok, N_e, N_e);
            unfused_quant_fp8_1x128<<<gb, 256>>>(dTmp1, dFP8_U, dSc_U, tot_tok, N_e);
        });
        double f_ms = bench_ms([&]{
            moe_grouped_expert_swiglu_bf16<Activation::SiLU, 128, QuantOut::DeepGEMM_FP8>(
                dA_bf16, dWg_bf16, dWu_bf16, d_tiles64, (int)h_tiles64.size(),
                dFP8_F, dSc_F, tot_tok, N_e, K_e);
        });
        HIP_CHECK(hipMemcpy(hQF.data(), dFP8_F, hQF.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hQU.data(), dFP8_U, hQU.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSF.data(), dSc_F,  hSF.size()*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSU.data(), dSc_U,  hSU.size()*4, hipMemcpyDeviceToHost));
        dequant_fp8_1x128(hQF.data(), hSF.data(), hDF.data(), tot_tok, N_e);
        dequant_fp8_1x128(hQU.data(), hSU.data(), hDU.data(), tot_tok, N_e);
        record("L10-BF16 GroupedMoE 64E SwiGLU+H128->FP8", calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)tot_tok*N_e),
               2e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // FP8 Grouped vs 131 launches!
        u_ms = bench_ms([&]{
            for (int e = 0; e < E_act; e++) {
                int st = offsets[e], cnt = offsets[e+1] - st;
                rocm_gemm::gemm_fp8(dA_fp8 + (size_t)st*K_e, dWg_fp8 + (size_t)e*chunk, dTmp1 + (size_t)st*N_e, cnt, N_e, K_e);
                rocm_gemm::gemm_fp8(dA_fp8 + (size_t)st*K_e, dWu_fp8 + (size_t)e*chunk, dTmp2 + (size_t)st*N_e, cnt, N_e, K_e);
            }
            int blk = ((size_t)tot_tok * N_e + 255) / 256;
            dim3 gb((N_e/128 + 7)/8, tot_tok);
            unfused_swiglu<<<blk, 256>>>(dTmp1, dTmp2, dOutU, tot_tok, N_e);
            unfused_fwht<128><<<gb, 256>>>(dOutU, dTmp1, tot_tok, N_e, N_e);
            unfused_quant_fp8_1x128<<<gb, 256>>>(dTmp1, dFP8_U, dSc_U, tot_tok, N_e);
        });
        f_ms = bench_ms([&]{
            moe_grouped_expert_swiglu_fp8<Activation::SiLU, 128, QuantOut::DeepGEMM_FP8>(
                dA_fp8, dWg_fp8, dWu_fp8, d_tiles128, (int)h_tiles128.size(),
                dFP8_F, dSc_F, tot_tok, N_e, K_e);
        });
        HIP_CHECK(hipMemcpy(hQF.data(), dFP8_F, hQF.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hQU.data(), dFP8_U, hQU.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSF.data(), dSc_F,  hSF.size()*4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSU.data(), dSc_U,  hSU.size()*4, hipMemcpyDeviceToHost));
        dequant_fp8_1x128(hQF.data(), hSF.data(), hDF.data(), tot_tok, N_e);
        dequant_fp8_1x128(hQU.data(), hSU.data(), hDU.data(), tot_tok, N_e);
        record("L10-FP8  GroupedMoE 64E SwiGLU+H128->FP8", calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)tot_tok*N_e),
               2e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        HIP_CHECK(hipFree(d_tiles64)); HIP_CHECK(hipFree(d_tiles128)); HIP_CHECK(hipFree(dWg_bf16)); HIP_CHECK(hipFree(dWu_bf16));
        HIP_CHECK(hipFree(dWg_fp8)); HIP_CHECK(hipFree(dWu_fp8));
    }

    // ========================================================================
    // LEVEL 11: Native RDNA 4 WMMA Fused FlashAttention-2 (D = 128)
    // ========================================================================
    printf("\n--- [Level 11] 11_flash_attention_rdna4.hpp (Native WMMA FlashAttention-2, D=128) ---\n");
    {
        // Case A: Bidirectional DiT MHA (Z-Image / Qwen-Image 2.1 / LTX-2.5 / MiniMax H3): H=24, S=2048, D=128
        int B = 1, Hq = 24, Hkv = 24, S = 2048, D = 128;
        float sm_scale = 1.0f / sqrtf((float)D);
        size_t qkv_elems = (size_t)B * Hq * S * D;
        uint16_t *dQ, *dK, *dV, *dOF, *dOU, *dSmat, *dVt;
        HIP_CHECK(hipMalloc(&dQ,    qkv_elems * 2));
        HIP_CHECK(hipMalloc(&dK,    qkv_elems * 2));
        HIP_CHECK(hipMalloc(&dV,    qkv_elems * 2));
        HIP_CHECK(hipMalloc(&dOF,   qkv_elems * 2));
        HIP_CHECK(hipMalloc(&dOU,   qkv_elems * 2));
        HIP_CHECK(hipMalloc(&dSmat, (size_t)S * S * 2));
        HIP_CHECK(hipMalloc(&dVt,   (size_t)D * S * 2));
        HIP_CHECK(hipMemcpy(dQ, dA_bf16, qkv_elems * 2, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(dK, dB_bf16, qkv_elems * 2, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(dV, dA_bf16 + 1024, qkv_elems * 2, hipMemcpyDeviceToDevice));

        double flops_bi = 4.0 * B * Hq * S * S * D;
        // Settle GPU clocks >= 1.0s before L11 FA2 timing
        {
            hipEvent_t ws, we; HIP_CHECK(hipEventCreate(&ws)); HIP_CHECK(hipEventCreate(&we));
            float wms = 0.0f; HIP_CHECK(hipEventRecord(ws));
            do {
                flash_attention_bf16_d128<false>(dQ, dK, dV, dOF, B, Hq, Hkv, S, S, sm_scale);
                HIP_CHECK(hipEventRecord(we)); HIP_CHECK(hipEventSynchronize(we));
                HIP_CHECK(hipEventElapsedTime(&wms, ws, we));
            } while (wms < 1000.0f);
            HIP_CHECK(hipEventDestroy(ws)); HIP_CHECK(hipEventDestroy(we));
        }
        double u_ms = bench_ms([&]{
            for (int h = 0; h < Hq; h++) {
                const uint16_t* qh = dQ + (size_t)h * S * D;
                const uint16_t* kh = dK + (size_t)h * S * D;
                const uint16_t* vh = dV + (size_t)h * S * D;
                uint16_t*       oh = dOU + (size_t)h * S * D;
                rocm_gemm::gemm_bf16(qh, kh, dSmat, S, S, D);
                unfused_attn_softmax_bf16<false><<<S, 256>>>(dSmat, S, sm_scale);
                transpose_sd_to_ds<<<(S*D + 255)/256, 256>>>(vh, dVt, S, D);
                rocm_gemm::gemm_bf16(dSmat, dVt, oh, S, D, S);
            }
        });
        double f_ms = bench_ms([&]{
            flash_attention_bf16_d128<false>(dQ, dK, dV, dOF, B, Hq, Hkv, S, S, sm_scale);
        });
        std::vector<uint16_t> hAF(qkv_elems), hAU(qkv_elems);
        HIP_CHECK(hipMemcpy(hAF.data(), dOF, qkv_elems * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hAU.data(), dOU, qkv_elems * 2, hipMemcpyDeviceToHost));
        record("L11-BF16 FlashAttn2 Bidir H24 S2048", calc_rel_l2_bf16(hAF.data(), hAU.data(), qkv_elems),
               1e-2, u_ms, f_ms, flops_bi / (f_ms * 1e9), "TFLOPS");

        // Case B: Causal LLM GQA (Qwen4-35B / Inkling-2-Mini): Hq=32, Hkv=8, S=2048, D=128
        int Hq2 = 32, Hkv2 = 8;
        size_t q2_elems = (size_t)Hq2 * S * D;
        HIP_CHECK(hipFree(dQ)); HIP_CHECK(hipFree(dOF)); HIP_CHECK(hipFree(dOU));
        HIP_CHECK(hipMalloc(&dQ,  q2_elems * 2));
        HIP_CHECK(hipMalloc(&dOF, q2_elems * 2));
        HIP_CHECK(hipMalloc(&dOU, q2_elems * 2));
        HIP_CHECK(hipMemcpy(dQ, dA_bf16, q2_elems * 2, hipMemcpyDeviceToDevice));

        double flops_ca = 2.0 * B * Hq2 * S * S * D; // half FLOPs due to causal triangle!
        u_ms = bench_ms([&]{
            for (int h = 0; h < Hq2; h++) {
                int kh_i = h / (Hq2 / Hkv2);
                const uint16_t* qh = dQ + (size_t)h * S * D;
                const uint16_t* kh = dK + (size_t)kh_i * S * D;
                const uint16_t* vh = dV + (size_t)kh_i * S * D;
                uint16_t*       oh = dOU + (size_t)h * S * D;
                rocm_gemm::gemm_bf16(qh, kh, dSmat, S, S, D);
                unfused_attn_softmax_bf16<true><<<S, 256>>>(dSmat, S, sm_scale);
                transpose_sd_to_ds<<<(S*D + 255)/256, 256>>>(vh, dVt, S, D);
                rocm_gemm::gemm_bf16(dSmat, dVt, oh, S, D, S);
            }
        });
        f_ms = bench_ms([&]{
            flash_attention_bf16_d128<true>(dQ, dK, dV, dOF, B, Hq2, Hkv2, S, S, sm_scale);
        });
        hAF.resize(q2_elems); hAU.resize(q2_elems);
        HIP_CHECK(hipMemcpy(hAF.data(), dOF, q2_elems * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hAU.data(), dOU, q2_elems * 2, hipMemcpyDeviceToHost));
        record("L11-BF16 FlashAttn2 Causal GQA 32:8 S2048", calc_rel_l2_bf16(hAF.data(), hAU.data(), q2_elems),
               1e-2, u_ms, f_ms, flops_ca / (f_ms * 1e9), "TFLOPS");

        // Case C: Long-context DiT Video (LTX-2.5 / MiniMax H3): H=24, S=4096, D=128
        int S4 = 4096, Hq4 = 24;
        size_t q4_elems = (size_t)Hq4 * S4 * D;
        HIP_CHECK(hipFree(dQ)); HIP_CHECK(hipFree(dK)); HIP_CHECK(hipFree(dV));
        HIP_CHECK(hipFree(dOF)); HIP_CHECK(hipFree(dOU)); HIP_CHECK(hipFree(dSmat)); HIP_CHECK(hipFree(dVt));
        HIP_CHECK(hipMalloc(&dQ,    q4_elems * 2));
        HIP_CHECK(hipMalloc(&dK,    q4_elems * 2));
        HIP_CHECK(hipMalloc(&dV,    q4_elems * 2));
        HIP_CHECK(hipMalloc(&dOF,   q4_elems * 2));
        HIP_CHECK(hipMalloc(&dOU,   q4_elems * 2));
        HIP_CHECK(hipMalloc(&dSmat, (size_t)S4 * S4 * 2));
        HIP_CHECK(hipMalloc(&dVt,   (size_t)D * S4 * 2));
        HIP_CHECK(hipMemcpy(dQ, dA_bf16, q4_elems * 2, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(dK, dB_bf16, q4_elems * 2, hipMemcpyDeviceToDevice));
        HIP_CHECK(hipMemcpy(dV, dA_bf16 + 1024, q4_elems * 2, hipMemcpyDeviceToDevice));

        double flops_4k = 4.0 * Hq4 * S4 * S4 * D;
        u_ms = bench_ms([&]{
            for (int h = 0; h < Hq4; h++) {
                const uint16_t* qh = dQ + (size_t)h * S4 * D;
                const uint16_t* kh = dK + (size_t)h * S4 * D;
                const uint16_t* vh = dV + (size_t)h * S4 * D;
                uint16_t*       oh = dOU + (size_t)h * S4 * D;
                rocm_gemm::gemm_bf16(qh, kh, dSmat, S4, S4, D);
                unfused_attn_softmax_bf16<false><<<S4, 256>>>(dSmat, S4, sm_scale);
                transpose_sd_to_ds<<<(S4*D + 255)/256, 256>>>(vh, dVt, S4, D);
                rocm_gemm::gemm_bf16(dSmat, dVt, oh, S4, D, S4);
            }
        }, 2, 7);
        f_ms = bench_ms([&]{
            flash_attention_bf16_d128<false>(dQ, dK, dV, dOF, 1, Hq4, Hq4, S4, S4, sm_scale);
        }, 2, 7);
        hAF.resize(q4_elems); hAU.resize(q4_elems);
        HIP_CHECK(hipMemcpy(hAF.data(), dOF, q4_elems * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hAU.data(), dOU, q4_elems * 2, hipMemcpyDeviceToHost));
        record("L11-BF16 FlashAttn2 Bidir H24 S4096", calc_rel_l2_bf16(hAF.data(), hAU.data(), q4_elems),
               1e-2, u_ms, f_ms, flops_4k / (f_ms * 1e9), "TFLOPS");
    }

    printf("\n====================================================================================================\n");
    printf("  SUMMARY (L07..L11): %d / %d ADVANCED FUSION TESTS PASSED\n", total_pass, total_tests);
    printf("====================================================================================================\n");
    return (total_pass == total_tests) ? 0 : 1;
}
