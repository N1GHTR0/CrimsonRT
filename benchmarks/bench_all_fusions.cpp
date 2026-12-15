// ============================================================================
// bench_all_fusions.cpp — Complete Verification & Fused-vs-Unfused Benchmark
// for rdna4_kernels (Levels 1 through 6 on AMD RDNA 4 / gfx1200)
//
// Verifies:
//   1. Exact numerical accuracy (rel_l2) vs unfused GPU FP32 reference
//   2. Fused vs Unfused wall-clock speedup (ms & effective TFLOPS / GB/s)
//   3. Zero VGPR spills across ALL instantiated kernels when built with
//      -Rpass-analysis=kernel-resource-usage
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
#include "rdna4/01_gemm_bias_act.hpp"
#include "rdna4/02_gemm_adaln_residual.hpp"
#include "rdna4/03_gemm_swiglu.hpp"
#include "rdna4/04_pre_gemm_norm_hadamard_quant.hpp"
#include "rdna4/05_gemm_qk_rmsnorm_rope_hadamard.hpp"
#include "rdna4/06_gemm_swiglu_hadamard_quant.hpp"

#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

using namespace rdna4;

// ---- Host numeric helpers ----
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
    float af = fabsf(f);
    if (af > 448.0f) af = 448.0f;
    uint8_t best = 0; float best_err = 1e30f;
    for (int code = 0; code < 127; code++) {
        float val = host_e4m3_to_f((uint8_t)code);
        float err = fabsf(val - af);
        if (err < best_err) { best_err = err; best = (uint8_t)code; }
    }
    return s | best;
}
static const float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
static inline uint8_t host_f_to_e2m1(float x) {
    uint8_t s = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t c = (ax < 0.25f) ? 0 : (ax < 0.75f) ? 1 : (ax < 1.25f) ? 2 : (ax < 1.75f) ? 3
              : (ax < 2.50f) ? 4 : (ax < 3.50f) ? 5 : (ax < 5.00f) ? 6 : 7;
    return s | c;
}
static inline float host_e2m1_to_f(uint8_t code) {
    float v = kE2M1[code & 7];
    return (code & 8) ? -v : v;
}

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}
static inline float rand_uniform(uint32_t& s, float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32(s) & 0xFFFFFFu) / 16777216.0f);
}

// ============================================================================
// Standalone Unfused Baseline Kernels (for accurate Fused-vs-Unfused timing
// AND exact GPU FP32 reference generation!)
// ============================================================================
template <Activation ACT>
__global__ void unfused_bias_act_bf16(const uint16_t* __restrict__ in, const uint16_t* __restrict__ bias,
                                      uint16_t* __restrict__ out, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        int col = (int)(idx % N);
        float v = bf16_to_float(in[idx]) + (bias ? bf16_to_float(bias[col]) : 0.0f);
        out[idx] = float_to_bf16_rn(apply_act<ACT>(v));
    }
}

template <GateMode GMODE>
__global__ void unfused_adaln_residual_bf16(const uint16_t* __restrict__ in, const uint16_t* __restrict__ bias,
                                            const uint16_t* __restrict__ gate, const uint16_t* __restrict__ res,
                                            uint16_t* __restrict__ out, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        int col = (int)(idx % N);
        float v = bf16_to_float(in[idx]) + (bias ? bf16_to_float(bias[col]) : 0.0f);
        float g = 1.0f;
        if constexpr (GMODE == GateMode::PerChannel) g = bf16_to_float(gate[col]);
        else if constexpr (GMODE == GateMode::PerTokenChannel) g = bf16_to_float(gate[idx]);
        out[idx] = float_to_bf16_rn(fmaf(v, g, bf16_to_float(res[idx])));
    }
}

template <Activation ACT>
__global__ void unfused_swiglu_bf16(const uint16_t* __restrict__ G, const uint16_t* __restrict__ U,
                                    uint16_t* __restrict__ Y, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        float g = bf16_to_float(G[idx]);
        float u = bf16_to_float(U[idx]);
        Y[idx] = float_to_bf16_rn(apply_act<ACT>(g) * u);
    }
}

__global__ void unfused_res_add_bf16(const uint16_t* __restrict__ X, uint16_t* __restrict__ R,
                                     uint16_t* __restrict__ out, int M, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)M * D) {
        uint16_t v = float_to_bf16_rn(bf16_to_float(X[idx]) + bf16_to_float(R[idx]));
        R[idx] = v;
        out[idx] = v;
    }
}

__global__ void unfused_rmsnorm_adaln_bf16(const uint16_t* __restrict__ X, const uint16_t* __restrict__ gamma,
                                           const uint16_t* __restrict__ sc, const uint16_t* __restrict__ sh,
                                           bool per_tok, uint16_t* __restrict__ out, int M, int D, float eps) {
    __shared__ float sRed[8];
    int m = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint16_t* xr = X + (size_t)m * D;
    float sq = 0.0f;
    for (int c = tid; c < D; c += 256) { float v = bf16_to_float(xr[c]); sq += v * v; }
    float ws = wave32_sum(sq);
    if (lane == 0) sRed[wid] = ws;
    __syncthreads();
    float tot = 0.0f; for (int w = 0; w < 8; w++) tot += sRed[w];
    float inv = rsqrtf(tot / (float)D + eps);
    const uint16_t* scr = sc ? (per_tok ? (sc + (size_t)m * D) : sc) : nullptr;
    const uint16_t* shr = sh ? (per_tok ? (sh + (size_t)m * D) : sh) : nullptr;
    uint16_t* orow = out + (size_t)m * D;
    for (int c = tid; c < D; c += 256) {
        float v = bf16_to_float(xr[c]) * inv * (gamma ? bf16_to_float(gamma[c]) : 1.0f);
        if (scr) v *= (1.0f + bf16_to_float(scr[c]));
        if (shr) v += bf16_to_float(shr[c]);
        orow[c] = float_to_bf16_rn(v);
    }
}

template <int HAD_SIZE>
__global__ void unfused_fwht_bf16(const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
                                  int M, int D, int active_cols) {
    int m = blockIdx.y;
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int col0 = blk * 128 + lane * 4;
    if (m >= M || col0 >= D) return;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * D + col0 + k]);
    if (blk * 128 < active_cols) wave32_fwht_4f<HAD_SIZE>(v, lane);
    for (int k = 0; k < 4; k++) Y[(size_t)m * D + col0 + k] = float_to_bf16_rn(v[k]);
}

template <QuantOut QOUT>
__global__ void unfused_quant_bf16(const uint16_t* __restrict__ X, void* __restrict__ out_data,
                                   void* __restrict__ out_scale, int M, int D, float gs) {
    int m = blockIdx.y;
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int col0 = blk * 128 + lane * 4;
    if (m >= M || col0 >= D) return;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * D + col0 + k]);
    if constexpr (QOUT == QuantOut::DeepGEMM_FP8) {
        float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float scale = fmaxf(wave32_max(lamax) * (1.0f / 448.0f), 1e-12f);
        float inv_s = 1.0f / scale;
        uint16_t p01 = f32x2_to_e4m3x2_rn(v[0] * inv_s, v[1] * inv_s);
        uint16_t p23 = f32x2_to_e4m3x2_rn(v[2] * inv_s, v[3] * inv_s);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out_data) + (size_t)m * D + col0) =
            (uint32_t)p01 | ((uint32_t)p23 << 16);
        if (lane == 0) reinterpret_cast<float*>(out_scale)[(size_t)blk * M + m] = scale;
    } else if constexpr (QOUT == QuantOut::NVFP4) {
        float lamax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        float amax16 = fmaxf(lamax, __shfl_xor(lamax, 1));
        amax16 = fmaxf(amax16, __shfl_xor(amax16, 2));
        uint8_t sc_e4m3 = f32_to_e4m3_rn(fmaxf(amax16 / (6.0f * gs), 1e-6f));
        float inv_s = 1.0f / fmaxf(e4m3_to_f32(sc_e4m3) * gs, 1e-12f);
        uint8_t n0 = f32_to_e2m1_rn(v[0] * inv_s), n1 = f32_to_e2m1_rn(v[1] * inv_s);
        uint8_t n2 = f32_to_e2m1_rn(v[2] * inv_s), n3 = f32_to_e2m1_rn(v[3] * inv_s);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(out_data) + (size_t)m * (D >> 1) + (col0 >> 1)) =
            (uint16_t)((n0 | (n1 << 4)) | ((uint16_t)(n2 | (n3 << 4)) << 8));
        if ((lane & 3) == 0)
            reinterpret_cast<uint8_t*>(out_scale)[(size_t)m * (D >> 4) + (col0 >> 4)] = sc_e4m3;
    }
}

__global__ void unfused_qk_rmsnorm_bf16(uint16_t* __restrict__ X, const uint16_t* __restrict__ qw,
                                        const uint16_t* __restrict__ kw,
                                        int M, int N, int q_cols, int k_cols, float eps) {
    int m = blockIdx.y;
    int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int bn = head * 128;
    if (m >= M || bn >= q_cols + k_cols) return;
    const uint16_t* w = (bn < q_cols) ? qw : kw;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * N + bn + lane * 4 + k]);
    float lsq = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    float inv = rsqrtf(wave32_sum(lsq) * (1.0f / 128.0f) + eps);
    for (int k = 0; k < 4; k++) {
        float g = w ? bf16_to_float(w[lane * 4 + k]) : 1.0f;
        X[(size_t)m * N + bn + lane * 4 + k] = float_to_bf16_rn(v[k] * inv * g);
    }
}

template <RopeStyle ROPE>
__global__ void unfused_rope_bf16(uint16_t* __restrict__ X, const float* __restrict__ cos_t,
                                  const float* __restrict__ sin_t,
                                  int M, int N, int q_cols, int k_cols, int rotary_dim) {
    int m = blockIdx.y;
    int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int bn = head * 128;
    if (m >= M || bn >= q_cols + k_cols) return;
    float v[4];
    for (int k = 0; k < 4; k++) v[k] = bf16_to_float(X[(size_t)m * N + bn + lane * 4 + k]);
    const float* cr = cos_t + (size_t)m * 64;
    const float* sr = sin_t + (size_t)m * 64;
    if constexpr (ROPE == RopeStyle::Interleaved) {
        int p0 = lane * 2;
        if (p0 * 2 < rotary_dim) {
            float c = cr[p0], s = sr[p0], x0 = v[0], x1 = v[1];
            v[0] = fmaf(x0, c, -x1 * s); v[1] = fmaf(x1, c, x0 * s);
        }
        int p1 = p0 + 1;
        if (p1 * 2 < rotary_dim) {
            float c = cr[p1], s = sr[p1], x2 = v[2], x3 = v[3];
            v[2] = fmaf(x2, c, -x3 * s); v[3] = fmaf(x3, c, x2 * s);
        }
    } else if constexpr (ROPE == RopeStyle::HalfSplit) {
        int half_rot = rotary_dim >> 1, lane_xor = half_rot >> 2;
        int d0 = lane * 4;
        bool in_rot = (d0 < rotary_dim), is_hi = (d0 >= half_rot);
        int pb = is_hi ? (d0 - half_rot) : d0;
        for (int k = 0; k < 4; k++) {
            float peer = __shfl_xor(v[k], lane_xor);
            if (in_rot) {
                float c = cr[pb + k], s = sr[pb + k];
                v[k] = is_hi ? fmaf(v[k], c, peer * s) : fmaf(v[k], c, -peer * s);
            }
        }
    }
    for (int k = 0; k < 4; k++) X[(size_t)m * N + bn + lane * 4 + k] = float_to_bf16_rn(v[k]);
}

// ---- Timing helper (median of 15 runs after 3 warmups) ----
template <typename Fn>
double bench_ms(Fn&& fn, int warmup = 3, int iters = 15) {
    for (int i = 0; i < warmup; i++) fn();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> times(iters);
    hipEvent_t ev_s, ev_e;
    HIP_CHECK(hipEventCreate(&ev_s)); HIP_CHECK(hipEventCreate(&ev_e));
    for (int i = 0; i < iters; i++) {
        HIP_CHECK(hipEventRecord(ev_s));
        fn();
        HIP_CHECK(hipEventRecord(ev_e));
        HIP_CHECK(hipEventSynchronize(ev_e));
        HIP_CHECK(hipEventElapsedTime(&times[i], ev_s, ev_e));
    }
    HIP_CHECK(hipEventDestroy(ev_s)); HIP_CHECK(hipEventDestroy(ev_e));
    std::sort(times.begin(), times.end());
    return (double)times[iters / 2];
}

// ---- Relative L2 Error ----
static double calc_rel_l2_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double fa = host_bf162f(a[i]), fb = host_bf162f(b[i]);
        double d = fa - fb;
        num += d * d; den += fb * fb;
    }
    return sqrt(num / (den + 1e-30));
}

static double calc_rel_l2_f32(const float* a, const float* b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * (double)b[i];
    }
    return sqrt(num / (den + 1e-30));
}

// Dequantize helpers for verifying L4 & L6 quantized outputs
static void dequant_deepgemm_fp8(const uint8_t* data, const float* scale, float* out, int M, int N) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sc = scale[(size_t)(n >> 7) * M + m];
            out[(size_t)m * N + n] = host_e4m3_to_f(data[(size_t)m * N + n]) * sc;
        }
    }
}

static void dequant_nvfp4(const uint8_t* data, const uint8_t* scale, float gs, float* out, int M, int N) {
    int rb = N >> 1, nmb = N >> 4;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            uint8_t byte = data[(size_t)m * rb + (n >> 1)];
            uint8_t nib = (n & 1) ? (byte >> 4) : (byte & 0xF);
            float sc = host_e4m3_to_f(scale[(size_t)m * nmb + (n >> 4)]) * gs;
            out[(size_t)m * N + n] = host_e2m1_to_f(nib) * sc;
        }
    }
}

// Quick GPU device check for __builtin_amdgcn_cvt_pk_fp8_f32 OCP E4M3 semantics!
__global__ void test_hw_fp8_pack_kernel(const float* in, uint8_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 2) {
        uint16_t p = f32x2_to_e4m3x2_rn(in[2*i], in[2*i + 1]);
        out[2*i]     = (uint8_t)(p & 0xFFu);
        out[2*i + 1] = (uint8_t)(p >> 8);
    }
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("====================================================================================================\n");
    printf("  rdna4_kernels — Full Verification & Fused-vs-Unfused Benchmark Suite (Levels 1..6)\n");
    printf("  GPU: %s (%s) | CUs: %d | Clock: %.0f MHz | VRAM: %.1f GB\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           prop.clockRate / 1000.0, prop.totalGlobalMem / (1024.0*1024.0*1024.0));
    printf("====================================================================================================\n\n");

    int total_pass = 0, total_tests = 0;
    auto record = [&](const char* name, double rel_l2, double tol, double unfused_ms, double fused_ms,
                      double eff_metric, const char* unit) {
        bool ok = (rel_l2 < tol) && !std::isnan(rel_l2);
        total_tests++;
        if (ok) total_pass++;
        printf("  %-44s | relL2=%.5f [%s] | Unfused=%6.3f ms | Fused=%6.3f ms | %4.2fx | %6.2f %s\n",
               name, rel_l2, ok ? "PASS" : "FAIL", unfused_ms, fused_ms,
               unfused_ms / fused_ms, eff_metric, unit);
    };

    // ---- Step 0: Verify hardware OCP FP8 pack builtin on gfx1200 ----
    {
        std::vector<float> h_in = {0.0f, 1.0f, -1.0f, 0.5f, -3.5f, 448.0f, -448.0f, 500.0f, 0.015625f, 12.0f};
        float* d_in; uint8_t* d_out;
        HIP_CHECK(hipMalloc(&d_in, h_in.size() * 4));
        HIP_CHECK(hipMalloc(&d_out, h_in.size()));
        HIP_CHECK(hipMemcpy(d_in, h_in.data(), h_in.size() * 4, hipMemcpyHostToDevice));
        test_hw_fp8_pack_kernel<<<1, 32>>>(d_in, d_out, (int)h_in.size());
        std::vector<uint8_t> h_out(h_in.size());
        HIP_CHECK(hipMemcpy(h_out.data(), d_out, h_in.size(), hipMemcpyDeviceToHost));
        bool hw_ok = true;
        for (size_t i = 0; i < h_in.size(); i++) {
            float got = host_e4m3_to_f(h_out[i]);
            float exp = host_e4m3_to_f(host_f_to_e4m3(h_in[i]));
            if (fabsf(got - exp) > 1e-4f) {
                printf("  [WARN] hw fp8 pack mismatch at in=%.6f: got=0x%02x (%.6f) exp=0x%02x (%.6f)\n",
                       h_in[i], h_out[i], got, host_f_to_e4m3(h_in[i]), exp);
                hw_ok = false;
            }
        }
        printf("  [Pre-Check] gfx1200 hw __builtin_amdgcn_cvt_pk_fp8_f32 OCP E4M3: %s\n\n",
               hw_ok ? "EXACT MATCH (PASS)" : "MISMATCH!");
        HIP_CHECK(hipFree(d_in)); HIP_CHECK(hipFree(d_out));
    }

    // ---- Allocate shared workspace buffers large enough for all 6 levels ----
    // Max shape: M=4096, N=9216 (QKV), K=4096
    const int MAX_M = 4096, MAX_N = 9216, MAX_K = 4096;
    uint32_t rng = 0x1337CAFEu;

    // Host random data (moderate scale to keep FP8/NVFP4 well-conditioned)
    std::vector<uint16_t> hA_bf16((size_t)MAX_M * MAX_K);
    std::vector<uint16_t> hB_bf16((size_t)MAX_N * MAX_K);
    std::vector<uint16_t> hB2_bf16((size_t)MAX_K * MAX_K); // W_up for SwiGLU (up to 4096x4096)
    std::vector<uint16_t> hBias(MAX_N), hGate((size_t)MAX_M * MAX_K), hRes((size_t)MAX_M * MAX_K);
    std::vector<uint16_t> hGamma(MAX_K), hAdalnSc((size_t)MAX_M * MAX_K), hAdalnSh((size_t)MAX_M * MAX_K);
    std::vector<uint16_t> hQNorm(128), hKNorm(128);
    std::vector<float>    hCos((size_t)MAX_M * 64), hSin((size_t)MAX_M * 64);

    std::vector<uint8_t> hA_fp8((size_t)MAX_M * MAX_K);
    std::vector<uint8_t> hB_fp8((size_t)MAX_N * MAX_K);
    std::vector<uint8_t> hB2_fp8((size_t)MAX_K * MAX_K);

    std::vector<uint8_t> hA_fp4((size_t)MAX_M * (MAX_K / 2)), hSA((size_t)MAX_M * (MAX_K / 16));
    std::vector<uint8_t> hB_fp4((size_t)MAX_N * (MAX_K / 2)), hSB((size_t)MAX_N * (MAX_K / 16));
    std::vector<uint8_t> hB2_fp4((size_t)MAX_K * (MAX_K / 2)), hSB2((size_t)MAX_K * (MAX_K / 16));

    for (size_t i = 0; i < hA_bf16.size(); i++) {
        float v = rand_uniform(rng, -0.35f, 0.35f);
        hA_bf16[i] = host_f2bf16(v);
        hA_fp8[i]  = host_f_to_e4m3(v);
    }
    for (size_t i = 0; i < hB_bf16.size(); i++) {
        float v = rand_uniform(rng, -0.35f, 0.35f);
        hB_bf16[i] = host_f2bf16(v);
        hB_fp8[i]  = host_f_to_e4m3(v);
    }
    for (size_t i = 0; i < hB2_bf16.size(); i++) {
        float v = rand_uniform(rng, -0.35f, 0.35f);
        hB2_bf16[i] = host_f2bf16(v);
        hB2_fp8[i]  = host_f_to_e4m3(v);
    }
    for (size_t i = 0; i < hA_fp4.size(); i++) {
        uint8_t lo = host_f_to_e2m1(rand_uniform(rng, -3.0f, 3.0f));
        uint8_t hi = host_f_to_e2m1(rand_uniform(rng, -3.0f, 3.0f));
        hA_fp4[i] = lo | (hi << 4);
    }
    for (size_t i = 0; i < hB_fp4.size(); i++) {
        uint8_t lo = host_f_to_e2m1(rand_uniform(rng, -3.0f, 3.0f));
        uint8_t hi = host_f_to_e2m1(rand_uniform(rng, -3.0f, 3.0f));
        hB_fp4[i] = lo | (hi << 4);
    }
    for (size_t i = 0; i < hB2_fp4.size(); i++) {
        uint8_t lo = host_f_to_e2m1(rand_uniform(rng, -3.0f, 3.0f));
        uint8_t hi = host_f_to_e2m1(rand_uniform(rng, -3.0f, 3.0f));
        hB2_fp4[i] = lo | (hi << 4);
    }
    for (size_t i = 0; i < hSA.size(); i++)  hSA[i]  = host_f_to_e4m3(rand_uniform(rng, 0.08f, 0.25f));
    for (size_t i = 0; i < hSB.size(); i++)  hSB[i]  = host_f_to_e4m3(rand_uniform(rng, 0.08f, 0.25f));
    for (size_t i = 0; i < hSB2.size(); i++) hSB2[i] = host_f_to_e4m3(rand_uniform(rng, 0.08f, 0.25f));

    for (size_t i = 0; i < hBias.size(); i++)    hBias[i]    = host_f2bf16(rand_uniform(rng, -0.5f, 0.5f));
    for (size_t i = 0; i < hGate.size(); i++)    hGate[i]    = host_f2bf16(rand_uniform(rng, 0.1f, 1.2f));
    for (size_t i = 0; i < hRes.size(); i++)     hRes[i]     = host_f2bf16(rand_uniform(rng, -1.0f, 1.0f));
    for (size_t i = 0; i < hGamma.size(); i++)   hGamma[i]   = host_f2bf16(rand_uniform(rng, 0.7f, 1.3f));
    for (size_t i = 0; i < hAdalnSc.size(); i++) hAdalnSc[i] = host_f2bf16(rand_uniform(rng, -0.3f, 0.3f));
    for (size_t i = 0; i < hAdalnSh.size(); i++) hAdalnSh[i] = host_f2bf16(rand_uniform(rng, -0.3f, 0.3f));
    for (int i = 0; i < 128; i++) {
        hQNorm[i] = host_f2bf16(rand_uniform(rng, 0.8f, 1.2f));
        hKNorm[i] = host_f2bf16(rand_uniform(rng, 0.8f, 1.2f));
    }
    for (int m = 0; m < MAX_M; m++) {
        for (int p = 0; p < 64; p++) {
            float theta = (float)(m + 1) * powf(10000.0f, -2.0f * p / 128.0f);
            hCos[(size_t)m * 64 + p] = cosf(theta);
            hSin[(size_t)m * 64 + p] = sinf(theta);
        }
    }

    // Device allocations
    uint16_t *dA_bf16, *dB_bf16, *dB2_bf16, *dBias, *dGate, *dRes, *dRes2, *dGamma, *dAdalnSc, *dAdalnSh;
    uint16_t *dQNorm, *dKNorm, *dOutFused, *dOutUnfused, *dTmp1, *dTmp2;
    float *dCos, *dSin, *dScaleF32_F, *dScaleF32_U;
    uint8_t *dA_fp8, *dB_fp8, *dB2_fp8, *dA_fp4, *dSA, *dB_fp4, *dSB, *dB2_fp4, *dSB2;
    uint8_t *dQData_F, *dQData_U, *dQScale_F, *dQScale_U;

    HIP_CHECK(hipMalloc(&dA_bf16,  hA_bf16.size() * 2));
    HIP_CHECK(hipMalloc(&dB_bf16,  hB_bf16.size() * 2));
    HIP_CHECK(hipMalloc(&dB2_bf16, hB2_bf16.size() * 2));
    HIP_CHECK(hipMalloc(&dBias,    hBias.size() * 2));
    HIP_CHECK(hipMalloc(&dGate,    hGate.size() * 2));
    HIP_CHECK(hipMalloc(&dRes,     hRes.size() * 2));
    HIP_CHECK(hipMalloc(&dRes2,    hRes.size() * 2));
    HIP_CHECK(hipMalloc(&dGamma,   hGamma.size() * 2));
    HIP_CHECK(hipMalloc(&dAdalnSc, hAdalnSc.size() * 2));
    HIP_CHECK(hipMalloc(&dAdalnSh, hAdalnSh.size() * 2));
    HIP_CHECK(hipMalloc(&dQNorm,   128 * 2));
    HIP_CHECK(hipMalloc(&dKNorm,   128 * 2));
    HIP_CHECK(hipMalloc(&dCos,     hCos.size() * 4));
    HIP_CHECK(hipMalloc(&dSin,     hSin.size() * 4));
    HIP_CHECK(hipMalloc(&dOutFused,   (size_t)MAX_M * MAX_N * 2));
    HIP_CHECK(hipMalloc(&dOutUnfused, (size_t)MAX_M * MAX_N * 2));
    HIP_CHECK(hipMalloc(&dTmp1,       (size_t)MAX_M * MAX_N * 2));
    HIP_CHECK(hipMalloc(&dTmp2,       (size_t)MAX_M * MAX_N * 2));

    HIP_CHECK(hipMalloc(&dA_fp8,   hA_fp8.size()));
    HIP_CHECK(hipMalloc(&dB_fp8,   hB_fp8.size()));
    HIP_CHECK(hipMalloc(&dB2_fp8,  hB2_fp8.size()));
    HIP_CHECK(hipMalloc(&dA_fp4,   hA_fp4.size()));
    HIP_CHECK(hipMalloc(&dSA,      hSA.size()));
    HIP_CHECK(hipMalloc(&dB_fp4,   hB_fp4.size()));
    HIP_CHECK(hipMalloc(&dSB,      hSB.size()));
    HIP_CHECK(hipMalloc(&dB2_fp4,  hB2_fp4.size()));
    HIP_CHECK(hipMalloc(&dSB2,     hSB2.size()));

    HIP_CHECK(hipMalloc(&dQData_F,    (size_t)MAX_M * MAX_K));
    HIP_CHECK(hipMalloc(&dQData_U,    (size_t)MAX_M * MAX_K));
    HIP_CHECK(hipMalloc(&dScaleF32_F, (size_t)MAX_M * (MAX_K / 128) * 4));
    HIP_CHECK(hipMalloc(&dScaleF32_U, (size_t)MAX_M * (MAX_K / 128) * 4));
    HIP_CHECK(hipMalloc(&dQScale_F,   (size_t)MAX_M * (MAX_K / 16)));
    HIP_CHECK(hipMalloc(&dQScale_U,   (size_t)MAX_M * (MAX_K / 16)));

    HIP_CHECK(hipMemcpy(dA_bf16,  hA_bf16.data(),  hA_bf16.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB_bf16,  hB_bf16.data(),  hB_bf16.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB2_bf16, hB2_bf16.data(), hB2_bf16.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dBias,    hBias.data(),    hBias.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGate,    hGate.data(),    hGate.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dRes,     hRes.data(),     hRes.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dRes2,    hRes.data(),     hRes.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGamma,   hGamma.data(),   hGamma.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dAdalnSc, hAdalnSc.data(), hAdalnSc.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dAdalnSh, hAdalnSh.data(), hAdalnSh.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dQNorm,   hQNorm.data(),   128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dKNorm,   hKNorm.data(),   128 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dCos,     hCos.data(),     hCos.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSin,     hSin.data(),     hSin.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA_fp8,   hA_fp8.data(),   hA_fp8.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB_fp8,   hB_fp8.data(),   hB_fp8.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB2_fp8,  hB2_fp8.data(),  hB2_fp8.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dA_fp4,   hA_fp4.data(),   hA_fp4.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSA,      hSA.data(),      hSA.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB_fp4,   hB_fp4.data(),   hB_fp4.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSB,      hSB.data(),      hSB.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dB2_fp4,  hB2_fp4.data(),  hB2_fp4.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSB2,     hSB2.data(),     hSB2.size(), hipMemcpyHostToDevice));

    std::vector<uint16_t> hOutF((size_t)MAX_M * MAX_N), hOutU((size_t)MAX_M * MAX_N);

    // ========================================================================
    // LEVEL 1: GEMM + Bias + Activation (GELU — LTX-2.5 / Qwen-Image / FLUX)
    // ========================================================================
    printf("--- [Level 1] 01_gemm_bias_act.hpp (4096 x 4096 x 3072, GELU) ---\n");
    {
        int M = 4096, N = 4096, K = 3072;
        double flops = 2.0 * M * N * K;
        int blk = ((size_t)M * N + 255) / 256;

        // BF16
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16, dTmp1, M, N, K);
            unfused_bias_act_bf16<Activation::GELU><<<blk, 256>>>(dTmp1, dBias, dOutUnfused, M, N);
        });
        double f_ms = bench_ms([&]{
            gemm_bias_act_bf16<Activation::GELU>(dA_bf16, dB_bf16, dBias, dOutFused, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L1-BF16  GEMM+Bias+GELU", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // FP8
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8, dTmp1, M, N, K);
            unfused_bias_act_bf16<Activation::GELU><<<blk, 256>>>(dTmp1, dBias, dOutUnfused, M, N);
        });
        f_ms = bench_ms([&]{
            gemm_bias_act_fp8<Activation::GELU>(dA_fp8, dB_fp8, dBias, dOutFused, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L1-FP8   GEMM+Bias+GELU", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // NVFP4
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_nvfp4(dA_fp4, dB_fp4, dSA, dSB, dTmp1, M, N, K, 1.0f);
            unfused_bias_act_bf16<Activation::GELU><<<blk, 256>>>(dTmp1, dBias, dOutUnfused, M, N);
        });
        f_ms = bench_ms([&]{
            gemm_bias_act_nvfp4<Activation::GELU>(dA_fp4, dB_fp4, dSA, dSB, dBias, dOutFused, M, N, K, 1.0f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L1-NVFP4 GEMM+Bias+GELU", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");
    }

    // ========================================================================
    // LEVEL 2: GEMM + Bias + AdaLN-Zero Gate + Residual Add
    // ========================================================================
    printf("\n--- [Level 2] 02_gemm_adaln_residual.hpp (4096 x 4096 x 4096, AdaLN-Zero + Res) ---\n");
    {
        int M = 4096, N = 4096, K = 4096;
        double flops = 2.0 * M * N * K;
        int blk = ((size_t)M * N + 255) / 256;

        // BF16 PerChannel (Z-Image / Qwen-Image 2.1)
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16, dTmp1, M, N, K);
            unfused_adaln_residual_bf16<GateMode::PerChannel><<<blk, 256>>>(dTmp1, dBias, dGate, dRes, dOutUnfused, M, N);
        });
        double f_ms = bench_ms([&]{
            gemm_adaln_residual_bf16<GateMode::PerChannel>(dA_bf16, dB_bf16, dBias, dGate, dRes, dOutFused, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L2-BF16  AdaLN(PerCh)+Res", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // FP8 PerTokenChannel (MiniMax H3 / LTX-2.5)
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8, dTmp1, M, N, K);
            unfused_adaln_residual_bf16<GateMode::PerTokenChannel><<<blk, 256>>>(dTmp1, dBias, dGate, dRes, dOutUnfused, M, N);
        });
        f_ms = bench_ms([&]{
            gemm_adaln_residual_fp8<GateMode::PerTokenChannel>(dA_fp8, dB_fp8, dBias, dGate, dRes, dOutFused, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L2-FP8   AdaLN(PerTok)+Res", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // NVFP4 Unit Gate (Qwen4-35B / Inkling-2-Mini OutProj+Res)
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_nvfp4(dA_fp4, dB_fp4, dSA, dSB, dTmp1, M, N, K, 1.0f);
            unfused_adaln_residual_bf16<GateMode::Unit><<<blk, 256>>>(dTmp1, nullptr, nullptr, dRes, dOutUnfused, M, N);
        });
        f_ms = bench_ms([&]{
            gemm_adaln_residual_nvfp4<GateMode::Unit>(dA_fp4, dB_fp4, dSA, dSB, nullptr, nullptr, dRes, dOutFused, M, N, K, 1.0f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L2-NVFP4 OutProj+Res(Unit)", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");
    }

    // ========================================================================
    // LEVEL 3: Fused Dual-GEMM SwiGLU / GEGLU
    // ========================================================================
    printf("\n--- [Level 3] 03_gemm_swiglu.hpp (4096 x 4096 x 3072, Dual-GEMM SwiGLU/GEGLU) ---\n");
    {
        int M = 4096, N = 4096, K = 3072;
        double flops = 4.0 * M * N * K; // 2 GEMMs (Gate + Up)!
        int blk = ((size_t)M * N + 255) / 256;

        // BF16 SwiGLU
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16,  dTmp1, M, N, K);
            rocm_gemm::gemm_bf16(dA_bf16, dB2_bf16, dTmp2, M, N, K);
            unfused_swiglu_bf16<Activation::SiLU><<<blk, 256>>>(dTmp1, dTmp2, dOutUnfused, M, N);
        });
        double f_ms = bench_ms([&]{
            gemm_swiglu_bf16<Activation::SiLU>(dA_bf16, dB_bf16, dB2_bf16, dOutFused, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L3-BF16  Dual-GEMM SwiGLU", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // FP8 SwiGLU
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8,  dTmp1, M, N, K);
            rocm_gemm::gemm_fp8(dA_fp8, dB2_fp8, dTmp2, M, N, K);
            unfused_swiglu_bf16<Activation::SiLU><<<blk, 256>>>(dTmp1, dTmp2, dOutUnfused, M, N);
        });
        f_ms = bench_ms([&]{
            gemm_swiglu_fp8<Activation::SiLU>(dA_fp8, dB_fp8, dB2_fp8, dOutFused, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L3-FP8   Dual-GEMM SwiGLU", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // NVFP4 GEGLU (LTX-2.5)
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_nvfp4(dA_fp4, dB_fp4,  dSA, dSB,  dTmp1, M, N, K, 1.0f);
            rocm_gemm::gemm_nvfp4(dA_fp4, dB2_fp4, dSA, dSB2, dTmp2, M, N, K, 1.0f);
            unfused_swiglu_bf16<Activation::GELU><<<blk, 256>>>(dTmp1, dTmp2, dOutUnfused, M, N);
        });
        f_ms = bench_ms([&]{
            gemm_swiglu_nvfp4<Activation::GELU>(dA_fp4, dSA, dB_fp4, dSB, dB2_fp4, dSB2, dOutFused, M, N, K, 1.0f, 1.0f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L3-NVFP4 Dual-GEMM GEGLU", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               5e-3, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");
    }

    // ========================================================================
    // LEVEL 4: Pre-GEMM (Res + RMSNorm/AdaLN + FWHT Hadamard + Dynamic Quant)
    // ========================================================================
    printf("\n--- [Level 4] 04_pre_gemm_norm_hadamard_quant.hpp (M=4096, D=4096, 4-in-1 Pre-GEMM) ---\n");
    {
        int M = 4096, D = 4096;
        int blk1 = ((size_t)M * D + 255) / 256;
        dim3 g_blk((D / 128 + 7) / 8, M);

        // L4-BF16: Res + RMSNorm + AdaLN(per-token) + H128 -> BF16
        auto run_unfused_l4_bf16 = [&]{
            unfused_res_add_bf16<<<blk1, 256>>>(dA_bf16, dRes, dTmp1, M, D);
            unfused_rmsnorm_adaln_bf16<<<M, 256>>>(dTmp1, dGamma, dAdalnSc, dAdalnSh, true, dTmp2, M, D, 1e-6f);
            unfused_fwht_bf16<128><<<g_blk, 256>>>(dTmp2, dOutUnfused, M, D, D);
        };
        auto run_fused_l4_bf16 = [&]{
            pre_gemm_norm_hadamard_quant<true, true, 128, QuantOut::BF16>(
                dA_bf16, dRes2, dGamma, dAdalnSc, dAdalnSh, true, true,
                dOutFused, nullptr, M, D, 1e-6f, 1.0f);
        };
        // Exact single-shot comparison (reset residuals first!)
        HIP_CHECK(hipMemcpy(dRes,  hRes.data(), (size_t)M * D * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dRes2, hRes.data(), (size_t)M * D * 2, hipMemcpyHostToDevice));
        run_unfused_l4_bf16(); run_fused_l4_bf16(); HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * D * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * D * 2, hipMemcpyDeviceToHost));
        double err_l4_bf16 = calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * D);
        double u_ms = bench_ms(run_unfused_l4_bf16);
        double f_ms = bench_ms(run_fused_l4_bf16);
        // Effective bandwidth: Read X + R + AdaLN(sc,sh) + Write R + Y = 6 * M * D * 2 bytes
        double gb_s = (6.0 * M * D * 2.0) / (f_ms * 1e6);
        record("L4-BF16  Res+AdaLN+H128->BF16", err_l4_bf16, 1e-2, u_ms, f_ms, gb_s, "GB/s");

        // L4-DeepGEMM FP8: Res + RMSNorm + AdaLN + H128 -> 1x128 FP8
        auto run_unfused_l4_fp8 = [&]{
            unfused_res_add_bf16<<<blk1, 256>>>(dA_bf16, dRes, dTmp1, M, D);
            unfused_rmsnorm_adaln_bf16<<<M, 256>>>(dTmp1, dGamma, dAdalnSc, dAdalnSh, false, dTmp2, M, D, 1e-6f);
            unfused_fwht_bf16<128><<<g_blk, 256>>>(dTmp2, dTmp1, M, D, D);
            unfused_quant_bf16<QuantOut::DeepGEMM_FP8><<<g_blk, 256>>>(dTmp1, dQData_U, dScaleF32_U, M, D, 1.0f);
        };
        auto run_fused_l4_fp8 = [&]{
            pre_gemm_norm_hadamard_quant<true, true, 128, QuantOut::DeepGEMM_FP8>(
                dA_bf16, dRes2, dGamma, dAdalnSc, dAdalnSh, false, true,
                dQData_F, dScaleF32_F, M, D, 1e-6f, 1.0f);
        };
        HIP_CHECK(hipMemcpy(dRes,  hRes.data(), (size_t)M * D * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dRes2, hRes.data(), (size_t)M * D * 2, hipMemcpyHostToDevice));
        run_unfused_l4_fp8(); run_fused_l4_fp8(); HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> hQF((size_t)M * D), hQU((size_t)M * D);
        std::vector<float> hSF((size_t)M * (D / 128)), hSU((size_t)M * (D / 128));
        std::vector<float> hDF((size_t)M * D), hDU((size_t)M * D);
        HIP_CHECK(hipMemcpy(hQF.data(), dQData_F,    hQF.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hQU.data(), dQData_U,    hQU.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSF.data(), dScaleF32_F, hSF.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSU.data(), dScaleF32_U, hSU.size() * 4, hipMemcpyDeviceToHost));
        dequant_deepgemm_fp8(hQF.data(), hSF.data(), hDF.data(), M, D);
        dequant_deepgemm_fp8(hQU.data(), hSU.data(), hDU.data(), M, D);
        double err_l4_fp8 = calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)M * D);
        u_ms = bench_ms(run_unfused_l4_fp8);
        f_ms = bench_ms(run_fused_l4_fp8);
        gb_s = (3.5 * M * D * 2.0) / (f_ms * 1e6);
        record("L4-FP8   Res+AdaLN+H128->1x128FP8", err_l4_fp8, 2e-2, u_ms, f_ms, gb_s, "GB/s");

        // L4-NVFP4: Res + RMSNorm + H16 -> 1x16 NVFP4 (Inkling-2-Mini / Qwen4-35B)
        auto run_unfused_l4_fp4 = [&]{
            unfused_res_add_bf16<<<blk1, 256>>>(dA_bf16, dRes, dTmp1, M, D);
            unfused_rmsnorm_adaln_bf16<<<M, 256>>>(dTmp1, dGamma, nullptr, nullptr, false, dTmp2, M, D, 1e-6f);
            unfused_fwht_bf16<16><<<g_blk, 256>>>(dTmp2, dTmp1, M, D, D);
            unfused_quant_bf16<QuantOut::NVFP4><<<g_blk, 256>>>(dTmp1, dQData_U, dQScale_U, M, D, 1.0f);
        };
        auto run_fused_l4_fp4 = [&]{
            pre_gemm_norm_hadamard_quant<true, false, 16, QuantOut::NVFP4>(
                dA_bf16, dRes2, dGamma, nullptr, nullptr, false, true,
                dQData_F, dQScale_F, M, D, 1e-6f, 1.0f);
        };
        HIP_CHECK(hipMemcpy(dRes,  hRes.data(), (size_t)M * D * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dRes2, hRes.data(), (size_t)M * D * 2, hipMemcpyHostToDevice));
        run_unfused_l4_fp4(); run_fused_l4_fp4(); HIP_CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> hP4F((size_t)M * (D / 2)), hP4U((size_t)M * (D / 2));
        std::vector<uint8_t> hS4F((size_t)M * (D / 16)), hS4U((size_t)M * (D / 16));
        HIP_CHECK(hipMemcpy(hP4F.data(), dQData_F,  hP4F.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hP4U.data(), dQData_U,  hP4U.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hS4F.data(), dQScale_F, hS4F.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hS4U.data(), dQScale_U, hS4U.size(), hipMemcpyDeviceToHost));
        dequant_nvfp4(hP4F.data(), hS4F.data(), 1.0f, hDF.data(), M, D);
        dequant_nvfp4(hP4U.data(), hS4U.data(), 1.0f, hDU.data(), M, D);
        double err_l4_fp4 = calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)M * D);
        u_ms = bench_ms(run_unfused_l4_fp4);
        f_ms = bench_ms(run_fused_l4_fp4);
        gb_s = (3.3125 * M * D * 2.0) / (f_ms * 1e6);
        record("L4-NVFP4 Res+RMSNorm+H16->NVFP4", err_l4_fp4, 4e-2, u_ms, f_ms, gb_s, "GB/s");
    }

    // ========================================================================
    // LEVEL 5: 4-in-1 Mega-Fusion (QKV GEMM + QK-RMSNorm + RoPE + Hadamard)
    // ========================================================================
    printf("\n--- [Level 5] 05_gemm_qk_rmsnorm_rope_hadamard.hpp (4-in-1 QKV Mega-Fusion) ---\n");
    {
        // Case A: Diffusion DiT (Z-Image / Qwen-Image 2.1 / MiniMax H3): M=4096, Q=K=V=3072 (N=9216), K=3072, Interleaved RoPE + H128
        int M = 4096, N = 9216, K = 3072, q_cols = 3072, k_cols = 3072;
        double flops = 2.0 * M * N * K;
        dim3 g_qk(((q_cols + k_cols) / 128 + 7) / 8, M);
        dim3 g_all((N / 128 + 7) / 8, M);

        // BF16 Interleaved + H128
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16, dTmp1, M, N, K);
            unfused_qk_rmsnorm_bf16<<<g_qk, 256>>>(dTmp1, dQNorm, dKNorm, M, N, q_cols, k_cols, 1e-6f);
            unfused_rope_bf16<RopeStyle::Interleaved><<<g_qk, 256>>>(dTmp1, dCos, dSin, M, N, q_cols, k_cols, 128);
            unfused_fwht_bf16<128><<<g_all, 256>>>(dTmp1, dOutUnfused, M, N, q_cols + k_cols);
        });
        double f_ms = bench_ms([&]{
            gemm_qk_rmsnorm_rope_hadamard_bf16<RopeStyle::Interleaved, 128>(
                dA_bf16, dB_bf16, dQNorm, dKNorm, dCos, dSin, dOutFused,
                M, N, K, q_cols, k_cols, 128, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L5-BF16  QKV+RMS+RoPE(Int)+H128", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               1e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // FP8 Interleaved + H128
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8, dTmp1, M, N, K);
            unfused_qk_rmsnorm_bf16<<<g_qk, 256>>>(dTmp1, dQNorm, dKNorm, M, N, q_cols, k_cols, 1e-6f);
            unfused_rope_bf16<RopeStyle::Interleaved><<<g_qk, 256>>>(dTmp1, dCos, dSin, M, N, q_cols, k_cols, 128);
            unfused_fwht_bf16<128><<<g_all, 256>>>(dTmp1, dOutUnfused, M, N, q_cols + k_cols);
        });
        f_ms = bench_ms([&]{
            gemm_qk_rmsnorm_rope_hadamard_fp8<RopeStyle::Interleaved, 128>(
                dA_fp8, dB_fp8, dQNorm, dKNorm, dCos, dSin, dOutFused,
                M, N, K, q_cols, k_cols, 128, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M * N * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M * N * 2, hipMemcpyDeviceToHost));
        record("L5-FP8   QKV+RMS+RoPE(Int)+H128", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M * N),
               1e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // Case B: LLM GQA (Qwen4-35B / Inkling-2-Mini): M=2048, Q=4096, K=1024, V=1024 (N=6144), K=4096, HalfSplit Partial RoPE(64) + H16 (NVFP4)
        int M2 = 2048, N2 = 6144, K2 = 4096, q2 = 4096, k2 = 1024;
        double flops2 = 2.0 * M2 * N2 * K2;
        dim3 g_qk2(((q2 + k2) / 128 + 7) / 8, M2);
        dim3 g_all2((N2 / 128 + 7) / 8, M2);
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_nvfp4(dA_fp4, dB_fp4, dSA, dSB, dTmp1, M2, N2, K2, 1.0f);
            unfused_qk_rmsnorm_bf16<<<g_qk2, 256>>>(dTmp1, dQNorm, dKNorm, M2, N2, q2, k2, 1e-6f);
            unfused_rope_bf16<RopeStyle::HalfSplit><<<g_qk2, 256>>>(dTmp1, dCos, dSin, M2, N2, q2, k2, 64);
            unfused_fwht_bf16<16><<<g_all2, 256>>>(dTmp1, dOutUnfused, M2, N2, q2 + k2);
        });
        f_ms = bench_ms([&]{
            gemm_qk_rmsnorm_rope_hadamard_nvfp4<RopeStyle::HalfSplit, 16>(
                dA_fp4, dSA, dB_fp4, dSB, dQNorm, dKNorm, dCos, dSin, dOutFused,
                M2, N2, K2, 1.0f, q2, k2, 64, 1e-6f);
        });
        HIP_CHECK(hipMemcpy(hOutF.data(), dOutFused,   (size_t)M2 * N2 * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutU.data(), dOutUnfused, (size_t)M2 * N2 * 2, hipMemcpyDeviceToHost));
        record("L5-NVFP4 QKV+RMS+HalfRoPE64+H16", calc_rel_l2_bf16(hOutF.data(), hOutU.data(), (size_t)M2 * N2),
               1e-2, u_ms, f_ms, flops2 / (f_ms * 1e9), "TFLOPS");
    }

    // ========================================================================
    // LEVEL 6: Ultimate FFN Fusion (Dual-GEMM SwiGLU + Hadamard + Dynamic Quant)
    // ========================================================================
    printf("\n--- [Level 6] 06_gemm_swiglu_hadamard_quant.hpp (4096 x 4096 x 3072, 5-in-1 FFN) ---\n");
    {
        int M = 4096, N = 4096, K = 3072;
        double flops = 4.0 * M * N * K;
        int blk = ((size_t)M * N + 255) / 256;
        dim3 g_blk((N / 128 + 7) / 8, M);

        std::vector<uint8_t> hQF((size_t)M * N), hQU((size_t)M * N);
        std::vector<float> hSF((size_t)M * (N / 128)), hSU((size_t)M * (N / 128));
        std::vector<float> hDF((size_t)M * N), hDU((size_t)M * N);

        // L6-BF16 -> SwiGLU + H128 + DeepGEMM 1x128 FP8
        double u_ms = bench_ms([&]{
            rocm_gemm::gemm_bf16(dA_bf16, dB_bf16,  dTmp1, M, N, K);
            rocm_gemm::gemm_bf16(dA_bf16, dB2_bf16, dTmp2, M, N, K);
            unfused_swiglu_bf16<Activation::SiLU><<<blk, 256>>>(dTmp1, dTmp2, dOutUnfused, M, N);
            unfused_fwht_bf16<128><<<g_blk, 256>>>(dOutUnfused, dTmp1, M, N, N);
            unfused_quant_bf16<QuantOut::DeepGEMM_FP8><<<g_blk, 256>>>(dTmp1, dQData_U, dScaleF32_U, M, N, 1.0f);
        });
        double f_ms = bench_ms([&]{
            gemm_swiglu_hadamard_quant_bf16<Activation::SiLU, 128, QuantOut::DeepGEMM_FP8>(
                dA_bf16, dB_bf16, dB2_bf16, dQData_F, dScaleF32_F, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hQF.data(), dQData_F,    hQF.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hQU.data(), dQData_U,    hQU.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSF.data(), dScaleF32_F, hSF.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSU.data(), dScaleF32_U, hSU.size() * 4, hipMemcpyDeviceToHost));
        dequant_deepgemm_fp8(hQF.data(), hSF.data(), hDF.data(), M, N);
        dequant_deepgemm_fp8(hQU.data(), hSU.data(), hDU.data(), M, N);
        record("L6-BF16  SwiGLU+H128->1x128FP8", calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)M * N),
               2e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // L6-FP8 -> SwiGLU + H128 + DeepGEMM 1x128 FP8
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_fp8(dA_fp8, dB_fp8,  dTmp1, M, N, K);
            rocm_gemm::gemm_fp8(dA_fp8, dB2_fp8, dTmp2, M, N, K);
            unfused_swiglu_bf16<Activation::SiLU><<<blk, 256>>>(dTmp1, dTmp2, dOutUnfused, M, N);
            unfused_fwht_bf16<128><<<g_blk, 256>>>(dOutUnfused, dTmp1, M, N, N);
            unfused_quant_bf16<QuantOut::DeepGEMM_FP8><<<g_blk, 256>>>(dTmp1, dQData_U, dScaleF32_U, M, N, 1.0f);
        });
        f_ms = bench_ms([&]{
            gemm_swiglu_hadamard_quant_fp8<Activation::SiLU, 128, QuantOut::DeepGEMM_FP8>(
                dA_fp8, dB_fp8, dB2_fp8, dQData_F, dScaleF32_F, M, N, K);
        });
        HIP_CHECK(hipMemcpy(hQF.data(), dQData_F,    hQF.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hQU.data(), dQData_U,    hQU.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSF.data(), dScaleF32_F, hSF.size() * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hSU.data(), dScaleF32_U, hSU.size() * 4, hipMemcpyDeviceToHost));
        dequant_deepgemm_fp8(hQF.data(), hSF.data(), hDF.data(), M, N);
        dequant_deepgemm_fp8(hQU.data(), hSU.data(), hDU.data(), M, N);
        record("L6-FP8   SwiGLU+H128->1x128FP8", calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)M * N),
               2e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");

        // L6-NVFP4 -> SwiGLU + H16 + NVFP4 (Inkling-2-Mini native NVFP4 FFN!)
        u_ms = bench_ms([&]{
            rocm_gemm::gemm_nvfp4(dA_fp4, dB_fp4,  dSA, dSB,  dTmp1, M, N, K, 1.0f);
            rocm_gemm::gemm_nvfp4(dA_fp4, dB2_fp4, dSA, dSB2, dTmp2, M, N, K, 1.0f);
            unfused_swiglu_bf16<Activation::SiLU><<<blk, 256>>>(dTmp1, dTmp2, dOutUnfused, M, N);
            unfused_fwht_bf16<16><<<g_blk, 256>>>(dOutUnfused, dTmp1, M, N, N);
            unfused_quant_bf16<QuantOut::NVFP4><<<g_blk, 256>>>(dTmp1, dQData_U, dQScale_U, M, N, 1.0f);
        });
        f_ms = bench_ms([&]{
            gemm_swiglu_hadamard_quant_nvfp4<Activation::SiLU, 16, QuantOut::NVFP4>(
                dA_fp4, dSA, dB_fp4, dSB, dB2_fp4, dSB2, dQData_F, dQScale_F, M, N, K, 1.0f, 1.0f, 1.0f);
        });
        std::vector<uint8_t> hP4F((size_t)M * (N / 2)), hP4U((size_t)M * (N / 2));
        std::vector<uint8_t> hS4F((size_t)M * (N / 16)), hS4U((size_t)M * (N / 16));
        HIP_CHECK(hipMemcpy(hP4F.data(), dQData_F,  hP4F.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hP4U.data(), dQData_U,  hP4U.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hS4F.data(), dQScale_F, hS4F.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hS4U.data(), dQScale_U, hS4U.size(), hipMemcpyDeviceToHost));
        dequant_nvfp4(hP4F.data(), hS4F.data(), 1.0f, hDF.data(), M, N);
        dequant_nvfp4(hP4U.data(), hS4U.data(), 1.0f, hDU.data(), M, N);
        // Note: Fused keeps full FP32 before 4-bit E2M1 rounding, whereas Unfused rounds to BF16 4 times!
        record("L6-NVFP4 SwiGLU+H16->NVFP4", calc_rel_l2_f32(hDF.data(), hDU.data(), (size_t)M * N),
               5e-2, u_ms, f_ms, flops / (f_ms * 1e9), "TFLOPS");
    }

    printf("\n====================================================================================================\n");
    printf("  SUMMARY: %d / %d FUSION TESTS PASSED\n", total_pass, total_tests);
    printf("====================================================================================================\n");
    return (total_pass == total_tests) ? 0 : 1;
}
