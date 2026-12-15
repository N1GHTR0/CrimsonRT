// ============================================================================
// bench_quant_accuracy.cpp — Exact Numerical Accuracy Benchmark on gfx1200:
//   FP32 Ground Truth vs BF16 vs DeepGEMM (1x128 FP8) vs NVFP4 (1x16 FP4)
//   tested on BOTH Standard Gaussian AND Heavy-Tailed Outlier LLM/DiT tensors,
//   with and without Online FWHT Hadamard rotation (H128 / H16)!
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cstring>
#include <algorithm>

#include "rdna4/gemm_base.hpp"
#include "rdna4/common.hpp"

#define HIP_CHECK(x) do { hipError_t err_ = (x); if (err_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); exit(1); } } while(0)

static inline uint16_t h_f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
static inline float h_bf162f(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline float h_e4m3_to_f(uint8_t x) {
    int s = (x >> 7) & 1, e = (x >> 3) & 15, m = x & 7;
    if (e == 15 && m == 7) return 0.0f;
    float v = (e == 0) ? ldexpf((float)m / 8.0f, -6) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return s ? -v : v;
}
static inline uint8_t h_f_to_e4m3(float f) {
    if (f == 0.0f) return 0;
    uint8_t s = (f < 0) ? 0x80 : 0;
    float af = fabsf(f); if (af > 448.0f) af = 448.0f;
    uint8_t best = 0; float best_err = 1e30f;
    for (int code = 0; code < 127; code++) {
        float val = h_e4m3_to_f((uint8_t)code);
        float err = fabsf(val - af);
        if (err < best_err) { best_err = err; best = (uint8_t)code; }
    }
    return s | best;
}
static inline uint8_t h_f_to_e2m1(float x) {
    uint8_t s = (x < 0.0f) ? 8u : 0u; float ax = fabsf(x);
    uint8_t c = (ax < 0.25f) ? 0 : (ax < 0.75f) ? 1 : (ax < 1.25f) ? 2 : (ax < 1.75f) ? 3
              : (ax < 2.50f) ? 4 : (ax < 3.50f) ? 5 : (ax < 5.00f) ? 6 : 7;
    return s | c;
}
static inline uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static inline float rand_normal(uint32_t& s) {
    float u1 = ((float)(xorshift32(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float u2 = ((float)(xorshift32(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

// Host FWHT along K in blocks of H
static void fwht_rows(std::vector<float>& X, int rows, int K, int H) {
    float inv_sqrt = 1.0f / sqrtf((float)H);
    for (int r = 0; r < rows; r++) {
        float* row = X.data() + (size_t)r * K;
        for (int blk = 0; blk < K; blk += H) {
            for (int step = 1; step < H; step <<= 1) {
                for (int i = 0; i < H; i += step * 2) {
                    for (int j = 0; j < step; j++) {
                        float u = row[blk + i + j];
                        float v = row[blk + i + j + step];
                        row[blk + i + j]        = u + v;
                        row[blk + i + j + step] = u - v;
                    }
                }
            }
            for (int i = 0; i < H; i++) row[blk + i] *= inv_sqrt;
        }
    }
}

// Exact FP32 reference GEMM on GPU: C_fp32 = A_fp32 @ B_fp32^T
__global__ void fp32_ref_gemm(const float* __restrict__ A, const float* __restrict__ B,
                              float* __restrict__ C, int M, int N, int K) {
    int col = blockIdx.x * 16 + threadIdx.x;
    int row = blockIdx.y * 16 + threadIdx.y;
    if (row >= M || col >= N) return;
    double acc = 0.0;
    const float* a = A + (size_t)row * K;
    const float* b = B + (size_t)col * K;
    for (int k = 0; k < K; k++) acc += (double)a[k] * (double)b[k];
    C[(size_t)row * N + col] = (float)acc;
}

struct Metrics {
    double rel_l2;
    double sqnr_db;
    double cos_sim;
    double max_abs;
};

static Metrics eval_metrics(const std::vector<uint16_t>& got_bf16, const std::vector<float>& ref) {
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0, max_e = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        double g = h_bf162f(got_bf16[i]);
        double r = ref[i];
        double d = g - r;
        err2 += d * d; ref2 += r * r; got2 += g * g; dot += g * r;
        if (fabs(d) > max_e) max_e = fabs(d);
    }
    double rel = sqrt(err2 / (ref2 + 1e-30));
    double sqnr = 10.0 * log10((ref2 + 1e-30) / (err2 + 1e-30));
    double cos_s = dot / (sqrt(ref2 * got2) + 1e-30);
    return {rel, sqnr, cos_s, max_e};
}

static void run_scenario(const char* title, bool add_outliers) {
    const int M = 1024, N = 1024, K = 3072; // Realistic FLUX/Qwen4 K=3072!
    uint32_t rng = add_outliers ? 0x99887766u : 0x11223344u;

    std::vector<float> hA((size_t)M * K), hB((size_t)N * K);
    // Generate realistic LLM/DiT activations (sigma ~ 1/sqrt(K)) and weights
    float scA = 1.0f, scB = 1.0f / sqrtf((float)K);
    for (size_t i = 0; i < hA.size(); i++) hA[i] = rand_normal(rng) * scA;
    for (size_t i = 0; i < hB.size(); i++) hB[i] = rand_normal(rng) * scB;

    if (add_outliers) {
        // Inject realistic LLM channel outliers: 1% of K-channels have 15x larger activation magnitude!
        for (int k = 0; k < K; k += 100) {
            for (int m = 0; m < M; m++) hA[(size_t)m * K + k] *= 15.0f;
        }
    }

    // 1. Exact FP64-accumulated FP32 Ground Truth on GPU
    float *dAf, *dBf, *dCf;
    HIP_CHECK(hipMalloc(&dAf, hA.size()*4)); HIP_CHECK(hipMalloc(&dBf, hB.size()*4)); HIP_CHECK(hipMalloc(&dCf, (size_t)M*N*4));
    HIP_CHECK(hipMemcpy(dAf, hA.data(), hA.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dBf, hB.data(), hB.size()*4, hipMemcpyHostToDevice));
    fp32_ref_gemm<<<dim3(N/16, M/16), dim3(16, 16)>>>(dAf, dBf, dCf, M, N, K);
    std::vector<float> hRef((size_t)M * N);
    HIP_CHECK(hipMemcpy(hRef.data(), dCf, hRef.size()*4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dAf)); HIP_CHECK(hipFree(dBf)); HIP_CHECK(hipFree(dCf));

    uint16_t* dOut; HIP_CHECK(hipMalloc(&dOut, (size_t)M*N*2));
    std::vector<uint16_t> hOut((size_t)M * N);

    printf("====================================================================================================\n");
    printf("  SCENARIO: %s  (M=%d, N=%d, K=%d)\n", title, M, N, K);
    printf("====================================================================================================\n");
    printf("  %-36s | %-10s | %-10s | %-10s | %-10s\n", "Format", "rel_L2", "SQNR (dB)", "CosineSim", "MaxAbsErr");
    printf("  -------------------------------------+------------+------------+------------+-----------\n");

    auto print_row = [&](const char* name, Metrics m) {
        printf("  %-36s | %9.5f%% | %7.2f dB | %10.6f | %10.5f\n",
               name, m.rel_l2 * 100.0, m.sqnr_db, m.cos_sim, m.max_abs);
    };

    // 2. Our BF16 GEMM
    {
        std::vector<uint16_t> a16(hA.size()), b16(hB.size());
        for (size_t i = 0; i < hA.size(); i++) a16[i] = h_f2bf16(hA[i]);
        for (size_t i = 0; i < hB.size(); i++) b16[i] = h_f2bf16(hB[i]);
        uint16_t *dA, *dB;
        HIP_CHECK(hipMalloc(&dA, a16.size()*2)); HIP_CHECK(hipMalloc(&dB, b16.size()*2));
        HIP_CHECK(hipMemcpy(dA, a16.data(), a16.size()*2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, b16.data(), b16.size()*2, hipMemcpyHostToDevice));
        rocm_gemm::gemm_bf16(dA, dB, dOut, M, N, K);
        HIP_CHECK(hipMemcpy(hOut.data(), dOut, hOut.size()*2, hipMemcpyDeviceToHost));
        print_row("BF16 GEMM (baseline)", eval_metrics(hOut, hRef));
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB));
    }

    // 3. Plain Per-Tensor FP8 (no block scaling!)
    {
        float amaxA = 0, amaxB = 0;
        for (float v : hA) amaxA = fmaxf(amaxA, fabsf(v));
        for (float v : hB) amaxB = fmaxf(amaxB, fabsf(v));
        float sA = amaxA / 448.0f, sB = amaxB / 448.0f;
        std::vector<uint8_t> a8(hA.size()), b8(hB.size());
        for (size_t i = 0; i < hA.size(); i++) a8[i] = h_f_to_e4m3(hA[i] / sA);
        for (size_t i = 0; i < hB.size(); i++) b8[i] = h_f_to_e4m3(hB[i] / sB);
        // Run via DeepGEMM with uniform scales = sA, sB (identical to per-tensor FP8!)
        int kb = K / 128, nb = N / 128;
        std::vector<float> vSA((size_t)kb * M, sA), vSB((size_t)nb * kb, sB);
        uint8_t *dA, *dB; float *dSA, *dSB;
        HIP_CHECK(hipMalloc(&dA, a8.size())); HIP_CHECK(hipMalloc(&dB, b8.size()));
        HIP_CHECK(hipMalloc(&dSA, vSA.size()*4)); HIP_CHECK(hipMalloc(&dSB, vSB.size()*4));
        HIP_CHECK(hipMemcpy(dA, a8.data(), a8.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, b8.data(), b8.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSA, vSA.data(), vSA.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSB, vSB.data(), vSB.size()*4, hipMemcpyHostToDevice));
        rocm_gemm::gemm_deepgemm_fp8(dA, dB, dSA, dSB, dOut, M, N, K);
        HIP_CHECK(hipMemcpy(hOut.data(), dOut, hOut.size()*2, hipMemcpyDeviceToHost));
        print_row("Per-Tensor FP8 (no block scale)", eval_metrics(hOut, hRef));
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dSA)); HIP_CHECK(hipFree(dSB));
    }

    // 4. DeepGEMM 1x128 x 128x128 Block-Scaled FP8 (Plain & + H128 Hadamard)
    for (int use_had = 0; use_had <= 1; use_had++) {
        std::vector<float> Acur = hA, Bcur = hB;
        if (use_had) { fwht_rows(Acur, M, K, 128); fwht_rows(Bcur, N, K, 128); }
        int kb = K / 128, nb = N / 128;
        std::vector<uint8_t> a8(hA.size()), b8(hB.size());
        std::vector<float> vSA((size_t)kb * M), vSB((size_t)nb * kb);
        for (int m = 0; m < M; m++) {
            for (int kbi = 0; kbi < kb; kbi++) {
                float amax = 0.0f;
                for (int k = 0; k < 128; k++) amax = fmaxf(amax, fabsf(Acur[(size_t)m * K + kbi*128 + k]));
                float sc = fmaxf(amax / 448.0f, 1e-12f);
                vSA[(size_t)kbi * M + m] = sc;
                for (int k = 0; k < 128; k++) a8[(size_t)m * K + kbi*128 + k] = h_f_to_e4m3(Acur[(size_t)m * K + kbi*128 + k] / sc);
            }
        }
        for (int nbi = 0; nbi < nb; nbi++) {
            for (int kbi = 0; kbi < kb; kbi++) {
                float amax = 0.0f;
                for (int n = 0; n < 128; n++)
                    for (int k = 0; k < 128; k++)
                        amax = fmaxf(amax, fabsf(Bcur[(size_t)(nbi*128 + n) * K + kbi*128 + k]));
                float sc = fmaxf(amax / 448.0f, 1e-12f);
                vSB[(size_t)nbi * kb + kbi] = sc;
                for (int n = 0; n < 128; n++)
                    for (int k = 0; k < 128; k++)
                        b8[(size_t)(nbi*128 + n) * K + kbi*128 + k] = h_f_to_e4m3(Bcur[(size_t)(nbi*128 + n) * K + kbi*128 + k] / sc);
            }
        }
        uint8_t *dA, *dB; float *dSA, *dSB;
        HIP_CHECK(hipMalloc(&dA, a8.size())); HIP_CHECK(hipMalloc(&dB, b8.size()));
        HIP_CHECK(hipMalloc(&dSA, vSA.size()*4)); HIP_CHECK(hipMalloc(&dSB, vSB.size()*4));
        HIP_CHECK(hipMemcpy(dA, a8.data(), a8.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, b8.data(), b8.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSA, vSA.data(), vSA.size()*4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSB, vSB.data(), vSB.size()*4, hipMemcpyHostToDevice));
        rocm_gemm::gemm_deepgemm_fp8(dA, dB, dSA, dSB, dOut, M, N, K);
        HIP_CHECK(hipMemcpy(hOut.data(), dOut, hOut.size()*2, hipMemcpyDeviceToHost));
        print_row(use_had ? "DeepGEMM 1x128 FP8 + H128 Hadamard" : "DeepGEMM 1x128 FP8 (block-scaled)",
                  eval_metrics(hOut, hRef));
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dSA)); HIP_CHECK(hipFree(dSB));
    }

    // 5. NVFP4 1x16 E2M1 + E4M3 Block-Scaled (Plain & + H16 Hadamard)
    for (int use_had = 0; use_had <= 1; use_had++) {
        std::vector<float> Acur = hA, Bcur = hB;
        if (use_had) { fwht_rows(Acur, M, K, 16); fwht_rows(Bcur, N, K, 16); }
        float amaxA = 0, amaxB = 0;
        for (float v : Acur) amaxA = fmaxf(amaxA, fabsf(v));
        for (float v : Bcur) amaxB = fmaxf(amaxB, fabsf(v));
        // Optimal NVFP4 global scale: map max micro-block scale to ~448.0 (full E4M3 dynamic range!)
        float gA = fmaxf(amaxA / (6.0f * 448.0f), 1e-12f);
        float gB = fmaxf(amaxB / (6.0f * 448.0f), 1e-12f);

        auto quant_nvfp4 = [&](const std::vector<float>& X, int rows, float g,
                               std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_s) {
            int rb = K / 2, nmb = K / 16;
            out_q.assign((size_t)rows * rb, 0);
            out_s.assign((size_t)rows * nmb, 0);
            for (int r = 0; r < rows; r++) {
                for (int mb = 0; mb < nmb; mb++) {
                    float am = 0.0f;
                    for (int k = 0; k < 16; k++) am = fmaxf(am, fabsf(X[(size_t)r * K + mb*16 + k]));
                    uint8_t sc_b = h_f_to_e4m3(fmaxf(am / (6.0f * g), 1e-6f));
                    out_s[(size_t)r * nmb + mb] = sc_b;
                    float eff = fmaxf(h_e4m3_to_f(sc_b) * g, 1e-12f);
                    for (int k = 0; k < 16; k += 2) {
                        uint8_t n0 = h_f_to_e2m1(X[(size_t)r * K + mb*16 + k]     / eff);
                        uint8_t n1 = h_f_to_e2m1(X[(size_t)r * K + mb*16 + k + 1] / eff);
                        out_q[(size_t)r * rb + (mb*8 + k/2)] = n0 | (n1 << 4);
                    }
                }
            }
        };
        std::vector<uint8_t> a4, sA, b4, sB;
        quant_nvfp4(Acur, M, gA, a4, sA);
        quant_nvfp4(Bcur, N, gB, b4, sB);
        uint8_t *dA, *dB, *dSA, *dSB;
        HIP_CHECK(hipMalloc(&dA, a4.size())); HIP_CHECK(hipMalloc(&dB, b4.size()));
        HIP_CHECK(hipMalloc(&dSA, sA.size())); HIP_CHECK(hipMalloc(&dSB, sB.size()));
        HIP_CHECK(hipMemcpy(dA, a4.data(), a4.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, b4.data(), b4.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSA, sA.data(), sA.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSB, sB.data(), sB.size(), hipMemcpyHostToDevice));
        rocm_gemm::gemm_nvfp4(dA, dB, dSA, dSB, dOut, M, N, K, gA * gB);
        HIP_CHECK(hipMemcpy(hOut.data(), dOut, hOut.size()*2, hipMemcpyDeviceToHost));
        print_row(use_had ? "NVFP4 1x16 E2M1 + H16 Hadamard" : "NVFP4 1x16 E2M1 (block-scaled)",
                  eval_metrics(hOut, hRef));
        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dSA)); HIP_CHECK(hipFree(dSB));
    }
    HIP_CHECK(hipFree(dOut));
    printf("\n");
}

int main() {
    run_scenario("1. Clean Gaussian Activations & Weights (DiT / Well-Conditioned)", false);
    run_scenario("2. Heavy-Tailed 15x Channel Outliers (Real LLM: Qwen4 / Inkling-2)", true);
    return 0;
}
