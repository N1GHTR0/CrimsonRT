// ============================================================================
// bench_gemv_decode.cpp — Verification & Bandwidth Benchmark for [Level 15]
//   Decode GEMV (M = 1, 4, 8) vs smallM_32 WMMA across BF16, DeepGEMM FP8, NVFP4
//   + Fused Dual-GEMV SwiGLU on Qwen4-35B & Inkling-2-Mini shapes!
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
#include "rdna4/15_gemv_decode.hpp"

#define HIP_CHECK(x) do { hipError_t err_ = (x); if (err_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); exit(1); } } while(0)

using namespace rdna4;

static inline uint16_t h_f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
static inline float h_bf162f(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static inline float rand_u(uint32_t& s) { return ((float)(xorshift32(s) & 0xFFFFu) / 32768.0f) - 1.0f; }

static float g_e4m3[256];
static const float g_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
static void init_lut() {
    for (int i = 0; i < 256; i++) {
        uint32_t s = (i >> 7) & 1u, e = (i >> 3) & 15u, m = i & 7u;
        if (e == 0) g_e4m3[i] = (m == 0) ? 0.0f : (s ? -ldexpf((float)m, -9) : ldexpf((float)m, -9));
        else if (e == 15 && m == 7) g_e4m3[i] = 0.0f;
        else { float v = ldexpf(1.0f + (float)m / 8.0f, (int)e - 7); g_e4m3[i] = s ? -v : v; }
    }
}

template <typename Fn>
static double bench_ms(Fn fn, int warmup = 10, int iters = 100) {
    for (int i = 0; i < warmup; i++) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e; HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
    HIP_CHECK(hipEventRecord(s));
    for (int i = 0; i < iters; i++) fn();
    HIP_CHECK(hipEventRecord(e));
    HIP_CHECK(hipEventSynchronize(e));
    float ms = 0.0f; HIP_CHECK(hipEventElapsedTime(&ms, s, e));
    HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
    return (double)ms / iters;
}

int main() {
    init_lut();
    hipDeviceProp_t prop; HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("====================================================================================================\n");
    printf("  [Level 15] Bandwidth-Saturating Decode GEMV (M = 1, 4, 8): BF16 / DeepGEMM FP8 / NVFP4 + SwiGLU\n");
    printf("  GPU: %s (%s) — Peak GDDR6 ~320 GB/s\n", prop.name, prop.gcnArchName);
    printf("====================================================================================================\n\n");

    // ---- PART 1: EXACT VERIFICATION (M=4, N=512, K=1024) ----
    int all_pass = 1;
    {
        const int M = 4, N = 512, K = 1024;
        uint32_t rng = 777u;
        std::vector<uint16_t> hXb(M * K), hWb(N * K), hW2b(N * K), hBias(N), hRes(M * N), hY(M * N);
        for (auto& x : hXb)   x = h_f2bf16(rand_u(rng) * 0.5f);
        for (auto& x : hWb)   x = h_f2bf16(rand_u(rng) * 0.5f);
        for (auto& x : hW2b)  x = h_f2bf16(rand_u(rng) * 0.5f);
        for (auto& x : hBias) x = h_f2bf16(rand_u(rng) * 0.1f);
        for (auto& x : hRes)  x = h_f2bf16(rand_u(rng) * 0.5f);

        uint16_t *dXb, *dWb, *dW2b, *dBias, *dRes, *dY;
        HIP_CHECK(hipMalloc(&dXb, M * K * 2)); HIP_CHECK(hipMalloc(&dWb, N * K * 2)); HIP_CHECK(hipMalloc(&dW2b, N * K * 2));
        HIP_CHECK(hipMalloc(&dBias, N * 2)); HIP_CHECK(hipMalloc(&dRes, M * N * 2)); HIP_CHECK(hipMalloc(&dY, M * N * 2));
        HIP_CHECK(hipMemcpy(dXb, hXb.data(), M * K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dWb, hWb.data(), N * K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dW2b, hW2b.data(), N * K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dBias, hBias.data(), N * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dRes, hRes.data(), M * N * 2, hipMemcpyHostToDevice));

        auto check = [&](const char* name, const std::vector<float>& ref) {
            HIP_CHECK(hipMemcpy(hY.data(), dY, M * N * 2, hipMemcpyDeviceToHost));
            double e = 0, n = 0;
            for (int i = 0; i < M * N; i++) {
                double d = (double)h_bf162f(hY[i]) - ref[i];
                e += d * d; n += (double)ref[i] * ref[i];
            }
            double rel = sqrt(e / (n + 1e-12));
            bool ok = rel < 5e-3; if (!ok) all_pass = 0;
            printf("  [VERIFY] %-44s | rel_L2 = %.6f  [%s]\n", name, rel, ok ? "PASS" : "FAIL");
        };

        // 1. BF16 GEMV + Bias + Residual
        gemv_decode_bf16<Activation::None, true>(dXb, dWb, dBias, dRes, dY, M, N, K);
        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double a = 0;
                for (int k = 0; k < K; k++) a += (double)h_bf162f(hXb[m * K + k]) * h_bf162f(hWb[n * K + k]);
                ref[m * N + n] = (float)a + h_bf162f(hBias[n]) + h_bf162f(hRes[m * N + n]);
            }
        check("L15 gemv_decode_bf16 (+Bias+Res, M=4)", ref);

        // 2. BF16 Dual-GEMV SwiGLU
        gemv_decode_swiglu_bf16<Activation::SiLU>(dXb, dWb, dW2b, dY, M, N, K);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double g = 0, u = 0;
                for (int k = 0; k < K; k++) {
                    double xv = h_bf162f(hXb[m * K + k]);
                    g += xv * h_bf162f(hWb[n * K + k]);
                    u += xv * h_bf162f(hW2b[n * K + k]);
                }
                ref[m * N + n] = (float)((g / (1.0 + exp(-g))) * u);
            }
        check("L15 gemv_decode_swiglu_bf16 (M=4)", ref);

        // 3. DeepGEMM FP8 GEMV + SwiGLU
        std::vector<uint8_t> hX8(M * K), hW8(N * K), hW28(N * K);
        std::vector<float> hsX((K / 128) * M), hsW((N / 128) * (K / 128)), hsW2((N / 128) * (K / 128));
        for (auto& x : hX8)  { uint8_t b = (uint8_t)(xorshift32(rng) & 0x7Fu); if (b == 0x7F) b = 0x38; x = b | ((xorshift32(rng) & 1) << 7); }
        for (auto& x : hW8)  { uint8_t b = (uint8_t)(xorshift32(rng) & 0x3Fu); x = b | ((xorshift32(rng) & 1) << 7); }
        for (auto& x : hW28) { uint8_t b = (uint8_t)(xorshift32(rng) & 0x3Fu); x = b | ((xorshift32(rng) & 1) << 7); }
        for (auto& s : hsX)  s = 0.02f + 0.01f * fabsf(rand_u(rng));
        for (auto& s : hsW)  s = 0.02f + 0.01f * fabsf(rand_u(rng));
        for (auto& s : hsW2) s = 0.02f + 0.01f * fabsf(rand_u(rng));
        uint8_t *dX8, *dW8, *dW28; float *dsX, *dsW, *dsW2;
        HIP_CHECK(hipMalloc(&dX8, M * K)); HIP_CHECK(hipMalloc(&dW8, N * K)); HIP_CHECK(hipMalloc(&dW28, N * K));
        HIP_CHECK(hipMalloc(&dsX, hsX.size() * 4)); HIP_CHECK(hipMalloc(&dsW, hsW.size() * 4)); HIP_CHECK(hipMalloc(&dsW2, hsW2.size() * 4));
        HIP_CHECK(hipMemcpy(dX8, hX8.data(), M * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dW8, hW8.data(), N * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dW28, hW28.data(), N * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsX, hsX.data(), hsX.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsW, hsW.data(), hsW.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsW2, hsW2.data(), hsW2.size() * 4, hipMemcpyHostToDevice));

        gemv_decode_deepgemm_fp8<Activation::None, false>(dX8, dsX, dW8, dsW, nullptr, nullptr, dY, M, N, K);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double a = 0;
                for (int kb = 0; kb < K / 128; kb++) {
                    double t = 0;
                    for (int k = 0; k < 128; k++) t += (double)g_e4m3[hX8[m * K + kb * 128 + k]] * g_e4m3[hW8[n * K + kb * 128 + k]];
                    a += t * hsX[kb * M + m] * hsW[(n / 128) * (K / 128) + kb];
                }
                ref[m * N + n] = (float)a;
            }
        check("L15 gemv_decode_deepgemm_fp8 (M=4)", ref);

        gemv_decode_swiglu_deepgemm_fp8<Activation::SiLU>(dX8, dsX, dW8, dsW, dW28, dsW2, dY, M, N, K);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double ag = 0, au = 0;
                for (int kb = 0; kb < K / 128; kb++) {
                    double tg = 0, tu = 0;
                    for (int k = 0; k < 128; k++) {
                        double xv = g_e4m3[hX8[m * K + kb * 128 + k]];
                        tg += xv * g_e4m3[hW8[n * K + kb * 128 + k]];
                        tu += xv * g_e4m3[hW28[n * K + kb * 128 + k]];
                    }
                    double sx = hsX[kb * M + m];
                    ag += tg * sx * hsW[(n / 128) * (K / 128) + kb];
                    au += tu * sx * hsW2[(n / 128) * (K / 128) + kb];
                }
                ref[m * N + n] = (float)((ag / (1.0 + exp(-ag))) * au);
            }
        check("L15 gemv_decode_swiglu_deepgemm_fp8 (M=4)", ref);

        // 4. NVFP4 GEMV + SwiGLU
        std::vector<uint8_t> hX4(M * K / 2), hW4(N * K / 2), hW24(N * K / 2);
        std::vector<uint8_t> hsX4(M * K / 16), hsW4(N * K / 16), hsW24(N * K / 16);
        for (auto& x : hX4)   x = (uint8_t)(xorshift32(rng) & 0xFFu);
        for (auto& x : hW4)   x = (uint8_t)(xorshift32(rng) & 0xFFu);
        for (auto& x : hW24)  x = (uint8_t)(xorshift32(rng) & 0xFFu);
        for (auto& s : hsX4)  s = (uint8_t)(0x28 + (xorshift32(rng) & 0x1Fu));
        for (auto& s : hsW4)  s = (uint8_t)(0x28 + (xorshift32(rng) & 0x1Fu));
        for (auto& s : hsW24) s = (uint8_t)(0x28 + (xorshift32(rng) & 0x1Fu));
        uint8_t *dX4, *dW4, *dW24, *dsX4, *dsW4, *dsW24;
        HIP_CHECK(hipMalloc(&dX4, hX4.size())); HIP_CHECK(hipMalloc(&dW4, hW4.size())); HIP_CHECK(hipMalloc(&dW24, hW24.size()));
        HIP_CHECK(hipMalloc(&dsX4, hsX4.size())); HIP_CHECK(hipMalloc(&dsW4, hsW4.size())); HIP_CHECK(hipMalloc(&dsW24, hsW24.size()));
        HIP_CHECK(hipMemcpy(dX4, hX4.data(), hX4.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dW4, hW4.data(), hW4.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dW24, hW24.data(), hW24.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsX4, hsX4.data(), hsX4.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsW4, hsW4.data(), hsW4.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsW24, hsW24.data(), hsW24.size(), hipMemcpyHostToDevice));

        float gs = 0.05f;
        gemv_decode_nvfp4<Activation::None, false>(dX4, dsX4, dW4, dsW4, nullptr, nullptr, dY, M, N, K, gs);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double a = 0;
                for (int mb = 0; mb < K / 16; mb++) {
                    double t = 0;
                    for (int b = 0; b < 8; b++) {
                        uint8_t xb = hX4[m * (K / 2) + mb * 8 + b], wb = hW4[n * (K / 2) + mb * 8 + b];
                        t += (double)g_e2m1[xb & 15] * g_e2m1[wb & 15] + (double)g_e2m1[xb >> 4] * g_e2m1[wb >> 4];
                    }
                    a += t * g_e4m3[hsX4[m * (K / 16) + mb]] * g_e4m3[hsW4[n * (K / 16) + mb]];
                }
                ref[m * N + n] = (float)(a * gs);
            }
        check("L15 gemv_decode_nvfp4 (M=4)", ref);

        gemv_decode_swiglu_nvfp4<Activation::SiLU>(dX4, dsX4, dW4, dsW4, dW24, dsW24, dY, M, N, K, gs, gs);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double ag = 0, au = 0;
                for (int mb = 0; mb < K / 16; mb++) {
                    double tg = 0, tu = 0;
                    for (int b = 0; b < 8; b++) {
                        uint8_t xb = hX4[m * (K / 2) + mb * 8 + b];
                        uint8_t gb = hW4[n * (K / 2) + mb * 8 + b], ub = hW24[n * (K / 2) + mb * 8 + b];
                        double x0 = g_e2m1[xb & 15], x1 = g_e2m1[xb >> 4];
                        tg += x0 * g_e2m1[gb & 15] + x1 * g_e2m1[gb >> 4];
                        tu += x0 * g_e2m1[ub & 15] + x1 * g_e2m1[ub >> 4];
                    }
                    double sx = g_e4m3[hsX4[m * (K / 16) + mb]];
                    ag += tg * sx * g_e4m3[hsW4[n * (K / 16) + mb]];
                    au += tu * sx * g_e4m3[hsW24[n * (K / 16) + mb]];
                }
                ag *= gs; au *= gs;
                ref[m * N + n] = (float)((ag / (1.0 + exp(-ag))) * au);
            }
        check("L15 gemv_decode_swiglu_nvfp4 (M=4)", ref);

        HIP_CHECK(hipFree(dXb)); HIP_CHECK(hipFree(dWb)); HIP_CHECK(hipFree(dW2b));
        HIP_CHECK(hipFree(dBias)); HIP_CHECK(hipFree(dRes)); HIP_CHECK(hipFree(dY));
        HIP_CHECK(hipFree(dX8)); HIP_CHECK(hipFree(dW8)); HIP_CHECK(hipFree(dW28));
        HIP_CHECK(hipFree(dsX)); HIP_CHECK(hipFree(dsW)); HIP_CHECK(hipFree(dsW2));
        HIP_CHECK(hipFree(dX4)); HIP_CHECK(hipFree(dW4)); HIP_CHECK(hipFree(dW24));
        HIP_CHECK(hipFree(dsX4)); HIP_CHECK(hipFree(dsW4)); HIP_CHECK(hipFree(dsW24));
    }

    // ---- PART 2: BANDWIDTH BENCHMARK vs smallM_32 WMMA (Qwen4-35B / Inkling-2-Mini Decode) ----
    printf("\n====================================================================================================\n");
    printf("  DECODE SPEEDUP & BANDWIDTH: L15 Decode GEMV vs smallM_32 WMMA (N=12288, K=4096 -> 100MB BF16 W!)\n");
    printf("====================================================================================================\n");
    {
        const int N = 12288, K = 4096;
        uint16_t *dXb, *dWb, *dW2b, *dY;
        uint8_t  *dX8, *dW8, *dW28, *dX4, *dW4, *dW24, *dsX4, *dsW4, *dsW24;
        float    *dsX, *dsW, *dsW2;
        HIP_CHECK(hipMalloc(&dXb, 8 * K * 2)); HIP_CHECK(hipMalloc(&dWb, (size_t)N * K * 2));
        HIP_CHECK(hipMalloc(&dW2b, (size_t)N * K * 2)); HIP_CHECK(hipMalloc(&dY, 8 * N * 2));
        HIP_CHECK(hipMalloc(&dX8, 8 * K)); HIP_CHECK(hipMalloc(&dW8, (size_t)N * K)); HIP_CHECK(hipMalloc(&dW28, (size_t)N * K));
        HIP_CHECK(hipMalloc(&dsX, (K / 128) * 8 * 4));
        HIP_CHECK(hipMalloc(&dsW, (size_t)(N / 128) * (K / 128) * 4));
        HIP_CHECK(hipMalloc(&dsW2, (size_t)(N / 128) * (K / 128) * 4));
        HIP_CHECK(hipMalloc(&dX4, 8 * K / 2)); HIP_CHECK(hipMalloc(&dW4, (size_t)N * K / 2)); HIP_CHECK(hipMalloc(&dW24, (size_t)N * K / 2));
        HIP_CHECK(hipMalloc(&dsX4, 8 * K / 16)); HIP_CHECK(hipMalloc(&dsW4, (size_t)N * K / 16)); HIP_CHECK(hipMalloc(&dsW24, (size_t)N * K / 16));
        HIP_CHECK(hipMemset(dXb, 0x3C, 8 * K * 2)); HIP_CHECK(hipMemset(dWb, 0x3C, (size_t)N * K * 2));
        HIP_CHECK(hipMemset(dW2b, 0x3C, (size_t)N * K * 2));
        HIP_CHECK(hipMemset(dX8, 0x38, 8 * K)); HIP_CHECK(hipMemset(dW8, 0x38, (size_t)N * K));
        HIP_CHECK(hipMemset(dW28, 0x38, (size_t)N * K));
        std::vector<float> f1((size_t)(N / 128) * (K / 128), 0.01f);
        HIP_CHECK(hipMemcpy(dsX, f1.data(), (K / 128) * 8 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsW, f1.data(), f1.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsW2, f1.data(), f1.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(dX4, 0x22, 8 * K / 2)); HIP_CHECK(hipMemset(dW4, 0x22, (size_t)N * K / 2));
        HIP_CHECK(hipMemset(dW24, 0x22, (size_t)N * K / 2));
        HIP_CHECK(hipMemset(dsX4, 0x38, 8 * K / 16)); HIP_CHECK(hipMemset(dsW4, 0x38, (size_t)N * K / 16));
        HIP_CHECK(hipMemset(dsW24, 0x38, (size_t)N * K / 16));

        double bf16_bytes = (double)N * K * 2.0;
        double fp8_bytes  = (double)N * K * 1.0;
        double fp4_bytes  = (double)N * K * 0.5625;

        for (int M : {1, 4, 8}) {
            double wmma_b = bench_ms([&]{ rocm_gemm::gemm_bf16(dXb, dWb, dY, M, N, K); });
            double gemv_b = bench_ms([&]{ gemv_decode_bf16(dXb, dWb, nullptr, nullptr, dY, M, N, K); });
            double wmma_d = bench_ms([&]{ rocm_gemm::gemm_deepgemm_fp8(dX8, dW8, dsX, dsW, dY, M, N, K); });
            double gemv_d = bench_ms([&]{ gemv_decode_deepgemm_fp8(dX8, dsX, dW8, dsW, nullptr, nullptr, dY, M, N, K); });
            double wmma_4 = bench_ms([&]{ rocm_gemm::gemm_nvfp4(dX4, dW4, dsX4, dsW4, dY, M, N, K, 1.0f); });
            double gemv_4 = bench_ms([&]{ gemv_decode_nvfp4(dX4, dsX4, dW4, dsW4, nullptr, nullptr, dY, M, N, K, 1.0f); });

            printf("  M=%d | BF16     : WMMA=%6.3fms -> GEMV=%6.3fms (%5.1f GB/s, %4.2fx)\n",
                   M, wmma_b, gemv_b, (bf16_bytes / 1e9) / (gemv_b / 1e3), wmma_b / gemv_b);
            printf("  M=%d | DeepFP8  : WMMA=%6.3fms -> GEMV=%6.3fms (%5.1f GB/s, %4.2fx, %4.2fx vs BF16-GEMV)\n",
                   M, wmma_d, gemv_d, (fp8_bytes / 1e9) / (gemv_d / 1e3), wmma_d / gemv_d, gemv_b / gemv_d);
            printf("  M=%d | NVFP4    : WMMA=%6.3fms -> GEMV=%6.3fms (%5.1f GB/s, %4.2fx, %4.2fx vs BF16-GEMV)\n",
                   M, wmma_4, gemv_4, (fp4_bytes / 1e9) / (gemv_4 / 1e3), wmma_4 / gemv_4, gemv_b / gemv_4);
        }
        printf("  --------------------------------------------------------------------------------------------------\n");
        double sg_b = bench_ms([&]{ gemv_decode_swiglu_bf16(dXb, dWb, dW2b, dY, 1, N, K); });
        double sg_d = bench_ms([&]{ gemv_decode_swiglu_deepgemm_fp8(dX8, dsX, dW8, dsW, dW28, dsW2, dY, 1, N, K); });
        double sg_4 = bench_ms([&]{ gemv_decode_swiglu_nvfp4(dX4, dsX4, dW4, dsW4, dW24, dsW24, dY, 1, N, K, 1.0f, 1.0f); });
        printf("  M=1 Fused Dual-GEMV SwiGLU (N=12288,K=4096): BF16=%6.3fms (%5.1f GB/s) | DeepFP8=%6.3fms (%5.1f GB/s) | NVFP4=%6.3fms (%5.1f GB/s)\n",
               sg_b, (2.0 * bf16_bytes / 1e9) / (sg_b / 1e3),
               sg_d, (2.0 * fp8_bytes  / 1e9) / (sg_d / 1e3),
               sg_4, (2.0 * fp4_bytes  / 1e9) / (sg_4 / 1e3));

        HIP_CHECK(hipFree(dXb)); HIP_CHECK(hipFree(dWb)); HIP_CHECK(hipFree(dW2b)); HIP_CHECK(hipFree(dY));
        HIP_CHECK(hipFree(dX8)); HIP_CHECK(hipFree(dW8)); HIP_CHECK(hipFree(dW28));
        HIP_CHECK(hipFree(dsX)); HIP_CHECK(hipFree(dsW)); HIP_CHECK(hipFree(dsW2));
        HIP_CHECK(hipFree(dX4)); HIP_CHECK(hipFree(dW4)); HIP_CHECK(hipFree(dW24));
        HIP_CHECK(hipFree(dsX4)); HIP_CHECK(hipFree(dsW4)); HIP_CHECK(hipFree(dsW24));
    }
    printf("====================================================================================================\n");
    printf("  ALL L15 DECODE GEMV TESTS: %s\n", all_pass ? "6/6 PASS" : "SOME FAILED");
    printf("====================================================================================================\n");
    return all_pass ? 0 : 1;
}
