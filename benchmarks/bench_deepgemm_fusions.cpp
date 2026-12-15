// ============================================================================
// bench_deepgemm_fusions.cpp — Verification & Silicon Benchmark for
//   DeepGEMM 1x128 x 128x128 Block-Scaled FP8 Fused Kernels:
//     - L01: gemm_bias_act_deepgemm_fp8          (GEMM + Bias + SiLU/GELU)
//     - L02: gemm_adaln_residual_deepgemm_fp8    (GEMM + Bias + AdaLN-Zero Gate + Residual)
//     - L06: gemm_swiglu_hadamard_quant_deepgemm_fp8 (Dual-GEMM SwiGLU + H128 + Direct DeepGEMM FP8!)
//     - L13: gemm_qkv_sage_prep_deepgemm_fp8     (7-in-1 QKV + Norm + RoPE + H128 + SageQuant + BHSD!)
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cstring>

#include "rdna4/gemm_base.hpp"
#include "rdna4/01_gemm_bias_act.hpp"
#include "rdna4/02_gemm_adaln_residual.hpp"
#include "rdna4/06_gemm_swiglu_hadamard_quant.hpp"
#include "rdna4/13_gemm_qkv_sage_prep.hpp"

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

static inline float h_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u, exp = (b >> 3) & 0xFu, mant = b & 7u;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        float v = ldexpf((float)mant, -9);
        return sign ? -v : v;
    }
    if (exp == 15 && mant == 7) return 0.0f;
    float v = ldexpf(1.0f + (float)mant / 8.0f, (int)exp - 7);
    return sign ? -v : v;
}
static inline uint8_t h_f32_to_e4m3(float x) {
    if (x > 448.0f) x = 448.0f;
    if (x < -448.0f) x = -448.0f;
    uint8_t best = 0; float bd = 1e30f;
    for (int i = 0; i < 256; i++) {
        if ((i & 0x7F) == 0x7F) continue;
        float v = h_e4m3_to_f32((uint8_t)i);
        float d = fabsf(v - x);
        if (d < bd) { bd = d; best = (uint8_t)i; }
    }
    return best;
}

// Fast lookup table for host E4M3 conversion
static float g_e4m3_lut[256];
static void init_e4m3_lut() {
    for (int i = 0; i < 256; i++) g_e4m3_lut[i] = h_e4m3_to_f32((uint8_t)i);
}

// Quantize host FP32 A [M, K] -> DeepGEMM 1x128 FP8 (scaleA [K/128, M])
static void quant_A_1x128(const std::vector<float>& A, int M, int K,
                          std::vector<uint8_t>& Aq, std::vector<float>& sA) {
    int nkb = K / 128;
    Aq.resize((size_t)M * K);
    sA.resize((size_t)nkb * M);
    for (int m = 0; m < M; m++) {
        for (int kb = 0; kb < nkb; kb++) {
            float am = 0.0f;
            for (int k = 0; k < 128; k++) am = fmaxf(am, fabsf(A[(size_t)m * K + kb * 128 + k]));
            float sc = fmaxf(am / 448.0f, 1e-12f);
            sA[(size_t)kb * M + m] = sc;
            float inv = 1.0f / sc;
            for (int k = 0; k < 128; k++) {
                float x = fminf(fmaxf(A[(size_t)m * K + kb * 128 + k] * inv, -448.0f), 448.0f);
                // Fast round via IEEE-754 exponent/mantissa
                int sign = (x < 0) ? 0x80 : 0;
                float ax = fabsf(x);
                if (ax < ldexpf(0.5f, -9)) { Aq[(size_t)m * K + kb * 128 + k] = (uint8_t)sign; continue; }
                int e; float m_f = frexpf(ax, &e); // ax = m_f * 2^e, m_f in [0.5, 1)
                int exp_u = e + 6;
                uint8_t out;
                if (exp_u <= 0) {
                    int m3 = (int)lrintf(ax * 512.0f);
                    out = (uint8_t)(sign | (m3 > 7 ? 8 : m3));
                } else {
                    int m3 = (int)lrintf((m_f * 2.0f - 1.0f) * 8.0f);
                    if (m3 == 8) { m3 = 0; exp_u++; }
                    if (exp_u >= 15) { exp_u = 15; if (m3 > 6) m3 = 6; }
                    out = (uint8_t)(sign | (exp_u << 3) | m3);
                }
                Aq[(size_t)m * K + kb * 128 + k] = out;
            }
        }
    }
}

// Quantize host FP32 B [N, K] -> DeepGEMM 128x128 FP8 (scaleB [ceil(N/128), K/128])
static void quant_B_128x128(const std::vector<float>& B, int N, int K,
                            std::vector<uint8_t>& Bq, std::vector<float>& sB) {
    int nnb = (N + 127) / 128, nkb = K / 128;
    Bq.resize((size_t)N * K);
    sB.resize((size_t)nnb * nkb);
    for (int nb = 0; nb < nnb; nb++) {
        int n0 = nb * 128, n1 = std::min(n0 + 128, N);
        for (int kb = 0; kb < nkb; kb++) {
            float am = 0.0f;
            for (int n = n0; n < n1; n++)
                for (int k = 0; k < 128; k++)
                    am = fmaxf(am, fabsf(B[(size_t)n * K + kb * 128 + k]));
            float sc = fmaxf(am / 448.0f, 1e-12f);
            sB[(size_t)nb * nkb + kb] = sc;
            float inv = 1.0f / sc;
            for (int n = n0; n < n1; n++) {
                for (int k = 0; k < 128; k++) {
                    float x = fminf(fmaxf(B[(size_t)n * K + kb * 128 + k] * inv, -448.0f), 448.0f);
                    int sign = (x < 0) ? 0x80 : 0;
                    float ax = fabsf(x);
                    if (ax < ldexpf(0.5f, -9)) { Bq[(size_t)n * K + kb * 128 + k] = (uint8_t)sign; continue; }
                    int e; float m_f = frexpf(ax, &e);
                    int exp_u = e + 6;
                    uint8_t out;
                    if (exp_u <= 0) {
                        int m3 = (int)lrintf(ax * 512.0f);
                        out = (uint8_t)(sign | (m3 > 7 ? 8 : m3));
                    } else {
                        int m3 = (int)lrintf((m_f * 2.0f - 1.0f) * 8.0f);
                        if (m3 == 8) { m3 = 0; exp_u++; }
                        if (exp_u >= 15) { exp_u = 15; if (m3 > 6) m3 = 6; }
                        out = (uint8_t)(sign | (exp_u << 3) | m3);
                    }
                    Bq[(size_t)n * K + kb * 128 + k] = out;
                }
            }
        }
    }
}

template <typename Fn>
static double bench_ms(Fn fn, int warmup = 5, int iters = 20) {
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

// Host FWHT helper (matches wave32_fwht_4f<128>)
static void host_fwht_128(float* x) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += h * 2) {
            for (int j = i; j < i + h; j++) {
                float a = x[j], b = x[j + h];
                x[j] = a + b; x[j + h] = a - b;
            }
        }
    }
    float inv = 1.0f / sqrtf(128.0f);
    for (int i = 0; i < 128; i++) x[i] *= inv;
}

int main() {
    init_e4m3_lut();
    hipDeviceProp_t prop; HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("====================================================================================================\n");
    printf("  DeepGEMM 1x128 x 128x128 Block-Scaled FP8 Fused Kernels — Accuracy & Silicon Speed\n");
    printf("  GPU: %s (%s)\n", prop.name, prop.gcnArchName);
    printf("====================================================================================================\n\n");

    // ---- PART 1: EXACT NUMERICAL VERIFICATION (M=256, N=256/384, K=512) ----
    int all_pass = 1;
    {
        const int M = 256, N = 256, K = 512;
        uint32_t rng = 12345u;
        std::vector<float> hA(M * K), hB(N * K), hB2(N * K), hBias(N), hGate(N), hRes(M * N);
        for (auto& x : hA)   x = rand_u(rng) * 0.5f;
        for (auto& x : hB)   x = rand_u(rng) * 0.5f;
        for (auto& x : hB2)  x = rand_u(rng) * 0.5f;
        for (auto& x : hBias) x = rand_u(rng) * 0.1f;
        for (auto& x : hGate) x = rand_u(rng) * 0.8f;
        for (auto& x : hRes)  x = rand_u(rng) * 1.0f;

        std::vector<uint8_t> hAq, hBq, hB2q;
        std::vector<float> hsA, hsB, hsB2;
        quant_A_1x128(hA, M, K, hAq, hsA);
        quant_B_128x128(hB, N, K, hBq, hsB);
        quant_B_128x128(hB2, N, K, hB2q, hsB2);

        std::vector<uint16_t> hBias16(N), hGate16(N), hRes16(M * N);
        for (int i = 0; i < N; i++) { hBias16[i] = h_f2bf16(hBias[i]); hGate16[i] = h_f2bf16(hGate[i]); }
        for (int i = 0; i < M * N; i++) hRes16[i] = h_f2bf16(hRes[i]);

        // Exact dequantized FP32 reference matmuls
        std::vector<float> ref1(M * N, 0.0f), ref2(M * N, 0.0f);
        for (int m = 0; m < M; m++) {
            for (int n = 0; n < N; n++) {
                double a1 = 0.0, a2 = 0.0;
                for (int kb = 0; kb < K / 128; kb++) {
                    double t1 = 0.0, t2 = 0.0;
                    for (int k = 0; k < 128; k++) {
                        float av = g_e4m3_lut[hAq[(size_t)m * K + kb * 128 + k]];
                        t1 += (double)av * g_e4m3_lut[hBq[(size_t)n * K + kb * 128 + k]];
                        t2 += (double)av * g_e4m3_lut[hB2q[(size_t)n * K + kb * 128 + k]];
                    }
                    a1 += t1 * hsA[(size_t)kb * M + m] * hsB[(size_t)(n / 128) * (K / 128) + kb];
                    a2 += t2 * hsA[(size_t)kb * M + m] * hsB2[(size_t)(n / 128) * (K / 128) + kb];
                }
                ref1[m * N + n] = (float)a1;
                ref2[m * N + n] = (float)a2;
            }
        }

        uint8_t *dAq, *dBq, *dB2q, *dOut8;
        float *dsA, *dsB, *dsB2, *dOutS;
        uint16_t *dBias, *dGate, *dRes, *dC;
        HIP_CHECK(hipMalloc(&dAq, M * K)); HIP_CHECK(hipMalloc(&dBq, N * K)); HIP_CHECK(hipMalloc(&dB2q, N * K));
        HIP_CHECK(hipMalloc(&dsA, (K / 128) * M * 4));
        HIP_CHECK(hipMalloc(&dsB, (N / 128) * (K / 128) * 4));
        HIP_CHECK(hipMalloc(&dsB2, (N / 128) * (K / 128) * 4));
        HIP_CHECK(hipMalloc(&dBias, N * 2)); HIP_CHECK(hipMalloc(&dGate, N * 2));
        HIP_CHECK(hipMalloc(&dRes, M * N * 2)); HIP_CHECK(hipMalloc(&dC, M * N * 2));
        HIP_CHECK(hipMalloc(&dOut8, M * N)); HIP_CHECK(hipMalloc(&dOutS, (N / 128) * M * 4));
        HIP_CHECK(hipMemcpy(dAq, hAq.data(), M * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dBq, hBq.data(), N * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB2q, hB2q.data(), N * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsA, hsA.data(), hsA.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsB, hsB.data(), hsB.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsB2, hsB2.data(), hsB2.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dBias, hBias16.data(), N * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dGate, hGate16.data(), N * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dRes, hRes16.data(), M * N * 2, hipMemcpyHostToDevice));

        std::vector<uint16_t> hC(M * N);
        auto check_bf16 = [&](const char* name, const std::vector<float>& ref) {
            HIP_CHECK(hipMemcpy(hC.data(), dC, M * N * 2, hipMemcpyDeviceToHost));
            double err = 0.0, norm = 0.0;
            for (int i = 0; i < M * N; i++) {
                double d = (double)h_bf162f(hC[i]) - ref[i];
                err += d * d; norm += (double)ref[i] * ref[i];
            }
            double rel = sqrt(err / (norm + 1e-12));
            bool ok = rel < 1e-2; if (!ok) all_pass = 0;
            printf("  [VERIFY] %-46s | rel_L2 = %.6f  [%s]\n", name, rel, ok ? "PASS" : "FAIL");
        };

        // 1. L01 DeepGEMM FP8 + Bias + SiLU
        gemm_bias_act_deepgemm_fp8<Activation::SiLU>(dAq, dBq, dsA, dsB, dBias, dC, M, N, K);
        std::vector<float> ref_l01(M * N);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                float x = ref1[m * N + n] + h_bf162f(hBias16[n]);
                ref_l01[m * N + n] = x / (1.0f + expf(-x));
            }
        check_bf16("L01 gemm_bias_act_deepgemm_fp8 (SiLU)", ref_l01);

        // 2. L02 DeepGEMM FP8 + Bias + AdaLN-Zero Gate + Residual
        gemm_adaln_residual_deepgemm_fp8<GateMode::PerChannel>(dAq, dBq, dsA, dsB, dBias, dGate, dRes, dC, M, N, K);
        std::vector<float> ref_l02(M * N);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                float x = ref1[m * N + n] + h_bf162f(hBias16[n]);
                ref_l02[m * N + n] = h_bf162f(hRes16[m * N + n]) + h_bf162f(hGate16[n]) * x;
            }
        check_bf16("L02 gemm_adaln_residual_deepgemm_fp8", ref_l02);

        // 3. L06 DeepGEMM FP8 SwiGLU + H128 + Direct DeepGEMM FP8 Output
        gemm_swiglu_hadamard_quant_deepgemm_fp8<Activation::SiLU, 128, QuantOut::DeepGEMM_FP8>(
            dAq, dsA, dBq, dsB, dB2q, dsB2, dOut8, dOutS, M, N, K);
        std::vector<uint8_t> hOut8(M * N); std::vector<float> hOutS((N / 128) * M);
        HIP_CHECK(hipMemcpy(hOut8.data(), dOut8, M * N, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hOutS.data(), dOutS, hOutS.size() * 4, hipMemcpyDeviceToHost));
        double e6 = 0.0, n6 = 0.0;
        for (int m = 0; m < M; m++) {
            for (int nb = 0; nb < N / 128; nb++) {
                float blk[128];
                for (int c = 0; c < 128; c++) {
                    float g = ref1[m * N + nb * 128 + c];
                    float u = ref2[m * N + nb * 128 + c];
                    blk[c] = (g / (1.0f + expf(-g))) * u;
                }
                host_fwht_128(blk);
                float sc = hOutS[(size_t)nb * M + m];
                for (int c = 0; c < 128; c++) {
                    float got = g_e4m3_lut[hOut8[(size_t)m * N + nb * 128 + c]] * sc;
                    double d = (double)got - blk[c];
                    e6 += d * d; n6 += (double)blk[c] * blk[c];
                }
            }
        }
        double rel6 = sqrt(e6 / (n6 + 1e-12));
        bool ok6 = rel6 < 0.05; if (!ok6) all_pass = 0;
        printf("  [VERIFY] %-46s | rel_L2 = %.6f  [%s] (FP8 output floor ~0.03)\n",
               "L06 gemm_swiglu_hadamard_quant_deepgemm_fp8", rel6, ok6 ? "PASS" : "FAIL");

        // 4. L13 DeepGEMM FP8 7-in-1 QKV-SagePrep (q_cols=128, k_cols=128, v_cols=128 -> N=384)
        const int Nqkv = 384;
        std::vector<float> hWqkv(Nqkv * K);
        for (auto& x : hWqkv) x = rand_u(rng) * 0.5f;
        std::vector<uint8_t> hWqkv_q; std::vector<float> hsWqkv;
        quant_B_128x128(hWqkv, Nqkv, K, hWqkv_q, hsWqkv);
        uint8_t *dWqkv, *dQq, *dKq, *dVq;
        float *dsWqkv, *dsQ, *dsK, *dsV, *dCos, *dSin;
        uint16_t *dNW;
        HIP_CHECK(hipMalloc(&dWqkv, Nqkv * K)); HIP_CHECK(hipMalloc(&dsWqkv, (Nqkv / 128) * (K / 128) * 4));
        HIP_CHECK(hipMalloc(&dQq, M * 128)); HIP_CHECK(hipMalloc(&dKq, M * 128)); HIP_CHECK(hipMalloc(&dVq, M * 128));
        HIP_CHECK(hipMalloc(&dsQ, M * 4)); HIP_CHECK(hipMalloc(&dsK, M * 4)); HIP_CHECK(hipMalloc(&dsV, (M / 64) * 128 * 4));
        HIP_CHECK(hipMalloc(&dCos, M * 64 * 4)); HIP_CHECK(hipMalloc(&dSin, M * 64 * 4));
        HIP_CHECK(hipMalloc(&dNW, 128 * 2));
        std::vector<uint16_t> hOnes(128, h_f2bf16(1.0f));
        std::vector<float> hCos(M * 64, 1.0f), hSin(M * 64, 0.0f);
        HIP_CHECK(hipMemcpy(dWqkv, hWqkv_q.data(), Nqkv * K, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsWqkv, hsWqkv.data(), hsWqkv.size() * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dNW, hOnes.data(), 128 * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dCos, hCos.data(), M * 64 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSin, hSin.data(), M * 64 * 4, hipMemcpyHostToDevice));

        gemm_qkv_sage_prep_deepgemm_fp8<RopeStyle::Interleaved, QKQuantMode::INT8, 128>(
            dAq, dsA, dWqkv, dsWqkv, dNW, dNW, dCos, dSin,
            dQq, dsQ, dKq, dsK, dVq, dsV, M, Nqkv, K, 128, 128, 128, 1e-6f);
        std::vector<int8_t> hQq(M * 128); std::vector<float> hsQ(M);
        std::vector<uint8_t> hVq(M * 128); std::vector<float> hsV((M / 64) * 128);
        HIP_CHECK(hipMemcpy(hQq.data(), dQq, M * 128, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hsQ.data(), dsQ, M * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hVq.data(), dVq, M * 128, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(hsV.data(), dsV, hsV.size() * 4, hipMemcpyDeviceToHost));

        // Verify Q (RMSNorm + H128 + INT8) & V (64x1 FP8)
        double eq = 0, nq = 0, ev = 0, nv = 0;
        for (int m = 0; m < M; m++) {
            float qrow[128], vrow[128];
            double sq = 0.0;
            for (int c = 0; c < 128; c++) {
                double aq = 0.0, av = 0.0;
                for (int kb = 0; kb < K / 128; kb++) {
                    double tq = 0.0, tv = 0.0;
                    for (int k = 0; k < 128; k++) {
                        float a = g_e4m3_lut[hAq[(size_t)m * K + kb * 128 + k]];
                        tq += (double)a * g_e4m3_lut[hWqkv_q[(size_t)c * K + kb * 128 + k]];
                        tv += (double)a * g_e4m3_lut[hWqkv_q[(size_t)(256 + c) * K + kb * 128 + k]];
                    }
                    aq += tq * hsA[(size_t)kb * M + m] * hsWqkv[(size_t)0 * (K / 128) + kb];
                    av += tv * hsA[(size_t)kb * M + m] * hsWqkv[(size_t)2 * (K / 128) + kb];
                }
                qrow[c] = (float)aq; sq += aq * aq;
                vrow[c] = (float)av;
            }
            float inv_rms = 1.0f / sqrtf((float)(sq / 128.0) + 1e-6f);
            for (int c = 0; c < 128; c++) qrow[c] *= inv_rms;
            host_fwht_128(qrow);
            for (int c = 0; c < 128; c++) {
                float gotq = (float)hQq[m * 128 + c] * hsQ[m];
                double dq = (double)gotq - qrow[c]; eq += dq * dq; nq += (double)qrow[c] * qrow[c];
                float gotv = g_e4m3_lut[hVq[m * 128 + c]] * hsV[(m / 64) * 128 + c];
                double dv = (double)gotv - vrow[c]; ev += dv * dv; nv += (double)vrow[c] * vrow[c];
            }
        }
        double relq = sqrt(eq / (nq + 1e-12)), relv = sqrt(ev / (nv + 1e-12));
        bool ok13 = (relq < 0.02 && relv < 0.05); if (!ok13) all_pass = 0;
        printf("  [VERIFY] %-46s | Q_relL2=%.5f, V_relL2=%.5f  [%s]\n",
               "L13 gemm_qkv_sage_prep_deepgemm_fp8 (7-in-1)", relq, relv, ok13 ? "PASS" : "FAIL");

        HIP_CHECK(hipFree(dAq)); HIP_CHECK(hipFree(dBq)); HIP_CHECK(hipFree(dB2q));
        HIP_CHECK(hipFree(dsA)); HIP_CHECK(hipFree(dsB)); HIP_CHECK(hipFree(dsB2));
        HIP_CHECK(hipFree(dBias)); HIP_CHECK(hipFree(dGate)); HIP_CHECK(hipFree(dRes)); HIP_CHECK(hipFree(dC));
        HIP_CHECK(hipFree(dOut8)); HIP_CHECK(hipFree(dOutS));
        HIP_CHECK(hipFree(dWqkv)); HIP_CHECK(hipFree(dsWqkv));
        HIP_CHECK(hipFree(dQq)); HIP_CHECK(hipFree(dKq)); HIP_CHECK(hipFree(dVq));
        HIP_CHECK(hipFree(dsQ)); HIP_CHECK(hipFree(dsK)); HIP_CHECK(hipFree(dsV));
        HIP_CHECK(hipFree(dCos)); HIP_CHECK(hipFree(dSin)); HIP_CHECK(hipFree(dNW));
    }

    // ---- PART 2: SILICON SPEED BENCHMARKS (Qwen-Image 2.1 / FLUX / Qwen4-35B Shapes) ----
    printf("\n====================================================================================================\n");
    printf("  SILICON SPEED (RX 9060 XT gfx1200): DeepGEMM 1x128 x 128x128 Block-Scaled FP8 Fused Engine\n");
    printf("====================================================================================================\n");
    {
        const int M = 4096, K = 3072, N_ffn = 12288, N_qkv = 9216;
        uint8_t *dA, *dB, *dB2, *dOut8, *dQq, *dKq, *dVq;
        float *dsA, *dsB, *dsB2, *dOutS, *dsQ, *dsK, *dsV, *dCos, *dSin;
        uint16_t *dBias, *dGate, *dRes, *dC, *dNW;
        HIP_CHECK(hipMalloc(&dA, (size_t)M * K));
        HIP_CHECK(hipMalloc(&dB, (size_t)N_ffn * K));
        HIP_CHECK(hipMalloc(&dB2, (size_t)N_ffn * K));
        HIP_CHECK(hipMalloc(&dsA, (size_t)(K / 128) * M * 4));
        HIP_CHECK(hipMalloc(&dsB, (size_t)(N_ffn / 128) * (K / 128) * 4));
        HIP_CHECK(hipMalloc(&dsB2, (size_t)(N_ffn / 128) * (K / 128) * 4));
        HIP_CHECK(hipMalloc(&dBias, N_ffn * 2)); HIP_CHECK(hipMalloc(&dGate, N_ffn * 2));
        HIP_CHECK(hipMalloc(&dRes, (size_t)M * N_ffn * 2)); HIP_CHECK(hipMalloc(&dC, (size_t)M * N_ffn * 2));
        HIP_CHECK(hipMalloc(&dOut8, (size_t)M * N_ffn)); HIP_CHECK(hipMalloc(&dOutS, (size_t)(N_ffn / 128) * M * 4));
        HIP_CHECK(hipMalloc(&dQq, (size_t)M * 3072)); HIP_CHECK(hipMalloc(&dKq, (size_t)M * 3072)); HIP_CHECK(hipMalloc(&dVq, (size_t)M * 3072));
        HIP_CHECK(hipMalloc(&dsQ, (size_t)24 * M * 4)); HIP_CHECK(hipMalloc(&dsK, (size_t)24 * M * 4));
        HIP_CHECK(hipMalloc(&dsV, (size_t)24 * (M / 64) * 128 * 4));
        HIP_CHECK(hipMalloc(&dCos, (size_t)M * 64 * 4)); HIP_CHECK(hipMalloc(&dSin, (size_t)M * 64 * 4));
        HIP_CHECK(hipMalloc(&dNW, 128 * 2));
        HIP_CHECK(hipMemset(dA, 0x38, (size_t)M * K)); HIP_CHECK(hipMemset(dB, 0x38, (size_t)N_ffn * K));
        HIP_CHECK(hipMemset(dB2, 0x38, (size_t)N_ffn * K));
        std::vector<float> h1s((size_t)(N_ffn / 128) * M, 0.01f);
        std::vector<uint16_t> h1b((size_t)M * N_ffn, h_f2bf16(0.5f));
        HIP_CHECK(hipMemcpy(dsA, h1s.data(), (size_t)(K / 128) * M * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsB, h1s.data(), (size_t)(N_ffn / 128) * (K / 128) * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsB2, h1s.data(), (size_t)(N_ffn / 128) * (K / 128) * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dBias, h1b.data(), N_ffn * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dGate, h1b.data(), N_ffn * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dRes, h1b.data(), (size_t)M * N_ffn * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dCos, h1s.data(), (size_t)M * 64 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dSin, h1s.data(), (size_t)M * 64 * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dNW, h1b.data(), 128 * 2, hipMemcpyHostToDevice));

        double ms0 = bench_ms([&]{
            rocm_gemm::gemm_deepgemm_fp8(dA, dB, dsA, dsB, dC, M, N_ffn, K);
        });
        printf("  BASE gemm_deepgemm_fp8      (4096x12288x3072) | %6.3f ms | %6.1f TFLOPS\n",
               ms0, (2.0 * M * N_ffn * K) / (ms0 * 1e9));

        double ms1 = bench_ms([&]{
            gemm_bias_act_deepgemm_fp8<Activation::SiLU>(dA, dB, dsA, dsB, dBias, dC, M, N_ffn, K);
        });
        printf("  L01 DeepGEMM+Bias+SiLU      (4096x12288x3072) | %6.3f ms | %6.1f TFLOPS\n",
               ms1, (2.0 * M * N_ffn * K) / (ms1 * 1e9));

        double ms2 = bench_ms([&]{
            gemm_adaln_residual_deepgemm_fp8<GateMode::PerChannel>(dA, dB, dsA, dsB, dBias, dGate, dRes, dC, M, K, K);
        });
        printf("  L02 DeepGEMM+AdaLN+Residual (4096x 3072x3072) | %6.3f ms | %6.1f TFLOPS\n",
               ms2, (2.0 * M * K * K) / (ms2 * 1e9));

        double ms6 = bench_ms([&]{
            gemm_swiglu_hadamard_quant_deepgemm_fp8<Activation::SiLU, 128, QuantOut::DeepGEMM_FP8>(
                dA, dsA, dB, dsB, dB2, dsB2, dOut8, dOutS, M, 8192, K);
        });
        printf("  L06 DeepGEMM SwiGLU+H128+Q  (4096x 8192x3072) | %6.3f ms | %6.1f TFLOPS (Dual-GEMM!)\n",
               ms6, (4.0 * M * 8192 * K) / (ms6 * 1e9));

        double ms13 = bench_ms([&]{
            gemm_qkv_sage_prep_deepgemm_fp8<RopeStyle::Interleaved, QKQuantMode::INT8, 128>(
                dA, dsA, dB, dsB, dNW, dNW, dCos, dSin,
                dQq, dsQ, dKq, dsK, dVq, dsV, M, N_qkv, K, 3072, 3072, 128, 1e-6f);
        });
        printf("  L13 DeepGEMM 7-in-1 QKVPrep (4096x 9216x3072) | %6.3f ms | %6.1f TFLOPS\n",
               ms13, (2.0 * M * N_qkv * K) / (ms13 * 1e9));

        HIP_CHECK(hipFree(dA)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dB2));
        HIP_CHECK(hipFree(dsA)); HIP_CHECK(hipFree(dsB)); HIP_CHECK(hipFree(dsB2));
        HIP_CHECK(hipFree(dBias)); HIP_CHECK(hipFree(dGate)); HIP_CHECK(hipFree(dRes)); HIP_CHECK(hipFree(dC));
        HIP_CHECK(hipFree(dOut8)); HIP_CHECK(hipFree(dOutS));
        HIP_CHECK(hipFree(dQq)); HIP_CHECK(hipFree(dKq)); HIP_CHECK(hipFree(dVq));
        HIP_CHECK(hipFree(dsQ)); HIP_CHECK(hipFree(dsK)); HIP_CHECK(hipFree(dsV));
        HIP_CHECK(hipFree(dCos)); HIP_CHECK(hipFree(dSin)); HIP_CHECK(hipFree(dNW));
    }
    printf("====================================================================================================\n");
    printf("  ALL DEEPGEMM FUSED TESTS: %s\n", all_pass ? "4/4 PASS" : "SOME FAILED");
    printf("====================================================================================================\n");
    return all_pass ? 0 : 1;
}
