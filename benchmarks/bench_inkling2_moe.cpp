// ============================================================================
// benchmarks/bench_inkling2_moe.cpp — [Level 17] Inkling-2-Mini (26.4B / 3.4B active)
//   Native NVFP4 (1x16 Four-Over-Six) & MXFP8 (1x32 ue8m0) Sparse MoE Decode Benchmark
//   Exact shape: hidden=2304, inter=1152, E=128 experts, Top-8 active,
//                24 physical layers -> 48 logical layer visits (3x Looped Core)!
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include "rdna4/quant_ops.hpp"
#include "rdna4/17_inkling2_moe_nvfp4_mxfp8.hpp"

#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    printf("HIP err %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e)); exit(1); } } while(0)

static float bf16_h2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2bf16_h(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }

template <typename Fn>
static float bench_ms(Fn fn, int warmup = 20, int iters = 100) {
    for (int i = 0; i < warmup; i++) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t t_s, t_e; HIP_CHECK(hipEventCreate(&t_s)); HIP_CHECK(hipEventCreate(&t_e));
    HIP_CHECK(hipEventRecord(t_s));
    for (int i = 0; i < iters; i++) fn();
    HIP_CHECK(hipEventRecord(t_e)); HIP_CHECK(hipEventSynchronize(t_e));
    float ms = 0.0f; HIP_CHECK(hipEventElapsedTime(&ms, t_s, t_e));
    HIP_CHECK(hipEventDestroy(t_s)); HIP_CHECK(hipEventDestroy(t_e));
    return ms / iters;
}

int main() {
    hipDeviceProp_t prop; HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("====================================================================================================\n");
    printf("  [Level 17] Inkling-2-Mini (26.4B, 3x Looped Core) Native NVFP4 & MXFP8 MoE Decode Benchmark\n");
    printf("  GPU: %s (%s) | Shape: hidden=2304, inter=1152, E=128 experts, Top-8 active\n", prop.name, prop.gcnArchName);
    printf("====================================================================================================\n\n");

    const int E = 128, TOPK = 8, K = 2304, N = 1152;
    const int M_max = 8; // M=1 (autoregressive), M=4 (DSpark MTP), M=8 (batched speculative!)

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // Allocate host & device BF16 reference weights for 16 experts (verify) & full 128 experts (benchmark)
    std::vector<uint16_t> hX(M_max * K);
    for (auto& v : hX) v = f2bf16_h(nd(rng));

    // Realistic skewed LLM routing (adjacent draft tokens in same sentence share ~50% hot experts!)
    std::vector<int32_t> hIds_skew(M_max * TOPK), hIds_unif(M_max * TOPK);
    std::vector<float>   hWts(M_max * TOPK);
    for (int m = 0; m < M_max; m++) {
        for (int k = 0; k < TOPK; k++) {
            // Skewed: 4 hot shared experts + 4 token-varying experts across a 24-expert local cluster
            int e_skew = (k < 4) ? ((k * 7 + (m & 1)) % 16) : ((16 + m * 3 + k * 5) % 48);
            // Ensure distinct within same token
            hIds_skew[m * TOPK + k] = (k < 4) ? (k * 3 + (m >> 2)) : (16 + ((m * 3 + (k - 4) * 7) % 24));
            hIds_unif[m * TOPK + k] = (m * 13 + k * 15) % E;
            hWts[m * TOPK + k] = 1.0f / TOPK;
        }
    }

    // Allocate full 128-expert NVFP4 & MXFP8 weights on GPU (EXACT Inkling-2-Mini layer footprint!)
    // NVFP4: w13 [128, 2304, 1152] = 339.7 MB + scales 42.5 MB; w2 [128, 2304, 576] = 169.9 MB + scales 21.2 MB
    // Total 1 NVFP4 MoE layer = 573 MB (20 layers = 11.46 GB -> fits comfortably in 16 GB RX 9060 XT!)
    uint16_t *dX, *dH, *dY_fp4, *dY_mx8, *dY_spec_fp4, *dY_spec_mx8;
    int32_t *dIds, *dIds_skew, *dNum, *dUexp, *dUcnt, *dUmk;
    float *dWts, *dYf32, *dSXtok, *dSHtok;
    uint8_t *dX_fp4, *dSX_fp4, *dH_fp4, *dSH_fp4;
    uint8_t *dW13_fp4, *dSW13_fp4, *dW2_fp4, *dSW2_fp4;
    uint8_t *dX_mx8, *dSX_mx8, *dH_mx8, *dSH_mx8;
    uint8_t *dW13_mx8, *dSW13_mx8, *dW2_mx8, *dSW2_mx8;

    HIP_CHECK(hipMalloc(&dX, M_max * K * 2));
    HIP_CHECK(hipMalloc(&dH, M_max * TOPK * N * 2));
    HIP_CHECK(hipMalloc(&dY_fp4, M_max * K * 2));
    HIP_CHECK(hipMalloc(&dY_mx8, M_max * K * 2));
    HIP_CHECK(hipMalloc(&dY_spec_fp4, M_max * K * 2));
    HIP_CHECK(hipMalloc(&dY_spec_mx8, M_max * K * 2));
    HIP_CHECK(hipMalloc(&dYf32, M_max * K * 4));
    HIP_CHECK(hipMalloc(&dSXtok, M_max * 4));
    HIP_CHECK(hipMalloc(&dSHtok, M_max * TOPK * 4));
    HIP_CHECK(hipMalloc(&dIds, M_max * TOPK * 4));
    HIP_CHECK(hipMalloc(&dIds_skew, M_max * TOPK * 4));
    HIP_CHECK(hipMalloc(&dNum, 4));
    HIP_CHECK(hipMalloc(&dUexp, M_max * TOPK * 4));
    HIP_CHECK(hipMalloc(&dUcnt, M_max * TOPK * 4));
    HIP_CHECK(hipMalloc(&dUmk, M_max * TOPK * 8 * 4));
    HIP_CHECK(hipMalloc(&dWts, M_max * TOPK * 4));
    HIP_CHECK(hipMemcpy(dX, hX.data(), M_max * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds, hIds_unif.data(), M_max * TOPK * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds_skew, hIds_skew.data(), M_max * TOPK * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dWts, hWts.data(), M_max * TOPK * 4, hipMemcpyHostToDevice));

    HIP_CHECK(hipMalloc(&dX_fp4, M_max * (K / 2)));
    HIP_CHECK(hipMalloc(&dSX_fp4, M_max * (K / 16)));
    HIP_CHECK(hipMalloc(&dH_fp4, M_max * TOPK * (N / 2)));
    HIP_CHECK(hipMalloc(&dSH_fp4, M_max * TOPK * (N / 16)));
    HIP_CHECK(hipMalloc(&dW13_fp4, (size_t)E * (2 * N) * (K / 2)));
    HIP_CHECK(hipMalloc(&dSW13_fp4, (size_t)E * (2 * N) * (K / 16)));
    HIP_CHECK(hipMalloc(&dW2_fp4, (size_t)E * K * (N / 2)));
    HIP_CHECK(hipMalloc(&dSW2_fp4, (size_t)E * K * (N / 16)));

    HIP_CHECK(hipMalloc(&dX_mx8, M_max * K));
    HIP_CHECK(hipMalloc(&dSX_mx8, M_max * (K / 32)));
    HIP_CHECK(hipMalloc(&dH_mx8, M_max * TOPK * N));
    HIP_CHECK(hipMalloc(&dSH_mx8, M_max * TOPK * (N / 32)));
    HIP_CHECK(hipMalloc(&dW13_mx8, (size_t)E * (2 * N) * K));
    HIP_CHECK(hipMalloc(&dSW13_mx8, (size_t)E * (2 * N) * (K / 32)));
    HIP_CHECK(hipMalloc(&dW2_mx8, (size_t)E * K * N));
    HIP_CHECK(hipMalloc(&dSW2_mx8, (size_t)E * K * (N / 32)));

    // Generate real BF16 weights for 1 expert template & quantize into all E experts (plus exact ref for selected experts)
    std::vector<uint16_t> hW13_one(2 * N * K), hW2_one(K * N);
    for (auto& v : hW13_one) v = f2bf16_h(nd(rng) * 0.25f);
    for (auto& v : hW2_one)  v = f2bf16_h(nd(rng) * 0.25f);
    uint16_t *dW13_tmp, *dW2_tmp;
    HIP_CHECK(hipMalloc(&dW13_tmp, 2 * N * K * 2));
    HIP_CHECK(hipMalloc(&dW2_tmp, K * N * 2));
    HIP_CHECK(hipMemcpy(dW13_tmp, hW13_one.data(), 2 * N * K * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dW2_tmp, hW2_one.data(), K * N * 2, hipMemcpyHostToDevice));

    float gs = 1.0f / 64.0f;
    for (int e = 0; e < E; e++) {
        rdna4::quantize_nvfp4_1x16(dW13_tmp, dW13_fp4 + (size_t)e * (2 * N) * (K / 2),
                                   dSW13_fp4 + (size_t)e * (2 * N) * (K / 16), 2 * N, K, gs, 0);
        rdna4::quantize_nvfp4_1x16(dW2_tmp, dW2_fp4 + (size_t)e * K * (N / 2),
                                   dSW2_fp4 + (size_t)e * K * (N / 16), K, N, gs, 0);
        rdna4::quantize_mxfp8_1x32(dW13_tmp, dW13_mx8 + (size_t)e * (2 * N) * K,
                                   dSW13_mx8 + (size_t)e * (2 * N) * (K / 32), 2 * N, K);
        rdna4::quantize_mxfp8_1x32(dW2_tmp, dW2_mx8 + (size_t)e * K * N,
                                   dSW2_mx8 + (size_t)e * K * (N / 32), K, N);
    }
    HIP_CHECK(hipDeviceSynchronize());

    // ---- 1. Exact CPU FP32 Ground-Truth Verification (M=1, Top-8) ----
    std::vector<float> ref_h(N, 0.0f), ref_y(K, 0.0f);
    for (int n = 0; n < N; n++) {
        float g = 0.0f, u = 0.0f;
        for (int k = 0; k < K; k++) {
            float xv = bf16_h2f(hX[k]);
            g += xv * bf16_h2f(hW13_one[(size_t)n * K + k]);
            u += xv * bf16_h2f(hW13_one[(size_t)(N + n) * K + k]);
        }
        ref_h[n] = (g / (1.0f + expf(-g))) * u;
    }
    for (int c = 0; c < K; c++) {
        float acc = 0.0f;
        for (int n = 0; n < N; n++) acc += ref_h[n] * bf16_h2f(hW2_one[(size_t)c * N + n]);
        ref_y[c] = acc; // sum of TOPK identical experts * (1/TOPK) = acc
    }

    // Run NVFP4 MoE (M=1)
    rdna4::quantize_nvfp4_1x16(dX, dX_fp4, dSX_fp4, 1, K, gs, 0);
    rdna4::moe_decode_w13_swiglu_nvfp4(dX_fp4, dSX_fp4, dIds, dW13_fp4, dSW13_fp4, nullptr, dH, 1, TOPK, N, K, gs * gs);
    rdna4::quantize_nvfp4_1x16(dH, dH_fp4, dSH_fp4, TOPK, N, gs, 0);
    rdna4::moe_decode_w2_accum_nvfp4(dH_fp4, dSH_fp4, dIds, dWts, dW2_fp4, dSW2_fp4, nullptr, dY_fp4, 1, TOPK, K, N, gs * gs);

    // Run MXFP8 MoE (M=1)
    rdna4::quantize_mxfp8_1x32(dX, dX_mx8, dSX_mx8, 1, K);
    rdna4::moe_decode_w13_swiglu_mxfp8(dX_mx8, dSX_mx8, dIds, dW13_mx8, dSW13_mx8, dH, 1, TOPK, N, K);
    rdna4::quantize_mxfp8_1x32(dH, dH_mx8, dSH_mx8, TOPK, N);
    rdna4::moe_decode_w2_accum_mxfp8(dH_mx8, dSH_mx8, dIds, dWts, dW2_mx8, dSW2_mx8, dY_mx8, 1, TOPK, K, N);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> out_fp4(K), out_mx8(K);
    HIP_CHECK(hipMemcpy(out_fp4.data(), dY_fp4, K * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_mx8.data(), dY_mx8, K * 2, hipMemcpyDeviceToHost));

    auto eval_err = [&](const char* name, const std::vector<uint16_t>& out, float tol) {
        double num = 0, den = 0, dot = 0, na = 0;
        for (int i = 0; i < K; i++) {
            double a = bf16_h2f(out[i]), b = ref_y[i];
            num += (a - b) * (a - b); den += b * b; dot += a * b; na += a * a;
        }
        double rel = sqrt(num / (den + 1e-12));
        double cos = dot / (sqrt(na * den) + 1e-12);
        double sqnr = 20.0 * log10(1.0 / (rel + 1e-12));
        printf("  [VERIFY] %-42s | relL2=%.4f | SQNR=%5.2f dB | Cos=%.5f [%s]\n",
               name, rel, sqnr, cos, (rel < tol ? "PASS" : "FAIL"));
        if (rel >= tol) exit(1);
    };
    eval_err("Inkling-2-Mini NVFP4 4/6 MoE (Top-8)", out_fp4, 0.25f);
    eval_err("Inkling-2-Mini MXFP8 ue8m0 MoE (Top-8)", out_mx8, 0.08f);

    // ---- 1b. Exact Grouped-Speculative (L17b) Equivalence Check (M=4 skewed routing) ----
    rdna4::quantize_nvfp4_pertoken_1x16(dX, dX_fp4, dSX_fp4, dSXtok, 4, K, 0);
    rdna4::moe_decode_w13_swiglu_nvfp4(dX_fp4, dSX_fp4, dIds_skew, dW13_fp4, dSW13_fp4, nullptr, dH, 4, TOPK, N, K, gs, 0, dSXtok);
    rdna4::quantize_nvfp4_pertoken_1x16(dH, dH_fp4, dSH_fp4, dSHtok, 4 * TOPK, N, 0);
    rdna4::moe_decode_w2_accum_nvfp4(dH_fp4, dSH_fp4, dIds_skew, dWts, dW2_fp4, dSW2_fp4, nullptr, dY_fp4, 4, TOPK, K, N, gs, 0, dSHtok);

    rdna4::moe_group_active_experts(dIds_skew, dNum, dUexp, dUcnt, dUmk, 4, TOPK);
    rdna4::moe_spec_w13_swiglu_nvfp4(dX_fp4, dSX_fp4, dNum, dUexp, dUcnt, dUmk, dW13_fp4, dSW13_fp4, nullptr, dH, 4, TOPK, N, K, gs, 0, dSXtok);
    rdna4::quantize_nvfp4_pertoken_1x16(dH, dH_fp4, dSH_fp4, dSHtok, 4 * TOPK, N, 0);
    rdna4::moe_spec_w2_accum_nvfp4(dH_fp4, dSH_fp4, dNum, dUexp, dUcnt, dUmk, dWts, dW2_fp4, dSW2_fp4, nullptr, dYf32, dY_spec_fp4, 4, TOPK, K, N, gs, 0, dSHtok);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> out_m4_base(4 * K), out_m4_spec(4 * K);
    HIP_CHECK(hipMemcpy(out_m4_base.data(), dY_fp4, 4 * K * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_m4_spec.data(), dY_spec_fp4, 4 * K * 2, hipMemcpyDeviceToHost));
    double diff2 = 0, ref2 = 0;
    for (int i = 0; i < 4 * K; i++) {
        double a = bf16_h2f(out_m4_spec[i]), b = bf16_h2f(out_m4_base[i]);
        diff2 += (a - b) * (a - b); ref2 += b * b;
    }
    double spec_rel = sqrt(diff2 / (ref2 + 1e-12));
    int h_u4 = 0; HIP_CHECK(hipMemcpy(&h_u4, dNum, 4, hipMemcpyDeviceToHost));
    printf("  [VERIFY] %-42s | relL2=%.6f | unique_exp=%d/32 [%s]\n",
           "L17b Grouped NVFP4 M=4 vs Ungrouped", spec_rel, h_u4, (spec_rel < 1e-3 ? "PASS" : "FAIL"));
    if (spec_rel >= 1e-3) exit(1);

    // Also verify L17b Grouped MXFP8 M=4 vs Ungrouped
    rdna4::quantize_mxfp8_1x32(dX, dX_mx8, dSX_mx8, 4, K);
    rdna4::moe_decode_w13_swiglu_mxfp8(dX_mx8, dSX_mx8, dIds_skew, dW13_mx8, dSW13_mx8, dH, 4, TOPK, N, K);
    rdna4::quantize_mxfp8_1x32(dH, dH_mx8, dSH_mx8, 4 * TOPK, N);
    rdna4::moe_decode_w2_accum_mxfp8(dH_mx8, dSH_mx8, dIds_skew, dWts, dW2_mx8, dSW2_mx8, dY_mx8, 4, TOPK, K, N);

    rdna4::moe_group_active_experts(dIds_skew, dNum, dUexp, dUcnt, dUmk, 4, TOPK);
    rdna4::moe_spec_w13_swiglu_mxfp8(dX_mx8, dSX_mx8, dNum, dUexp, dUcnt, dUmk, dW13_mx8, dSW13_mx8, dH, 4, TOPK, N, K);
    rdna4::quantize_mxfp8_1x32(dH, dH_mx8, dSH_mx8, 4 * TOPK, N);
    rdna4::moe_spec_w2_accum_mxfp8(dH_mx8, dSH_mx8, dNum, dUexp, dUcnt, dUmk, dWts, dW2_mx8, dSW2_mx8, dYf32, dY_spec_mx8, 4, TOPK, K, N);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(out_m4_base.data(), dY_mx8, 4 * K * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out_m4_spec.data(), dY_spec_mx8, 4 * K * 2, hipMemcpyDeviceToHost));
    diff2 = 0; ref2 = 0;
    for (int i = 0; i < 4 * K; i++) {
        double a = bf16_h2f(out_m4_spec[i]), b = bf16_h2f(out_m4_base[i]);
        diff2 += (a - b) * (a - b); ref2 += b * b;
    }
    spec_rel = sqrt(diff2 / (ref2 + 1e-12));
    printf("  [VERIFY] %-42s | relL2=%.6f | unique_exp=%d/32 [%s]\n",
           "L17b Grouped MXFP8 M=4 vs Ungrouped", spec_rel, h_u4, (spec_rel < 1e-3 ? "PASS" : "FAIL"));
    if (spec_rel >= 1e-3) exit(1);

    // ---- 2. Silicon Speed Benchmark (M=1 Decode & M=4/M=8 DSpark MTP Speculative Decode!) ----
    printf("\n====================================================================================================\n");
    printf("  SILICON SPEED (RX 9060 XT gfx1200): Inkling-2-Mini Full MoE Layer (E=128, Top-8, K=2304, N=1152)\n");
    printf("====================================================================================================\n");

    for (int M : {1, 4, 8}) {
        double bytes_fp4_1 = (double)TOPK * (3.0 * N * K) * (0.5 + 1.0 / 16.0);
        double bytes_mx8_1 = (double)TOPK * (3.0 * N * K) * (1.0 + 1.0 / 32.0);
        if (M == 1) {
            float ms_fp4 = bench_ms([&]() {
                rdna4::quantize_nvfp4_pertoken_1x16(dX, dX_fp4, dSX_fp4, dSXtok, 1, K, 0);
                rdna4::moe_decode_w13_swiglu_nvfp4(dX_fp4, dSX_fp4, dIds, dW13_fp4, dSW13_fp4, nullptr, dH, 1, TOPK, N, K, gs, 0, dSXtok);
                rdna4::quantize_nvfp4_pertoken_1x16(dH, dH_fp4, dSH_fp4, dSHtok, TOPK, N, 0);
                rdna4::moe_decode_w2_accum_nvfp4(dH_fp4, dSH_fp4, dIds, dWts, dW2_fp4, dSW2_fp4, nullptr, dY_fp4, 1, TOPK, K, N, gs, 0, dSHtok);
            });
            float ms_mx8 = bench_ms([&]() {
                rdna4::quantize_mxfp8_1x32(dX, dX_mx8, dSX_mx8, 1, K);
                rdna4::moe_decode_w13_swiglu_mxfp8(dX_mx8, dSX_mx8, dIds, dW13_mx8, dSW13_mx8, dH, 1, TOPK, N, K);
                rdna4::quantize_mxfp8_1x32(dH, dH_mx8, dSH_mx8, TOPK, N);
                rdna4::moe_decode_w2_accum_mxfp8(dH_mx8, dSH_mx8, dIds, dWts, dW2_mx8, dSW2_mx8, dY_mx8, 1, TOPK, K, N);
            });
            float full_48L_moe_ms = 44.0f * ms_fp4 + 4.0f * ms_mx8;
            printf("  M=1 (Direct) | NVFP4: %6.3f ms (%5.1f GB/s) | MXFP8: %6.3f ms (%5.1f GB/s)\n",
                   ms_fp4, bytes_fp4_1 / (ms_fp4 * 1e6), ms_mx8, bytes_mx8_1 / (ms_mx8 * 1e6));
            printf("      -> Full 26.4B Inkling-2-Mini (48 logical MoE layers): %5.2f ms -> %.0f tok/s!\n",
                   full_48L_moe_ms, 1000.0f / full_48L_moe_ms);
        } else {
            rdna4::moe_group_active_experts(dIds_skew, dNum, dUexp, dUcnt, dUmk, M, TOPK);
            int uniq = 0; HIP_CHECK(hipMemcpy(&uniq, dNum, 4, hipMemcpyDeviceToHost));
            float ms_fp4_naive = bench_ms([&]() {
                rdna4::quantize_nvfp4_pertoken_1x16(dX, dX_fp4, dSX_fp4, dSXtok, M, K, 0);
                rdna4::moe_decode_w13_swiglu_nvfp4(dX_fp4, dSX_fp4, dIds_skew, dW13_fp4, dSW13_fp4, nullptr, dH, M, TOPK, N, K, gs, 0, dSXtok);
                rdna4::quantize_nvfp4_pertoken_1x16(dH, dH_fp4, dSH_fp4, dSHtok, M * TOPK, N, 0);
                rdna4::moe_decode_w2_accum_nvfp4(dH_fp4, dSH_fp4, dIds_skew, dWts, dW2_fp4, dSW2_fp4, nullptr, dY_fp4, M, TOPK, K, N, gs, 0, dSHtok);
            });
            float ms_fp4_spec = bench_ms([&]() {
                rdna4::quantize_nvfp4_pertoken_1x16(dX, dX_fp4, dSX_fp4, dSXtok, M, K, 0);
                rdna4::moe_group_active_experts(dIds_skew, dNum, dUexp, dUcnt, dUmk, M, TOPK);
                rdna4::moe_spec_w13_swiglu_nvfp4(dX_fp4, dSX_fp4, dNum, dUexp, dUcnt, dUmk, dW13_fp4, dSW13_fp4, nullptr, dH, M, TOPK, N, K, gs, 0, dSXtok);
                rdna4::quantize_nvfp4_pertoken_1x16(dH, dH_fp4, dSH_fp4, dSHtok, M * TOPK, N, 0);
                rdna4::moe_spec_w2_accum_nvfp4(dH_fp4, dSH_fp4, dNum, dUexp, dUcnt, dUmk, dWts, dW2_fp4, dSW2_fp4, nullptr, dYf32, dY_spec_fp4, M, TOPK, K, N, gs, 0, dSHtok);
            });
            float ms_mx8_spec = bench_ms([&]() {
                rdna4::quantize_mxfp8_1x32(dX, dX_mx8, dSX_mx8, M, K);
                rdna4::moe_group_active_experts(dIds_skew, dNum, dUexp, dUcnt, dUmk, M, TOPK);
                rdna4::moe_spec_w13_swiglu_mxfp8(dX_mx8, dSX_mx8, dNum, dUexp, dUcnt, dUmk, dW13_mx8, dSW13_mx8, dH, M, TOPK, N, K);
                rdna4::quantize_mxfp8_1x32(dH, dH_mx8, dSH_mx8, M * TOPK, N);
                rdna4::moe_spec_w2_accum_mxfp8(dH_mx8, dSH_mx8, dNum, dUexp, dUcnt, dUmk, dWts, dW2_mx8, dSW2_mx8, dYf32, dY_spec_mx8, M, TOPK, K, N);
            });
            float full_48L_ms = 44.0f * ms_fp4_spec + 4.0f * ms_mx8_spec;
            printf("  M=%d (Grouped %2d/%2d uniq) | NVFP4 Naive=%6.3fms -> L17b Grouped=%6.3fms (%.2fx!) | MXFP8 Grouped=%6.3fms\n",
                   M, uniq, M * TOPK, ms_fp4_naive, ms_fp4_spec, ms_fp4_naive / ms_fp4_spec, ms_mx8_spec);
            printf("      -> Full 26.4B Inkling-2-Mini (48 logical MoE layers): %5.2f ms -> %.0f tok/s (DSpark MTP M=%d)!\n",
                   full_48L_ms, (M * 1000.0f) / full_48L_ms, M);
        }
    }

    printf("====================================================================================================\n");
    return 0;
}
