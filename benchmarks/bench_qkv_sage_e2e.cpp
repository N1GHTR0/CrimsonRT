// ============================================================================
// bench_qkv_sage_e2e.cpp — End-to-End Attention Block Benchmark on RX 9060 XT:
//   Compares full [QKV Proj -> QK-RMSNorm -> RoPE -> Transpose -> Attention]
//
//   Pipeline A (Standard BF16):
//     L05 (BF16 QKV+Norm+RoPE) -> BHSD Transpose -> L11 (BF16 FlashAttention-2)
//   Pipeline B (Unfused SagePrep):
//     L05 (FP8 QKV+Norm+RoPE)  -> BHSD Transpose -> SagePrep(Q,K,V) -> L12 (SageAttn INT8+FP8)
//   Pipeline C (ZERO-PREP-OVERHEAD 2-Kernel Pipeline!!):
//     L13 (7-in-1 FP8 QKV+Norm+RoPE+H128+INT8 Q/K+64x1 FP8 V+BHSD) -> L12 (SageAttn INT8+FP8)
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

#include "rdna4/05_gemm_qk_rmsnorm_rope_hadamard.hpp"
#include "rdna4/11_flash_attention_rdna4.hpp"
#include "rdna4/12_sage_attention_rdna4.hpp"
#include "rdna4/13_gemm_qkv_sage_prep.hpp"

#define HIP_CHECK(x) do { hipError_t err_ = (x); if (err_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); exit(1); } } while(0)

using namespace rdna4;

static inline uint16_t h_f2bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
static inline float h_bf162f(uint16_t h) { uint32_t u = ((uint32_t)h) << 16; float f; memcpy(&f, &u, 4); return f; }
static inline float h_e4m3_to_f(uint8_t x) {
    int s = (x >> 7) & 1, e = (x >> 3) & 15, m = x & 7;
    if (e == 15 && m == 7) return 0.0f;
    float v = (e == 0) ? ldexpf((float)m / 8.0f, -6) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return s ? -v : v;
}
static inline uint8_t h_f_to_e4m3(float f) {
    if (f == 0.0f) return 0;
    uint8_t s = (f < 0) ? 0x80 : 0; float af = fabsf(f); if (af > 448.0f) af = 448.0f;
    uint8_t best = 0; float best_err = 1e30f;
    for (int c = 0; c < 127; c++) { float e = fabsf(h_e4m3_to_f((uint8_t)c) - af); if (e < best_err) { best_err = e; best = (uint8_t)c; } }
    return s | best;
}
static inline uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static inline float rand_u(uint32_t& s, float lo, float hi) { return lo + (hi - lo) * ((float)(xorshift32(s) & 0xFFFFFFu) / 16777216.0f); }

// Split [M, q_cols + k_cols + v_cols] BF16 -> separate BHSD Q [Hq, M, 128], K [Hkv, M, 128], V [Hv, M, 128]
__global__ void split_qkv_to_bhsd_bf16(const uint16_t* __restrict__ qkv,
                                       uint16_t* __restrict__ Q, uint16_t* __restrict__ K, uint16_t* __restrict__ V,
                                       int M, int N, int q_cols, int k_cols) {
    int m = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || col >= N) return;
    uint16_t val = qkv[(size_t)m * N + col];
    if (col < q_cols) {
        int h = col >> 7, d = col & 127;
        Q[((size_t)h * M + m) * 128 + d] = val;
    } else if (col < q_cols + k_cols) {
        int c = col - q_cols, h = c >> 7, d = c & 127;
        K[((size_t)h * M + m) * 128 + d] = val;
    } else {
        int c = col - q_cols - k_cols, h = c >> 7, d = c & 127;
        V[((size_t)h * M + m) * 128 + d] = val;
    }
}

template <typename Fn>
double bench_ms(Fn&& fn, int warmup = 3, int iters = 15) {
    for (int i = 0; i < warmup; i++) fn();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> t(iters);
    hipEvent_t s, e; HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
    for (int i = 0; i < iters; i++) {
        HIP_CHECK(hipEventRecord(s)); fn(); HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e)); HIP_CHECK(hipEventElapsedTime(&t[i], s, e));
    }
    HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
    std::sort(t.begin(), t.end()); return (double)t[iters / 2];
}

static double rel_l2_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < a.size(); i++) {
        double fa = h_bf162f(a[i]), fb = h_bf162f(b[i]), d = fa - fb;
        e2 += d * d; r2 += fb * fb;
    }
    return sqrt(e2 / (r2 + 1e-30));
}

static void run_e2e_case(const char* title, int M, int K, int Hq, int Hkv, bool causal, bool halfsplit_rope) {
    int q_cols = Hq * 128, k_cols = Hkv * 128, v_cols = Hkv * 128;
    int N = q_cols + k_cols + v_cols;
    int num_kv_blks = (M + 63) / 64;
    uint32_t rng = 0x5A6E2026u;

    std::vector<uint16_t> hX_b((size_t)M*K), hW_b((size_t)N*K), hQN(128), hKN(128);
    std::vector<uint8_t>  hX_8((size_t)M*K), hW_8((size_t)N*K);
    std::vector<float>    hCos((size_t)M*64), hSin((size_t)M*64);
    for (size_t i = 0; i < hX_b.size(); i++) { float v = rand_u(rng, -0.35f, 0.35f); hX_b[i] = h_f2bf16(v); hX_8[i] = h_f_to_e4m3(v); }
    for (size_t i = 0; i < hW_b.size(); i++) { float v = rand_u(rng, -0.35f, 0.35f); hW_b[i] = h_f2bf16(v); hW_8[i] = h_f_to_e4m3(v); }
    for (int i = 0; i < 128; i++) { hQN[i] = h_f2bf16(rand_u(rng, 0.8f, 1.2f)); hKN[i] = h_f2bf16(rand_u(rng, 0.8f, 1.2f)); }
    for (int m = 0; m < M; m++)
        for (int p = 0; p < 64; p++) {
            float th = (float)(m + 1) * powf(10000.0f, -2.0f * p / 128.0f);
            hCos[(size_t)m*64 + p] = cosf(th); hSin[(size_t)m*64 + p] = sinf(th);
        }

    uint16_t *dX_b, *dW_b, *dQN, *dKN, *dQKV_b, *dQ_b, *dK_b, *dV_b, *dO_bf16, *dO_sage;
    uint8_t  *dX_8, *dW_8, *dQ_q, *dK_q, *dV_q;
    float    *dCos, *dSin, *dsQ, *dsK, *dsV, *dMeanK;

    HIP_CHECK(hipMalloc(&dX_b, hX_b.size()*2)); HIP_CHECK(hipMalloc(&dW_b, hW_b.size()*2));
    HIP_CHECK(hipMalloc(&dX_8, hX_8.size()));   HIP_CHECK(hipMalloc(&dW_8, hW_8.size()));
    HIP_CHECK(hipMalloc(&dQN, 256)); HIP_CHECK(hipMalloc(&dKN, 256));
    HIP_CHECK(hipMalloc(&dCos, hCos.size()*4)); HIP_CHECK(hipMalloc(&dSin, hSin.size()*4));
    HIP_CHECK(hipMalloc(&dQKV_b, (size_t)M*N*2));
    HIP_CHECK(hipMalloc(&dQ_b, (size_t)Hq*M*128*2)); HIP_CHECK(hipMalloc(&dK_b, (size_t)Hkv*M*128*2)); HIP_CHECK(hipMalloc(&dV_b, (size_t)Hkv*M*128*2));
    HIP_CHECK(hipMalloc(&dO_bf16, (size_t)Hq*M*128*2)); HIP_CHECK(hipMalloc(&dO_sage, (size_t)Hq*M*128*2));
    HIP_CHECK(hipMalloc(&dQ_q, (size_t)Hq*M*128)); HIP_CHECK(hipMalloc(&dK_q, (size_t)Hkv*M*128)); HIP_CHECK(hipMalloc(&dV_q, (size_t)Hkv*M*128));
    HIP_CHECK(hipMalloc(&dsQ, (size_t)Hq*M*4)); HIP_CHECK(hipMalloc(&dsK, (size_t)Hkv*M*4));
    HIP_CHECK(hipMalloc(&dsV, (size_t)Hkv*num_kv_blks*128*4)); HIP_CHECK(hipMalloc(&dMeanK, (size_t)Hkv*128*4));

    HIP_CHECK(hipMemcpy(dX_b, hX_b.data(), hX_b.size()*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dW_b, hW_b.data(), hW_b.size()*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dX_8, hX_8.data(), hX_8.size(),   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dW_8, hW_8.data(), hW_8.size(),   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dQN,  hQN.data(),  256,           hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dKN,  hKN.data(),  256,           hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dCos, hCos.data(), hCos.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dSin, hSin.data(), hSin.size()*4, hipMemcpyHostToDevice));

    dim3 g_split((N + 255) / 256, M);

    // Pipeline A: BF16 L05 (QKV+Norm+RoPE) -> Split/BHSD -> BF16 L11 FlashAttn-2
    double pipeA_ms = bench_ms([&]{
        if (halfsplit_rope)
            gemm_qk_rmsnorm_rope_hadamard_bf16<RopeStyle::HalfSplit, 0>(dX_b, dW_b, dQN, dKN, dCos, dSin, dQKV_b, M, N, K, q_cols, k_cols, 128, 1e-6f);
        else
            gemm_qk_rmsnorm_rope_hadamard_bf16<RopeStyle::Interleaved, 0>(dX_b, dW_b, dQN, dKN, dCos, dSin, dQKV_b, M, N, K, q_cols, k_cols, 128, 1e-6f);
        split_qkv_to_bhsd_bf16<<<g_split, 256>>>(dQKV_b, dQ_b, dK_b, dV_b, M, N, q_cols, k_cols);
        if (causal) flash_attention_bf16_d128<true>(dQ_b, dK_b, dV_b, dO_bf16, 1, Hq, Hkv, M, M);
        else        flash_attention_bf16_d128<false>(dQ_b, dK_b, dV_b, dO_bf16, 1, Hq, Hkv, M, M);
    });

    // Pipeline B (FP8 QKV + Separate Transpose + Separate SagePrep + L12 SageAttn)
    double pipeB_ms = bench_ms([&]{
        if (halfsplit_rope)
            gemm_qk_rmsnorm_rope_hadamard_fp8<RopeStyle::HalfSplit, 0>(dX_8, dW_8, dQN, dKN, dCos, dSin, dQKV_b, M, N, K, q_cols, k_cols, 128, 1e-6f);
        else
            gemm_qk_rmsnorm_rope_hadamard_fp8<RopeStyle::Interleaved, 0>(dX_8, dW_8, dQN, dKN, dCos, dSin, dQKV_b, M, N, K, q_cols, k_cols, 128, 1e-6f);
        split_qkv_to_bhsd_bf16<<<g_split, 256>>>(dQKV_b, dQ_b, dK_b, dV_b, M, N, q_cols, k_cols);
        sage_prep_q<QKQuantMode::INT8, 128>(dQ_b, dQ_q, dsQ, 1, Hq, M);
        sage_prep_k<QKQuantMode::INT8, 128, false>(dK_b, dMeanK, dK_q, dsK, 1, Hkv, M);
        sage_prep_v_blockscaled_fp8(dV_b, dV_q, dsV, 1, Hkv, M);
        if (causal) sage_attention_d128<QKQuantMode::INT8, true>(dQ_q, dsQ, dK_q, dsK, dV_q, dsV, dO_sage, 1, Hq, Hkv, M, M);
        else        sage_attention_d128<QKQuantMode::INT8, false>(dQ_q, dsQ, dK_q, dsK, dV_q, dsV, dO_sage, 1, Hq, Hkv, M, M);
    });

    // Pipeline C (ZERO-PREP-OVERHEAD! 2 KERNELS TOTAL: L13 7-in-1 FP8 QKV-SagePrep -> L12 SageAttn!)
    double l13_only_ms = bench_ms([&]{
        if (halfsplit_rope)
            gemm_qkv_sage_prep_fp8<RopeStyle::HalfSplit, QKQuantMode::INT8, 128>(
                dX_8, dW_8, dQN, dKN, dCos, dSin, dQ_q, dsQ, dK_q, dsK, dV_q, dsV, M, N, K, q_cols, k_cols, 128, 1e-6f);
        else
            gemm_qkv_sage_prep_fp8<RopeStyle::Interleaved, QKQuantMode::INT8, 128>(
                dX_8, dW_8, dQN, dKN, dCos, dSin, dQ_q, dsQ, dK_q, dsK, dV_q, dsV, M, N, K, q_cols, k_cols, 128, 1e-6f);
    });
    double pipeC_ms = bench_ms([&]{
        if (halfsplit_rope)
            gemm_qkv_sage_prep_fp8<RopeStyle::HalfSplit, QKQuantMode::INT8, 128>(
                dX_8, dW_8, dQN, dKN, dCos, dSin, dQ_q, dsQ, dK_q, dsK, dV_q, dsV, M, N, K, q_cols, k_cols, 128, 1e-6f);
        else
            gemm_qkv_sage_prep_fp8<RopeStyle::Interleaved, QKQuantMode::INT8, 128>(
                dX_8, dW_8, dQN, dKN, dCos, dSin, dQ_q, dsQ, dK_q, dsK, dV_q, dsV, M, N, K, q_cols, k_cols, 128, 1e-6f);
        if (causal) sage_attention_d128<QKQuantMode::INT8, true>(dQ_q, dsQ, dK_q, dsK, dV_q, dsV, dO_sage, 1, Hq, Hkv, M, M);
        else        sage_attention_d128<QKQuantMode::INT8, false>(dQ_q, dsQ, dK_q, dsK, dV_q, dsV, dO_sage, 1, Hq, Hkv, M, M);
    });

    // Accuracy check: Pipeline C (L13 BF16 -> L12 SageAttn) vs Pipeline A (BF16 FA2)
    if (halfsplit_rope)
        gemm_qkv_sage_prep_bf16<RopeStyle::HalfSplit, QKQuantMode::INT8, 128>(
            dX_b, dW_b, dQN, dKN, dCos, dSin, dQ_q, dsQ, dK_q, dsK, dV_q, dsV, M, N, K, q_cols, k_cols, 128, 1e-6f);
    else
        gemm_qkv_sage_prep_bf16<RopeStyle::Interleaved, QKQuantMode::INT8, 128>(
            dX_b, dW_b, dQN, dKN, dCos, dSin, dQ_q, dsQ, dK_q, dsK, dV_q, dsV, M, N, K, q_cols, k_cols, 128, 1e-6f);
    if (causal) sage_attention_d128<QKQuantMode::INT8, true>(dQ_q, dsQ, dK_q, dsK, dV_q, dsV, dO_sage, 1, Hq, Hkv, M, M);
    else        sage_attention_d128<QKQuantMode::INT8, false>(dQ_q, dsQ, dK_q, dsK, dV_q, dsV, dO_sage, 1, Hq, Hkv, M, M);

    std::vector<uint16_t> hA((size_t)Hq*M*128), hC((size_t)Hq*M*128);
    HIP_CHECK(hipMemcpy(hA.data(), dO_bf16, hA.size()*2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hC.data(), dO_sage, hC.size()*2, hipMemcpyDeviceToHost));
    double err = rel_l2_bf16(hC, hA);
    double qkv_tflops = (2.0 * M * N * K) / (l13_only_ms * 1e9);

    printf("  %-30s | relL2=%.4f [%s] | BF16-FA2=%6.3f ms | UnfSage=%6.3f ms | L13+L12=%6.3f ms | vsFA2=%4.2fx | vsUnf=%4.2fx | L13=%5.1fT\n",
           title, err, (err < 0.06) ? "PASS" : "FAIL",
           pipeA_ms, pipeB_ms, pipeC_ms, pipeA_ms / pipeC_ms, pipeB_ms / pipeC_ms, qkv_tflops);

    HIP_CHECK(hipFree(dX_b)); HIP_CHECK(hipFree(dW_b)); HIP_CHECK(hipFree(dX_8)); HIP_CHECK(hipFree(dW_8));
    HIP_CHECK(hipFree(dQN)); HIP_CHECK(hipFree(dKN)); HIP_CHECK(hipFree(dCos)); HIP_CHECK(hipFree(dSin));
    HIP_CHECK(hipFree(dQKV_b)); HIP_CHECK(hipFree(dQ_b)); HIP_CHECK(hipFree(dK_b)); HIP_CHECK(hipFree(dV_b));
    HIP_CHECK(hipFree(dO_bf16)); HIP_CHECK(hipFree(dO_sage));
    HIP_CHECK(hipFree(dQ_q)); HIP_CHECK(hipFree(dK_q)); HIP_CHECK(hipFree(dV_q));
    HIP_CHECK(hipFree(dsQ)); HIP_CHECK(hipFree(dsK)); HIP_CHECK(hipFree(dsV)); HIP_CHECK(hipFree(dMeanK));
}

int main() {
    printf("=====================================================================================================================\n");
    printf("  END-TO-END ATTENTION BLOCK: [L13 7-in-1 QKV-SagePrep -> L12 SageAttn-2++] vs BF16-FA2 & Unfused SagePrep\n");
    printf("=====================================================================================================================\n");
    run_e2e_case("DiT Bidir   H24:24 S=4096 K3072", 4096, 3072, 24, 24, false, false);
    run_e2e_case("LLM Causal  H32:8  S=4096 K4096", 4096, 4096, 32,  8, true,  true);
    run_e2e_case("DiT Bidir   H24:24 S=2048 K3072", 2048, 3072, 24, 24, false, false);
    run_e2e_case("LLM Causal  H32:8  S=2048 K4096", 2048, 4096, 32,  8, true,  true);
    printf("=====================================================================================================================\n");
    return 0;
}
