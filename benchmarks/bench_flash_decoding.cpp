// ============================================================================
// bench_flash_decoding.cpp — Verification & Bandwidth Benchmark for L14
//   GQA-Shared Split-KV FlashDecoding (BF16 vs Sage INT8-K+H128 / 64x1 FP8-V)
//   on AMD Radeon RX 9060 XT (gfx1200, 320 GB/s GDDR6 peak)
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

#include "rdna4/12_sage_attention_rdna4.hpp"
#include "rdna4/14_flash_decoding_splitkv.hpp"

#define HIP_CHECK(x) do { hipError_t err_ = (x); if (err_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); exit(1); } } while(0)

using namespace rdna4;

static inline uint16_t h_f2bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
static inline float h_bf162f(uint16_t h) { uint32_t u = ((uint32_t)h) << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static inline float rand_normal(uint32_t& s) {
    float u1 = ((float)(xorshift32(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float u2 = ((float)(xorshift32(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

// Baseline: Non-Split, Non-GQA-Shared BF16 Decode (1 CTA per Q head -> 32 CTAs, 4x redundant KV reads!)
__global__ void naive_bf16_decode_kernel(const uint16_t* __restrict__ Q,
                                         const uint16_t* __restrict__ K,
                                         const uint16_t* __restrict__ V,
                                         uint16_t* __restrict__ O,
                                         int Hq, int Hkv, int Skv, float sm_scale) {
    int bh = blockIdx.x, lane = threadIdx.x;
    int b = bh / Hq, hq = bh % Hq, hkv = hq / (Hq / Hkv);
    const uint16_t* qp = Q + (size_t)bh * 128 + lane * 4;
    const uint16_t* kh = K + (size_t)(b * Hkv + hkv) * Skv * 128;
    const uint16_t* vh = V + (size_t)(b * Hkv + hkv) * Skv * 128;

    float q[4], o[4] = {0,0,0,0};
    for (int k = 0; k < 4; k++) q[k] = bf16_to_float(qp[k]) * sm_scale;
    float m = -1e30f, l = 0.0f;
    for (int s = 0; s < Skv; s++) {
        size_t off = (size_t)s * 128 + lane * 4;
        float kf[4], vf[4];
        for (int k = 0; k < 4; k++) { kf[k] = bf16_to_float(kh[off + k]); vf[k] = bf16_to_float(vh[off + k]); }
        float score = wave32_sum(q[0]*kf[0] + q[1]*kf[1] + q[2]*kf[2] + q[3]*kf[3]);
        float m_new = fmaxf(m, score);
        float a = (m > -1e20f) ? __expf(m - m_new) : 0.0f;
        float p = __expf(score - m_new);
        l = l * a + p;
        for (int k = 0; k < 4; k++) o[k] = fmaf(p, vf[k], o[k] * a);
        m = m_new;
    }
    for (int k = 0; k < 4; k++) O[(size_t)bh * 128 + lane * 4 + k] = float_to_bf16_rn(o[k] / l);
}

template <typename Fn>
double bench_ms(Fn&& fn, int warmup = 5, int iters = 30) {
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

static double rel_l2(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < a.size(); i++) {
        double fa = h_bf162f(a[i]), fb = h_bf162f(b[i]), d = fa - fb;
        e2 += d * d; r2 += fb * fb;
    }
    return sqrt(e2 / (r2 + 1e-30));
}

static void run_decode_case(const char* name, int B, int Hq, int Hkv, int Skv, int num_splits) {
    float sm_scale = 1.0f / sqrtf(128.0f);
    uint32_t rng = 0xDEC0DE26u;
    size_t q_elems = (size_t)B * Hq * 128;
    size_t kv_elems = (size_t)B * Hkv * Skv * 128;
    int num_blks = (Skv + 63) / 64;

    std::vector<uint16_t> hQ(q_elems), hK(kv_elems), hV(kv_elems);
    for (size_t i = 0; i < q_elems; i++)  hQ[i] = h_f2bf16(rand_normal(rng) * 0.7f);
    for (size_t i = 0; i < kv_elems; i++) { hK[i] = h_f2bf16(rand_normal(rng) * 0.7f); hV[i] = h_f2bf16(rand_normal(rng) * 0.5f); }

    uint16_t *dQ, *dK, *dV, *dO_naive, *dO_bf16, *dO_sage;
    uint8_t  *dK_i8, *dV_fp8;
    float    *dsK, *dsV, *dMeanK, *dO_part, *dLSE;

    HIP_CHECK(hipMalloc(&dQ, q_elems*2)); HIP_CHECK(hipMalloc(&dK, kv_elems*2)); HIP_CHECK(hipMalloc(&dV, kv_elems*2));
    HIP_CHECK(hipMalloc(&dO_naive, q_elems*2)); HIP_CHECK(hipMalloc(&dO_bf16, q_elems*2)); HIP_CHECK(hipMalloc(&dO_sage, q_elems*2));
    HIP_CHECK(hipMalloc(&dK_i8, kv_elems)); HIP_CHECK(hipMalloc(&dV_fp8, kv_elems));
    HIP_CHECK(hipMalloc(&dsK, (size_t)B*Hkv*Skv*4));
    HIP_CHECK(hipMalloc(&dsV, (size_t)B*Hkv*num_blks*128*4));
    HIP_CHECK(hipMalloc(&dMeanK, (size_t)B*Hkv*128*4));
    HIP_CHECK(hipMalloc(&dO_part, (size_t)B*Hq*num_splits*128*4));
    HIP_CHECK(hipMalloc(&dLSE,    (size_t)B*Hq*num_splits*4));

    HIP_CHECK(hipMemcpy(dQ, hQ.data(), q_elems*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dK, hK.data(), kv_elems*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dV, hV.data(), kv_elems*2, hipMemcpyHostToDevice));

    // Pre-quantize KV-cache (done incrementally as tokens are appended to KV-cache!)
    sage_prep_k<QKQuantMode::INT8, 128, false>(dK, dMeanK, dK_i8, dsK, B, Hkv, Skv);
    sage_prep_v_blockscaled_fp8(dV, dV_fp8, dsV, B, Hkv, Skv);

    double naive_ms = bench_ms([&]{
        naive_bf16_decode_kernel<<<B * Hq, 32>>>(dQ, dK, dV, dO_naive, Hq, Hkv, Skv, sm_scale);
    });
    double bf16_ms = bench_ms([&]{
        flash_decode_bf16_d128(dQ, dK, dV, dO_part, dLSE, dO_bf16, B, Hq, Hkv, Skv, num_splits, sm_scale);
    });
    double sage_ms = bench_ms([&]{
        flash_decode_sage_i8k_fp8v_d128<128>(dQ, (const int8_t*)dK_i8, dsK, dV_fp8, dsV,
                                             dO_part, dLSE, dO_sage, B, Hq, Hkv, Skv, num_splits, sm_scale);
    });

    std::vector<uint16_t> hN(q_elems), hB(q_elems), hS(q_elems);
    HIP_CHECK(hipMemcpy(hN.data(), dO_naive, q_elems*2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hB.data(), dO_bf16,  q_elems*2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(hS.data(), dO_sage,  q_elems*2, hipMemcpyDeviceToHost));

    double err_bf16 = rel_l2(hB, hN);
    double err_sage = rel_l2(hS, hN);
    double kv_bytes_bf16 = 2.0 * kv_elems * 2.0;
    double kv_bytes_sage = 2.0 * kv_elems * 1.0;

    printf("  %-26s | BF16 err=%.5f [%s] | Sage err=%.4f [%s] | Naive=%6.3f ms | SplitBF16=%6.3f ms (%5.1f GB/s, %4.2fx) | SplitSage=%6.3f ms (%5.1f GB/s, %4.2fx)\n",
           name,
           err_bf16, (err_bf16 < 5e-3) ? "PASS" : "FAIL",
           err_sage, (err_sage < 5e-2) ? "PASS" : "FAIL",
           naive_ms,
           bf16_ms, kv_bytes_bf16 / (bf16_ms * 1e6), naive_ms / bf16_ms,
           sage_ms, kv_bytes_sage / (sage_ms * 1e6), naive_ms / sage_ms);

    HIP_CHECK(hipFree(dQ)); HIP_CHECK(hipFree(dK)); HIP_CHECK(hipFree(dV));
    HIP_CHECK(hipFree(dO_naive)); HIP_CHECK(hipFree(dO_bf16)); HIP_CHECK(hipFree(dO_sage));
    HIP_CHECK(hipFree(dK_i8)); HIP_CHECK(hipFree(dV_fp8));
    HIP_CHECK(hipFree(dsK)); HIP_CHECK(hipFree(dsV)); HIP_CHECK(hipFree(dMeanK));
    HIP_CHECK(hipFree(dO_part)); HIP_CHECK(hipFree(dLSE));
}

int main() {
    printf("========================================================================================================================================\n");
    printf("  L14 GQA-SHARED SPLIT-KV FLASHDECODING (RX 9060 XT gfx1200, 320 GB/s GDDR6): BF16 vs Sage INT8-K(+H128) / 64x1 FP8-V KV-Cache\n");
    printf("========================================================================================================================================\n");
    run_decode_case("Qwen4/Ink2 B1 GQA32:8  4K", 1, 32, 8,  4096, 16);
    run_decode_case("Qwen4/Ink2 B1 GQA32:8  8K", 1, 32, 8,  8192, 16);
    run_decode_case("Qwen4/Ink2 B1 GQA32:8 16K", 1, 32, 8, 16384, 32);
    run_decode_case("Qwen4/Ink2 B1 GQA32:8 32K", 1, 32, 8, 32768, 32);
    run_decode_case("Qwen4-QSA  B1 GQA32:4 16K", 1, 32, 4, 16384, 32);
    run_decode_case("Batch=4    B4 GQA32:8  8K", 4, 32, 8,  8192,  8);
    printf("========================================================================================================================================\n");
    return 0;
}
