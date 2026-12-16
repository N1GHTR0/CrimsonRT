// ============================================================================
// bench_sage_attention.cpp — Quality Ablation & Silicon Speed Benchmark for
//   Native RDNA 4 SageAttention-2++ (INT8/FP8 QK + K-Smooth + H128 Hadamard +
//   64x1 Block-Scaled OCP FP8 V) vs BF16 FlashAttention-2 & FP32 Ground Truth!
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

#include "rdna4/11_flash_attention_rdna4.hpp"
#include "rdna4/12_sage_attention_rdna4.hpp"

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
static inline float rand_normal(uint32_t& s) {
    float u1 = ((float)(xorshift32(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float u2 = ((float)(xorshift32(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

// Exact FP64-accumulated FP32 Attention Ground Truth on GPU (1 thread = 1 (bh, q_row, d))
template <bool CAUSAL>
__global__ void fp32_exact_attn_ref(const float* __restrict__ Q,
                                    const float* __restrict__ K,
                                    const float* __restrict__ V,
                                    float* __restrict__ O,
                                    int Hq, int Hkv, int S, float sm_scale) {
    int bh = blockIdx.y;
    int q_row = blockIdx.x;
    int d = threadIdx.x; // 0..127
    int b = bh / Hq, hq = bh % Hq, hkv = hq / (Hq / Hkv);
    const float* qh = Q + ((size_t)(b * Hq + hq) * S + q_row) * 128;
    const float* kh = K + ((size_t)(b * Hkv + hkv) * S) * 128;
    const float* vh = V + ((size_t)(b * Hkv + hkv) * S) * 128;

    __shared__ double sDot[128];
    int k_lim = CAUSAL ? (q_row + 1) : S;

    double m = -1e300, l = 0.0, acc = 0.0;
    for (int k = 0; k < k_lim; k++) {
        // Parallel dot product across 128 threads
        sDot[d] = (double)qh[d] * (double)kh[(size_t)k * 128 + d];
        __syncthreads();
        for (int s = 64; s >= 1; s >>= 1) {
            if (d < s) sDot[d] += sDot[d + s];
            __syncthreads();
        }
        double score = sDot[0] * (double)sm_scale;
        double m_new = (score > m) ? score : m;
        double alpha = (m > -1e200) ? exp(m - m_new) : 0.0;
        double p = exp(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * (double)vh[(size_t)k * 128 + d];
        m = m_new;
    }
    O[((size_t)(b * Hq + hq) * S + q_row) * 128 + d] = (float)(acc / l);
}

struct Metrics { double rel_l2, sqnr_db, cos_sim, max_abs; };
static Metrics eval_metrics(const std::vector<uint16_t>& got, const std::vector<float>& ref) {
    double e2 = 0, r2 = 0, g2 = 0, dot = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        double g = h_bf162f(got[i]), r = ref[i], d = g - r;
        e2 += d * d; r2 += r * r; g2 += g * g; dot += g * r;
        if (fabs(d) > mx) mx = fabs(d);
    }
    return {sqrt(e2 / (r2 + 1e-30)), 10.0 * log10((r2 + 1e-30) / (e2 + 1e-30)),
            dot / (sqrt(r2 * g2) + 1e-30), mx};
}

template <typename Fn>
void warmup_min_ms(Fn&& fn, double min_warmup_ms = 1000.0) {
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s)); HIP_CHECK(hipEventCreate(&e));
    float elapsed = 0.0f;
    HIP_CHECK(hipEventRecord(s));
    do {
        fn();
        HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e));
        HIP_CHECK(hipEventElapsedTime(&elapsed, s, e));
    } while ((double)elapsed < min_warmup_ms);
    HIP_CHECK(hipEventDestroy(s)); HIP_CHECK(hipEventDestroy(e));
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

struct TrialStats {
    double med, min_v, max_v;
};

static TrialStats summarize_trials(std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    return {vals[vals.size() / 2], vals.front(), vals.back()};
}

static void run_quality_ablation(const char* title, bool add_outliers, bool causal) {
    const int B = 1, Hq = 8, Hkv = 8, S = 512, D = 128;
    const float sm_scale = 1.0f / sqrtf((float)D);
    uint32_t rng = add_outliers ? 0xC0FFEE99u : 0xFACE1234u;
    size_t elems = (size_t)B * Hq * S * D;

    std::vector<float> hQf(elems), hKf(elems), hVf(elems);
    for (size_t i = 0; i < elems; i++) {
        hQf[i] = rand_normal(rng) * 0.7f;
        hKf[i] = rand_normal(rng) * 0.7f;
        hVf[i] = rand_normal(rng) * 0.5f;
    }

    if (add_outliers) {
        // Realistic LLM / DiT Attention Outliers (SageAttention paper setup!):
        //   - K has strong per-channel DC bias (+/- 8.0) + 12x channel spikes (cols 0, 17, 63)
        //   - Q has 12x channel spikes (cols 0, 31, 95)
        //   - V has 15x channel spikes (cols 5, 42, 100) + occasional 8x token spikes!
        for (int h = 0; h < Hq; h++) {
            float k_bias[128];
            for (int d = 0; d < 128; d++) k_bias[d] = (d % 16 == 0) ? 8.0f : ((d % 16 == 1) ? -7.0f : rand_normal(rng) * 1.5f);
            for (int s = 0; s < S; s++) {
                size_t base = ((size_t)h * S + s) * 128;
                for (int d = 0; d < 128; d++) hKf[base + d] += k_bias[d];
                hKf[base + 0]  *= 4.0f; hKf[base + 17] *= 10.0f; hKf[base + 63] *= 10.0f;
                hQf[base + 0]  *= 8.0f; hQf[base + 31] *= 10.0f; hQf[base + 95] *= 10.0f;
                hVf[base + 5]  *= 15.0f; hVf[base + 42] *= 12.0f; hVf[base + 100] *= 15.0f;
                if (s % 64 == 7) {
                    for (int d = 0; d < 128; d++) hVf[base + d] *= 5.0f;
                }
            }
        }
    }

    std::vector<uint16_t> hQb(elems), hKb(elems), hVb(elems);
    for (size_t i = 0; i < elems; i++) {
        hQb[i] = h_f2bf16(hQf[i]); hKb[i] = h_f2bf16(hKf[i]); hVb[i] = h_f2bf16(hVf[i]);
    }

    float *dQf, *dKf, *dVf, *dRef;
    HIP_CHECK(hipMalloc(&dQf, elems*4)); HIP_CHECK(hipMalloc(&dKf, elems*4));
    HIP_CHECK(hipMalloc(&dVf, elems*4)); HIP_CHECK(hipMalloc(&dRef, elems*4));
    HIP_CHECK(hipMemcpy(dQf, hQf.data(), elems*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dKf, hKf.data(), elems*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dVf, hVf.data(), elems*4, hipMemcpyHostToDevice));
    if (causal) fp32_exact_attn_ref<true><<<dim3(S, B*Hq), 128>>>(dQf, dKf, dVf, dRef, Hq, Hkv, S, sm_scale);
    else        fp32_exact_attn_ref<false><<<dim3(S, B*Hq), 128>>>(dQf, dKf, dVf, dRef, Hq, Hkv, S, sm_scale);
    std::vector<float> hRef(elems);
    HIP_CHECK(hipMemcpy(hRef.data(), dRef, elems*4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dQf)); HIP_CHECK(hipFree(dKf)); HIP_CHECK(hipFree(dVf)); HIP_CHECK(hipFree(dRef));

    uint16_t *dQ, *dK, *dV, *dO;
    uint8_t  *dQq, *dKq, *dVq;
    float    *dsQ, *dsK, *dsV, *dMeanK;
    int num_blks = (S + 63) / 64;
    HIP_CHECK(hipMalloc(&dQ, elems*2)); HIP_CHECK(hipMalloc(&dK, elems*2)); HIP_CHECK(hipMalloc(&dV, elems*2)); HIP_CHECK(hipMalloc(&dO, elems*2));
    HIP_CHECK(hipMalloc(&dQq, elems));  HIP_CHECK(hipMalloc(&dKq, elems));  HIP_CHECK(hipMalloc(&dVq, elems));
    HIP_CHECK(hipMalloc(&dsQ, B*Hq*S*4)); HIP_CHECK(hipMalloc(&dsK, B*Hkv*S*4));
    HIP_CHECK(hipMalloc(&dsV, B*Hkv*num_blks*D*4)); HIP_CHECK(hipMalloc(&dMeanK, B*Hkv*D*4));
    HIP_CHECK(hipMemcpy(dQ, hQb.data(), elems*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dK, hKb.data(), elems*2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dV, hVb.data(), elems*2, hipMemcpyHostToDevice));

    std::vector<uint16_t> hO(elems);
    printf("====================================================================================================\n");
    printf("  QUALITY ABLATION: %s (S=%d, H=%d, D=128, %s)\n", title, S, Hq, causal ? "Causal" : "Bidir");
    printf("====================================================================================================\n");
    printf("  %-50s | %-9s | %-9s | %-10s | %-9s\n", "Attention Variant", "rel_L2", "SQNR (dB)", "CosineSim", "MaxAbsErr");
    printf("  ---------------------------------------------------+-----------+-----------+------------+----------\n");
    auto show = [&](const char* name) {
        HIP_CHECK(hipMemcpy(hO.data(), dO, elems*2, hipMemcpyDeviceToHost));
        auto m = eval_metrics(hO, hRef);
        printf("  %-50s | %8.4f%% | %6.2f dB | %10.6f | %9.5f\n",
               name, m.rel_l2 * 100.0, m.sqnr_db, m.cos_sim, m.max_abs);
    };

    // 1. BF16 FlashAttention-2
    if (causal) flash_attention_bf16_d128<true>(dQ, dK, dV, dO, B, Hq, Hkv, S, S, sm_scale);
    else        flash_attention_bf16_d128<false>(dQ, dK, dV, dO, B, Hq, Hkv, S, S, sm_scale);
    show("1. BF16 FlashAttention-2 (baseline)");

    sage_prep_v_blockscaled_fp8(dV, dVq, dsV, B, Hkv, S);

    // 2. INT8 QK (NO Smooth, NO Hadamard) + BlockScaled FP8 V
    sage_prep_q<QKQuantMode::INT8, 0>(dQ, dQq, dsQ, B, Hq, S);
    sage_prep_k<QKQuantMode::INT8, 0, false>(dK, dMeanK, dKq, dsK, B, Hkv, S);
    if (causal) sage_attention_d128<QKQuantMode::INT8, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    else        sage_attention_d128<QKQuantMode::INT8, false>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    show("2. INT8 QK (Plain) + BlockScaled FP8 V");

    // 3. INT8 QK (+ K-Smooth ONLY, NO Hadamard) + BlockScaled FP8 V
    sage_prep_q<QKQuantMode::INT8, 0>(dQ, dQq, dsQ, B, Hq, S);
    sage_prep_k<QKQuantMode::INT8, 0, true>(dK, dMeanK, dKq, dsK, B, Hkv, S);
    if (causal) sage_attention_d128<QKQuantMode::INT8, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    else        sage_attention_d128<QKQuantMode::INT8, false>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    show("3. INT8 QK (+ K-Smooth) + BlockScaled FP8 V");

    // 4. INT8 QK (+ K-Smooth + H128 Hadamard) + BlockScaled FP8 V (SageAttention-2++!)
    sage_prep_q<QKQuantMode::INT8, 128>(dQ, dQq, dsQ, B, Hq, S);
    sage_prep_k<QKQuantMode::INT8, 128, true>(dK, dMeanK, dKq, dsK, B, Hkv, S);
    if (causal) sage_attention_d128<QKQuantMode::INT8, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    else        sage_attention_d128<QKQuantMode::INT8, false>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    show("4. INT8 QK (+ K-Smooth + H128) + BlockScaled FP8 V");

    // 5. FP8 QK (Plain) + BlockScaled FP8 V
    sage_prep_q<QKQuantMode::FP8, 0>(dQ, dQq, dsQ, B, Hq, S);
    sage_prep_k<QKQuantMode::FP8, 0, false>(dK, dMeanK, dKq, dsK, B, Hkv, S);
    if (causal) sage_attention_d128<QKQuantMode::FP8, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    else        sage_attention_d128<QKQuantMode::FP8, false>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    show("5. FP8  QK (Plain) + BlockScaled FP8 V");

    // 6. FP8 QK (+ K-Smooth + H128 Hadamard) + BlockScaled FP8 V
    sage_prep_q<QKQuantMode::FP8, 128>(dQ, dQq, dsQ, B, Hq, S);
    sage_prep_k<QKQuantMode::FP8, 128, true>(dK, dMeanK, dKq, dsK, B, Hkv, S);
    if (causal) sage_attention_d128<QKQuantMode::FP8, true, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    else        sage_attention_d128<QKQuantMode::FP8, false, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    show("6. FP8  QK (+ K-Smooth + H128) + BlockScaled FP8 V");

    // 7. INT8 QK (+ K-Smooth + H128) + Per-Channel FP8 V (SageAttn-2 Turbo Direct-WMMA!)
    sage_prep_q<QKQuantMode::INT8, 128>(dQ, dQq, dsQ, B, Hq, S);
    sage_prep_k<QKQuantMode::INT8, 128, true>(dK, dMeanK, dKq, dsK, B, Hkv, S);
    sage_prep_v_perchannel_fp8(dV, dVq, dsV, B, Hkv, S);
    if (causal) sage_attention_d128<QKQuantMode::INT8, true, false>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    else        sage_attention_d128<QKQuantMode::INT8, false, false>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    show("7. INT8 QK (+ K-Smooth + H128) + PerCh FP8 V Turbo");

    printf("\n");
    HIP_CHECK(hipFree(dQ)); HIP_CHECK(hipFree(dK)); HIP_CHECK(hipFree(dV)); HIP_CHECK(hipFree(dO));
    HIP_CHECK(hipFree(dQq)); HIP_CHECK(hipFree(dKq)); HIP_CHECK(hipFree(dVq));
    HIP_CHECK(hipFree(dsQ)); HIP_CHECK(hipFree(dsK)); HIP_CHECK(hipFree(dsV)); HIP_CHECK(hipFree(dMeanK));
}

static void run_speed_bench(const char* name, int Hq, int Hkv, int S, bool causal) {
    const int B = 1, D = 128;
    const float sm_scale = 1.0f / sqrtf((float)D);
    size_t q_elems = (size_t)Hq * S * D, kv_elems = (size_t)Hkv * S * D;
    int num_blks = (S + 63) / 64;

    uint16_t *dQ, *dK, *dV, *dO;
    uint8_t  *dQq, *dKq, *dVq;
    float    *dsQ, *dsK, *dsV, *dMeanK;
    HIP_CHECK(hipMalloc(&dQ, q_elems*2)); HIP_CHECK(hipMalloc(&dK, kv_elems*2));
    HIP_CHECK(hipMalloc(&dV, kv_elems*2)); HIP_CHECK(hipMalloc(&dO, q_elems*2));
    HIP_CHECK(hipMalloc(&dQq, q_elems)); HIP_CHECK(hipMalloc(&dKq, kv_elems)); HIP_CHECK(hipMalloc(&dVq, kv_elems));
    HIP_CHECK(hipMalloc(&dsQ, Hq*S*4)); HIP_CHECK(hipMalloc(&dsK, Hkv*S*4));
    HIP_CHECK(hipMalloc(&dsV, Hkv*num_blks*D*4)); HIP_CHECK(hipMalloc(&dMeanK, Hkv*D*4));
    HIP_CHECK(hipMemset(dQ, 0x3C, q_elems*2));
    HIP_CHECK(hipMemset(dK, 0x3C, kv_elems*2));
    HIP_CHECK(hipMemset(dV, 0x3C, kv_elems*2));

    double flops = (causal ? 2.0 : 4.0) * B * Hq * (double)S * S * D;

    auto run_bf16 = [&]{
        if (causal) flash_attention_bf16_d128<true>(dQ, dK, dV, dO, B, Hq, Hkv, S, S, sm_scale);
        else        flash_attention_bf16_d128<false>(dQ, dK, dV, dO, B, Hq, Hkv, S, S, sm_scale);
    };

    // Separate prepped V buffers for 64x1 block-scaled vs per-channel FP8 V so order can be swapped freely
    uint8_t *dVq_pch; float *dsV_pch;
    HIP_CHECK(hipMalloc(&dVq_pch, kv_elems));
    HIP_CHECK(hipMalloc(&dsV_pch, Hkv * D * 4));
    sage_prep_q<QKQuantMode::INT8, 128>(dQ, dQq, dsQ, B, Hq, S);
    sage_prep_k<QKQuantMode::INT8, 128, true>(dK, dMeanK, dKq, dsK, B, Hkv, S);
    sage_prep_v_blockscaled_fp8(dV, dVq, dsV, B, Hkv, S);
    sage_prep_v_perchannel_fp8(dV, dVq_pch, dsV_pch, B, Hkv, S);

    auto run_i8_blk = [&]{
        if (causal) sage_attention_d128<QKQuantMode::INT8, true, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
        else        sage_attention_d128<QKQuantMode::INT8, false, true>(dQq, dsQ, dKq, dsK, dVq, dsV, dO, B, Hq, Hkv, S, S, sm_scale);
    };
    auto run_i8_pch = [&]{
        if (causal) sage_attention_d128<QKQuantMode::INT8, true, false>(dQq, dsQ, dKq, dsK, dVq_pch, dsV_pch, dO, B, Hq, Hkv, S, S, sm_scale);
        else        sage_attention_d128<QKQuantMode::INT8, false, false>(dQq, dsQ, dKq, dsK, dVq_pch, dsV_pch, dO, B, Hq, Hkv, S, S, sm_scale);
    };
    auto run_fp8_pch = [&]{
        if (causal) sage_attention_d128<QKQuantMode::FP8, true, false>(dQq, dsQ, dKq, dsK, dVq_pch, dsV_pch, dO, B, Hq, Hkv, S, S, sm_scale);
        else        sage_attention_d128<QKQuantMode::FP8, false, false>(dQq, dsQ, dKq, dsK, dVq_pch, dsV_pch, dO, B, Hq, Hkv, S, S, sm_scale);
    };

    // Settle GPU boost clocks with >= 1.0 second warmup before measuring
    warmup_min_ms(run_bf16, 1000.0);

    // 5 independent trials with alternating order (even: BF16->Sage, odd: Sage->BF16)
    constexpr int N_TRIALS = 5;
    std::vector<double> t_bf16(N_TRIALS), t_i8_blk(N_TRIALS), t_i8_pch(N_TRIALS), t_fp8_pch(N_TRIALS);
    for (int tr = 0; tr < N_TRIALS; tr++) {
        if (tr % 2 == 0) {
            t_bf16[tr]    = bench_ms(run_bf16, 3, 15);
            t_i8_blk[tr]  = bench_ms(run_i8_blk, 3, 15);
            t_i8_pch[tr]  = bench_ms(run_i8_pch, 3, 15);
            t_fp8_pch[tr] = bench_ms(run_fp8_pch, 3, 15);
        } else {
            t_fp8_pch[tr] = bench_ms(run_fp8_pch, 3, 15);
            t_i8_pch[tr]  = bench_ms(run_i8_pch, 3, 15);
            t_i8_blk[tr]  = bench_ms(run_i8_blk, 3, 15);
            t_bf16[tr]    = bench_ms(run_bf16, 3, 15);
        }
    }

    TrialStats s_bf16    = summarize_trials(t_bf16);
    TrialStats s_i8_blk  = summarize_trials(t_i8_blk);
    TrialStats s_i8_pch  = summarize_trials(t_i8_pch);
    TrialStats s_fp8_pch = summarize_trials(t_fp8_pch);

    printf("  %-26s | BF16=%5.2f [%4.2f-%4.2f]ms (%4.1fT) | INT8+BlkV=%5.2f [%4.2f-%4.2f]ms (%4.1fT, %4.2fx) | INT8+PerChV=%5.2f [%4.2f-%4.2f]ms (%5.1fT, %4.2fx) | FP8+PerChV=%5.2f [%4.2f-%4.2f]ms (%5.1fT)\n",
           name,
           s_bf16.med, s_bf16.min_v, s_bf16.max_v, flops / (s_bf16.med * 1e9),
           s_i8_blk.med, s_i8_blk.min_v, s_i8_blk.max_v, flops / (s_i8_blk.med * 1e9), s_bf16.med / s_i8_blk.med,
           s_i8_pch.med, s_i8_pch.min_v, s_i8_pch.max_v, flops / (s_i8_pch.med * 1e9), s_bf16.med / s_i8_pch.med,
           s_fp8_pch.med, s_fp8_pch.min_v, s_fp8_pch.max_v, flops / (s_fp8_pch.med * 1e9));

    HIP_CHECK(hipFree(dVq_pch)); HIP_CHECK(hipFree(dsV_pch));
    HIP_CHECK(hipFree(dQ)); HIP_CHECK(hipFree(dK)); HIP_CHECK(hipFree(dV)); HIP_CHECK(hipFree(dO));
    HIP_CHECK(hipFree(dQq)); HIP_CHECK(hipFree(dKq)); HIP_CHECK(hipFree(dVq));
    HIP_CHECK(hipFree(dsQ)); HIP_CHECK(hipFree(dsK)); HIP_CHECK(hipFree(dsV)); HIP_CHECK(hipFree(dMeanK));
}

int main() {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("====================================================================================================\n");
    printf("  RDNA 4 SageAttention-2++ Lab: INT8/FP8 QK (+ K-Smooth + H128) + 64x1 Block-Scaled FP8 V\n");
    printf("  GPU: %s (%s)\n", prop.name, prop.gcnArchName);
    printf("====================================================================================================\n\n");

    // Part 1: Exact Quality Ablation vs FP64-accumulated FP32 Ground Truth
    run_quality_ablation("1. Clean Gaussian Q, K, V (Bidirectional DiT)", false, false);
    run_quality_ablation("2. Outlier-Heavy Q/K/V (K-Bias + 10-15x Channel & Token Spikes)", true, false);
    run_quality_ablation("3. Outlier-Heavy Causal LLM Attention (Qwen4 / Inkling-2)", true, true);

    // Part 2: Full Speed Benchmark vs BF16 FlashAttention-2 (>=1s warmup, 5x alternating-order trials, median [min-max])
    printf("====================================================================================================\n");
    printf("  SPEED BENCHMARK (%s %s): BF16 FA2 vs SageAttn (>=1s warmup, 5x swapped-order, med [min-max])\n",
           prop.name, prop.gcnArchName);
    printf("====================================================================================================\n");
    run_speed_bench("Bidir  H24:24  S=2048 (DiT)",  24, 24, 2048, false);
    run_speed_bench("Causal H32:8   S=2048 (LLM)",  32,  8, 2048, true);
    run_speed_bench("Bidir  H24:24  S=4096 (Vid)",  24, 24, 4096, false);
    run_speed_bench("Causal H32:8   S=4096 (LLM)",  32,  8, 4096, true);
    run_speed_bench("Bidir  H24:24  S=8192 (Vid)",  24, 24, 8192, false);
    run_speed_bench("Causal H32:8   S=8192 (LLM)",  32,  8, 8192, true);
    printf("====================================================================================================\n");
    return 0;
}
