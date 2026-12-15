// ============================================================================
// bench_vae_groupnorm.cpp — Accuracy (SQNR vs FP32) & Speed Benchmark for
//   [Level 16] Fused FP16/BF16 VAE GroupNorm(G=32) + SiLU (+ Residual)
//   on Qwen-Image 2.1 / Z-Image / LTX-2.5 VAE Decoder Shapes (128^2 .. 1024^2)!
// ============================================================================
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cstring>

#include "rdna4/16_vae_groupnorm_silu.hpp"

#define HIP_CHECK(x) do { hipError_t err_ = (x); if (err_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err_)); exit(1); } } while(0)

using namespace rdna4;

static inline uint16_t h_f2fp16(float f) {
    _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u;
}
static inline float h_fp162f(uint16_t u) {
    _Float16 h; memcpy(&h, &u, 2); return (float)h;
}
static inline uint16_t h_f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
static inline float h_bf162f(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16; float f; memcpy(&f, &v, 4); return f;
}
static inline uint32_t xorshift32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static inline float rand_u(uint32_t& s) { return ((float)(xorshift32(s) & 0xFFFFu) / 32768.0f) - 1.0f; }

// Unfused FP32 PyTorch-style baseline: Kernel 1 (GroupNorm FP32) + Kernel 2 (SiLU FP32)
__global__ void unfused_gn_fp32_kernel(const float* __restrict__ X, const float* __restrict__ gamma,
                                       const float* __restrict__ beta, float* __restrict__ Y,
                                       int C, int HW, int G, float eps) {
    __shared__ float sSum[8], sSq[8];
    int bg = blockIdx.x, b = bg / G, g = bg % G;
    int cpg = C / G, c0 = g * cpg, n = cpg * HW;
    const float* xg = X + ((size_t)b * C + c0) * HW;
    float*       yg = Y + ((size_t)b * C + c0) * HW;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float lsum = 0.0f, lsq = 0.0f;
    for (int i = tid; i < n; i += 256) { float v = xg[i]; lsum += v; lsq = fmaf(v, v, lsq); }
    lsum = wave32_sum(lsum); lsq = wave32_sum(lsq);
    if (lane == 0) { sSum[wid] = lsum; sSq[wid] = lsq; }
    __syncthreads();
    if (wid == 0) {
        float ws = wave32_sum(lane < 8 ? sSum[lane] : 0.0f);
        float wq = wave32_sum(lane < 8 ? sSq[lane] : 0.0f);
        if (lane == 0) {
            float m = ws / (float)n;
            sSum[0] = m;
            sSq[0]  = rsqrtf(fmaxf(wq / (float)n - m * m, 0.0f) + eps);
        }
    }
    __syncthreads();
    float m = sSum[0], is = sSq[0];
    for (int c_loc = 0; c_loc < cpg; c_loc++) {
        float sc = is * gamma[c0 + c_loc], bt = beta[c0 + c_loc];
        const float* xc = xg + (size_t)c_loc * HW;
        float*       yc = yg + (size_t)c_loc * HW;
        for (int j = tid; j < HW; j += 256) yc[j] = fmaf(xc[j] - m, sc, bt);
    }
}

__global__ void unfused_silu_fp32_kernel(const float* __restrict__ X, float* __restrict__ Y, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) { float v = X[i]; Y[i] = v / (1.0f + __expf(-v)); }
}

template <typename Fn>
static double bench_ms(Fn fn, int warmup = 10, int iters = 50) {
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
    hipDeviceProp_t prop; HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("====================================================================================================\n");
    printf("  [Level 16] Fused FP16/BF16 VAE GroupNorm(G=32) + SiLU (+ Residual) — Accuracy & Silicon Speed\n");
    printf("  GPU: %s (%s)\n", prop.name, prop.gcnArchName);
    printf("====================================================================================================\n\n");

    // ---- PART 1: ACCURACY & SQNR VERIFICATION (both LDS path & Large path, incl. big mean shift!) ----
    int all_pass = 1;
    auto verify_case = [&](const char* name, int B, int C, int H, int W, int G, bool use_fp16, bool with_res) {
        size_t total = (size_t)B * C * H * W;
        uint32_t rng = 42u + C + H;
        std::vector<float> hXf(total), hGf(C), hBf(C), hRf(total);
        // Add a realistic large DC offset (+15.0f) to stress-test variance numerical stability!
        for (size_t i = 0; i < total; i++) { hXf[i] = 15.0f + rand_u(rng) * 2.0f; hRf[i] = rand_u(rng) * 0.5f; }
        for (int c = 0; c < C; c++) { hGf[c] = 0.8f + 0.4f * rand_u(rng); hBf[c] = rand_u(rng) * 0.3f; }

        std::vector<uint16_t> hX16(total), hG16(C), hB16(C), hR16(total), hY16(total);
        for (size_t i = 0; i < total; i++) {
            hX16[i] = use_fp16 ? h_f2fp16(hXf[i]) : h_f2bf16(hXf[i]);
            hR16[i] = use_fp16 ? h_f2fp16(hRf[i]) : h_f2bf16(hRf[i]);
        }
        for (int c = 0; c < C; c++) {
            hG16[c] = use_fp16 ? h_f2fp16(hGf[c]) : h_f2bf16(hGf[c]);
            hB16[c] = use_fp16 ? h_f2fp16(hBf[c]) : h_f2bf16(hBf[c]);
        }

        // Exact FP64 ground truth on FP32 inputs
        std::vector<float> ref(total);
        int cpg = C / G, HW = H * W;
        for (int b = 0; b < B; b++) {
            for (int g = 0; g < G; g++) {
                double sum = 0.0;
                for (int cl = 0; cl < cpg; cl++) {
                    size_t base = ((size_t)b * C + g * cpg + cl) * HW;
                    for (int j = 0; j < HW; j++) sum += hXf[base + j];
                }
                double mean = sum / ((double)cpg * HW);
                double sq = 0.0;
                for (int cl = 0; cl < cpg; cl++) {
                    size_t base = ((size_t)b * C + g * cpg + cl) * HW;
                    for (int j = 0; j < HW; j++) { double d = hXf[base + j] - mean; sq += d * d; }
                }
                double inv_std = 1.0 / sqrt(sq / ((double)cpg * HW) + 1e-6);
                for (int cl = 0; cl < cpg; cl++) {
                    int c = g * cpg + cl;
                    size_t base = ((size_t)b * C + c) * HW;
                    for (int j = 0; j < HW; j++) {
                        double y = (hXf[base + j] - mean) * inv_std * hGf[c] + hBf[c];
                        y = y / (1.0 + exp(-y));
                        if (with_res) y += hRf[base + j];
                        ref[base + j] = (float)y;
                    }
                }
            }
        }

        uint16_t *dX, *dG, *dB, *dR, *dY;
        HIP_CHECK(hipMalloc(&dX, total * 2)); HIP_CHECK(hipMalloc(&dG, C * 2));
        HIP_CHECK(hipMalloc(&dB, C * 2)); HIP_CHECK(hipMalloc(&dR, total * 2)); HIP_CHECK(hipMalloc(&dY, total * 2));
        HIP_CHECK(hipMemcpy(dX, hX16.data(), total * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dG, hG16.data(), C * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, hB16.data(), C * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dR, hR16.data(), total * 2, hipMemcpyHostToDevice));

        if (use_fp16) {
            if (with_res) vae_groupnorm_silu_fp16<true, true>(dX, dG, dB, dR, dY, B, C, H, W, G);
            else          vae_groupnorm_silu_fp16<true, false>(dX, dG, dB, nullptr, dY, B, C, H, W, G);
        } else {
            if (with_res) vae_groupnorm_silu_bf16<true, true>(dX, dG, dB, dR, dY, B, C, H, W, G);
            else          vae_groupnorm_silu_bf16<true, false>(dX, dG, dB, nullptr, dY, B, C, H, W, G);
        }
        HIP_CHECK(hipMemcpy(hY16.data(), dY, total * 2, hipMemcpyDeviceToHost));

        double err = 0.0, norm = 0.0;
        for (size_t i = 0; i < total; i++) {
            double got = use_fp16 ? h_fp162f(hY16[i]) : h_bf162f(hY16[i]);
            double d = got - ref[i];
            err += d * d; norm += (double)ref[i] * ref[i];
        }
        double rel = sqrt(err / (norm + 1e-12));
        double sqnr = 20.0 * log10(1.0 / (rel + 1e-12));
        // Theoretical FP16 input quant floor with DC=15 & std=1.15 is ~49 dB (BF16 ~30 dB)
        bool ok = (use_fp16 ? (sqnr > 48.0) : (sqnr > 30.0));
        if (!ok) all_pass = 0;
        printf("  [VERIFY] %-46s | rel_L2=%.6f | SQNR=%5.2f dB  [%s]\n",
               name, rel, sqnr, ok ? "PASS" : "FAIL");

        HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dG)); HIP_CHECK(hipFree(dB)); HIP_CHECK(hipFree(dR)); HIP_CHECK(hipFree(dY));
    };

    verify_case("L16 FP16 LDS-Cached (C=512, 32x32, +DC=15)",   1, 512,  32,  32, 32, true,  false);
    verify_case("L16 FP16 Large-Map  (C=256, 128x128, +Res)",   1, 256, 128, 128, 32, true,  true);
    verify_case("L16 BF16 Large-Map  (C=256, 128x128, SiLU)",   1, 256, 128, 128, 32, false, false);

    // ---- PART 2: SILICON SPEED BENCHMARK ON REAL VAE DECODER STAGES (128^2 .. 1024^2) ----
    printf("\n====================================================================================================\n");
    printf("  VAE DECODER SPEED (Qwen-Image 2.1 / Z-Image / LTX-2.5): Unfused FP32 vs Fused L16 FP16 & BF16\n");
    printf("====================================================================================================\n");
    struct VaeStage { const char* name; int C, H, W; };
    VaeStage stages[] = {
        {"VAE Stage 1 (C=512,  128x128)", 512,  128,  128},
        {"VAE Stage 2 (C=512,  256x256)", 512,  256,  256},
        {"VAE Stage 3 (C=256,  512x512)", 256,  512,  512},
        {"VAE Stage 4 (C=128, 1024x1024)",128, 1024, 1024},
    };

    for (auto st : stages) {
        size_t total = (size_t)st.C * st.H * st.W;
        float *dXf, *dGf, *dBf, *dTmpf, *dYf;
        uint16_t *dX16, *dG16, *dB16, *dY16;
        HIP_CHECK(hipMalloc(&dXf, total * 4)); HIP_CHECK(hipMalloc(&dTmpf, total * 4)); HIP_CHECK(hipMalloc(&dYf, total * 4));
        HIP_CHECK(hipMalloc(&dGf, st.C * 4));  HIP_CHECK(hipMalloc(&dBf, st.C * 4));
        HIP_CHECK(hipMalloc(&dX16, total * 2)); HIP_CHECK(hipMalloc(&dY16, total * 2));
        HIP_CHECK(hipMalloc(&dG16, st.C * 2));  HIP_CHECK(hipMalloc(&dB16, st.C * 2));
        std::vector<float> h1(st.C, 1.0f);
        HIP_CHECK(hipMemcpy(dGf, h1.data(), st.C * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(dBf, 0, st.C * 4));
        HIP_CHECK(hipMemset(dXf, 0x3F, total * 4));
        HIP_CHECK(hipMemset(dX16, 0x3C, total * 2));
        HIP_CHECK(hipMemset(dG16, 0x3C, st.C * 2));
        HIP_CHECK(hipMemset(dB16, 0, st.C * 2));

        double fp32_ms = bench_ms([&]{
            unfused_gn_fp32_kernel<<<32, 256>>>(dXf, dGf, dBf, dTmpf, st.C, st.H * st.W, 32, 1e-6f);
            unfused_silu_fp32_kernel<<<(total + 255) / 256, 256>>>(dTmpf, dYf, total);
        });
        double fp16_ms = bench_ms([&]{
            vae_groupnorm_silu_fp16<true, false>(dX16, dG16, dB16, nullptr, dY16, 1, st.C, st.H, st.W, 32);
        });
        double bf16_ms = bench_ms([&]{
            vae_groupnorm_silu_bf16<true, false>(dX16, dG16, dB16, nullptr, dY16, 1, st.C, st.H, st.W, 32);
        });

        // Actual DRAM traffic: 2 reads + 1 write = 6 B/elem when X > 32MB L3, else 1 read + 1 write = 4 B/elem
        double dram_bytes = (double)total * ((total * 2 > 32ULL * 1024 * 1024) ? 6.0 : 4.0);
        printf("  %-30s | Unfused FP32=%6.3fms | L16 FP16=%6.3fms (%5.1f GB/s, %5.2fx) | L16 BF16=%6.3fms (%5.2fx)\n",
               st.name, fp32_ms,
               fp16_ms, (dram_bytes / 1e9) / (fp16_ms / 1e3), fp32_ms / fp16_ms,
               bf16_ms, fp32_ms / bf16_ms);

        HIP_CHECK(hipFree(dXf)); HIP_CHECK(hipFree(dTmpf)); HIP_CHECK(hipFree(dYf));
        HIP_CHECK(hipFree(dGf)); HIP_CHECK(hipFree(dBf));
        HIP_CHECK(hipFree(dX16)); HIP_CHECK(hipFree(dY16)); HIP_CHECK(hipFree(dG16)); HIP_CHECK(hipFree(dB16));
    }
    printf("====================================================================================================\n");
    printf("  ALL L16 VAE GROUPNORM+SILU TESTS: %s\n", all_pass ? "3/3 PASS" : "SOME FAILED");
    printf("====================================================================================================\n");
    return all_pass ? 0 : 1;
}
