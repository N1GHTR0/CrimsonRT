#pragma once
// ============================================================================
// rdna4/common.hpp — Core RDNA 4 (gfx1200 / RX 9060 XT / RX 9070) Primitives
//
// Shared low-level building blocks for all base & fused GEMM kernels:
//   - WMMA Wave32 vector types & BF16/FP8/FP16 conversions
//   - Zero bank-conflict LDS XOR swizzles (64B & 128B rows)
//   - Serpentine CTA L3 swizzling
//   - 1-cycle DPP __shfl_xor(1) FP8 repack (2x K=16 fragments per ds_load_b128)
//   - Hardware OCP FP8 E4M3 -> FP16 (__builtin_amdgcn_cvt_f32_fp8)
//   - 14-instruction NVFP4 (E2M1 + 1x16 E4M3) -> scaled FP16x8 unpack
//   - Wave32 online Fast Walsh-Hadamard Transform (H16 / H32 / H128)
//   - Fast activations (SiLU, GELU-tanh, ReLU2)
// ============================================================================
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

namespace rdna4 {

typedef short    v8s __attribute__((ext_vector_type(8)));
typedef int      v2i __attribute__((ext_vector_type(2)));
typedef int      v8i __attribute__((ext_vector_type(8)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float    v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));

// ---- Numeric conversions ----
__device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

__device__ __forceinline__ float bf16_to_float(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t x) {
    return __builtin_amdgcn_cvt_f32_fp8((uint32_t)x, 0);
}

__device__ __forceinline__ _Float16 e4m3_to_f16_hw(uint8_t x) {
    return (_Float16)__builtin_amdgcn_cvt_f32_fp8((uint32_t)x, 0);
}

// Fast OCP FP8 E4M3 quantization (round-to-nearest-even, saturate to +/-448.0 — no NaN!)
__device__ __forceinline__ uint8_t f32_to_e4m3_rn(float x) {
    // Hardware gfx1200 OCP FP8 pack instruction: clamp +/-448 so >448 saturates instead of 0x7f NaN
    float xc = fminf(fmaxf(x, -448.0f), 448.0f);
    uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(xc, 0.0f, 0u, false);
    return (uint8_t)(packed & 0xFFu);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_rn(float a, float b) {
    float ac = fminf(fmaxf(a, -448.0f), 448.0f);
    float bc = fminf(fmaxf(b, -448.0f), 448.0f);
    uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(ac, bc, 0u, false);
    return (uint16_t)(packed & 0xFFFFu);
}

// Fast NVFP4 E2M1 quantization (values: +/-{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0})
__device__ __forceinline__ uint8_t f32_to_e2m1_rn(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t code;
    if      (ax < 0.25f) code = 0u;
    else if (ax < 0.75f) code = 1u;
    else if (ax < 1.25f) code = 2u;
    else if (ax < 1.75f) code = 3u;
    else if (ax < 2.50f) code = 4u;
    else if (ax < 3.50f) code = 5u;
    else if (ax < 5.00f) code = 6u;
    else                 code = 7u;
    return sign | code;
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t n) {
    constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = LUT[n & 7u];
    return (n & 8u) ? -val : val;
}

// ---- Activations ----
enum class Activation : int {
    None = 0,
    SiLU = 1,
    GELU = 2,
    ReLU2 = 3
};

// ---- Dynamic Quantization Output Formats (for L4 & L6) ----
enum class QuantOut : int {
    BF16         = 0,
    DeepGEMM_FP8 = 1, // 1x128 OCP FP8 E4M3 + FP32 scale [N/128, M]
    NVFP4        = 2  // 1x16 E2M1 packed + E4M3 scale [M, N/16]
};

template <Activation ACT>
__device__ __forceinline__ float apply_act(float x) {
    if constexpr (ACT == Activation::None) {
        return x;
    } else if constexpr (ACT == Activation::SiLU) {
        return x / (1.0f + __expf(-x));
    } else if constexpr (ACT == Activation::GELU) {
        // Fast tanh GELU approximation used by FLUX / LTX-2.5 / Qwen-Image
        constexpr float kAlpha = 0.7978845608f; // sqrt(2/pi)
        float inner = kAlpha * (x + 0.044715f * x * x * x);
        float e2 = __expf(2.0f * inner);
        float th = (e2 - 1.0f) / (e2 + 1.0f);
        // Handle large positive x cleanly to avoid inf/inf NaN
        th = (inner > 8.0f) ? 1.0f : ((inner < -8.0f) ? -1.0f : th);
        return 0.5f * x * (1.0f + th);
    } else {
        float r = (x > 0.0f) ? x : 0.0f;
        return r * r;
    }
}

// ---- LDS Bank-Conflict-Free Swizzles & CTA Snake Swizzle ----
__device__ __forceinline__ int swz64b(int row, int chunk16)  { return chunk16 ^ ((row >> 1) & 3); }
__device__ __forceinline__ int swz128b(int row, int chunk16) { return chunk16 ^ (row & 7); }

__device__ __forceinline__ void cta_swizzle_snake(int grid_m, int grid_n, int group_m, int& tile_m, int& tile_n) {
    int linear_id = blockIdx.y * grid_n + blockIdx.x;
    int tiles_per_group = group_m * grid_n;
    int group_id = linear_id / tiles_per_group;
    int first_m = group_id * group_m;
    int cur_group_m = min(group_m, grid_m - first_m);
    int in_group = linear_id - group_id * tiles_per_group;
    tile_m = first_m + (in_group % cur_group_m);
    int raw_n = in_group / cur_group_m;
    tile_n = (group_id & 1) ? (grid_n - 1 - raw_n) : raw_n;
}

// ---- 1-cycle DPP __shfl_xor(1) FP8 Repack (2x K=16 per ds_load_b128) ----
__device__ __forceinline__ v4u fp8_repack_x1(v4u v, int is_odd) {
    uint32_t send0 = is_odd ? v[0] : v[2];
    uint32_t send1 = is_odd ? v[1] : v[3];
    uint32_t recv0 = __shfl_xor(send0, 1);
    uint32_t recv1 = __shfl_xor(send1, 1);
    if (is_odd) { v[0] = recv0; v[1] = recv1; }
    else        { v[2] = recv0; v[3] = recv1; }
    return v;
}
__device__ __forceinline__ v2i lo_v2i(v4u v) { return v2i{(int)v[0], (int)v[1]}; }
__device__ __forceinline__ v2i hi_v2i(v4u v) { return v2i{(int)v[2], (int)v[3]}; }

// ---- 14-instruction NVFP4x8 -> scaled FP16x8 (v4u) ----
__device__ __forceinline__ v4u unpack_nvfp4_to_f16v4u(uint32_t packed, _Float16 scale) {
    constexpr uint32_t H_LO = 0x3E3C3800u; // {0.0, 0.5, 1.0, 1.5}
    constexpr uint32_t H_HI = 0x46444240u; // {2.0, 3.0, 4.0, 6.0}
    uint32_t hi_e = __builtin_amdgcn_perm(H_HI, H_LO, packed & 0x07070707u) | ((packed << 4) & 0x80808080u);
    uint32_t hi_o = __builtin_amdgcn_perm(H_HI, H_LO, (packed >> 4) & 0x07070707u) | (packed & 0x80808080u);
    uint32_t u01 = __builtin_amdgcn_perm(hi_o, hi_e, 0x040C000Cu);
    uint32_t u23 = __builtin_amdgcn_perm(hi_o, hi_e, 0x050C010Cu);
    uint32_t u45 = __builtin_amdgcn_perm(hi_o, hi_e, 0x060C020Cu);
    uint32_t u67 = __builtin_amdgcn_perm(hi_o, hi_e, 0x070C030Cu);
    v2h sc2 = {scale, scale};
    v2h h01, h23, h45, h67;
    __builtin_memcpy(&h01, &u01, 4);
    __builtin_memcpy(&h23, &u23, 4);
    __builtin_memcpy(&h45, &u45, 4);
    __builtin_memcpy(&h67, &u67, 4);
    h01 = h01 * sc2; h23 = h23 * sc2; h45 = h45 * sc2; h67 = h67 * sc2;
    uint32_t r0, r1, r2, r3;
    __builtin_memcpy(&r0, &h01, 4);
    __builtin_memcpy(&r1, &h23, 4);
    __builtin_memcpy(&r2, &h45, 4);
    __builtin_memcpy(&r3, &h67, 4);
    return v4u{r0, r1, r2, r3};
}

// ---- Wave32 Reductions ----
__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

// ---- Wave32 Online Fast Walsh-Hadamard Transform (Normalized: 1/sqrt(N)) ----
// Each lane holds 4 contiguous floats: v[0..3] at indices [lane*4 + 0..3] (total 128 floats/wave!).
// HAD_SIZE: 0 = bypass, 16 = 16x16 blocks (NVFP4 1x16!), 32 = 32x32, 128 = full 128-head FWHT!
template <int HAD_SIZE>
__device__ __forceinline__ void wave32_fwht_4f(float v[4], int lane) {
    if constexpr (HAD_SIZE == 0) return;

    // Stage 1 (stride 1): local (0,1) and (2,3)
    {
        float a0 = v[0] + v[1], b0 = v[0] - v[1];
        float a1 = v[2] + v[3], b1 = v[2] - v[3];
        // Stage 2 (stride 2): local (0,2) and (1,3)
        v[0] = a0 + a1; v[2] = a0 - a1;
        v[1] = b0 + b1; v[3] = b0 - b1;
    }

    auto xchg_stage = [&](int mask) {
        bool neg = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float peer = __shfl_xor(v[k], mask);
            v[k] = neg ? (peer - v[k]) : (v[k] + peer);
        }
    };

    if constexpr (HAD_SIZE >= 8)   xchg_stage(1);
    if constexpr (HAD_SIZE >= 16)  xchg_stage(2);
    if constexpr (HAD_SIZE >= 32)  xchg_stage(4);
    if constexpr (HAD_SIZE >= 64)  xchg_stage(8);
    if constexpr (HAD_SIZE >= 128) xchg_stage(16);

    constexpr float kNorm = (HAD_SIZE == 16)  ? 0.25f :
                            (HAD_SIZE == 32)  ? 0.1767766953f :
                            (HAD_SIZE == 64)  ? 0.125f :
                            (HAD_SIZE == 128) ? 0.0883883476f : 1.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++) v[k] *= kNorm;
}

} // namespace rdna4
