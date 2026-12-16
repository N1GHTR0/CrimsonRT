#pragma once
// ============================================================================
// rocm_gemm_gfx1200.hpp — Generalized High-Performance GEMM Library for RDNA 4 (gfx1200)
//
// Supports arbitrary (M, N, K) shapes for Flow-Matching Diffusion (FLUX.1-dev, FLUX.2 Klein,
// Z-Image-Turbo, Wan2.1/HunyuanVideo) and Local LLMs / MoEs (Inkling-2-Mini, Qwen3.5-35B-A3B,
// Qwen3-30B-A3B, Qwen3-14B, Llama-3, Gemma-3):
//   1. gemm_bf16(...)              — BF16 x BF16 -> BF16 (FP32 accumulate)
//   2. gemm_fp8(...)               — OCP FP8 E4M3 x FP8 E4M3 -> BF16 (FP32 accumulate)
//   3. gemm_deepgemm_fp8(...)      — DeepGEMM 1x128 x 128x128 block-scaled FP8 -> BF16
//   4. gemm_nvfp4(...)             — NVIDIA NVFP4 (E2M1 + 1x16 E4M3 + FP32 global) -> BF16
//
// Key Engineering Features:
//   - Zero-branch M/N-tail clamping when K % 128 == 0: out-of-bounds rows clamp to M-1/N-1
//     once before the K-loop, giving ZERO K-loop overhead on non-multiple M/N (e.g. M=4544, 333)!
//   - Full K-tail predication when K % 128 != 0 (e.g. K=1600)
//   - Multi-tile adaptive dispatch: 32x128 (M<=32), 64x128 (32<M<=64), 128x128 (general),
//     256x256 (large aligned FP8/NVFP4)
//   - Zero bank-conflict XOR-swizzled LDS + serpentine CTA L3 swizzling
// ============================================================================
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace rocm_gemm {

typedef short    v8s __attribute__((ext_vector_type(8)));
typedef int      v2i __attribute__((ext_vector_type(2)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float    v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

__device__ __forceinline__ float bf16_to_float(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t x) {
    uint32_t sign = (uint32_t)(x & 0x80u) << 24;
    uint32_t e = (x >> 3) & 0xFu;
    uint32_t m = x & 0x7u;
    uint32_t norm_bits = sign | ((e + 120u) << 23) | (m << 20);
    float norm_val = __uint_as_float(norm_bits);
    float sub_val = (float)m * (1.0f / 512.0f);
    sub_val = sign ? -sub_val : sub_val;
    return (e == 0) ? sub_val : norm_val;
}

__device__ __forceinline__ v8h unpack_and_scale_fp4x8_to_f16x8(uint32_t packed, _Float16 scale) {
    constexpr uint32_t H_LO = 0x3E3C3800u; // {0.0, 0.5, 1.0, 1.5} FP16 high bytes
    constexpr uint32_t H_HI = 0x46444240u; // {2.0, 3.0, 4.0, 6.0} FP16 high bytes

    uint32_t dup0 = __builtin_amdgcn_perm(0u, packed, 0x01010000u);
    uint32_t sel0 = (dup0 & 0x000F000Fu) | ((dup0 >> 4) & 0x0F000F00u);
    uint32_t hi0  = __builtin_amdgcn_perm(H_HI, H_LO, sel0 & 0x07070707u) | ((sel0 & 0x08080808u) << 4);

    uint32_t dup1 = __builtin_amdgcn_perm(0u, packed, 0x03030202u);
    uint32_t sel1 = (dup1 & 0x000F000Fu) | ((dup1 >> 4) & 0x0F000F00u);
    uint32_t hi1  = __builtin_amdgcn_perm(H_HI, H_LO, sel1 & 0x07070707u) | ((sel1 & 0x08080808u) << 4);

    uint32_t u01 = __builtin_amdgcn_perm(hi0, 0u, 0x05000400u);
    uint32_t u23 = __builtin_amdgcn_perm(hi0, 0u, 0x07000600u);
    uint32_t u45 = __builtin_amdgcn_perm(hi1, 0u, 0x05000400u);
    uint32_t u67 = __builtin_amdgcn_perm(hi1, 0u, 0x07000600u);

    v2h sc2 = {scale, scale};
    v2h h01, h23, h45, h67;
    __builtin_memcpy(&h01, &u01, 4);
    __builtin_memcpy(&h23, &u23, 4);
    __builtin_memcpy(&h45, &u45, 4);
    __builtin_memcpy(&h67, &u67, 4);

    h01 = h01 * sc2; h23 = h23 * sc2; h45 = h45 * sc2; h67 = h67 * sc2;
    v8h out = {h01[0], h01[1], h23[0], h23[1], h45[0], h45[1], h67[0], h67[1]};
    return out;
}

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

// Clamped row-pointer load: ZERO branches when HAS_K_TAIL==false (even for odd M/N!)
template <bool HAS_K_TAIL>
__device__ __forceinline__ v4u load_clamped_v4u(const uint8_t* row_ptr, int byte_col, int max_bytes) {
    if constexpr (!HAS_K_TAIL) {
        return *reinterpret_cast<const v4u*>(row_ptr + byte_col);
    } else {
        return (byte_col < max_bytes) ? *reinterpret_cast<const v4u*>(row_ptr + byte_col) : v4u{0u, 0u, 0u, 0u};
    }
}

template <bool HAS_K_TAIL>
__device__ __forceinline__ uint64_t load_clamped_scale8(const uint8_t* row_ptr, int kb_col, int num_mb) {
    if constexpr (!HAS_K_TAIL) {
        return *reinterpret_cast<const uint64_t*>(row_ptr + kb_col);
    } else {
        if (kb_col + 8 <= num_mb) return *reinterpret_cast<const uint64_t*>(row_ptr + kb_col);
        uint64_t out = 0;
        for (int i = 0; i < 8 && kb_col + i < num_mb; i++) out |= ((uint64_t)row_ptr[kb_col + i]) << (i * 8);
        return out;
    }
}

__device__ __forceinline__ v2i load_fp8_frag128(const v4u sRow[8], int row, int kk, int half) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(&sRow[swz128b(row, kk)]) + half * 2;
    return *reinterpret_cast<const v2i*>(p);
}

// 1-cycle DPP __shfl_xor(1) repack so ONE ds_load_b128 (v4u) loads 2 consecutive K=16 FP8 fragments!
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

// Hardware gfx1200 OCP FP8 E4M3 -> FP16 (2 ops, exact including subnormals, branchless!)
__device__ __forceinline__ _Float16 e4m3_to_f16_hw(uint8_t x) {
    return (_Float16)__builtin_amdgcn_cvt_f32_fp8((uint32_t)x, 0);
}

// Ultra-compact 14-op NVFP4x8 -> scaled FP16x8 (v4u) for Global->LDS unpack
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

// ============================================================================
// 1. BF16 GEMM KERNELS:
//    * 32x128x128 (4w, software-pipelined)  — M <= 32
//    * 64x128x128 (4w, 2x4 WMMA/w, pipe)    — 32 < M <= 64 (reads B only ONCE!)
//    * 128x128x128 (8w, 2x4 WMMA/w, pipe)   — General M > 64 (0-branch odd M/N!)
// ============================================================================
template <int BM, bool HAS_K_TAIL>
__global__ __launch_bounds__(128, 2)
void bf16_gemm_smallM_128x128_4w(const uint16_t* __restrict__ A,
                                 const uint16_t* __restrict__ B,
                                 uint16_t* __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BN = 128, BK = 128;
    constexpr int A_ITERS = BM / 8; // 4 for BM=32, 8 for BM=64
    __shared__ v4u sA[BM][16];      // 8KB or 16KB
    __shared__ v4u sB[BN][16];      // 32KB -> 40KB or 48KB total!

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    // BM=32: 1x4 waves (wm=0, wn=wave_id*32 -> 2x2 WMMA)
    // BM=64: 2x2 waves (wm=(wave_id>>1)*32, wn=(wave_id&1)*64 -> 2x4 WMMA)
    constexpr int WN_TILES = (BM == 32) ? 2 : 4;
    int wm = (BM == 32) ? 0 : ((wave_id >> 1) * 32);
    int wn = (BM == 32) ? (wave_id * 32) : ((wave_id & 1) * 64);

    v8f acc[2][WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 4, load_chk = tid & 15;
    size_t row_bytes = (size_t)K * 2;
    const uint8_t* bA = reinterpret_cast<const uint8_t*>(A);
    const uint8_t* bB = reinterpret_cast<const uint8_t*>(B);

    // Precompute clamped row pointers ONCE before K-loop -> ZERO M/N branches in K-loop!
    const uint8_t* pA[A_ITERS];
    const uint8_t* pB[16];
    int swzA[A_ITERS], swzB[16];
    #pragma unroll
    for (int r = 0; r < A_ITERS; r++) {
        int row = load_row0 + r * 8;
        pA[r] = bA + (size_t)min(bm + row, M - 1) * row_bytes + load_chk * 16;
        swzA[r] = load_chk ^ (row & 7);
    }
    #pragma unroll
    for (int r = 0; r < 16; r++) {
        int row = load_row0 + r * 8;
        pB[r] = bB + (size_t)min(bn + row, N - 1) * row_bytes + load_chk * 16;
        swzB[r] = load_chk ^ (row & 7);
    }

    int a_row[2], b_row[WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < WN_TILES; j++) b_row[j] = wn + j * 16 + idx;

    int num_k = (K + BK - 1) / BK;
    int max_bytes = K * 2 - load_chk * 16;

    // Prologue
    {
        v4u rA[A_ITERS], rB[16];
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], 0, max_bytes);
        #pragma unroll
        for (int r = 0; r < 16; r++)      rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], 0, max_bytes);
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) sA[load_row0 + r * 8][swzA[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 16; r++)      sB[load_row0 + r * 8][swzB[r]] = rB[r];
    }
    __syncthreads();

    auto compute_tile = [&]() {
        v8s a_cur[2], b_cur[WN_TILES], a_nxt[2], b_nxt[WN_TILES];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = *reinterpret_cast<const v8s*>(&sA[a_row[i]][half ^ (a_row[i] & 7)]);
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) b_cur[j] = *reinterpret_cast<const v8s*>(&sB[b_row[j]][half ^ (b_row[j] & 7)]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            if (kk < 7) {
                int chk = (kk + 1) * 2 + half;
                #pragma unroll
                for (int i = 0; i < 2; i++) a_nxt[i] = *reinterpret_cast<const v8s*>(&sA[a_row[i]][chk ^ (a_row[i] & 7)]);
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++) b_nxt[j] = *reinterpret_cast<const v8s*>(&sB[b_row[j]][chk ^ (b_row[j] & 7)]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[i], b_cur[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_cur[i] = a_nxt[i];
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++) b_cur[j] = b_nxt[j];
            }
        }
    };

    for (int kt = 0; kt < num_k - 1; kt++) {
        v4u rA[A_ITERS], rB[16];
        int off = (kt + 1) * 256;
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], off, max_bytes);
        #pragma unroll
        for (int r = 0; r < 16; r++)      rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], off, max_bytes);
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) sA[load_row0 + r * 8][swzA[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 16; r++)      sB[load_row0 + r * 8][swzB[r]] = rB[r];
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

template <int GROUP_M, bool HAS_K_TAIL>
__global__ __launch_bounds__(256, 1)
void bf16_gemm_128x128x128_8w(const uint16_t* __restrict__ A,
                              const uint16_t* __restrict__ B,
                              uint16_t* __restrict__ C,
                              int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 128;
    __shared__ v4u sA[BM][16];
    __shared__ v4u sB[BN][16];

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int tile_m, tile_n;
    cta_swizzle_snake(grid_m, grid_n, GROUP_M, tile_m, tile_n);
    int bm = tile_m * BM, bn = tile_n * BN;
    int wm = (wave_id >> 1) * 32, wn = (wave_id & 1) * 64;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 4, load_chk = tid & 15;
    size_t row_bytes = (size_t)K * 2;
    const uint8_t* bA = reinterpret_cast<const uint8_t*>(A);
    const uint8_t* bB = reinterpret_cast<const uint8_t*>(B);

    const uint8_t* pA[8];
    const uint8_t* pB[8];
    int swz[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int row = load_row0 + r * 16;
        pA[r] = bA + (size_t)min(bm + row, M - 1) * row_bytes + load_chk * 16;
        pB[r] = bB + (size_t)min(bn + row, N - 1) * row_bytes + load_chk * 16;
        swz[r] = load_chk ^ (row & 7);
    }

    int a_row[2], b_row[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) b_row[j] = wn + j * 16 + idx;

    int num_k = (K + BK - 1) / BK;
    int max_bytes = K * 2 - load_chk * 16;

    {
        v4u rA[8], rB[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], 0, max_bytes);
            rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], 0, max_bytes);
        }
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            sA[load_row0 + r * 16][swz[r]] = rA[r];
            sB[load_row0 + r * 16][swz[r]] = rB[r];
        }
    }
    __syncthreads();

    auto compute_tile = [&]() {
        v8s a_cur[2], b_cur[4], a_nxt[2], b_nxt[4];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = *reinterpret_cast<const v8s*>(&sA[a_row[i]][half ^ (a_row[i] & 7)]);
        #pragma unroll
        for (int j = 0; j < 4; j++) b_cur[j] = *reinterpret_cast<const v8s*>(&sB[b_row[j]][half ^ (b_row[j] & 7)]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            if (kk < 7) {
                int chk = (kk + 1) * 2 + half;
                #pragma unroll
                for (int i = 0; i < 2; i++) a_nxt[i] = *reinterpret_cast<const v8s*>(&sA[a_row[i]][chk ^ (a_row[i] & 7)]);
                #pragma unroll
                for (int j = 0; j < 4; j++) b_nxt[j] = *reinterpret_cast<const v8s*>(&sB[b_row[j]][chk ^ (b_row[j] & 7)]);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[i], b_cur[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_cur[i] = a_nxt[i];
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
            }
        }
    };

    for (int kt = 0; kt < num_k - 1; kt++) {
        v4u rA[8], rB[8];
        int off = (kt + 1) * 256;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], off, max_bytes);
            rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], off, max_bytes);
        }
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            sA[load_row0 + r * 16][swz[r]] = rA[r];
            sB[load_row0 + r * 16][swz[r]] = rB[r];
        }
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// ============================================================================
// 2. FP8 (OCP E4M3) GEMM KERNELS:
//    * 32x128x128 / 64x128x128 (4w, double-buffered LDS)
//    * 128x128x128 (8w, 64KB dbl LDS, 0-branch odd M/N!)
//    * 256x256x128 (16w, 64KB LDS, 122-127 TFLOPS!)
// ============================================================================
template <int BM, bool HAS_K_TAIL>
__global__ __launch_bounds__(128, 2)
void fp8_gemm_smallM_128x128_4w(const uint8_t* __restrict__ A,
                                const uint8_t* __restrict__ B,
                                uint16_t* __restrict__ C,
                                int M, int N, int K) {
    constexpr int BN = 128, BK = 128;
    constexpr int A_ITERS = BM / 16; // 2 for BM=32, 4 for BM=64
    constexpr int WN_TILES = (BM == 32) ? 2 : 4;
    __shared__ v4u sA[2][BM][8]; // 8KB or 16KB
    __shared__ v4u sB[2][BN][8]; // 32KB -> 40KB or 48KB double-buffered!

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    int wm = (BM == 32) ? 0 : ((wave_id >> 1) * 32);
    int wn = (BM == 32) ? (wave_id * 32) : ((wave_id & 1) * 64);

    v8f acc[2][WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 3, load_chk = tid & 7;
    size_t row_bytes = (size_t)K;
    const uint8_t* pA[A_ITERS];
    const uint8_t* pB[8];
    int swzA[A_ITERS], swzB[8];
    #pragma unroll
    for (int r = 0; r < A_ITERS; r++) {
        int row = load_row0 + r * 16;
        pA[r] = A + (size_t)min(bm + row, M - 1) * row_bytes + load_chk * 16;
        swzA[r] = swz128b(row, load_chk);
    }
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int row = load_row0 + r * 16;
        pB[r] = B + (size_t)min(bn + row, N - 1) * row_bytes + load_chk * 16;
        swzB[r] = swz128b(row, load_chk);
    }

    int a_row[2], b_row[WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < WN_TILES; j++) b_row[j] = wn + j * 16 + idx;

    int num_k = (K + BK - 1) / BK;
    int max_bytes = K - load_chk * 16;

    {
        v4u rA[A_ITERS], rB[8];
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], 0, max_bytes);
        #pragma unroll
        for (int r = 0; r < 8; r++)       rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], 0, max_bytes);
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) sA[0][load_row0 + r * 16][swzA[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 8; r++)       sB[0][load_row0 + r * 16][swzB[r]] = rB[r];
    }
    __syncthreads();

    int cur_s = 0;
    for (int kt = 0; kt < num_k; kt++) {
        v4u rA[A_ITERS], rB[8];
        if (kt + 1 < num_k) {
            int off = (kt + 1) * 128;
            #pragma unroll
            for (int r = 0; r < A_ITERS; r++) rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], off, max_bytes);
            #pragma unroll
            for (int r = 0; r < 8; r++)       rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], off, max_bytes);
        }
        __builtin_amdgcn_sched_barrier(0);

        v2i a_cur[2], b_cur[WN_TILES], a_nxt[2], b_nxt[WN_TILES];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], 0, half);
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) b_cur[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], 0, half);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_nxt[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], kk + 1, half);
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++) b_nxt[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], kk + 1, half);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_cur[i], b_cur[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_cur[i] = a_nxt[i];
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++) b_cur[j] = b_nxt[j];
            }
        }

        if (kt + 1 < num_k) {
            int nxt_s = cur_s ^ 1;
            #pragma unroll
            for (int r = 0; r < A_ITERS; r++) { int row = load_row0 + r * 16; sA[nxt_s][row][swz128b(row, load_chk)] = rA[r]; }
            #pragma unroll
            for (int r = 0; r < 8; r++)       { int row = load_row0 + r * 16; sB[nxt_s][row][swz128b(row, load_chk)] = rB[r]; }
            __syncthreads();
            cur_s = nxt_s;
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

template <int GROUP_M, bool HAS_K_TAIL>
__global__ __launch_bounds__(256, 1)
void fp8_gemm_128x128x128_8w_dbl(const uint8_t* __restrict__ A,
                                 const uint8_t* __restrict__ B,
                                 uint16_t* __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 128;
    __shared__ v4u sA[2][BM][8];
    __shared__ v4u sB[2][BN][8];

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int tile_m, tile_n;
    cta_swizzle_snake(grid_m, grid_n, GROUP_M, tile_m, tile_n);
    int bm = tile_m * BM, bn = tile_n * BN;
    int wm = (wave_id >> 1) * 32, wn = (wave_id & 1) * 64;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 3, load_chk = tid & 7;
    size_t row_bytes = (size_t)K;
    const uint8_t* pA[4];
    const uint8_t* pB[4];
    int swz[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int row = load_row0 + r * 32;
        pA[r] = A + (size_t)min(bm + row, M - 1) * row_bytes + load_chk * 16;
        pB[r] = B + (size_t)min(bn + row, N - 1) * row_bytes + load_chk * 16;
        swz[r] = swz128b(row, load_chk);
    }

    int a_row[2], b_row[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) b_row[j] = wn + j * 16 + idx;

    int num_k = (K + BK - 1) / BK;
    int max_bytes = K - load_chk * 16;

    {
        v4u rA[4], rB[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], 0, max_bytes);
            rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], 0, max_bytes);
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            sA[0][load_row0 + r * 32][swz[r]] = rA[r];
            sB[0][load_row0 + r * 32][swz[r]] = rB[r];
        }
    }
    __syncthreads();

    auto step = [&](int cur_s, int nxt_s, int kt, bool do_prefetch) {
        v4u rA[4], rB[4];
        if (do_prefetch) {
            int off = (kt + 1) * 128;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], off, max_bytes);
                rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], off, max_bytes);
            }
        }
        v2i a_cur[2], b_cur[4], a_nxt[2], b_nxt[4];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], 0, half);
        #pragma unroll
        for (int j = 0; j < 4; j++) b_cur[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], 0, half);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_nxt[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], kk + 1, half);
                #pragma unroll
                for (int j = 0; j < 4; j++) b_nxt[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], kk + 1, half);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_cur[i], b_cur[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_cur[i] = a_nxt[i];
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
            }
        }
        if (do_prefetch) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                sA[nxt_s][load_row0 + r * 32][swz[r]] = rA[r];
                sB[nxt_s][load_row0 + r * 32][swz[r]] = rB[r];
            }
            __syncthreads();
        }
    };

    // Unroll ping-pong by 2 for static stage indices!
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        step(0, 1, kt, true);
        step(1, 0, kt + 1, true);
    }
    if (kt + 1 < num_k) {
        step(0, 1, kt, true);
        step(1, 0, kt + 1, false);
    } else {
        step(0, 1, kt, false);
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

template <int GROUP_M>
__global__ __launch_bounds__(512, 1)
void fp8_gemm_256x256x128_16w(const uint8_t* __restrict__ A,
                              const uint8_t* __restrict__ B,
                              uint16_t* __restrict__ C,
                              int M, int N, int K) {
    constexpr int BM = 256, BN = 256, BK = 128;
    __shared__ v4u sA[BM][8];
    __shared__ v4u sB[BN][8];

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int tile_m, tile_n;
    cta_swizzle_snake(grid_m, grid_n, GROUP_M, tile_m, tile_n);
    int bm = tile_m * BM, bn = tile_n * BN;
    int wm = (wave_id >> 2) * 64, wn = (wave_id & 3) * 64;

    v8f acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 3, load_chk = tid & 7;
    size_t row_bytes = (size_t)K;
    const uint8_t* pA[4];
    const uint8_t* pB[4];
    int swz[4], a_row[4], b_row[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int row = load_row0 + r * 64;
        pA[r] = A + (size_t)min(bm + row, M - 1) * row_bytes + load_chk * 16;
        pB[r] = B + (size_t)min(bn + row, N - 1) * row_bytes + load_chk * 16;
        swz[r] = swz128b(row, load_chk);
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) { a_row[i] = wm + i * 16 + idx; b_row[i] = wn + i * 16 + idx; }

    {
        v4u rA[4], rB[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) { rA[r] = *reinterpret_cast<const v4u*>(pA[r]); rB[r] = *reinterpret_cast<const v4u*>(pB[r]); }
        #pragma unroll
        for (int r = 0; r < 4; r++) { sA[load_row0 + r * 64][swz[r]] = rA[r]; sB[load_row0 + r * 64][swz[r]] = rB[r]; }
    }
    __syncthreads();

    auto compute_tile = [&]() {
        v2i a_cur[4], b_cur[4], a_nxt[4], b_nxt[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) a_cur[i] = load_fp8_frag128(sA[a_row[i]], a_row[i], 0, half);
        #pragma unroll
        for (int j = 0; j < 4; j++) b_cur[j] = load_fp8_frag128(sB[b_row[j]], b_row[j], 0, half);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 4; i++) a_nxt[i] = load_fp8_frag128(sA[a_row[i]], a_row[i], kk + 1, half);
                #pragma unroll
                for (int j = 0; j < 4; j++) b_nxt[j] = load_fp8_frag128(sB[b_row[j]], b_row[j], kk + 1, half);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_cur[i], b_cur[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 4; i++) a_cur[i] = a_nxt[i];
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
            }
        }
    };

    int num_k = K / BK;
    for (int kt = 0; kt < num_k - 1; kt++) {
        v4u rA[4], rB[4];
        int off = (kt + 1) * 128;
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            rA[r] = *reinterpret_cast<const v4u*>(pA[r] + off);
            rB[r] = *reinterpret_cast<const v4u*>(pB[r] + off);
        }
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; r++) { sA[load_row0 + r * 64][swz[r]] = rA[r]; sB[load_row0 + r * 64][swz[r]] = rB[r]; }
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// ============================================================================
// 3. DEEPGEMM BLOCK-SCALED FP8 (1x128 x 128x128):
//    * 32x128x128 / 64x128x128 (4w, dbl LDS)
//    * 128x128x128 (8w, 64KB dbl LDS, 0-spill, 0-branch odd M/N -> 100+ TFLOPS even on M=4544!)
// ============================================================================
template <int BM, bool HAS_K_TAIL>
__global__ __launch_bounds__(128, 2)
void deepgemm_smallM_128x128_4w(const uint8_t* __restrict__ A,
                                const uint8_t* __restrict__ B,
                                const float* __restrict__ scaleA,
                                const float* __restrict__ scaleB,
                                uint16_t* __restrict__ C,
                                int M, int N, int K) {
    constexpr int BN = 128, BK = 128;
    constexpr int A_ITERS = BM / 16;
    constexpr int WN_TILES = (BM == 32) ? 2 : 4;
    __shared__ v4u sA[2][BM][8];
    __shared__ v4u sB[2][BN][8];

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int tile_m = blockIdx.y, tile_n = blockIdx.x;
    int bm = tile_m * BM, bn = tile_n * BN;
    int wm = (BM == 32) ? 0 : ((wave_id >> 1) * 32);
    int wn = (BM == 32) ? (wave_id * 32) : ((wave_id & 1) * 64);

    v8f acc[2][WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 3, load_chk = tid & 7;
    size_t row_bytes = (size_t)K;
    int a_row[2], b_row[WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < WN_TILES; j++) b_row[j] = wn + j * 16 + idx;

    int num_k = (K + BK - 1) / BK;
    int max_bytes = K - load_chk * 16;
    const float* gSB = scaleB + (size_t)tile_n * num_k;

    auto ldA = [&](int r, int off) -> v4u {
        int row = min(bm + load_row0 + r * 16, M - 1);
        return load_clamped_v4u<HAS_K_TAIL>(A + (size_t)row * row_bytes + load_chk * 16, off, max_bytes);
    };
    auto ldB = [&](int r, int off) -> v4u {
        int row = min(bn + load_row0 + r * 16, N - 1);
        return load_clamped_v4u<HAS_K_TAIL>(B + (size_t)row * row_bytes + load_chk * 16, off, max_bytes);
    };

    {
        v4u rA[A_ITERS], rB[8];
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) rA[r] = ldA(r, 0);
        #pragma unroll
        for (int r = 0; r < 8; r++)       rB[r] = ldB(r, 0);
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) { int row = load_row0 + r * 16; sA[0][row][swz128b(row, load_chk)] = rA[r]; }
        #pragma unroll
        for (int r = 0; r < 8; r++)       { int row = load_row0 + r * 16; sB[0][row][swz128b(row, load_chk)] = rB[r]; }
    }
    __syncthreads();

    int cur_s = 0;
    for (int kt = 0; kt < num_k; kt++) {
        v4u rA[A_ITERS], rB[8];
        if (kt + 1 < num_k) {
            int off = (kt + 1) * 128;
            #pragma unroll
            for (int r = 0; r < A_ITERS; r++) rA[r] = ldA(r, off);
            #pragma unroll
            for (int r = 0; r < 8; r++)       rB[r] = ldB(r, off);
        }
        __builtin_amdgcn_sched_barrier(0);

        v8f tile_acc[2][WN_TILES];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < WN_TILES; j++) tile_acc[i][j] = {0,0,0,0,0,0,0,0};

        v2i a_cur[2], b_cur[WN_TILES], a_nxt[2], b_nxt[WN_TILES];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], 0, half);
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) b_cur[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], 0, half);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_nxt[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], kk + 1, half);
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++) b_nxt[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], kk + 1, half);
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++)
                    tile_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_cur[i], b_cur[j], tile_acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                #pragma unroll
                for (int i = 0; i < 2; i++) a_cur[i] = a_nxt[i];
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++) b_cur[j] = b_nxt[j];
            }
        }

        float scaleB_val = gSB[kt];
        const float* sA_base = scaleA + (size_t)kt * M;
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int row = min(bm + wm + i * 16 + half * 8 + r, M - 1);
                float s = sA_base[row] * scaleB_val;
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++)
                    acc[i][j][r] = fmaf(tile_acc[i][j][r], s, acc[i][j][r]);
            }
        }

        if (kt + 1 < num_k) {
            int nxt_s = cur_s ^ 1;
            #pragma unroll
            for (int r = 0; r < A_ITERS; r++) { int row = load_row0 + r * 16; sA[nxt_s][row][swz128b(row, load_chk)] = rA[r]; }
            #pragma unroll
            for (int r = 0; r < 8; r++)       { int row = load_row0 + r * 16; sB[nxt_s][row][swz128b(row, load_chk)] = rB[r]; }
            __syncthreads();
            cur_s = nxt_s;
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

template <int GROUP_M, bool HAS_TAIL>
__global__ __launch_bounds__(256, 1)
void deepgemm_128x128x128_8w_dbl(const uint8_t* __restrict__ A,
                                 const uint8_t* __restrict__ B,
                                 const float* __restrict__ scaleA,
                                 const float* __restrict__ scaleB,
                                 uint16_t* __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 128;
    __shared__ v4u sA[2][BM][8];
    __shared__ v4u sB[2][BN][8];

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int tile_m, tile_n;
    cta_swizzle_snake(grid_m, grid_n, GROUP_M, tile_m, tile_n);
    int bm = tile_m * BM, bn = tile_n * BN;
    int wm = (wave_id >> 1) * 32, wn = (wave_id & 1) * 64;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 3, load_chk = tid & 7;
    int swz[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) swz[r] = swz128b(load_row0 + r * 32, load_chk);

    int a_row[2], b_row[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) b_row[j] = wn + j * 16 + idx;

    int num_k = (K + BK - 1) / BK;
    const float* gSB = scaleB + (size_t)tile_n * num_k;
    const v4u* gA_base = reinterpret_cast<const v4u*>(A + (size_t)(bm + load_row0) * K) + load_chk;
    const v4u* gB_base = reinterpret_cast<const v4u*>(B + (size_t)(bn + load_row0) * K) + load_chk;
    size_t row32_v4 = (size_t)32 * (K >> 4);
    int max_bytes = K - load_chk * 16;

    auto ldA = [&](int r, int kt) -> v4u {
        if constexpr (!HAS_TAIL) {
            return gA_base[r * row32_v4 + kt * 8];
        } else {
            int row = min(bm + load_row0 + r * 32, M - 1);
            int off = kt * 128;
            return (off < max_bytes) ? *reinterpret_cast<const v4u*>(A + (size_t)row * K + load_chk * 16 + off) : v4u{0u,0u,0u,0u};
        }
    };
    auto ldB = [&](int r, int kt) -> v4u {
        if constexpr (!HAS_TAIL) {
            return gB_base[r * row32_v4 + kt * 8];
        } else {
            int row = min(bn + load_row0 + r * 32, N - 1);
            int off = kt * 128;
            return (off < max_bytes) ? *reinterpret_cast<const v4u*>(B + (size_t)row * K + load_chk * 16 + off) : v4u{0u,0u,0u,0u};
        }
    };

    {
        v4u rA[4], rB[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) { rA[r] = ldA(r, 0); rB[r] = ldB(r, 0); }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            sA[0][load_row0 + r * 32][swz[r]] = rA[r];
            sB[0][load_row0 + r * 32][swz[r]] = rB[r];
        }
    }
    __syncthreads();

    auto step = [&](int cur_s, int nxt_s, int kt, bool do_prefetch) {
        v4u rA[4], rB[4];
        if (do_prefetch) {
            #pragma unroll
            for (int r = 0; r < 4; r++) { rA[r] = ldA(r, kt + 1); rB[r] = ldB(r, kt + 1); }
        }
        v8f tile_acc[2][4];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) tile_acc[i][j] = {0,0,0,0,0,0,0,0};

        if constexpr (!HAS_TAIL) {
            v2i a_cur[2], b_cur[4], a_nxt[2], b_nxt[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) a_cur[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], 0, half);
            #pragma unroll
            for (int j = 0; j < 4; j++) b_cur[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], 0, half);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                if (kk < 7) {
                    #pragma unroll
                    for (int i = 0; i < 2; i++) a_nxt[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], kk + 1, half);
                    #pragma unroll
                    for (int j = 0; j < 4; j++) b_nxt[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], kk + 1, half);
                }
                #pragma unroll
                for (int i = 0; i < 2; i++)
                    #pragma unroll
                    for (int j = 0; j < 4; j++)
                        tile_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_cur[i], b_cur[j], tile_acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);
                if (kk < 7) {
                    #pragma unroll
                    for (int i = 0; i < 2; i++) a_cur[i] = a_nxt[i];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
                }
            }
        } else {
            // Single-buffered fragments in tail path to stay strictly ZERO-SPILL!
            #pragma unroll 1
            for (int kk = 0; kk < 8; kk++) {
                v2i a_cur[2], b_cur[4];
                #pragma unroll
                for (int i = 0; i < 2; i++) a_cur[i] = load_fp8_frag128(sA[cur_s][a_row[i]], a_row[i], kk, half);
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = load_fp8_frag128(sB[cur_s][b_row[j]], b_row[j], kk, half);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < 2; i++)
                    #pragma unroll
                    for (int j = 0; j < 4; j++)
                        tile_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a_cur[i], b_cur[j], tile_acc[i][j]);
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        float scaleB_val = gSB[kt];
        const float* sA_base = scaleA + (size_t)kt * M;
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int row = HAS_TAIL ? min(bm + wm + i * 16 + half * 8 + r, M - 1)
                                   : (bm + wm + i * 16 + half * 8 + r);
                float s = sA_base[row] * scaleB_val;
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j][r] = fmaf(tile_acc[i][j][r], s, acc[i][j][r]);
            }
        }

        if (do_prefetch) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                sA[nxt_s][load_row0 + r * 32][swz[r]] = rA[r];
                sB[nxt_s][load_row0 + r * 32][swz[r]] = rB[r];
            }
            __syncthreads();
        }
    };

    if constexpr (!HAS_TAIL) {
        for (int kt = 0; kt < num_k - 2; kt += 2) {
            step(0, 1, kt, true);
            step(1, 0, kt + 1, true);
        }
        if ((num_k & 1) == 0) {
            step(0, 1, num_k - 2, true);
            step(1, 0, num_k - 1, false);
        } else {
            step(0, 1, num_k - 1, false);
        }
    } else {
        int cur_s = 0;
        for (int kt = 0; kt < num_k - 1; kt++) {
            step(cur_s, cur_s ^ 1, kt, true);
            cur_s ^= 1;
        }
        step(cur_s, cur_s ^ 1, num_k - 1, false);
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (!HAS_TAIL || col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (!HAS_TAIL || row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// ============================================================================
// 4. NVFP4 (E2M1 + 1x16 E4M3 + FP32) GEMM KERNELS:
//    * 32x128x128 / 64x128x128 (4w, dbl LDS)
//    * 128x128x128 (8w, 40KB dbl LDS, 0-branch odd M/N!)
//    * 256x256x128 (16w, 40KB LDS, 0-branch odd M/N, ~48.8 TFLOPS!)
// ============================================================================
template <int BM, bool HAS_K_TAIL>
__global__ __launch_bounds__(128, 2)
void nvfp4_gemm_smallM_128x128_4w(const uint8_t* __restrict__ A_fp4,
                                  const uint8_t* __restrict__ B_fp4,
                                  const uint8_t* __restrict__ scaleA,
                                  const uint8_t* __restrict__ scaleB,
                                  uint16_t* __restrict__ C,
                                  int M, int N, int K,
                                  float global_scale,
                                  const uint16_t* __restrict__ bias = nullptr,
                                  const float* __restrict__ scaleA_tok = nullptr) {
    constexpr int BN = 128, BK = 128;
    constexpr int A_ITERS = BM / 32; // 1 for BM=32, 2 for BM=64
    constexpr int WN_TILES = (BM == 32) ? 2 : 4;
    __shared__ v4u      sA[2][BM][4];   //  4KB or  8KB
    __shared__ v4u      sB[2][BN][4];   // 16KB
    __shared__ _Float16 sSA[2][BM][8];  //  1KB or  2KB
    __shared__ _Float16 sSB[2][BN][8];  //  4KB -> 25KB or 30KB dbl!

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    int wm = (BM == 32) ? 0 : ((wave_id >> 1) * 32);
    int wn = (BM == 32) ? (wave_id * 32) : ((wave_id & 1) * 64);

    v8f acc[2][WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < WN_TILES; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 2, load_chk = tid & 3;
    int row_bytes = K >> 1, num_mb = K >> 4;
    int num_k = (K + BK - 1) / BK;
    int max_bytes = row_bytes - load_chk * 16;

    const uint8_t* pA[A_ITERS];
    const uint8_t* pB[4];
    int swzA[A_ITERS], swzB[4];
    #pragma unroll
    for (int r = 0; r < A_ITERS; r++) {
        int row = load_row0 + r * 32;
        pA[r] = A_fp4 + (size_t)min(bm + row, M - 1) * row_bytes + load_chk * 16;
        swzA[r] = swz64b(row, load_chk);
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int row = load_row0 + r * 32;
        pB[r] = B_fp4 + (size_t)min(bn + row, N - 1) * row_bytes + load_chk * 16;
        swzB[r] = swz64b(row, load_chk);
    }
    const uint8_t* pScA = scaleA + (size_t)min(bm + tid, M - 1) * num_mb;
    const uint8_t* pScB = scaleB + (size_t)min(bn + tid, N - 1) * num_mb;

    int a_row[2], b_row[WN_TILES];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < WN_TILES; j++) b_row[j] = wn + j * 16 + idx;

    auto load_fp4_word = [&](const v4u sRow[4], int row, int kk) -> uint32_t {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(&sRow[swz64b(row, kk >> 1)]);
        return p[(kk & 1) * 2 + half];
    };

    // Prologue
    {
        #pragma unroll
        for (int r = 0; r < A_ITERS; r++) sA[0][load_row0 + r * 32][swzA[r]] = load_clamped_v4u<HAS_K_TAIL>(pA[r], 0, max_bytes);
        #pragma unroll
        for (int r = 0; r < 4; r++)       sB[0][load_row0 + r * 32][swzB[r]] = load_clamped_v4u<HAS_K_TAIL>(pB[r], 0, max_bytes);
        if (tid < BM) {
            uint64_t sc = load_clamped_scale8<HAS_K_TAIL>(pScA, 0, num_mb);
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) sSA[0][tid][kk] = (_Float16)e4m3_to_f32((uint8_t)((sc >> (kk * 8)) & 0xFFu));
        }
        {
            uint64_t sc = load_clamped_scale8<HAS_K_TAIL>(pScB, 0, num_mb);
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) sSB[0][tid][kk] = (_Float16)e4m3_to_f32((uint8_t)((sc >> (kk * 8)) & 0xFFu));
        }
    }
    __syncthreads();

    int cur_s = 0;
    for (int kt = 0; kt < num_k; kt++) {
        v4u rA[A_ITERS], rB[4];
        uint64_t rScA = 0, rScB = 0;
        if (kt + 1 < num_k) {
            int off = (kt + 1) * 64;
            #pragma unroll
            for (int r = 0; r < A_ITERS; r++) rA[r] = load_clamped_v4u<HAS_K_TAIL>(pA[r], off, max_bytes);
            #pragma unroll
            for (int r = 0; r < 4; r++)       rB[r] = load_clamped_v4u<HAS_K_TAIL>(pB[r], off, max_bytes);
            int kb_col = (kt + 1) * 8;
            if (tid < BM) rScA = load_clamped_scale8<HAS_K_TAIL>(pScA, kb_col, num_mb);
            rScB = load_clamped_scale8<HAS_K_TAIL>(pScB, kb_col, num_mb);
        }
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll 1
        for (int kk = 0; kk < 8; kk++) {
            v8h a_f16[2], b_f16[WN_TILES];
            #pragma unroll
            for (int i = 0; i < 2; i++)
                a_f16[i] = unpack_and_scale_fp4x8_to_f16x8(load_fp4_word(sA[cur_s][a_row[i]], a_row[i], kk), sSA[cur_s][a_row[i]][kk]);
            #pragma unroll
            for (int j = 0; j < WN_TILES; j++)
                b_f16[j] = unpack_and_scale_fp4x8_to_f16x8(load_fp4_word(sB[cur_s][b_row[j]], b_row[j], kk), sSB[cur_s][b_row[j]][kk]);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_f16[i], b_f16[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (kt + 1 < num_k) {
            int nxt_s = cur_s ^ 1;
            #pragma unroll
            for (int r = 0; r < A_ITERS; r++) sA[nxt_s][load_row0 + r * 32][swzA[r]] = rA[r];
            #pragma unroll
            for (int r = 0; r < 4; r++)       sB[nxt_s][load_row0 + r * 32][swzB[r]] = rB[r];
            if (tid < BM) {
                #pragma unroll
                for (int kk = 0; kk < 8; kk++) sSA[nxt_s][tid][kk] = (_Float16)e4m3_to_f32((uint8_t)((rScA >> (kk * 8)) & 0xFFu));
            }
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) sSB[nxt_s][tid][kk] = (_Float16)e4m3_to_f32((uint8_t)((rScB >> (kk * 8)) & 0xFFu));
            __syncthreads();
            cur_s = nxt_s;
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int row = bm + wm + i * 16 + half * 8 + r;
            if (row < M) {
                float rs = global_scale * (scaleA_tok ? scaleA_tok[row] : 1.0f);
                #pragma unroll
                for (int j = 0; j < WN_TILES; j++) {
                    int col = bn + wn + j * 16 + idx;
                    if (col < N) {
                        float val = acc[i][j][r] * rs;
                        if (bias) val += bf16_to_float(bias[col]);
                        C[(size_t)row * N + col] = float_to_bf16_rn(val);
                    }
                }
            }
        }
}

template <int GROUP_M, bool HAS_K_TAIL>
__global__ __launch_bounds__(256, 1)
void nvfp4_gemm_128x128x128_8w_dbl(const uint8_t* __restrict__ A_fp4,
                                   const uint8_t* __restrict__ B_fp4,
                                   const uint8_t* __restrict__ scaleA,
                                   const uint8_t* __restrict__ scaleB,
                                   uint16_t* __restrict__ C,
                                   int M, int N, int K,
                                   float global_scale,
                                   const uint16_t* __restrict__ bias = nullptr,
                                   const float* __restrict__ scaleA_tok = nullptr) {
    constexpr int BM = 128, BN = 128, BK = 128;
    __shared__ v4u      sA[2][BM][4];
    __shared__ v4u      sB[2][BN][4];
    __shared__ _Float16 sSA[2][BM][8];
    __shared__ _Float16 sSB[2][BN][8];

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int tile_m, tile_n;
    cta_swizzle_snake(grid_m, grid_n, GROUP_M, tile_m, tile_n);
    int bm = tile_m * BM, bn = tile_n * BN;
    int wm = (wave_id >> 1) * 32, wn = (wave_id & 1) * 64;

    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 2, load_chk = tid & 3;
    int swz0 = swz64b(load_row0, load_chk), swz1 = swz64b(load_row0 + 64, load_chk);
    int sc_is_B = tid >> 7, sc_row = tid & 127;

    int row_bytes = K >> 1, num_mb = K >> 4;
    int num_k = (K + BK - 1) / BK;
    int max_bytes = row_bytes - load_chk * 16;

    const uint8_t* pA0 = A_fp4 + (size_t)min(bm + load_row0,      M - 1) * row_bytes + load_chk * 16;
    const uint8_t* pA1 = A_fp4 + (size_t)min(bm + load_row0 + 64, M - 1) * row_bytes + load_chk * 16;
    const uint8_t* pB0 = B_fp4 + (size_t)min(bn + load_row0,      N - 1) * row_bytes + load_chk * 16;
    const uint8_t* pB1 = B_fp4 + (size_t)min(bn + load_row0 + 64, N - 1) * row_bytes + load_chk * 16;
    const uint8_t* pSc = sc_is_B ? (scaleB + (size_t)min(bn + sc_row, N - 1) * num_mb)
                                 : (scaleA + (size_t)min(bm + sc_row, M - 1) * num_mb);

    int a_row[2], b_row[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) a_row[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) b_row[j] = wn + j * 16 + idx;

    auto load_fp4_word = [&](const v4u sRow[4], int row, int kk) -> uint32_t {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(&sRow[swz64b(row, kk >> 1)]);
        return p[(kk & 1) * 2 + half];
    };
    auto store_sc = [&](int s, uint64_t rSc) {
        if (sc_is_B) {
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) sSB[s][sc_row][kk] = (_Float16)e4m3_to_f32((uint8_t)((rSc >> (kk * 8)) & 0xFFu));
        } else {
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) sSA[s][sc_row][kk] = (_Float16)e4m3_to_f32((uint8_t)((rSc >> (kk * 8)) & 0xFFu));
        }
    };

    {
        sA[0][load_row0][swz0]      = load_clamped_v4u<HAS_K_TAIL>(pA0, 0, max_bytes);
        sA[0][load_row0 + 64][swz1] = load_clamped_v4u<HAS_K_TAIL>(pA1, 0, max_bytes);
        sB[0][load_row0][swz0]      = load_clamped_v4u<HAS_K_TAIL>(pB0, 0, max_bytes);
        sB[0][load_row0 + 64][swz1] = load_clamped_v4u<HAS_K_TAIL>(pB1, 0, max_bytes);
        store_sc(0, load_clamped_scale8<HAS_K_TAIL>(pSc, 0, num_mb));
    }
    __syncthreads();

    int cur_s = 0;
    for (int kt = 0; kt < num_k; kt++) {
        v4u rA0, rA1, rB0, rB1;
        uint64_t rSc = 0;
        if (kt + 1 < num_k) {
            int off = (kt + 1) * 64;
            rA0 = load_clamped_v4u<HAS_K_TAIL>(pA0, off, max_bytes);
            rA1 = load_clamped_v4u<HAS_K_TAIL>(pA1, off, max_bytes);
            rB0 = load_clamped_v4u<HAS_K_TAIL>(pB0, off, max_bytes);
            rB1 = load_clamped_v4u<HAS_K_TAIL>(pB1, off, max_bytes);
            rSc = load_clamped_scale8<HAS_K_TAIL>(pSc, (kt + 1) * 8, num_mb);
        }
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll 1
        for (int kk = 0; kk < 8; kk++) {
            v8h a_f16[2], b_f16[4];
            #pragma unroll
            for (int i = 0; i < 2; i++)
                a_f16[i] = unpack_and_scale_fp4x8_to_f16x8(load_fp4_word(sA[cur_s][a_row[i]], a_row[i], kk), sSA[cur_s][a_row[i]][kk]);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                b_f16[j] = unpack_and_scale_fp4x8_to_f16x8(load_fp4_word(sB[cur_s][b_row[j]], b_row[j], kk), sSB[cur_s][b_row[j]][kk]);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_f16[i], b_f16[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (kt + 1 < num_k) {
            int nxt_s = cur_s ^ 1;
            sA[nxt_s][load_row0][swz0]      = rA0;
            sA[nxt_s][load_row0 + 64][swz1] = rA1;
            sB[nxt_s][load_row0][swz0]      = rB0;
            sB[nxt_s][load_row0 + 64][swz1] = rB1;
            store_sc(nxt_s, rSc);
            __syncthreads();
            cur_s = nxt_s;
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int row = bm + wm + i * 16 + half * 8 + r;
            if (row < M) {
                float rs = global_scale * (scaleA_tok ? scaleA_tok[row] : 1.0f);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int col = bn + wn + j * 16 + idx;
                    if (col < N) {
                        float val = acc[i][j][r] * rs;
                        if (bias) val += bf16_to_float(bias[col]);
                        C[(size_t)row * N + col] = float_to_bf16_rn(val);
                    }
                }
            }
        }
}

template <int GROUP_M>
__global__ __launch_bounds__(512, 1)
void nvfp4_gemm_256x256x128_16w(const uint8_t* __restrict__ A_fp4,
                                const uint8_t* __restrict__ B_fp4,
                                const uint8_t* __restrict__ scaleA,
                                const uint8_t* __restrict__ scaleB,
                                uint16_t* __restrict__ C,
                                int M, int N, int K,
                                float global_scale) {
    constexpr int BM = 256, BN = 256, BK = 128;
    __shared__ v4u      sA[BM][4];
    __shared__ v4u      sB[BN][4];
    __shared__ _Float16 sSA[BM][8];
    __shared__ _Float16 sSB[BN][8];

    int tid = threadIdx.x, wave_id = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int grid_m = (M + BM - 1) / BM, grid_n = (N + BN - 1) / BN;
    int tile_m, tile_n;
    cta_swizzle_snake(grid_m, grid_n, GROUP_M, tile_m, tile_n);
    int bm = tile_m * BM, bn = tile_n * BN;
    int wm = (wave_id >> 2) * 64, wn = (wave_id & 3) * 64;

    v8f acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int load_row0 = tid >> 2, load_chk = tid & 3;
    int swz0 = swz64b(load_row0, load_chk), swz1 = swz64b(load_row0 + 128, load_chk);
    int sc_is_B = tid >> 8, sc_row = tid & 255;

    int row_bytes = K >> 1, num_mb = K >> 4;
    const uint8_t* pA0 = A_fp4 + (size_t)min(bm + load_row0,       M - 1) * row_bytes + load_chk * 16;
    const uint8_t* pA1 = A_fp4 + (size_t)min(bm + load_row0 + 128, M - 1) * row_bytes + load_chk * 16;
    const uint8_t* pB0 = B_fp4 + (size_t)min(bn + load_row0,       N - 1) * row_bytes + load_chk * 16;
    const uint8_t* pB1 = B_fp4 + (size_t)min(bn + load_row0 + 128, N - 1) * row_bytes + load_chk * 16;
    const uint64_t* gSc_ptr = sc_is_B
        ? reinterpret_cast<const uint64_t*>(scaleB + (size_t)min(bn + sc_row, N - 1) * num_mb)
        : reinterpret_cast<const uint64_t*>(scaleA + (size_t)min(bm + sc_row, M - 1) * num_mb);

    int a_row[4], b_row[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) { a_row[i] = wm + i * 16 + idx; b_row[i] = wn + i * 16 + idx; }

    auto store_scales_f16 = [&](uint64_t rSc) {
        if (sc_is_B) {
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) sSB[sc_row][kk] = (_Float16)e4m3_to_f32((uint8_t)((rSc >> (kk * 8)) & 0xFFu));
        } else {
            #pragma unroll
            for (int kk = 0; kk < 8; kk++) sSA[sc_row][kk] = (_Float16)e4m3_to_f32((uint8_t)((rSc >> (kk * 8)) & 0xFFu));
        }
    };
    auto load_fp4_word = [&](const v4u sRow[4], int row, int kk) -> uint32_t {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(&sRow[swz64b(row, kk >> 1)]);
        return p[(kk & 1) * 2 + half];
    };

    {
        v4u rA0 = *reinterpret_cast<const v4u*>(pA0), rA1 = *reinterpret_cast<const v4u*>(pA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(pB0), rB1 = *reinterpret_cast<const v4u*>(pB1);
        uint64_t rSc = gSc_ptr[0];
        sA[load_row0][swz0] = rA0; sA[load_row0 + 128][swz1] = rA1;
        sB[load_row0][swz0] = rB0; sB[load_row0 + 128][swz1] = rB1;
        store_scales_f16(rSc);
    }
    __syncthreads();

    auto compute_tile = [&]() {
        #pragma unroll 1
        for (int kk = 0; kk < 8; kk++) {
            v8h a_f16[4], b_f16[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                a_f16[i] = unpack_and_scale_fp4x8_to_f16x8(load_fp4_word(sA[a_row[i]], a_row[i], kk), sSA[a_row[i]][kk]);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                b_f16[j] = unpack_and_scale_fp4x8_to_f16x8(load_fp4_word(sB[b_row[j]], b_row[j], kk), sSB[b_row[j]][kk]);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_f16[i], b_f16[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    int num_k = K / BK;
    for (int kt = 0; kt < num_k - 1; kt++) {
        int off = (kt + 1) * 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(pA0 + off), rA1 = *reinterpret_cast<const v4u*>(pA1 + off);
        v4u rB0 = *reinterpret_cast<const v4u*>(pB0 + off), rB1 = *reinterpret_cast<const v4u*>(pB1 + off);
        uint64_t rSc = gSc_ptr[kt + 1];
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        sA[load_row0][swz0] = rA0; sA[load_row0 + 128][swz1] = rA1;
        sB[load_row0][swz0] = rB0; sB[load_row0 + 128][swz1] = rB1;
        store_scales_f16(rSc);
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r] * global_scale);
                }
            }
        }
}

// ============================================================================
// OPTIMIZED V2 KERNELS (Iterations 1-4: Zero-Spill, 8w/SIMD, DPP-Repack, LDS-FP16 NVFP4)
// ============================================================================

// --- BF16 V2-A: 64x128x32 dbl 4w (24KB LDS, 0 SPILL! Replaces spilled 64x128x128) ---
template <int GROUP_M>
__global__ __launch_bounds__(128, 5)
void bf16_gemm_64x128x32_4w_dbl(const uint16_t* __restrict__ A,
                                const uint16_t* __restrict__ B,
                                uint16_t* __restrict__ C,
                                int M, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 32;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(A) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(B) + (size_t)bn * rbytes;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA[2], oB[4]; int swz[4];
    #pragma unroll
    for (int r = 0; r < 2; r++) oA[r] = (uint32_t)min(lrow0 + r * 32, remM) * (uint32_t)rbytes + lchk * 16;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int row = lrow0 + r * 32;
        oB[r] = (uint32_t)min(row, remN) * (uint32_t)rbytes + lchk * 16;
        swz[r] = lchk ^ ((row >> 1) & 3);
    }

    int ar[2], br[4], aswz[2][2], bswz[4][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        ar[i] = wm + i * 16 + idx;
        int sh = (ar[i] >> 1) & 3;
        aswz[i][0] = half ^ sh; aswz[i][1] = (2 + half) ^ sh;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        br[j] = wn + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA[2], rB[4];
        #pragma unroll
        for (int r = 0; r < 2; r++) rA[r] = *reinterpret_cast<const v4u*>(baseA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 4; r++) rB[r] = *reinterpret_cast<const v4u*>(baseB + oB[r]);
        #pragma unroll
        for (int r = 0; r < 2; r++) sA[0][lrow0 + r * 32][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 4; r++) sB[0][lrow0 + r * 32][swz[r]] = rB[r];
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8s a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8s*>(&sA[buf][ar[0]][aswz[0][0]]);
        b0[0] = *reinterpret_cast<const v8s*>(&sB[buf][br[0]][bswz[0][0]]);
        b0[1] = *reinterpret_cast<const v8s*>(&sB[buf][br[1]][bswz[1][0]]);
        a0[1] = *reinterpret_cast<const v8s*>(&sA[buf][ar[1]][aswz[1][0]]);
        b0[2] = *reinterpret_cast<const v8s*>(&sB[buf][br[2]][bswz[2][0]]);
        b0[3] = *reinterpret_cast<const v8s*>(&sB[buf][br[3]][bswz[3][0]]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8s*>(&sA[buf][ar[0]][aswz[0][1]]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8s*>(&sB[buf][br[0]][bswz[0][1]]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8s*>(&sB[buf][br[1]][bswz[1][1]]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8s*>(&sA[buf][ar[1]][aswz[1][1]]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8s*>(&sB[buf][br[2]][bswz[2][1]]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8s*>(&sB[buf][br[3]][bswz[3][1]]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[2], acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[3], acc[1][3]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1[i], b1[j], acc[i][j]);
    };

    const uint8_t* kA = baseA;
    const uint8_t* kB = baseB;
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        v4u rA[2], rB[4];
        kA += 64; kB += 64;
        #pragma unroll
        for (int r = 0; r < 2; r++) rA[r] = *reinterpret_cast<const v4u*>(kA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 4; r++) rB[r] = *reinterpret_cast<const v4u*>(kB + oB[r]);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int r = 0; r < 2; r++) sA[1][lrow0 + r * 32][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 4; r++) sB[1][lrow0 + r * 32][swz[r]] = rB[r];
        __syncthreads();

        kA += 64; kB += 64;
        #pragma unroll
        for (int r = 0; r < 2; r++) rA[r] = *reinterpret_cast<const v4u*>(kA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 4; r++) rB[r] = *reinterpret_cast<const v4u*>(kB + oB[r]);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int r = 0; r < 2; r++) sA[0][lrow0 + r * 32][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 4; r++) sB[0][lrow0 + r * 32][swz[r]] = rB[r];
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        v4u rA[2], rB[4];
        kA += 64; kB += 64;
        #pragma unroll
        for (int r = 0; r < 2; r++) rA[r] = *reinterpret_cast<const v4u*>(kA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 4; r++) rB[r] = *reinterpret_cast<const v4u*>(kB + oB[r]);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        #pragma unroll
        for (int r = 0; r < 2; r++) sA[nxt][lrow0 + r * 32][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 4; r++) sB[nxt][lrow0 + r * 32][swz[r]] = rB[r];
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// --- BF16 V2-B: 128x128x32 dbl 8w (32KB LDS, 166 VGPRs, 8 waves/SIMD, 75-77 TFLOPS!) ---
template <int GROUP_M>
__global__ __launch_bounds__(256, 4)
void bf16_gemm_128x128x32_8w_dbl(const uint16_t* __restrict__ A,
                                 const uint16_t* __restrict__ B,
                                 uint16_t* __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(A) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(B) + (size_t)bn * rbytes;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)rbytes + lchk * 16;
    uint32_t oA1 = (uint32_t)min(lrow0 + 64, remM) * (uint32_t)rbytes + lchk * 16;
    uint32_t oB0 = (uint32_t)min(lrow0, remN) * (uint32_t)rbytes + lchk * 16;
    uint32_t oB1 = (uint32_t)min(lrow0 + 64, remN) * (uint32_t)rbytes + lchk * 16;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);

    int ar[2], br[4], aswz[2][2], bswz[4][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        ar[i] = wm + i * 16 + idx;
        int sh = (ar[i] >> 1) & 3;
        aswz[i][0] = half ^ sh; aswz[i][1] = (2 + half) ^ sh;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        br[j] = wn + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA0 = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rA1 = *reinterpret_cast<const v4u*>(baseA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(baseB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(baseB + oB1);
        sA[0][lrow0][swz0] = rA0; sA[0][lrow0 + 64][swz1] = rA1;
        sB[0][lrow0][swz0] = rB0; sB[0][lrow0 + 64][swz1] = rB1;
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8s a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8s*>(&sA[buf][ar[0]][aswz[0][0]]);
        b0[0] = *reinterpret_cast<const v8s*>(&sB[buf][br[0]][bswz[0][0]]);
        b0[1] = *reinterpret_cast<const v8s*>(&sB[buf][br[1]][bswz[1][0]]);
        a0[1] = *reinterpret_cast<const v8s*>(&sA[buf][ar[1]][aswz[1][0]]);
        b0[2] = *reinterpret_cast<const v8s*>(&sB[buf][br[2]][bswz[2][0]]);
        b0[3] = *reinterpret_cast<const v8s*>(&sB[buf][br[3]][bswz[3][0]]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8s*>(&sA[buf][ar[0]][aswz[0][1]]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8s*>(&sB[buf][br[0]][bswz[0][1]]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8s*>(&sB[buf][br[1]][bswz[1][1]]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8s*>(&sA[buf][ar[1]][aswz[1][1]]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8s*>(&sB[buf][br[2]][bswz[2][1]]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8s*>(&sB[buf][br[3]][bswz[3][1]]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[2], acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0[1], b0[3], acc[1][3]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1[i], b1[j], acc[i][j]);
    };

    const uint8_t* kA = baseA;
    const uint8_t* kB = baseB;
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        sA[1][lrow0][swz0] = rA0; sA[1][lrow0 + 64][swz1] = rA1;
        sB[1][lrow0][swz0] = rB0; sB[1][lrow0 + 64][swz1] = rB1;
        __syncthreads();

        kA += 64; kB += 64;
        rA0 = *reinterpret_cast<const v4u*>(kA + oA0);
        rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        rB0 = *reinterpret_cast<const v4u*>(kB + oB0);
        rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        sA[0][lrow0][swz0] = rA0; sA[0][lrow0 + 64][swz1] = rA1;
        sB[0][lrow0][swz0] = rB0; sB[0][lrow0 + 64][swz1] = rB1;
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rA1 = *reinterpret_cast<const v4u*>(kA + oA1);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        sA[nxt][lrow0][swz0] = rA0; sA[nxt][lrow0 + 64][swz1] = rA1;
        sB[nxt][lrow0][swz0] = rB0; sB[nxt][lrow0 + 64][swz1] = rB1;
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// --- BF16 V2-C: 128x128x128 sgl 8w (64KB LDS, 32-bit offsets, interleaved ds_load -> beats LT on 4K/8K/16K!) ---
template <int GROUP_M>
__global__ __launch_bounds__(256, 2)
void bf16_gemm_128x128x128_8w_opt(const uint16_t* __restrict__ A,
                                  const uint16_t* __restrict__ B,
                                  uint16_t* __restrict__ C,
                                  int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 128;
    __shared__ v4u sA[BM][16];
    __shared__ v4u sB[BN][16];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 4, lchk = tid & 15;
    size_t rbytes = (size_t)K * 2;
    const uint8_t* baseA = reinterpret_cast<const uint8_t*>(A) + (size_t)bm * rbytes;
    const uint8_t* baseB = reinterpret_cast<const uint8_t*>(B) + (size_t)bn * rbytes;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA[8], oB[8]; int swz[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int row = lrow0 + r * 16;
        oA[r] = (uint32_t)min(row, remM) * (uint32_t)rbytes + lchk * 16;
        oB[r] = (uint32_t)min(row, remN) * (uint32_t)rbytes + lchk * 16;
        swz[r] = lchk ^ (row & 7);
    }

    int ar[2], br[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) ar[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) br[j] = wn + j * 16 + idx;

    int num_k = K / BK;
    {
        v4u rA[8], rB[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) rA[r] = *reinterpret_cast<const v4u*>(baseA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) rB[r] = *reinterpret_cast<const v4u*>(baseB + oB[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) sA[lrow0 + r * 16][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 8; r++) sB[lrow0 + r * 16][swz[r]] = rB[r];
    }
    __syncthreads();

    auto compute_tile = [&]() {
        v8s a_cur[2], b_cur[4], a_nxt[2], b_nxt[4];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = *reinterpret_cast<const v8s*>(&sA[ar[i]][half ^ (ar[i] & 7)]);
        #pragma unroll
        for (int j = 0; j < 4; j++) b_cur[j] = *reinterpret_cast<const v8s*>(&sB[br[j]][half ^ (br[j] & 7)]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            int chk = (kk + 1) * 2 + half;
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[0], acc[0][0]);
            if (kk < 7) a_nxt[0] = *reinterpret_cast<const v8s*>(&sA[ar[0]][chk ^ (ar[0] & 7)]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[1], acc[0][1]);
            if (kk < 7) b_nxt[0] = *reinterpret_cast<const v8s*>(&sB[br[0]][chk ^ (br[0] & 7)]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[2], acc[0][2]);
            if (kk < 7) b_nxt[1] = *reinterpret_cast<const v8s*>(&sB[br[1]][chk ^ (br[1] & 7)]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[0], b_cur[3], acc[0][3]);
            if (kk < 7) a_nxt[1] = *reinterpret_cast<const v8s*>(&sA[ar[1]][chk ^ (ar[1] & 7)]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[0], acc[1][0]);
            if (kk < 7) b_nxt[2] = *reinterpret_cast<const v8s*>(&sB[br[2]][chk ^ (br[2] & 7)]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[1], acc[1][1]);
            if (kk < 7) b_nxt[3] = *reinterpret_cast<const v8s*>(&sB[br[3]][chk ^ (br[3] & 7)]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[2], acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_cur[1], b_cur[3], acc[1][3]);
            __builtin_amdgcn_sched_barrier(0);
            if (kk < 7) {
                a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
            }
        }
    };

    const uint8_t* kA = baseA;
    const uint8_t* kB = baseB;
    for (int kt = 0; kt < num_k - 1; kt++) {
        v4u rA[8], rB[8];
        kA += 256; kB += 256;
        #pragma unroll
        for (int r = 0; r < 8; r++) rA[r] = *reinterpret_cast<const v4u*>(kA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) rB[r] = *reinterpret_cast<const v4u*>(kB + oB[r]);
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; r++) sA[lrow0 + r * 16][swz[r]] = rA[r];
        #pragma unroll
        for (int r = 0; r < 8; r++) sB[lrow0 + r * 16][swz[r]] = rB[r];
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// --- FP8 V2-A: 128x256x64 dbl 16w (48KB LDS, 158 VGPRs, 8w/SIMD, DPP-repack -> 135-142 TFLOPS!) ---
template <int GROUP_M>
__global__ __launch_bounds__(512, 2)
void fp8_gemm_128x256x64_16w_dbl(const uint8_t* __restrict__ A,
                                 const uint8_t* __restrict__ B,
                                 uint16_t* __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BM = 128, BN = 256, BK = 64;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 2) * 32, wn = (wid & 3) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, is_odd = lchk & 1;
    const uint8_t* baseA = A + (size_t)bm * K;
    const uint8_t* baseB = B + (size_t)bn * K;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA0 = (uint32_t)min(lrow0, remM) * (uint32_t)K + lchk * 16;
    uint32_t oB0 = (uint32_t)min(lrow0, remN) * (uint32_t)K + lchk * 16;
    uint32_t oB1 = (uint32_t)min(lrow0 + 128, remN) * (uint32_t)K + lchk * 16;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 128) >> 1) & 3);

    int ar[2], br[4], aswz[2][2], bswz[4][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        ar[i] = wm + i * 16 + idx;
        int sh = (ar[i] >> 1) & 3;
        aswz[i][0] = half ^ sh; aswz[i][1] = (2 + half) ^ sh;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        br[j] = wn + j * 16 + idx;
        int sh = (br[j] >> 1) & 3;
        bswz[j][0] = half ^ sh; bswz[j][1] = (2 + half) ^ sh;
    }

    int num_k = K / BK;
    {
        v4u rA0 = *reinterpret_cast<const v4u*>(baseA + oA0);
        v4u rB0 = *reinterpret_cast<const v4u*>(baseB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(baseB + oB1);
        sA[0][lrow0][swz0]       = fp8_repack_x1(rA0, is_odd);
        sB[0][lrow0][swz0]       = fp8_repack_x1(rB0, is_odd);
        sB[0][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v4u a0[2], b0[4], a1[2], b1[4];
        a0[0] = sA[buf][ar[0]][aswz[0][0]];
        b0[0] = sB[buf][br[0]][bswz[0][0]];
        b0[1] = sB[buf][br[1]][bswz[1][0]];
        a0[1] = sA[buf][ar[1]][aswz[1][0]];
        b0[2] = sB[buf][br[2]][bswz[2][0]];
        b0[3] = sB[buf][br[3]][bswz[3][0]];
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[0]), acc[0][0]);
        a1[0] = sA[buf][ar[0]][aswz[0][1]];
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[1]), acc[0][1]);
        b1[0] = sB[buf][br[0]][bswz[0][1]];
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[2]), acc[0][2]);
        b1[1] = sB[buf][br[1]][bswz[1][1]];
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[0]), lo_v2i(b0[3]), acc[0][3]);
        a1[1] = sA[buf][ar[1]][aswz[1][1]];
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[0]), acc[1][0]);
        b1[2] = sB[buf][br[2]][bswz[2][1]];
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[1]), acc[1][1]);
        b1[3] = sB[buf][br[3]][bswz[3][1]];
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[2]), acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0[1]), lo_v2i(b0[3]), acc[1][3]);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a0[i]), hi_v2i(b0[j]), acc[i][j]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a1[i]), lo_v2i(b1[j]), acc[i][j]);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a1[i]), hi_v2i(b1[j]), acc[i][j]);
    };

    const uint8_t* kA = baseA;
    const uint8_t* kB = baseB;
    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        sA[1][lrow0][swz0]       = fp8_repack_x1(rA0, is_odd);
        sB[1][lrow0][swz0]       = fp8_repack_x1(rB0, is_odd);
        sB[1][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();

        kA += 64; kB += 64;
        rA0 = *reinterpret_cast<const v4u*>(kA + oA0);
        rB0 = *reinterpret_cast<const v4u*>(kB + oB0);
        rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        sA[0][lrow0][swz0]       = fp8_repack_x1(rA0, is_odd);
        sB[0][lrow0][swz0]       = fp8_repack_x1(rB0, is_odd);
        sB[0][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        kA += 64; kB += 64;
        v4u rA0 = *reinterpret_cast<const v4u*>(kA + oA0);
        v4u rB0 = *reinterpret_cast<const v4u*>(kB + oB0);
        v4u rB1 = *reinterpret_cast<const v4u*>(kB + oB1);
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        sA[nxt][lrow0][swz0]       = fp8_repack_x1(rA0, is_odd);
        sB[nxt][lrow0][swz0]       = fp8_repack_x1(rB0, is_odd);
        sB[nxt][lrow0 + 128][swz1] = fp8_repack_x1(rB1, is_odd);
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// --- FP8 V2-B: 128x256x128 sgl 16w (48KB LDS, 172 VGPRs, 8w/SIMD, DPP-repack -> 140 TFLOPS on 4K!) ---
template <int GROUP_M>
__global__ __launch_bounds__(512, 2)
void fp8_gemm_128x256x128_16w_sgl(const uint8_t* __restrict__ A,
                                  const uint8_t* __restrict__ B,
                                  uint16_t* __restrict__ C,
                                  int M, int N, int K) {
    constexpr int BM = 128, BN = 256, BK = 128;
    __shared__ v4u sA[BM][8];
    __shared__ v4u sB[BN][8];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 2) * 32, wn = (wid & 3) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 3, lchk = tid & 7, is_odd = lchk & 1;
    const uint8_t* baseA = A + (size_t)bm * K;
    const uint8_t* baseB = B + (size_t)bn * K;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA[2], oB[4]; int swz[4];
    #pragma unroll
    for (int r = 0; r < 2; r++) oA[r] = (uint32_t)min(lrow0 + r * 64, remM) * (uint32_t)K + lchk * 16;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int row = lrow0 + r * 64;
        oB[r] = (uint32_t)min(row, remN) * (uint32_t)K + lchk * 16;
        swz[r] = lchk ^ (row & 7);
    }

    int ar[2], br[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) ar[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) br[j] = wn + j * 16 + idx;

    int num_k = K / BK;
    {
        v4u rA[2], rB[4];
        #pragma unroll
        for (int r = 0; r < 2; r++) rA[r] = *reinterpret_cast<const v4u*>(baseA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 4; r++) rB[r] = *reinterpret_cast<const v4u*>(baseB + oB[r]);
        #pragma unroll
        for (int r = 0; r < 2; r++) sA[lrow0 + r * 64][swz[r]] = fp8_repack_x1(rA[r], is_odd);
        #pragma unroll
        for (int r = 0; r < 4; r++) sB[lrow0 + r * 64][swz[r]] = fp8_repack_x1(rB[r], is_odd);
    }
    __syncthreads();

    auto compute_tile = [&]() {
        v4u a_cur[2], b_cur[4], a_nxt[2], b_nxt[4];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = sA[ar[i]][half ^ (ar[i] & 7)];
        #pragma unroll
        for (int j = 0; j < 4; j++) b_cur[j] = sB[br[j]][half ^ (br[j] & 7)];
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int chk = (p + 1) * 2 + half;
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[0]), acc[0][0]);
            if (p < 3) a_nxt[0] = sA[ar[0]][chk ^ (ar[0] & 7)];
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[1]), acc[0][1]);
            if (p < 3) b_nxt[0] = sB[br[0]][chk ^ (br[0] & 7)];
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[2]), acc[0][2]);
            if (p < 3) b_nxt[1] = sB[br[1]][chk ^ (br[1] & 7)];
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[3]), acc[0][3]);
            if (p < 3) a_nxt[1] = sA[ar[1]][chk ^ (ar[1] & 7)];
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[0]), acc[1][0]);
            if (p < 3) b_nxt[2] = sB[br[2]][chk ^ (br[2] & 7)];
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[1]), acc[1][1]);
            if (p < 3) b_nxt[3] = sB[br[3]][chk ^ (br[3] & 7)];
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[2]), acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[3]), acc[1][3]);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a_cur[i]), hi_v2i(b_cur[j]), acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (p < 3) {
                a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
            }
        }
    };

    const uint8_t* kA = baseA;
    const uint8_t* kB = baseB;
    for (int kt = 0; kt < num_k - 1; kt++) {
        v4u rA[2], rB[4];
        kA += 128; kB += 128;
        #pragma unroll
        for (int r = 0; r < 2; r++) rA[r] = *reinterpret_cast<const v4u*>(kA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 4; r++) rB[r] = *reinterpret_cast<const v4u*>(kB + oB[r]);
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 2; r++) sA[lrow0 + r * 64][swz[r]] = fp8_repack_x1(rA[r], is_odd);
        #pragma unroll
        for (int r = 0; r < 4; r++) sB[lrow0 + r * 64][swz[r]] = fp8_repack_x1(rB[r], is_odd);
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// --- FP8 V2-C: 128x128x256 sgl 8w (64KB LDS, 256B rows -> 100T on LTX K=16384, 124T on 8K!) ---
template <int GROUP_M>
__global__ __launch_bounds__(256, 2)
void fp8_gemm_128x128x256_8w_sgl(const uint8_t* __restrict__ A,
                                 const uint8_t* __restrict__ B,
                                 uint16_t* __restrict__ C,
                                 int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 256;
    __shared__ v4u sA[BM][16];
    __shared__ v4u sB[BN][16];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 4, lchk = tid & 15, is_odd = lchk & 1;
    const uint8_t* baseA = A + (size_t)bm * K;
    const uint8_t* baseB = B + (size_t)bn * K;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    uint32_t oA[8], oB[8]; int swz[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int row = lrow0 + r * 16;
        oA[r] = (uint32_t)min(row, remM) * (uint32_t)K + lchk * 16;
        oB[r] = (uint32_t)min(row, remN) * (uint32_t)K + lchk * 16;
        swz[r] = lchk ^ (row & 7);
    }

    int ar[2], br[4];
    #pragma unroll
    for (int i = 0; i < 2; i++) ar[i] = wm + i * 16 + idx;
    #pragma unroll
    for (int j = 0; j < 4; j++) br[j] = wn + j * 16 + idx;

    int num_k = K / BK;
    {
        v4u rA[8], rB[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) rA[r] = *reinterpret_cast<const v4u*>(baseA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) rB[r] = *reinterpret_cast<const v4u*>(baseB + oB[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) sA[lrow0 + r * 16][swz[r]] = fp8_repack_x1(rA[r], is_odd);
        #pragma unroll
        for (int r = 0; r < 8; r++) sB[lrow0 + r * 16][swz[r]] = fp8_repack_x1(rB[r], is_odd);
    }
    __syncthreads();

    auto compute_tile = [&]() {
        v4u a_cur[2], b_cur[4], a_nxt[2], b_nxt[4];
        #pragma unroll
        for (int i = 0; i < 2; i++) a_cur[i] = sA[ar[i]][half ^ (ar[i] & 7)];
        #pragma unroll
        for (int j = 0; j < 4; j++) b_cur[j] = sB[br[j]][half ^ (br[j] & 7)];
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int chk = (p + 1) * 2 + half;
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[0]), acc[0][0]);
            if (p < 7) a_nxt[0] = sA[ar[0]][chk ^ (ar[0] & 7)];
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[1]), acc[0][1]);
            if (p < 7) b_nxt[0] = sB[br[0]][chk ^ (br[0] & 7)];
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[2]), acc[0][2]);
            if (p < 7) b_nxt[1] = sB[br[1]][chk ^ (br[1] & 7)];
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[0]), lo_v2i(b_cur[3]), acc[0][3]);
            if (p < 7) a_nxt[1] = sA[ar[1]][chk ^ (ar[1] & 7)];
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[0]), acc[1][0]);
            if (p < 7) b_nxt[2] = sB[br[2]][chk ^ (br[2] & 7)];
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[1]), acc[1][1]);
            if (p < 7) b_nxt[3] = sB[br[3]][chk ^ (br[3] & 7)];
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[2]), acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a_cur[1]), lo_v2i(b_cur[3]), acc[1][3]);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a_cur[i]), hi_v2i(b_cur[j]), acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
            if (p < 7) {
                a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1];
                #pragma unroll
                for (int j = 0; j < 4; j++) b_cur[j] = b_nxt[j];
            }
        }
    };

    const uint8_t* kA = baseA;
    const uint8_t* kB = baseB;
    for (int kt = 0; kt < num_k - 1; kt++) {
        v4u rA[8], rB[8];
        kA += 256; kB += 256;
        #pragma unroll
        for (int r = 0; r < 8; r++) rA[r] = *reinterpret_cast<const v4u*>(kA + oA[r]);
        #pragma unroll
        for (int r = 0; r < 8; r++) rB[r] = *reinterpret_cast<const v4u*>(kB + oB[r]);
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; r++) sA[lrow0 + r * 16][swz[r]] = fp8_repack_x1(rA[r], is_odd);
        #pragma unroll
        for (int r = 0; r < 8; r++) sB[lrow0 + r * 16][swz[r]] = fp8_repack_x1(rB[r], is_odd);
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// --- DeepGEMM V2-A: 128x128x64 dbl 8w (32KB LDS, 212 VGPRs, 0 spill, 6w/SIMD -> 110-118 TFLOPS!) ---
// Supports both aligned (CLAMP_MN=false) and odd M/N (CLAMP_MN=true, e.g. M=4544, 333) at 0 spill!
template <int GROUP_M, bool CLAMP_MN = false>
__global__ __launch_bounds__(256, 3)
void deepgemm_128x128x64_8w_dbl_opt(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                                    const float* __restrict__ scaleA, const float* __restrict__ scaleB,
                                    uint16_t* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, is_odd = lchk & 1;
    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);

    const v4u* gA0 = reinterpret_cast<const v4u*>(A + (size_t)(CLAMP_MN ? min(bm + lrow0, M - 1) : (bm + lrow0)) * K) + lchk;
    const v4u* gA1 = reinterpret_cast<const v4u*>(A + (size_t)(CLAMP_MN ? min(bm + lrow0 + 64, M - 1) : (bm + lrow0 + 64)) * K) + lchk;
    const v4u* gB0 = reinterpret_cast<const v4u*>(B + (size_t)(CLAMP_MN ? min(bn + lrow0, N - 1) : (bn + lrow0)) * K) + lchk;
    const v4u* gB1 = reinterpret_cast<const v4u*>(B + (size_t)(CLAMP_MN ? min(bn + lrow0 + 64, N - 1) : (bn + lrow0 + 64)) * K) + lchk;

    int num_kb = K >> 7;
    const float* gSB = scaleB + (size_t)tn * num_kb;
    const float* gSA0 = scaleA + (size_t)(bm + wm + half * 8);

    {
        v4u rA0 = gA0[0], rA1 = gA1[0], rB0 = gB0[0], rB1 = gB1[0];
        sA[0][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
        sA[0][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
        sB[0][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
        sB[0][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
    }
    __syncthreads();

    auto compute_buf = [&](int buf, v8f tile_acc[2][4]) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int chk = p * 2 + half;
            v4u b[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) { int r = wn + j * 16 + idx; b[j] = sB[buf][r][chk ^ ((r >> 1) & 3)]; }
            {
                int r = wm + idx;
                v4u a0 = sA[buf][r][chk ^ ((r >> 1) & 3)];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a0), lo_v2i(b[j]), tile_acc[0][j]);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a0), hi_v2i(b[j]), tile_acc[0][j]);
            }
            {
                int r = wm + 16 + idx;
                v4u a1 = sA[buf][r][chk ^ ((r >> 1) & 3)];
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a1), lo_v2i(b[j]), tile_acc[1][j]);
                #pragma unroll
                for (int j = 0; j < 4; j++) tile_acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a1), hi_v2i(b[j]), tile_acc[1][j]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    auto run_kb = [&](int kb, bool prefetch_next) {
        v8f tile_acc[2][4];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) tile_acc[i][j] = {0,0,0,0,0,0,0,0};

        {
            int off1 = kb * 8 + 4;
            v4u rA0 = gA0[off1], rA1 = gA1[off1], rB0 = gB0[off1], rB1 = gB1[off1];
            __builtin_amdgcn_sched_barrier(0);
            compute_buf(0, tile_acc);
            __builtin_amdgcn_sched_barrier(0);
            sA[1][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
            sA[1][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
            sB[1][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
            sB[1][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
            __syncthreads();
        }
        {
            v4u rA0, rA1, rB0, rB1;
            if (prefetch_next) {
                int off2 = (kb + 1) * 8;
                rA0 = gA0[off2]; rA1 = gA1[off2]; rB0 = gB0[off2]; rB1 = gB1[off2];
            }
            __builtin_amdgcn_sched_barrier(0);
            compute_buf(1, tile_acc);
            __builtin_amdgcn_sched_barrier(0);
            float sb = gSB[kb];
            if constexpr (!CLAMP_MN) {
                const float* sa = gSA0 + (size_t)kb * M;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    float s0 = sa[r] * sb;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) acc[0][j][r] = fmaf(tile_acc[0][j][r], s0, acc[0][j][r]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    float s1 = sa[16 + r] * sb;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) acc[1][j][r] = fmaf(tile_acc[1][j][r], s1, acc[1][j][r]);
                }
            } else {
                const float* sa_row0 = scaleA + (size_t)kb * M;
                int base_r = bm + wm + half * 8;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    float s0 = sa_row0[min(base_r + r, M - 1)] * sb;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) acc[0][j][r] = fmaf(tile_acc[0][j][r], s0, acc[0][j][r]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    float s1 = sa_row0[min(base_r + 16 + r, M - 1)] * sb;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) acc[1][j][r] = fmaf(tile_acc[1][j][r], s1, acc[1][j][r]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            if (prefetch_next) {
                sA[0][lrow0][swz0]      = fp8_repack_x1(rA0, is_odd);
                sA[0][lrow0 + 64][swz1] = fp8_repack_x1(rA1, is_odd);
                sB[0][lrow0][swz0]      = fp8_repack_x1(rB0, is_odd);
                sB[0][lrow0 + 64][swz1] = fp8_repack_x1(rB1, is_odd);
                __syncthreads();
            }
        }
    };

    for (int kb = 0; kb < num_kb - 1; kb++) run_kb(kb, true);
    run_kb(num_kb - 1, false);

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (!CLAMP_MN || col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (!CLAMP_MN || row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
                }
            }
        }
}

// --- DeepGEMM V2-B: 128x128x128 dbl 8w (64KB LDS, 0 spill, DPP-repack -> 103T on 8K, 68T on LTX 16K!) ---
template <int GROUP_M>
__global__ __launch_bounds__(256, 2)
void deepgemm_128x128x128_8w_dbl_opt(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                                     const float* __restrict__ scaleA, const float* __restrict__ scaleB,
                                     uint16_t* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 128;
    __shared__ v4u sA[2][BM][8];
    __shared__ v4u sB[2][BN][8];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = M / BM, gn = N / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 3, lchk = tid & 7, is_odd = lchk & 1;
    int swz[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) swz[r] = lchk ^ ((lrow0 + r * 32) & 7);

    const v4u* gA = reinterpret_cast<const v4u*>(A + (size_t)(bm + lrow0) * K) + lchk;
    const v4u* gB = reinterpret_cast<const v4u*>(B + (size_t)(bn + lrow0) * K) + lchk;
    size_t row32_v4 = (size_t)32 * (K >> 4);

    int num_kb = K >> 7;
    const float* gSB = scaleB + (size_t)tn * num_kb;
    const float* gSA0 = scaleA + (size_t)(bm + wm + half * 8);

    {
        v4u rA[4], rB[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) { rA[r] = gA[r * row32_v4]; rB[r] = gB[r * row32_v4]; }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            sA[0][lrow0 + r * 32][swz[r]] = fp8_repack_x1(rA[r], is_odd);
            sB[0][lrow0 + r * 32][swz[r]] = fp8_repack_x1(rB[r], is_odd);
        }
    }
    __syncthreads();

    auto step = [&](int cur_s, int nxt_s, int kb, bool do_prefetch) {
        v4u rA[4], rB[4];
        if (do_prefetch) {
            int off = (kb + 1) * 8;
            #pragma unroll
            for (int r = 0; r < 4; r++) { rA[r] = gA[r * row32_v4 + off]; rB[r] = gB[r * row32_v4 + off]; }
        }
        __builtin_amdgcn_sched_barrier(0);
        v8f tile_acc[2][4];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) tile_acc[i][j] = {0,0,0,0,0,0,0,0};

        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int chk = p * 2 + half;
            v4u a[2], b[4];
            #pragma unroll
            for (int i = 0; i < 2; i++) { int r = wm + i * 16 + idx; a[i] = sA[cur_s][r][chk ^ (r & 7)]; }
            #pragma unroll
            for (int j = 0; j < 4; j++) { int r = wn + j * 16 + idx; b[j] = sB[cur_s][r][chk ^ (r & 7)]; }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    tile_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(lo_v2i(a[i]), lo_v2i(b[j]), tile_acc[i][j]);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    tile_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(hi_v2i(a[i]), hi_v2i(b[j]), tile_acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }

        float sb = gSB[kb];
        const float* sa = gSA0 + (size_t)kb * M;
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float s = sa[i * 16 + r] * sb;
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j][r] = fmaf(tile_acc[i][j][r], s, acc[i][j][r]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        if (do_prefetch) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                sA[nxt_s][lrow0 + r * 32][swz[r]] = fp8_repack_x1(rA[r], is_odd);
                sB[nxt_s][lrow0 + r * 32][swz[r]] = fp8_repack_x1(rB[r], is_odd);
            }
            __syncthreads();
        }
    };

    for (int kb = 0; kb < num_kb - 2; kb += 2) {
        step(0, 1, kb, true);
        step(1, 0, kb + 1, true);
    }
    if ((num_kb & 1) == 0) {
        step(0, 1, num_kb - 2, true);
        step(1, 0, num_kb - 1, false);
    } else {
        step(0, 1, num_kb - 1, false);
    }

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int row = bm + wm + i * 16 + half * 8 + r;
                C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r]);
            }
        }
}

// --- NVFP4 V2-A: 128x256x32 dbl 16w (Global->LDS FP16 unpack, 48KB LDS, 8w/SIMD -> 67-70.4 TFLOPS!) ---
template <int GROUP_M>
__global__ __launch_bounds__(512, 2)
void nvfp4_gemm_128x256x32_16w_dbl_lds(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                                       const uint8_t* __restrict__ sA_sc, const uint8_t* __restrict__ sB_sc,
                                       uint16_t* __restrict__ C, int M, int N, int K, float gscale,
                                       const uint16_t* __restrict__ bias = nullptr,
                                       const float* __restrict__ scaleA_tok = nullptr) {
    constexpr int BM = 128, BN = 256, BK = 32;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 2) * 32, wn = (wid & 3) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, sc_sub = lchk >> 1;
    int rbytes = K >> 1, nmb = K >> 4;
    int rA = min(bm + lrow0, M - 1);
    int rB0 = min(bn + lrow0, N - 1);
    int rB1 = min(bn + lrow0 + 128, N - 1);

    const uint32_t* pA  = reinterpret_cast<const uint32_t*>(A + (size_t)rA * rbytes) + lchk;
    const uint32_t* pB0 = reinterpret_cast<const uint32_t*>(B + (size_t)rB0 * rbytes) + lchk;
    const uint32_t* pB1 = reinterpret_cast<const uint32_t*>(B + (size_t)rB1 * rbytes) + lchk;
    const uint8_t* pSA  = sA_sc + (size_t)rA * nmb + sc_sub;
    const uint8_t* pSB0 = sB_sc + (size_t)rB0 * nmb + sc_sub;
    const uint8_t* pSB1 = sB_sc + (size_t)rB1 * nmb + sc_sub;

    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 128) >> 1) & 3);

    int ar0 = wm + idx, ar1 = wm + 16 + idx;
    int br0 = wn + idx, br1 = wn + 16 + idx, br2 = wn + 32 + idx, br3 = wn + 48 + idx;

    int num_k = K / BK;
    {
        uint32_t vA = pA[0], vB0 = pB0[0], vB1 = pB1[0];
        uint8_t s0 = pSA[0], sb0 = pSB0[0], sb1 = pSB1[0];
        sA[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[0][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8h a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8h*>(&sA[buf][ar0][half ^ ((ar0 >> 1) & 3)]);
        b0[0] = *reinterpret_cast<const v8h*>(&sB[buf][br0][half ^ ((br0 >> 1) & 3)]);
        b0[1] = *reinterpret_cast<const v8h*>(&sB[buf][br1][half ^ ((br1 >> 1) & 3)]);
        a0[1] = *reinterpret_cast<const v8h*>(&sA[buf][ar1][half ^ ((ar1 >> 1) & 3)]);
        b0[2] = *reinterpret_cast<const v8h*>(&sB[buf][br2][half ^ ((br2 >> 1) & 3)]);
        b0[3] = *reinterpret_cast<const v8h*>(&sB[buf][br3][half ^ ((br3 >> 1) & 3)]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8h*>(&sA[buf][ar0][(2 + half) ^ ((ar0 >> 1) & 3)]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8h*>(&sB[buf][br0][(2 + half) ^ ((br0 >> 1) & 3)]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8h*>(&sB[buf][br1][(2 + half) ^ ((br1 >> 1) & 3)]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8h*>(&sA[buf][ar1][(2 + half) ^ ((ar1 >> 1) & 3)]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8h*>(&sB[buf][br2][(2 + half) ^ ((br2 >> 1) & 3)]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8h*>(&sB[buf][br3][(2 + half) ^ ((br3 >> 1) & 3)]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[2], acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[3], acc[1][3]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1[i], b1[j], acc[i][j]);
    };

    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA = pA[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t s0 = pSA[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        sA[1][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[1][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[1][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();

        int o2 = (kt + 2) * 4, s2 = (kt + 2) * 2;
        vA = pA[o2]; vB0 = pB0[o2]; vB1 = pB1[o2];
        s0 = pSA[s2]; sb0 = pSB0[s2]; sb1 = pSB1[s2];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        sA[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[0][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[0][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA = pA[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t s0 = pSA[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        sA[nxt][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vA,  e4m3_to_f16_hw(s0));
        sB[nxt][lrow0][swz0]       = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[nxt][lrow0 + 128][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int row = bm + wm + i * 16 + half * 8 + r;
            if (row < M) {
                float rs = gscale * (scaleA_tok ? scaleA_tok[row] : 1.0f);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int col = bn + wn + j * 16 + idx;
                    if (col < N) {
                        float val = acc[i][j][r] * rs;
                        if (bias) val += bf16_to_float(bias[col]);
                        C[(size_t)row * N + col] = float_to_bf16_rn(val);
                    }
                }
            }
        }
}

// --- NVFP4 V3: 128x256x64 sgl + register prefetch, 16w (48KB LDS, uint64 micro-blocks, 155 VGPR, 8w/SIMD, 0 spill!) ---
template <int GROUP_M>
__global__ __launch_bounds__(512, 2)
void nvfp4_gemm_128x256x64_16w_pref(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                                    const uint8_t* __restrict__ sA_sc, const uint8_t* __restrict__ sB_sc,
                                    uint16_t* __restrict__ C, int M, int N, int K, float gscale,
                                    const uint16_t* __restrict__ bias = nullptr,
                                    const float* __restrict__ scaleA_tok = nullptr) {
    constexpr int BM = 128, BN = 256, BK = 64;
    __shared__ v4u sA[BM][8];
    __shared__ v4u sB[BN][8];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 2) * 32, wn = (wid & 3) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lmb = tid & 3;
    int rbytes = K >> 1, nmb = K >> 4;
    int rA  = min(bm + lrow0, M - 1);
    int rB0 = min(bn + lrow0, N - 1);
    int rB1 = min(bn + lrow0 + 128, N - 1);

    const uint64_t* pA  = reinterpret_cast<const uint64_t*>(A + (size_t)rA  * rbytes) + lmb;
    const uint64_t* pB0 = reinterpret_cast<const uint64_t*>(B + (size_t)rB0 * rbytes) + lmb;
    const uint64_t* pB1 = reinterpret_cast<const uint64_t*>(B + (size_t)rB1 * rbytes) + lmb;
    const uint8_t* pSA  = sA_sc + (size_t)rA  * nmb + lmb;
    const uint8_t* pSB0 = sB_sc + (size_t)rB0 * nmb + lmb;
    const uint8_t* pSB1 = sB_sc + (size_t)rB1 * nmb + lmb;

    int c0 = lmb * 2, c1 = lmb * 2 + 1;
    int swzA0  = c0 ^ (lrow0 & 7),         swzA1  = c1 ^ (lrow0 & 7);
    int swzB10 = c0 ^ ((lrow0 + 128) & 7), swzB11 = c1 ^ ((lrow0 + 128) & 7);

    int ar0 = wm + idx, ar1 = wm + 16 + idx;
    int br0 = wn + idx, br1 = wn + 16 + idx, br2 = wn + 32 + idx, br3 = wn + 48 + idx;

    auto unpack_and_store = [&](uint64_t vA, uint64_t vB0, uint64_t vB1,
                                uint8_t sa, uint8_t sb0, uint8_t sb1) {
        _Float16 fsa  = e4m3_to_f16_hw(sa);
        _Float16 fsb0 = e4m3_to_f16_hw(sb0);
        _Float16 fsb1 = e4m3_to_f16_hw(sb1);
        sA[lrow0][swzA0]        = unpack_nvfp4_to_f16v4u((uint32_t)vA,          fsa);
        sA[lrow0][swzA1]        = unpack_nvfp4_to_f16v4u((uint32_t)(vA >> 32),  fsa);
        sB[lrow0][swzA0]        = unpack_nvfp4_to_f16v4u((uint32_t)vB0,         fsb0);
        sB[lrow0][swzA1]        = unpack_nvfp4_to_f16v4u((uint32_t)(vB0 >> 32), fsb0);
        sB[lrow0 + 128][swzB10] = unpack_nvfp4_to_f16v4u((uint32_t)vB1,         fsb1);
        sB[lrow0 + 128][swzB11] = unpack_nvfp4_to_f16v4u((uint32_t)(vB1 >> 32), fsb1);
    };

    int num_k = K / BK;
    {
        uint64_t vA = pA[0], vB0 = pB0[0], vB1 = pB1[0];
        uint8_t sa = pSA[0], sb0 = pSB0[0], sb1 = pSB1[0];
        unpack_and_store(vA, vB0, vB1, sa, sb0, sb1);
    }
    __syncthreads();

    auto compute_k64 = [&]() {
        #pragma unroll
        for (int ks = 0; ks < 4; ks += 2) {
            v8h a0[2], b0[4], a1[2], b1[4];
            int k0 = ks * 2 + half, k1 = (ks + 1) * 2 + half;
            a0[0] = *reinterpret_cast<const v8h*>(&sA[ar0][k0 ^ (ar0 & 7)]);
            b0[0] = *reinterpret_cast<const v8h*>(&sB[br0][k0 ^ (br0 & 7)]);
            b0[1] = *reinterpret_cast<const v8h*>(&sB[br1][k0 ^ (br1 & 7)]);
            a0[1] = *reinterpret_cast<const v8h*>(&sA[ar1][k0 ^ (ar1 & 7)]);
            b0[2] = *reinterpret_cast<const v8h*>(&sB[br2][k0 ^ (br2 & 7)]);
            b0[3] = *reinterpret_cast<const v8h*>(&sB[br3][k0 ^ (br3 & 7)]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[0], acc[0][0]);
            a1[0] = *reinterpret_cast<const v8h*>(&sA[ar0][k1 ^ (ar0 & 7)]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[1], acc[0][1]);
            b1[0] = *reinterpret_cast<const v8h*>(&sB[br0][k1 ^ (br0 & 7)]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[2], acc[0][2]);
            b1[1] = *reinterpret_cast<const v8h*>(&sB[br1][k1 ^ (br1 & 7)]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[3], acc[0][3]);
            a1[1] = *reinterpret_cast<const v8h*>(&sA[ar1][k1 ^ (ar1 & 7)]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[0], acc[1][0]);
            b1[2] = *reinterpret_cast<const v8h*>(&sB[br2][k1 ^ (br2 & 7)]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[1], acc[1][1]);
            b1[3] = *reinterpret_cast<const v8h*>(&sB[br3][k1 ^ (br3 & 7)]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[2], acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[3], acc[1][3]);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1[i], b1[j], acc[i][j]);
        }
    };

    for (int kt = 0; kt < num_k - 1; kt++) {
        int off = (kt + 1) * 4;
        uint64_t vA = pA[off], vB0 = pB0[off], vB1 = pB1[off];
        uint8_t sa = pSA[off], sb0 = pSB0[off], sb1 = pSB1[off];
        __builtin_amdgcn_sched_barrier(0);
        compute_k64();
        __syncthreads();
        unpack_and_store(vA, vB0, vB1, sa, sb0, sb1);
        __syncthreads();
    }
    compute_k64();

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int row = bm + wm + i * 16 + half * 8 + r;
            if (row < M) {
                float rs = gscale * (scaleA_tok ? scaleA_tok[row] : 1.0f);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int col = bn + wn + j * 16 + idx;
                    if (col < N) {
                        float val = acc[i][j][r] * rs;
                        if (bias) val += bf16_to_float(bias[col]);
                        C[(size_t)row * N + col] = float_to_bf16_rn(val);
                    }
                }
            }
        }
}

// --- NVFP4 V2-B: 256x256x64 sgl 16w (Global->LDS FP16 unpack, 64KB LDS, 0 spill -> 68-70.4 TFLOPS!) ---
template <int GROUP_M>
__global__ __launch_bounds__(512, 1)
void nvfp4_gemm_256x256x64_16w_sgl_lds(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                                       const uint8_t* __restrict__ sA_sc, const uint8_t* __restrict__ sB_sc,
                                       uint16_t* __restrict__ C, int M, int N, int K, float gscale) {
    constexpr int BM = 256, BN = 256, BK = 64;
    __shared__ v4u sA[BM][8];
    __shared__ v4u sB[BN][8];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 2) * 64, wn = (wid & 3) * 64;
    v8f acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 3, lchk = tid & 7, sc_sub = lchk >> 1;
    int rbytes = K >> 1, nmb = K >> 4;
    int remM = M - 1 - bm, remN = N - 1 - bn;

    const uint8_t* baseA  = A     + (size_t)bm * rbytes;
    const uint8_t* baseB  = B     + (size_t)bn * rbytes;
    const uint8_t* baseSA = sA_sc + (size_t)bm * nmb;
    const uint8_t* baseSB = sB_sc + (size_t)bn * nmb;

    uint32_t oA[4], oB[4], oSA[4], oSB[4]; int swz[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        int row = lrow0 + r * 64;
        oA[r]  = (uint32_t)min(row, remM) * (uint32_t)rbytes + lchk * 4;
        oB[r]  = (uint32_t)min(row, remN) * (uint32_t)rbytes + lchk * 4;
        oSA[r] = (uint32_t)min(row, remM) * (uint32_t)nmb + sc_sub;
        oSB[r] = (uint32_t)min(row, remN) * (uint32_t)nmb + sc_sub;
        swz[r] = lchk ^ (row & 7);
    }

    int num_k = K / BK;
    {
        uint32_t vA[4], vB[4]; uint8_t sa[4], sb[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            vA[r] = *reinterpret_cast<const uint32_t*>(baseA + oA[r]);
            vB[r] = *reinterpret_cast<const uint32_t*>(baseB + oB[r]);
            sa[r] = baseSA[oSA[r]]; sb[r] = baseSB[oSB[r]];
        }
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            sA[lrow0 + r * 64][swz[r]] = unpack_nvfp4_to_f16v4u(vA[r], e4m3_to_f16_hw(sa[r]));
            sB[lrow0 + r * 64][swz[r]] = unpack_nvfp4_to_f16v4u(vB[r], e4m3_to_f16_hw(sb[r]));
        }
    }
    __syncthreads();

    auto compute_tile = [&]() {
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            int chk = kk * 2 + half;
            v8h a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) { int r = wm + i * 16 + idx; a[i] = *reinterpret_cast<const v8h*>(&sA[r][chk ^ (r & 7)]); }
            #pragma unroll
            for (int j = 0; j < 4; j++) { int r = wn + j * 16 + idx; b[j] = *reinterpret_cast<const v8h*>(&sB[r][chk ^ (r & 7)]); }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    const uint8_t *kA = baseA, *kB = baseB, *kSA = baseSA, *kSB = baseSB;
    for (int kt = 0; kt < num_k - 1; kt++) {
        kA += 32; kB += 32; kSA += 4; kSB += 4;
        uint32_t vA[4], vB[4]; uint8_t sa[4], sb[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            vA[r] = *reinterpret_cast<const uint32_t*>(kA + oA[r]);
            vB[r] = *reinterpret_cast<const uint32_t*>(kB + oB[r]);
            sa[r] = kSA[oSA[r]]; sb[r] = kSB[oSB[r]];
        }
        __builtin_amdgcn_sched_barrier(0);
        compute_tile();
        __builtin_amdgcn_sched_barrier(0);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            sA[lrow0 + r * 64][swz[r]] = unpack_nvfp4_to_f16v4u(vA[r], e4m3_to_f16_hw(sa[r]));
            sB[lrow0 + r * 64][swz[r]] = unpack_nvfp4_to_f16v4u(vB[r], e4m3_to_f16_hw(sb[r]));
        }
        __syncthreads();
    }
    compute_tile();

    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = bn + wn + j * 16 + idx;
            if (col < N) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int row = bm + wm + i * 16 + half * 8 + r;
                    if (row < M) C[(size_t)row * N + col] = float_to_bf16_rn(acc[i][j][r] * gscale);
                }
            }
        }
}

// --- NVFP4 V2-C: 128x128x32 dbl 8w (Global->LDS FP16 unpack, 32KB LDS, 8w/SIMD -> fast small-grid MoE!) ---
template <int GROUP_M>
__global__ __launch_bounds__(256, 4)
void nvfp4_gemm_128x128x32_8w_dbl_lds(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                                      const uint8_t* __restrict__ sA_sc, const uint8_t* __restrict__ sB_sc,
                                      uint16_t* __restrict__ C, int M, int N, int K, float gscale,
                                      const uint16_t* __restrict__ bias = nullptr,
                                      const float* __restrict__ scaleA_tok = nullptr) {
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ v4u sA[2][BM][4];
    __shared__ v4u sB[2][BN][4];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, half = lane >> 4, idx = lane & 15;
    int gm = (M + BM - 1) / BM, gn = (N + BN - 1) / BN;
    int tm, tn; cta_swizzle_snake(gm, gn, GROUP_M, tm, tn);
    int bm = tm * BM, bn = tn * BN;

    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    v8f acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = {0,0,0,0,0,0,0,0};

    int lrow0 = tid >> 2, lchk = tid & 3, sc_sub = lchk >> 1;
    int rbytes = K >> 1, nmb = K >> 4;
    int rA0 = min(bm + lrow0, M - 1), rA1 = min(bm + lrow0 + 64, M - 1);
    int rB0 = min(bn + lrow0, N - 1), rB1 = min(bn + lrow0 + 64, N - 1);

    const uint32_t* pA0 = reinterpret_cast<const uint32_t*>(A + (size_t)rA0 * rbytes) + lchk;
    const uint32_t* pA1 = reinterpret_cast<const uint32_t*>(A + (size_t)rA1 * rbytes) + lchk;
    const uint32_t* pB0 = reinterpret_cast<const uint32_t*>(B + (size_t)rB0 * rbytes) + lchk;
    const uint32_t* pB1 = reinterpret_cast<const uint32_t*>(B + (size_t)rB1 * rbytes) + lchk;
    const uint8_t* pSA0 = sA_sc + (size_t)rA0 * nmb + sc_sub;
    const uint8_t* pSA1 = sA_sc + (size_t)rA1 * nmb + sc_sub;
    const uint8_t* pSB0 = sB_sc + (size_t)rB0 * nmb + sc_sub;
    const uint8_t* pSB1 = sB_sc + (size_t)rB1 * nmb + sc_sub;

    int swz0 = lchk ^ ((lrow0 >> 1) & 3);
    int swz1 = lchk ^ (((lrow0 + 64) >> 1) & 3);

    int ar0 = wm + idx, ar1 = wm + 16 + idx;
    int br0 = wn + idx, br1 = wn + 16 + idx, br2 = wn + 32 + idx, br3 = wn + 48 + idx;

    int num_k = K / BK;
    {
        uint32_t vA0 = pA0[0], vA1 = pA1[0], vB0 = pB0[0], vB1 = pB1[0];
        uint8_t sa0 = pSA0[0], sa1 = pSA1[0], sb0 = pSB0[0], sb1 = pSB1[0];
        sA[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        sA[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        sB[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
    }
    __syncthreads();

    auto compute_buf = [&](int buf) {
        v8h a0[2], b0[4], a1[2], b1[4];
        a0[0] = *reinterpret_cast<const v8h*>(&sA[buf][ar0][half ^ ((ar0 >> 1) & 3)]);
        b0[0] = *reinterpret_cast<const v8h*>(&sB[buf][br0][half ^ ((br0 >> 1) & 3)]);
        b0[1] = *reinterpret_cast<const v8h*>(&sB[buf][br1][half ^ ((br1 >> 1) & 3)]);
        a0[1] = *reinterpret_cast<const v8h*>(&sA[buf][ar1][half ^ ((ar1 >> 1) & 3)]);
        b0[2] = *reinterpret_cast<const v8h*>(&sB[buf][br2][half ^ ((br2 >> 1) & 3)]);
        b0[3] = *reinterpret_cast<const v8h*>(&sB[buf][br3][half ^ ((br3 >> 1) & 3)]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[0], acc[0][0]);
        a1[0] = *reinterpret_cast<const v8h*>(&sA[buf][ar0][(2 + half) ^ ((ar0 >> 1) & 3)]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[1], acc[0][1]);
        b1[0] = *reinterpret_cast<const v8h*>(&sB[buf][br0][(2 + half) ^ ((br0 >> 1) & 3)]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[2], acc[0][2]);
        b1[1] = *reinterpret_cast<const v8h*>(&sB[buf][br1][(2 + half) ^ ((br1 >> 1) & 3)]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[0], b0[3], acc[0][3]);
        a1[1] = *reinterpret_cast<const v8h*>(&sA[buf][ar1][(2 + half) ^ ((ar1 >> 1) & 3)]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[0], acc[1][0]);
        b1[2] = *reinterpret_cast<const v8h*>(&sB[buf][br2][(2 + half) ^ ((br2 >> 1) & 3)]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[1], acc[1][1]);
        b1[3] = *reinterpret_cast<const v8h*>(&sB[buf][br3][(2 + half) ^ ((br3 >> 1) & 3)]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[2], acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0[1], b0[3], acc[1][3]);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1[i], b1[j], acc[i][j]);
    };

    int kt = 0;
    for (; kt + 2 < num_k; kt += 2) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA0 = pA0[o1], vA1 = pA1[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t sa0 = pSA0[s1], sa1 = pSA1[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(0);
        __builtin_amdgcn_sched_barrier(0);
        sA[1][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        sA[1][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        sB[1][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[1][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();

        int o2 = (kt + 2) * 4, s2 = (kt + 2) * 2;
        vA0 = pA0[o2]; vA1 = pA1[o2]; vB0 = pB0[o2]; vB1 = pB1[o2];
        sa0 = pSA0[s2]; sa1 = pSA1[s2]; sb0 = pSB0[s2]; sb1 = pSB1[s2];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(1);
        __builtin_amdgcn_sched_barrier(0);
        sA[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        sA[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        sB[0][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[0][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();
    }
    int cur = 0;
    for (; kt < num_k - 1; kt++) {
        int o1 = (kt + 1) * 4, s1 = (kt + 1) * 2;
        uint32_t vA0 = pA0[o1], vA1 = pA1[o1], vB0 = pB0[o1], vB1 = pB1[o1];
        uint8_t sa0 = pSA0[s1], sa1 = pSA1[s1], sb0 = pSB0[s1], sb1 = pSB1[s1];
        __builtin_amdgcn_sched_barrier(0);
        compute_buf(cur);
        __builtin_amdgcn_sched_barrier(0);
        int nxt = cur ^ 1;
        sA[nxt][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vA0, e4m3_to_f16_hw(sa0));
        sA[nxt][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vA1, e4m3_to_f16_hw(sa1));
        sB[nxt][lrow0][swz0]      = unpack_nvfp4_to_f16v4u(vB0, e4m3_to_f16_hw(sb0));
        sB[nxt][lrow0 + 64][swz1] = unpack_nvfp4_to_f16v4u(vB1, e4m3_to_f16_hw(sb1));
        __syncthreads();
        cur = nxt;
    }
    compute_buf(cur);

    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int row = bm + wm + i * 16 + half * 8 + r;
            if (row < M) {
                float rs = gscale * (scaleA_tok ? scaleA_tok[row] : 1.0f);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    int col = bn + wn + j * 16 + idx;
                    if (col < N) {
                        float val = acc[i][j][r] * rs;
                        if (bias) val += bf16_to_float(bias[col]);
                        C[(size_t)row * N + col] = float_to_bf16_rn(val);
                    }
                }
            }
        }
}

// ============================================================================
// PUBLIC ADAPTIVE DISPATCHERS (V2.2: 100% Zero-Spill, Consistent All-Shape Dispatch)
// ============================================================================
inline void gemm_bf16(const uint16_t* A, const uint16_t* B, uint16_t* C,
                      int M, int N, int K, hipStream_t stream = 0) {
    if (M <= 32 || (M <= 64 && (K % 4096 == 0))) {
        dim3 grid((N + 127) / 128, (M + 31) / 32);
        if (K % 128 == 0) bf16_gemm_smallM_128x128_4w<32, false><<<grid, 128, 0, stream>>>(A, B, C, M, N, K);
        else              bf16_gemm_smallM_128x128_4w<32, true> <<<grid, 128, 0, stream>>>(A, B, C, M, N, K);
    } else if (M <= 64 && K % 32 == 0) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        bf16_gemm_64x128x32_4w_dbl<8><<<grid, 128, 0, stream>>>(A, B, C, M, N, K);
    } else if (K % 128 == 0 && ((K % 2048 == 0) || (K % 5120 == 0) || (M <= 512))) {
        // 4KB/10KB-multiple row strides (K=2048,4096,5120,8192,12288,16384) or DRAM-bound M<=512: 256B bursts!
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        bf16_gemm_128x128x128_8w_opt<4><<<grid, 256, 0, stream>>>(A, B, C, M, N, K);
    } else if (K % 32 == 0) {
        // Non-2048-mult K (3072, 2304, 2560, 3840, 2432, 1536, 1600): 32KB dbl 8w/SIMD -> 70-75 TFLOPS!
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        bf16_gemm_128x128x32_8w_dbl<8><<<grid, 256, 0, stream>>>(A, B, C, M, N, K);
    } else {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        bf16_gemm_128x128x128_8w<8, true><<<grid, 256, 0, stream>>>(A, B, C, M, N, K);
    }
}

inline void gemm_fp8(const uint8_t* A, const uint8_t* B, uint16_t* C,
                     int M, int N, int K, hipStream_t stream = 0) {
    bool k_tail128 = (K % 128 != 0);
    int ctas_128x256 = ((M + 127) / 128) * ((N + 255) / 256);
    if (M <= 32) {
        dim3 grid((N + 127) / 128, (M + 31) / 32);
        if (!k_tail128) fp8_gemm_smallM_128x128_4w<32, false><<<grid, 128, 0, stream>>>(A, B, C, M, N, K);
        else            fp8_gemm_smallM_128x128_4w<32, true> <<<grid, 128, 0, stream>>>(A, B, C, M, N, K);
    } else if (M <= 64) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        if (!k_tail128) fp8_gemm_smallM_128x128_4w<64, false><<<grid, 128, 0, stream>>>(A, B, C, M, N, K);
        else            fp8_gemm_smallM_128x128_4w<64, true> <<<grid, 128, 0, stream>>>(A, B, C, M, N, K);
    } else if (K >= 8192 && (K % 8192 == 0)) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        fp8_gemm_128x128x256_8w_sgl<4><<<grid, 256, 0, stream>>>(A, B, C, M, N, K);
    } else if (!k_tail128 && (K % 4096 == 0) && N >= 256 && ctas_128x256 >= 16) {
        dim3 grid((N + 255) / 256, (M + 127) / 128);
        fp8_gemm_128x256x128_16w_sgl<4><<<grid, 512, 0, stream>>>(A, B, C, M, N, K);
    } else if (K % 64 == 0 && N >= 256 && ctas_128x256 >= 16) {
        dim3 grid((N + 255) / 256, (M + 127) / 128);
        fp8_gemm_128x256x64_16w_dbl<8><<<grid, 512, 0, stream>>>(A, B, C, M, N, K);
    } else {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        if (!k_tail128) fp8_gemm_128x128x128_8w_dbl<8, false><<<grid, 256, 0, stream>>>(A, B, C, M, N, K);
        else            fp8_gemm_128x128x128_8w_dbl<8, true> <<<grid, 256, 0, stream>>>(A, B, C, M, N, K);
    }
}

inline void gemm_deepgemm_fp8(const uint8_t* A, const uint8_t* B,
                              const float* scaleA, const float* scaleB,
                              uint16_t* C, int M, int N, int K, hipStream_t stream = 0) {
    bool k_tail = (K % 128 != 0);
    if (M <= 64) {
        dim3 grid((N + 127) / 128, (M + 31) / 32);
        if (!k_tail) deepgemm_smallM_128x128_4w<32, false><<<grid, 128, 0, stream>>>(A, B, scaleA, scaleB, C, M, N, K);
        else         deepgemm_smallM_128x128_4w<32, true> <<<grid, 128, 0, stream>>>(A, B, scaleA, scaleB, C, M, N, K);
    } else if (M % 128 == 0 && N % 128 == 0 && !k_tail) {
        dim3 grid(N / 128, M / 128);
        if (K % 8192 == 0) {
            deepgemm_128x128x128_8w_dbl_opt<4><<<grid, 256, 0, stream>>>(A, B, scaleA, scaleB, C, M, N, K);
        } else {
            deepgemm_128x128x64_8w_dbl_opt<8, false><<<grid, 256, 0, stream>>>(A, B, scaleA, scaleB, C, M, N, K);
        }
    } else {
        // Strictly ZERO-SPILL tail path for odd M/N/K
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        deepgemm_128x128x128_8w_dbl<8, true><<<grid, 256, 0, stream>>>(A, B, scaleA, scaleB, C, M, N, K);
    }
}

inline void gemm_nvfp4(const uint8_t* A_fp4, const uint8_t* B_fp4,
                       const uint8_t* scaleA, const uint8_t* scaleB,
                       uint16_t* C, int M, int N, int K,
                       float global_scale, hipStream_t stream = 0,
                       const uint16_t* bias = nullptr,
                       const float* scaleA_tok = nullptr) {
    bool k_tail128 = (K % 128 != 0);
    int ctas_128x256 = ((M + 127) / 128) * ((N + 255) / 256);
    if (M <= 32) {
        dim3 grid((N + 127) / 128, (M + 31) / 32);
        if (!k_tail128) nvfp4_gemm_smallM_128x128_4w<32, false><<<grid, 128, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
        else            nvfp4_gemm_smallM_128x128_4w<32, true> <<<grid, 128, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
    } else if (M <= 64) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        if (!k_tail128) nvfp4_gemm_smallM_128x128_4w<64, false><<<grid, 128, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
        else            nvfp4_gemm_smallM_128x128_4w<64, true> <<<grid, 128, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
    } else if (K % 64 == 0 && N >= 256 && ctas_128x256 >= 16) {
        // V3 128x256x64 uint64 micro-block prefetch (155 VGPR, 8w/SIMD, 0 spill -> +15-48% over 256x256 sgl!)
        dim3 grid((N + 255) / 256, (M + 127) / 128);
        nvfp4_gemm_128x256x64_16w_pref<8><<<grid, 512, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
    } else if (K % 32 == 0 && N >= 256 && ctas_128x256 >= 16) {
        dim3 grid((N + 255) / 256, (M + 127) / 128);
        nvfp4_gemm_128x256x32_16w_dbl_lds<4><<<grid, 512, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
    } else if (K % 32 == 0) {
        // Fast Global->LDS FP16 128x128x32 (2x more CTAs for MoE M=128..256 & odd-K=1600!)
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        nvfp4_gemm_128x128x32_8w_dbl_lds<8><<<grid, 256, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
    } else {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        nvfp4_gemm_128x128x128_8w_dbl<8, true><<<grid, 256, 0, stream>>>(A_fp4, B_fp4, scaleA, scaleB, C, M, N, K, global_scale, bias, scaleA_tok);
    }
}

} // namespace rocm_gemm
