#pragma once
// ============================================================================
// rdna4/02_gemm_adaln_residual.hpp — [Level 2 Fusion] GEMM + Bias + AdaLN-Zero Gate + Residual
//
// Computes:  Y[m, n] = Residual[m, n] + gate * ( (A @ B^T)[m, n] + bias[n] )
//
// Gate modes (compile-time zero-overhead):
//   - GateMode::Unit            : gate = 1.0 (Qwen4-35B, Inkling-2-Mini OutProj/DownProj)
//   - GateMode::PerChannel      : gate[n]    (FLUX, Z-Image, Qwen-Image 2.1, LTX-2.5 AdaLN-Zero)
//   - GateMode::PerTokenChannel : gate[m, n] (MiniMax H3 packed-modality AdaLN-Zero, LTX-2.5)
//
// Formats: BF16, OCP FP8 E4M3 (DPP repack), NVFP4 (Global->LDS FP16)
// Eliminates the full-tensor Residual + Gate memory-bound kernel completely!
// ============================================================================
#include "01_gemm_bias_act.hpp"

namespace rdna4 {

enum class GateMode : int {
    Unit            = 0, // Y = Res + (GEMM + bias)
    PerChannel      = 1, // Y = Res + gate[n] * (GEMM + bias)
    PerTokenChannel = 2  // Y = Res + gate[m, n] * (GEMM + bias)
};

namespace detail {

template <GateMode GMODE>
struct AdaLNResidualEpilogue {
    const uint16_t* bias;     // optional [N]
    const uint16_t* gate;     // nullptr (Unit), [N] (PerChannel), or [M, N] (PerTokenChannel)
    const uint16_t* residual; // [M, N] (may alias C for in-place update!)
    uint16_t* C;

    __device__ __forceinline__ void operator()(v8f acc[2][4], int row_base, int col_base,
                                               int half, int idx, int M, int N) const {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int col = col_base + j * 16 + idx;
            if (col < N) {
                float b = bias ? bf16_to_float(bias[col]) : 0.0f;
                float g_col = 1.0f;
                if constexpr (GMODE == GateMode::PerChannel) {
                    g_col = bf16_to_float(gate[col]);
                }
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++) {
                        int row = row_base + i * 16 + half * 8 + r;
                        if (row < M) {
                            size_t off = (size_t)row * N + col;
                            float res = bf16_to_float(residual[off]);
                            float g = g_col;
                            if constexpr (GMODE == GateMode::PerTokenChannel) {
                                g = bf16_to_float(gate[off]);
                            }
                            float out = fmaf(acc[i][j][r] + b, g, res);
                            C[off] = float_to_bf16_rn(out);
                        }
                    }
                }
            }
        }
    }
};

} // namespace detail

// ============================================================================
// Public API — [Level 2] Fused GEMM + Bias + AdaLN-Zero Gate + Residual Add
// ============================================================================
template <GateMode GMODE>
inline void gemm_adaln_residual_bf16(const uint16_t* A, const uint16_t* B,
                                     const uint16_t* bias, const uint16_t* gate,
                                     const uint16_t* residual, uint16_t* C,
                                     int M, int N, int K, hipStream_t stream = 0) {
    detail::AdaLNResidualEpilogue<GMODE> epi{bias, gate, residual, C};
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    if (K % 128 == 0 && ((K % 2048 == 0) || (K % 5120 == 0) || (M <= 512))) {
        detail::bf16_128x128x128_epilogue_kernel<4><<<grid, 256, 0, stream>>>(A, B, M, N, K, epi);
    } else {
        detail::bf16_128x128x32_epilogue_kernel<8><<<grid, 256, 0, stream>>>(A, B, M, N, K, epi);
    }
}

template <GateMode GMODE>
inline void gemm_adaln_residual_fp8(const uint8_t* A, const uint8_t* B,
                                    const uint16_t* bias, const uint16_t* gate,
                                    const uint16_t* residual, uint16_t* C,
                                    int M, int N, int K, hipStream_t stream = 0) {
    detail::AdaLNResidualEpilogue<GMODE> epi{bias, gate, residual, C};
    dim3 grid((N + 255) / 256, (M + 127) / 128);
    detail::fp8_128x256x64_epilogue_kernel<8><<<grid, 512, 0, stream>>>(A, B, M, N, K, epi);
}

template <GateMode GMODE>
inline void gemm_adaln_residual_deepgemm_fp8(const uint8_t* A, const uint8_t* B,
                                             const float* scaleA, const float* scaleB,
                                             const uint16_t* bias, const uint16_t* gate,
                                             const uint16_t* residual, uint16_t* C,
                                             int M, int N, int K, hipStream_t stream = 0) {
    detail::AdaLNResidualEpilogue<GMODE> epi{bias, gate, residual, C};
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    detail::deepgemm_128x128x64_epilogue_kernel<8><<<grid, 256, 0, stream>>>(
        A, B, scaleA, scaleB, M, N, K, epi);
}

template <GateMode GMODE>
inline void gemm_adaln_residual_nvfp4(const uint8_t* A_fp4, const uint8_t* B_fp4,
                                      const uint8_t* scaleA, const uint8_t* scaleB,
                                      const uint16_t* bias, const uint16_t* gate,
                                      const uint16_t* residual, uint16_t* C,
                                      int M, int N, int K, float global_scale,
                                      hipStream_t stream = 0) {
    detail::AdaLNResidualEpilogue<GMODE> epi{bias, gate, residual, C};
    dim3 grid((N + 255) / 256, (M + 127) / 128);
    detail::nvfp4_128x256x32_epilogue_kernel<4><<<grid, 512, 0, stream>>>(
        A_fp4, B_fp4, scaleA, scaleB, M, N, K, global_scale, epi);
}

} // namespace rdna4
