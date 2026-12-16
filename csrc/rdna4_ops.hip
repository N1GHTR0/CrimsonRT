// ============================================================================
// csrc/rdna4_ops.hip — PyTorch C++/HIP Extension for rdna4_kernels (gfx1200)
//   Exposes zero-spill RDNA 4 GEMMs, DeepGEMM FP8, NVFP4, SageAttention-2++,
//   FlashAttention-2, Decode GEMV (M=1..8), and Fused FP16/BF16 VAE GroupNorm+SiLU!
// ============================================================================
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <tuple>
#include <optional>

#include "rdna4/quant_ops.hpp"
#include "rdna4/gemm_base.hpp"
#include "rdna4/01_gemm_bias_act.hpp"
#include "rdna4/02_gemm_adaln_residual.hpp"
#include "rdna4/06_gemm_swiglu_hadamard_quant.hpp"
#include "rdna4/11_flash_attention_rdna4.hpp"
#include "rdna4/12_sage_attention_rdna4.hpp"
#include "rdna4/13_gemm_qkv_sage_prep.hpp"
#include "rdna4/14_flash_decoding_splitkv.hpp"
#include "rdna4/15_gemv_decode.hpp"
#include "rdna4/16_vae_groupnorm_silu.hpp"
#include "rdna4/17_inkling2_moe_nvfp4_mxfp8.hpp"

namespace {

inline hipStream_t cur_stream() {
    return c10::hip::getCurrentHIPStream().stream();
}

inline const uint16_t* bf16_ptr(const torch::Tensor& t) {
    return reinterpret_cast<const uint16_t*>(t.data_ptr());
}
inline uint16_t* bf16_mut_ptr(torch::Tensor& t) {
    return reinterpret_cast<uint16_t*>(t.data_ptr());
}
inline const uint8_t* u8_ptr(const torch::Tensor& t) {
    return reinterpret_cast<const uint8_t*>(t.data_ptr());
}
inline uint8_t* u8_mut_ptr(torch::Tensor& t) {
    return reinterpret_cast<uint8_t*>(t.data_ptr());
}
inline const float* f32_ptr(const torch::Tensor& t) {
    return t.data_ptr<float>();
}
inline float* f32_mut_ptr(torch::Tensor& t) {
    return t.data_ptr<float>();
}

// ============================================================================
// 1. GPU-Accelerated Quantization & FWHT Hadamard Ops
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> quantize_act_deepgemm_fp8(
    torch::Tensor X, int had_size) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16, "X must be CUDA BF16");
    auto Xc = X.contiguous();
    int K = (int)Xc.size(-1);
    int M = (int)(Xc.numel() / K);
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128");
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto X_fp8  = torch::empty({M, K}, opts_u8);
    auto scaleX = torch::empty({K / 128, M}, opts_f32);
    rdna4::quantize_act_1x128_fp8(bf16_ptr(Xc), u8_mut_ptr(X_fp8), f32_mut_ptr(scaleX),
                                  M, K, had_size, cur_stream());
    return std::make_tuple(X_fp8, scaleX);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_weight_deepgemm_fp8(
    torch::Tensor W, int had_size) {
    TORCH_CHECK(W.is_cuda() && W.dim() == 2 && W.scalar_type() == torch::kBFloat16, "W must be 2D CUDA BF16");
    auto Wc = W.contiguous();
    int N = (int)Wc.size(0), K = (int)Wc.size(1);
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128");
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(W.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(W.device());
    auto W_fp8  = torch::empty({N, K}, opts_u8);
    auto scaleW = torch::empty({(N + 127) / 128, K / 128}, opts_f32);
    rdna4::quantize_weight_128x128_fp8(bf16_ptr(Wc), u8_mut_ptr(W_fp8), f32_mut_ptr(scaleW),
                                       N, K, had_size, cur_stream());
    return std::make_tuple(W_fp8, scaleW);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_nvfp4(
    torch::Tensor X, double global_scale, int had_size) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16, "X must be CUDA BF16");
    auto Xc = X.contiguous();
    int K = (int)Xc.size(-1);
    int M = (int)(Xc.numel() / K);
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128");
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto X_fp4  = torch::empty({M, K / 2}, opts_u8);
    auto scaleX = torch::empty({M, K / 16}, opts_u8);
    rdna4::quantize_nvfp4_1x16(bf16_ptr(Xc), u8_mut_ptr(X_fp4), u8_mut_ptr(scaleX),
                               M, K, (float)global_scale, had_size, cur_stream());
    return std::make_tuple(X_fp4, scaleX);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_nvfp4_pertoken(
    torch::Tensor X, int had_size) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16, "X must be CUDA BF16");
    auto Xc = X.contiguous();
    int K = (int)Xc.size(-1);
    int M = (int)(Xc.numel() / K);
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128");
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto X_fp4    = torch::empty({M, K / 2}, opts_u8);
    auto scaleX   = torch::empty({M, K / 16}, opts_u8);
    auto scaleTok = torch::empty({M}, opts_f32);
    rdna4::quantize_nvfp4_pertoken_1x16(bf16_ptr(Xc), u8_mut_ptr(X_fp4), u8_mut_ptr(scaleX),
                                        f32_mut_ptr(scaleTok), M, K, had_size, cur_stream());
    return std::make_tuple(X_fp4, scaleX, scaleTok);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> swiglu_quant_nvfp4_pertoken_op(
    torch::Tensor GU, int had_size, int act_id) {
    TORCH_CHECK(GU.is_cuda() && GU.scalar_type() == torch::kBFloat16, "GU must be CUDA BF16");
    auto GUc = GU.contiguous();
    int twoN = (int)GUc.size(-1);
    int N = twoN / 2;
    int M = (int)(GUc.numel() / twoN);
    TORCH_CHECK((twoN % 256) == 0, "2*N must be divisible by 256");
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(GU.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(GU.device());
    auto H_fp4    = torch::empty({M, N / 2}, opts_u8);
    auto scaleH   = torch::empty({M, N / 16}, opts_u8);
    auto scaleTok = torch::empty({M}, opts_f32);
    rdna4::swiglu_quant_nvfp4_pertoken(bf16_ptr(GUc), u8_mut_ptr(H_fp4), u8_mut_ptr(scaleH),
                                       f32_mut_ptr(scaleTok), M, N, had_size, act_id, cur_stream());
    return std::make_tuple(H_fp4, scaleH, scaleTok);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> adaln_quant_nvfp4_pertoken_op(
    torch::Tensor H, torch::Tensor mod_sc,
    std::optional<torch::Tensor> delta_opt,
    std::optional<torch::Tensor> gate_opt,
    double eps, int had_size) {
    auto Hc = H.contiguous();
    auto sc = mod_sc.contiguous();
    int K = (int)Hc.size(-1);
    int M = (int)(Hc.numel() / K);
    TORCH_CHECK(K == 4096, "adaln_quant_nvfp4_pertoken supports K=4096");
    bool has_res = (delta_opt.has_value() && delta_opt->defined() && gate_opt.has_value() && gate_opt->defined());
    bool per_tok = (sc.numel() == (int64_t)M * K);
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(H.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(H.device());
    auto X_fp4    = torch::empty({M, K / 2}, opts_u8);
    auto scaleX   = torch::empty({M, K / 16}, opts_u8);
    auto scaleTok = torch::empty({M}, opts_f32);
    auto H_out    = has_res ? torch::empty_like(Hc) : Hc;
    torch::Tensor dc, gc;
    const uint16_t* dp = nullptr;
    const uint16_t* gp = nullptr;
    if (has_res) {
        dc = delta_opt->contiguous();
        gc = gate_opt->contiguous();
        if (per_tok && gc.numel() != (int64_t)M * K) gc = gc.expand_as(Hc).contiguous();
        dp = bf16_ptr(dc);
        gp = bf16_ptr(gc);
    }
    rdna4::adaln_quant_nvfp4_pertoken(
        bf16_ptr(Hc), has_res ? bf16_mut_ptr(H_out) : nullptr, dp, gp, bf16_ptr(sc),
        u8_mut_ptr(X_fp4), u8_mut_ptr(scaleX), f32_mut_ptr(scaleTok),
        M, K, (float)eps, has_res, per_tok, had_size, cur_stream());
    return std::make_tuple(H_out, X_fp4, scaleX, scaleTok);
}

void fwht_inplace(torch::Tensor X, int had_size) {
    TORCH_CHECK(X.is_cuda() && X.is_contiguous() && X.scalar_type() == torch::kBFloat16, "X must be contiguous CUDA BF16");
    int K = (int)X.size(-1);
    int M = (int)(X.numel() / K);
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128");
    rdna4::fwht_bf16_inplace(bf16_mut_ptr(X), M, K, had_size, cur_stream());
}

std::tuple<torch::Tensor, torch::Tensor> swiglu_quant_deepgemm_fp8(
    torch::Tensor GU, int had_size, int act_id) {
    TORCH_CHECK(GU.is_cuda() && GU.scalar_type() == torch::kBFloat16, "GU must be CUDA BF16");
    auto GUc = GU.contiguous();
    int twoN = (int)GUc.size(-1);
    int N = twoN / 2;
    int M = (int)(GUc.numel() / twoN);
    TORCH_CHECK((twoN % 256) == 0, "2*N must be divisible by 256");
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(GU.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(GU.device());
    auto H_fp8  = torch::empty({M, N}, opts_u8);
    auto scaleH = torch::empty({N / 128, M}, opts_f32);
    rdna4::swiglu_quant_1x128_fp8(bf16_ptr(GUc), u8_mut_ptr(H_fp8), f32_mut_ptr(scaleH),
                                  M, N, had_size, act_id, cur_stream());
    return std::make_tuple(H_fp8, scaleH);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> adaln_quant_deepgemm_fp8_op(
    torch::Tensor H, torch::Tensor mod_sc,
    std::optional<torch::Tensor> delta_opt,
    std::optional<torch::Tensor> gate_opt,
    double eps) {
    auto Hc = H.contiguous();
    auto sc = mod_sc.contiguous();
    int K = (int)Hc.size(-1);
    int M = (int)(Hc.numel() / K);
    TORCH_CHECK(K == 4096 || K == 3072, "adaln_quant_deepgemm_fp8 supports K=4096 or 3072");
    bool has_res = (delta_opt.has_value() && delta_opt->defined() && gate_opt.has_value() && gate_opt->defined());
    bool per_tok = (sc.numel() == (int64_t)M * K);
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(H.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(H.device());
    auto X_fp8  = torch::empty({M, K}, opts_u8);
    auto scaleX = torch::empty({K / 128, M}, opts_f32);
    auto H_out  = has_res ? torch::empty_like(Hc) : Hc;
    torch::Tensor dc, gc;
    const uint16_t* dp = nullptr;
    const uint16_t* gp = nullptr;
    if (has_res) {
        dc = delta_opt->contiguous();
        gc = gate_opt->contiguous();
        if (per_tok && gc.numel() != (int64_t)M * K) gc = gc.expand_as(Hc).contiguous();
        dp = bf16_ptr(dc);
        gp = bf16_ptr(gc);
    }
    rdna4::adaln_quant_1x128_fp8(
        bf16_ptr(Hc), has_res ? bf16_mut_ptr(H_out) : nullptr, dp, gp, bf16_ptr(sc),
        u8_mut_ptr(X_fp8), f32_mut_ptr(scaleX), M, K, (float)eps, has_res, per_tok, cur_stream());
    return std::make_tuple(H_out, X_fp8, scaleX);
}

torch::Tensor gated_residual_add_bf16_op(
    torch::Tensor H, torch::Tensor delta, torch::Tensor gate) {
    auto Hc = H.contiguous(), dc = delta.contiguous(), gc = gate.contiguous();
    int K = (int)Hc.size(-1);
    int M = (int)(Hc.numel() / K);
    bool per_tok = (gc.numel() == (int64_t)M * K);
    auto H_out = torch::empty_like(Hc);
    rdna4::gated_residual_add_bf16(bf16_ptr(Hc), bf16_ptr(dc), bf16_ptr(gc), bf16_mut_ptr(H_out),
                                   M, K, per_tok, cur_stream());
    return H_out;
}

// ============================================================================
// 2. GEMM & Fused Linear Ops (Auto-Dispatches L15 Decode GEMV for M <= 8!)
// ============================================================================
torch::Tensor gemm_bf16_op(torch::Tensor A, torch::Tensor B) {
    auto Ac = A.contiguous(), Bc = B.contiguous();
    int K = (int)Ac.size(-1), M = (int)(Ac.numel() / K), N = (int)Bc.size(0);
    auto C = torch::empty({M, N}, Ac.options());
    if (M <= 8 && (K % 8 == 0)) {
        rdna4::gemv_decode_bf16(bf16_ptr(Ac), bf16_ptr(Bc), nullptr, nullptr, bf16_mut_ptr(C), M, N, K, cur_stream());
    } else {
        rocm_gemm::gemm_bf16(bf16_ptr(Ac), bf16_ptr(Bc), bf16_mut_ptr(C), M, N, K, cur_stream());
    }
    return C;
}

torch::Tensor gemm_deepgemm_fp8_op(
    torch::Tensor A_fp8, torch::Tensor scaleA,
    torch::Tensor W_fp8, torch::Tensor scaleW,
    std::optional<torch::Tensor> bias_opt,
    int act_id) {
    auto Ac = A_fp8.contiguous(), sAc = scaleA.contiguous();
    auto Wc = W_fp8.contiguous(), sWc = scaleW.contiguous();
    int M = (int)Ac.size(0), K = (int)Ac.size(1), N = (int)Wc.size(0);
    auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(A_fp8.device());
    auto C = torch::empty({M, N}, opts_bf16);

    const uint16_t* bp = nullptr;
    torch::Tensor bc;
    if (bias_opt.has_value() && bias_opt->defined()) {
        bc = bias_opt->contiguous();
        bp = bf16_ptr(bc);
    }

    hipStream_t st = cur_stream();
    if (M <= 8 && (K % 128 == 0)) {
        if      (act_id == 1) rdna4::gemv_decode_deepgemm_fp8<rdna4::Activation::SiLU, false>(u8_ptr(Ac), f32_ptr(sAc), u8_ptr(Wc), f32_ptr(sWc), bp, nullptr, bf16_mut_ptr(C), M, N, K, st);
        else if (act_id == 2) rdna4::gemv_decode_deepgemm_fp8<rdna4::Activation::GELU, false>(u8_ptr(Ac), f32_ptr(sAc), u8_ptr(Wc), f32_ptr(sWc), bp, nullptr, bf16_mut_ptr(C), M, N, K, st);
        else                  rdna4::gemv_decode_deepgemm_fp8<rdna4::Activation::None, false>(u8_ptr(Ac), f32_ptr(sAc), u8_ptr(Wc), f32_ptr(sWc), bp, nullptr, bf16_mut_ptr(C), M, N, K, st);
    } else if (bp == nullptr && act_id == 0) {
        rocm_gemm::gemm_deepgemm_fp8(u8_ptr(Ac), u8_ptr(Wc), f32_ptr(sAc), f32_ptr(sWc), bf16_mut_ptr(C), M, N, K, st);
    } else {
        if      (act_id == 1) rdna4::gemm_bias_act_deepgemm_fp8<rdna4::Activation::SiLU>(u8_ptr(Ac), u8_ptr(Wc), f32_ptr(sAc), f32_ptr(sWc), bp, bf16_mut_ptr(C), M, N, K, st);
        else if (act_id == 2) rdna4::gemm_bias_act_deepgemm_fp8<rdna4::Activation::GELU>(u8_ptr(Ac), u8_ptr(Wc), f32_ptr(sAc), f32_ptr(sWc), bp, bf16_mut_ptr(C), M, N, K, st);
        else                  rdna4::gemm_bias_act_deepgemm_fp8<rdna4::Activation::None>(u8_ptr(Ac), u8_ptr(Wc), f32_ptr(sAc), f32_ptr(sWc), bp, bf16_mut_ptr(C), M, N, K, st);
    }
    return C;
}

torch::Tensor gemm_adaln_residual_deepgemm_fp8_op(
    torch::Tensor A_fp8, torch::Tensor scaleA,
    torch::Tensor W_fp8, torch::Tensor scaleW,
    std::optional<torch::Tensor> bias_opt,
    std::optional<torch::Tensor> gate_opt,
    torch::Tensor residual,
    int gate_mode) {
    auto Ac = A_fp8.contiguous(), sAc = scaleA.contiguous();
    auto Wc = W_fp8.contiguous(), sWc = scaleW.contiguous();
    auto Rc = residual.contiguous();
    int M = (int)Ac.size(0), K = (int)Ac.size(1), N = (int)Wc.size(0);
    auto C = torch::empty({M, N}, Rc.options());
    torch::Tensor bc, gc;
    const uint16_t* bp = nullptr;
    const uint16_t* gp = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) { bc = bias_opt->contiguous(); bp = bf16_ptr(bc); }
    if (gate_opt.has_value() && gate_opt->defined()) { gc = gate_opt->contiguous(); gp = bf16_ptr(gc); }
    hipStream_t st = cur_stream();
    if      (gate_mode == 1) rdna4::gemm_adaln_residual_deepgemm_fp8<rdna4::GateMode::PerChannel>     (u8_ptr(Ac), u8_ptr(Wc), f32_ptr(sAc), f32_ptr(sWc), bp, gp, bf16_ptr(Rc), bf16_mut_ptr(C), M, N, K, st);
    else if (gate_mode == 2) rdna4::gemm_adaln_residual_deepgemm_fp8<rdna4::GateMode::PerTokenChannel>(u8_ptr(Ac), u8_ptr(Wc), f32_ptr(sAc), f32_ptr(sWc), bp, gp, bf16_ptr(Rc), bf16_mut_ptr(C), M, N, K, st);
    else                     rdna4::gemm_adaln_residual_deepgemm_fp8<rdna4::GateMode::Unit>           (u8_ptr(Ac), u8_ptr(Wc), f32_ptr(sAc), f32_ptr(sWc), bp, gp, bf16_ptr(Rc), bf16_mut_ptr(C), M, N, K, st);
    return C;
}

std::tuple<torch::Tensor, torch::Tensor> gemm_swiglu_deepgemm_fp8_op(
    torch::Tensor X_fp8, torch::Tensor scaleX,
    torch::Tensor Wg_fp8, torch::Tensor scaleWg,
    torch::Tensor Wu_fp8, torch::Tensor scaleWu,
    int had_size, int act_id) {
    auto Xc = X_fp8.contiguous(), sXc = scaleX.contiguous();
    auto Wgc = Wg_fp8.contiguous(), sWgc = scaleWg.contiguous();
    auto Wuc = Wu_fp8.contiguous(), sWuc = scaleWu.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1), N = (int)Wgc.size(0);
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(X_fp8.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X_fp8.device());
    auto out_fp8 = torch::empty({M, N}, opts_u8);
    auto out_s   = torch::empty({(N + 127) / 128, M}, opts_f32);
    hipStream_t st = cur_stream();
    if (act_id == 2) {
        if (had_size == 128) rdna4::gemm_swiglu_hadamard_quant_deepgemm_fp8<rdna4::Activation::GELU, 128, rdna4::QuantOut::DeepGEMM_FP8>(u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wgc), f32_ptr(sWgc), u8_ptr(Wuc), f32_ptr(sWuc), out_fp8.data_ptr(), out_s.data_ptr(), M, N, K, 1.0f, st);
        else                 rdna4::gemm_swiglu_hadamard_quant_deepgemm_fp8<rdna4::Activation::GELU, 0,   rdna4::QuantOut::DeepGEMM_FP8>(u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wgc), f32_ptr(sWgc), u8_ptr(Wuc), f32_ptr(sWuc), out_fp8.data_ptr(), out_s.data_ptr(), M, N, K, 1.0f, st);
    } else {
        if (had_size == 128) rdna4::gemm_swiglu_hadamard_quant_deepgemm_fp8<rdna4::Activation::SiLU, 128, rdna4::QuantOut::DeepGEMM_FP8>(u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wgc), f32_ptr(sWgc), u8_ptr(Wuc), f32_ptr(sWuc), out_fp8.data_ptr(), out_s.data_ptr(), M, N, K, 1.0f, st);
        else                 rdna4::gemm_swiglu_hadamard_quant_deepgemm_fp8<rdna4::Activation::SiLU, 0,   rdna4::QuantOut::DeepGEMM_FP8>(u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wgc), f32_ptr(sWgc), u8_ptr(Wuc), f32_ptr(sWuc), out_fp8.data_ptr(), out_s.data_ptr(), M, N, K, 1.0f, st);
    }
    return std::make_tuple(out_fp8, out_s);
}

torch::Tensor gemm_nvfp4_op(
    torch::Tensor A_fp4, torch::Tensor scaleA,
    torch::Tensor W_fp4, torch::Tensor scaleW,
    std::optional<torch::Tensor> bias_opt,
    double global_scale,
    std::optional<torch::Tensor> scaleA_tok_opt) {
    auto Ac = A_fp4.contiguous(), sAc = scaleA.contiguous();
    auto Wc = W_fp4.contiguous(), sWc = scaleW.contiguous();
    int M = (int)Ac.size(0), K = (int)Ac.size(1) * 2, N = (int)Wc.size(0);
    auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(A_fp4.device());
    auto C = torch::empty({M, N}, opts_bf16);
    hipStream_t st = cur_stream();
    torch::Tensor bc, stc;
    const uint16_t* bp = nullptr;
    const float* sTokp = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) { bc = bias_opt->contiguous(); bp = bf16_ptr(bc); }
    if (scaleA_tok_opt.has_value() && scaleA_tok_opt->defined()) { stc = scaleA_tok_opt->contiguous(); sTokp = f32_ptr(stc); }
    if (M <= 8 && (K % 16 == 0)) {
        rdna4::gemv_decode_nvfp4<rdna4::Activation::None, false>(
            u8_ptr(Ac), u8_ptr(sAc), u8_ptr(Wc), u8_ptr(sWc), bp, nullptr, bf16_mut_ptr(C), M, N, K, (float)global_scale, st, sTokp);
    } else {
        rocm_gemm::gemm_nvfp4(u8_ptr(Ac), u8_ptr(Wc), u8_ptr(sAc), u8_ptr(sWc), bf16_mut_ptr(C), M, N, K, (float)global_scale, st, bp, sTokp);
    }
    return C;
}

// ============================================================================
// 3. Attention Ops (L11 BF16 FlashAttention-2 & L12 Turbo SageAttention-2++)
// ============================================================================
torch::Tensor flash_attention_bf16_op(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V, bool causal, double sm_scale) {
    TORCH_CHECK(Q.is_cuda() && Q.dim() == 4 && Q.size(3) == 128 && Q.scalar_type() == torch::kBFloat16,
                "Q/K/V must be [B, H, S, 128] CUDA BF16");
    auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
    int B = (int)Qc.size(0), Hq = (int)Qc.size(1), Sq = (int)Qc.size(2);
    int Hkv = (int)Kc.size(1), Skv = (int)Kc.size(2);
    auto O = torch::empty_like(Qc);
    float sc = (sm_scale == 0.0) ? (1.0f / std::sqrt(128.0f)) : (float)sm_scale;
    if (causal) rdna4::flash_attention_bf16_d128<true> (bf16_ptr(Qc), bf16_ptr(Kc), bf16_ptr(Vc), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, cur_stream());
    else        rdna4::flash_attention_bf16_d128<false>(bf16_ptr(Qc), bf16_ptr(Kc), bf16_ptr(Vc), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, cur_stream());
    return O;
}

torch::Tensor sage_attention_bf16_op(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    bool causal, double sm_scale, bool k_smooth, bool had_128, bool v_per_block, bool fp8_qk) {
    TORCH_CHECK(Q.is_cuda() && Q.dim() == 4 && Q.size(3) == 128 && Q.scalar_type() == torch::kBFloat16,
                "Q/K/V must be [B, H, S, 128] CUDA BF16");
    auto Qc = Q.contiguous(), Kc = K.contiguous(), Vc = V.contiguous();
    int B = (int)Qc.size(0), Hq = (int)Qc.size(1), Sq = (int)Qc.size(2);
    int Hkv = (int)Kc.size(1), Skv = (int)Kc.size(2);
    hipStream_t st = cur_stream();

    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(Q.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(Q.device());
    auto Qq = torch::empty({B, Hq, Sq, 128}, opts_u8);
    auto Kq = torch::empty({B, Hkv, Skv, 128}, opts_u8);
    auto Vq = torch::empty({B, Hkv, Skv, 128}, opts_u8);
    auto sQ = torch::empty({B, Hq, Sq}, opts_f32);
    auto sK = torch::empty({B, Hkv, Skv}, opts_f32);
    auto meanK = k_smooth ? torch::empty({B, Hkv, 128}, opts_f32) : torch::empty({0}, opts_f32);
    int num_blks = (Skv + 63) / 64;
    auto sV = v_per_block ? torch::empty({B, Hkv, num_blks, 128}, opts_f32)
                          : torch::empty({B, Hkv, 128}, opts_f32);
    auto O  = torch::empty_like(Qc);

    float sc = (sm_scale == 0.0) ? (1.0f / std::sqrt(128.0f)) : (float)sm_scale;
    float* mean_p = k_smooth ? f32_mut_ptr(meanK) : nullptr;

    if (!fp8_qk) {
        if (had_128) {
            rdna4::sage_prep_q<rdna4::QKQuantMode::INT8, 128>(bf16_ptr(Qc), u8_mut_ptr(Qq), f32_mut_ptr(sQ), B, Hq, Sq, st);
            if (k_smooth) rdna4::sage_prep_k<rdna4::QKQuantMode::INT8, 128, true> (bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
            else          rdna4::sage_prep_k<rdna4::QKQuantMode::INT8, 128, false>(bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
        } else {
            rdna4::sage_prep_q<rdna4::QKQuantMode::INT8, 0>(bf16_ptr(Qc), u8_mut_ptr(Qq), f32_mut_ptr(sQ), B, Hq, Sq, st);
            if (k_smooth) rdna4::sage_prep_k<rdna4::QKQuantMode::INT8, 0, true> (bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
            else          rdna4::sage_prep_k<rdna4::QKQuantMode::INT8, 0, false>(bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
        }
    } else {
        if (had_128) {
            rdna4::sage_prep_q<rdna4::QKQuantMode::FP8, 128>(bf16_ptr(Qc), u8_mut_ptr(Qq), f32_mut_ptr(sQ), B, Hq, Sq, st);
            if (k_smooth) rdna4::sage_prep_k<rdna4::QKQuantMode::FP8, 128, true> (bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
            else          rdna4::sage_prep_k<rdna4::QKQuantMode::FP8, 128, false>(bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
        } else {
            rdna4::sage_prep_q<rdna4::QKQuantMode::FP8, 0>(bf16_ptr(Qc), u8_mut_ptr(Qq), f32_mut_ptr(sQ), B, Hq, Sq, st);
            if (k_smooth) rdna4::sage_prep_k<rdna4::QKQuantMode::FP8, 0, true> (bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
            else          rdna4::sage_prep_k<rdna4::QKQuantMode::FP8, 0, false>(bf16_ptr(Kc), mean_p, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
        }
    }

    if (v_per_block) rdna4::sage_prep_v_blockscaled_fp8(bf16_ptr(Vc), u8_mut_ptr(Vq), f32_mut_ptr(sV), B, Hkv, Skv, st);
    else             rdna4::sage_prep_v_perchannel_fp8 (bf16_ptr(Vc), u8_mut_ptr(Vq), f32_mut_ptr(sV), B, Hkv, Skv, st);

    if (!fp8_qk) {
        if (causal) {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, true,  true> (u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, true,  false>(u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        } else {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, false, true> (u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, false, false>(u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        }
    } else {
        if (causal) {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, true,  true> (u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, true,  false>(u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        } else {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, false, true> (u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, false, false>(u8_ptr(Qq), f32_ptr(sQ), u8_ptr(Kq), f32_ptr(sK), u8_ptr(Vq), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        }
    }
    return O;
}

// L13 7-in-1 QKV DeepGEMM FP8 + QK-RMSNorm + Interleaved RoPE + H128 + INT8/FP8 Q,K + 64x1 FP8 V + Direct BHSD!
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
qkv_sage_prep_deepgemm_fp8_op(
    torch::Tensor X_fp8, torch::Tensor scaleX,
    torch::Tensor W_qkv_fp8, torch::Tensor scaleW,
    std::optional<torch::Tensor> q_norm_w_opt,
    std::optional<torch::Tensor> k_norm_w_opt,
    torch::Tensor cos_table, torch::Tensor sin_table,
    int q_cols, int k_cols, double eps, bool had_128, bool fp8_qk,
    std::optional<torch::Tensor> K_buf_opt,
    std::optional<torch::Tensor> sK_buf_opt,
    std::optional<torch::Tensor> V_buf_opt,
    std::optional<torch::Tensor> sV_buf_opt,
    int kv_prefix) {
    auto Xc = X_fp8.contiguous(), sXc = scaleX.contiguous();
    auto Wc = W_qkv_fp8.contiguous(), sWc = scaleW.contiguous();
    auto cc = cos_table.contiguous(), sc = sin_table.contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1), N = (int)Wc.size(0);
    int Hq = q_cols / 128, Hkv = k_cols / 128, Hv = (N - q_cols - k_cols) / 128;
    int num_blks = (M + 63) / 64;

    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(X_fp8.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(X_fp8.device());
    auto Q_q   = torch::empty({1, Hq,  M, 128}, opts_u8);
    auto sQ    = torch::empty({1, Hq,  M},      opts_f32);
    auto K_q   = (K_buf_opt.has_value()  && K_buf_opt->defined())  ? *K_buf_opt  : torch::empty({1, Hkv, M + kv_prefix, 128}, opts_u8);
    auto sK    = (sK_buf_opt.has_value() && sK_buf_opt->defined()) ? *sK_buf_opt : torch::empty({1, Hkv, M + kv_prefix},      opts_f32);
    auto V_fp8 = (V_buf_opt.has_value()  && V_buf_opt->defined())  ? *V_buf_opt  : torch::empty({1, Hv,  M + kv_prefix, 128}, opts_u8);
    auto sV    = (sV_buf_opt.has_value() && sV_buf_opt->defined()) ? *sV_buf_opt : torch::empty({1, Hv,  num_blks + ((kv_prefix + 63) / 64), 128}, opts_f32);

    torch::Tensor qnc, knc;
    const uint16_t* qnp = nullptr;
    const uint16_t* knp = nullptr;
    if (q_norm_w_opt.has_value() && q_norm_w_opt->defined()) { qnc = q_norm_w_opt->contiguous(); qnp = bf16_ptr(qnc); }
    if (k_norm_w_opt.has_value() && k_norm_w_opt->defined()) { knc = k_norm_w_opt->contiguous(); knp = bf16_ptr(knc); }

    hipStream_t st = cur_stream();
    if (!fp8_qk) {
        if (had_128) rdna4::gemm_qkv_sage_prep_deepgemm_fp8<rdna4::RopeStyle::Interleaved, rdna4::QKQuantMode::INT8, 128>(u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wc), f32_ptr(sWc), qnp, knp, f32_ptr(cc), f32_ptr(sc), u8_mut_ptr(Q_q), f32_mut_ptr(sQ), u8_mut_ptr(K_q), f32_mut_ptr(sK), u8_mut_ptr(V_fp8), f32_mut_ptr(sV), M, N, K, q_cols, k_cols, 128, (float)eps, st, kv_prefix);
        else         rdna4::gemm_qkv_sage_prep_deepgemm_fp8<rdna4::RopeStyle::Interleaved, rdna4::QKQuantMode::INT8, 0>  (u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wc), f32_ptr(sWc), qnp, knp, f32_ptr(cc), f32_ptr(sc), u8_mut_ptr(Q_q), f32_mut_ptr(sQ), u8_mut_ptr(K_q), f32_mut_ptr(sK), u8_mut_ptr(V_fp8), f32_mut_ptr(sV), M, N, K, q_cols, k_cols, 128, (float)eps, st, kv_prefix);
    } else {
        if (had_128) rdna4::gemm_qkv_sage_prep_deepgemm_fp8<rdna4::RopeStyle::Interleaved, rdna4::QKQuantMode::FP8,  128>(u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wc), f32_ptr(sWc), qnp, knp, f32_ptr(cc), f32_ptr(sc), u8_mut_ptr(Q_q), f32_mut_ptr(sQ), u8_mut_ptr(K_q), f32_mut_ptr(sK), u8_mut_ptr(V_fp8), f32_mut_ptr(sV), M, N, K, q_cols, k_cols, 128, (float)eps, st, kv_prefix);
        else         rdna4::gemm_qkv_sage_prep_deepgemm_fp8<rdna4::RopeStyle::Interleaved, rdna4::QKQuantMode::FP8,  0>  (u8_ptr(Xc), f32_ptr(sXc), u8_ptr(Wc), f32_ptr(sWc), qnp, knp, f32_ptr(cc), f32_ptr(sc), u8_mut_ptr(Q_q), f32_mut_ptr(sQ), u8_mut_ptr(K_q), f32_mut_ptr(sK), u8_mut_ptr(V_fp8), f32_mut_ptr(sV), M, N, K, q_cols, k_cols, 128, (float)eps, st, kv_prefix);
    }
    return std::make_tuple(Q_q, sQ, K_q, sK, V_fp8, sV);
}

// L12 Direct Pre-Quantized SageAttention-2++ (0.000 ms prep overhead, consumes L13 outputs directly!)
torch::Tensor sage_attention_prequant_op(
    torch::Tensor Q_q, torch::Tensor sQ,
    torch::Tensor K_q, torch::Tensor sK,
    torch::Tensor V_fp8, torch::Tensor sV,
    bool causal, double sm_scale, bool v_per_block, bool fp8_qk) {
    int B = (int)Q_q.size(0), Hq = (int)Q_q.size(1), Sq = (int)Q_q.size(2);
    int Hkv = (int)K_q.size(1), Skv = (int)K_q.size(2);
    auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(Q_q.device());
    auto O = torch::empty({B, Hq, Sq, 128}, opts_bf16);
    float sc = (sm_scale == 0.0) ? (1.0f / std::sqrt(128.0f)) : (float)sm_scale;
    hipStream_t st = cur_stream();
    if (!fp8_qk) {
        if (causal) {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, true,  true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, true,  false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        } else {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, false, true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::INT8, false, false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        }
    } else {
        if (causal) {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, true,  true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, true,  false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        } else {
            if (v_per_block) rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, false, true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128<rdna4::QKQuantMode::FP8, false, false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), bf16_mut_ptr(O), B, Hq, Hkv, Sq, Skv, sc, st);
        }
    }
    return O;
}

// L12 Direct Pre-Quantized SageAttention-2++ -> DIRECT BSHD 1x128 DeepGEMM FP8 Output!
// Eliminates O transpose.flatten + quantize_act + 32MB BF16 O round-trip before to_out!
std::tuple<torch::Tensor, torch::Tensor> sage_attention_prequant_bshd_fp8_op(
    torch::Tensor Q_q, torch::Tensor sQ,
    torch::Tensor K_q, torch::Tensor sK,
    torch::Tensor V_fp8, torch::Tensor sV,
    bool causal, double sm_scale, bool v_per_block, bool fp8_qk) {
    int B = (int)Q_q.size(0), Hq = (int)Q_q.size(1), Sq = (int)Q_q.size(2);
    int Hkv = (int)K_q.size(1), Skv = (int)K_q.size(2);
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(Q_q.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(Q_q.device());
    auto O_fp8 = torch::empty({B * Sq, Hq * 128}, opts_u8);
    auto sO    = torch::empty({Hq, B * Sq},       opts_f32);
    float sc = (sm_scale == 0.0) ? (1.0f / std::sqrt(128.0f)) : (float)sm_scale;
    hipStream_t st = cur_stream();
    if (!fp8_qk) {
        if (causal) {
            if (v_per_block) rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::INT8, true,  true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::INT8, true,  false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
        } else {
            if (v_per_block) rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::INT8, false, true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::INT8, false, false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
        }
    } else {
        if (causal) {
            if (v_per_block) rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::FP8, true,  true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::FP8, true,  false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
        } else {
            if (v_per_block) rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::FP8, false, true> (u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
            else             rdna4::sage_attention_d128_bshd_fp8<rdna4::QKQuantMode::FP8, false, false>(u8_ptr(Q_q), f32_ptr(sQ), u8_ptr(K_q), f32_ptr(sK), u8_ptr(V_fp8), f32_ptr(sV), u8_mut_ptr(O_fp8), f32_mut_ptr(sO), B, Hq, Hkv, Sq, Skv, sc, st);
        }
    }
    return std::make_tuple(O_fp8, sO);
}

// Pre-quantize cached prefix K, V ([B, Hkv, T_pre, 128] BF16) ONCE for L13+L12 cached denoising steps!
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
sage_prep_kv_prequant_op(torch::Tensor K, torch::Tensor V, bool had_128, bool fp8_qk) {
    auto Kc = K.contiguous(), Vc = V.contiguous();
    int B = (int)Kc.size(0), Hkv = (int)Kc.size(1), Skv = (int)Kc.size(2);
    int num_blks = (Skv + 63) / 64;
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(K.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(K.device());
    auto Kq = torch::empty({B, Hkv, Skv, 128}, opts_u8);
    auto sK = torch::empty({B, Hkv, Skv}, opts_f32);
    auto Vq = torch::empty({B, Hkv, Skv, 128}, opts_u8);
    auto sV = torch::empty({B, Hkv, num_blks, 128}, opts_f32);
    hipStream_t st = cur_stream();
    if (!fp8_qk) {
        if (had_128) rdna4::sage_prep_k<rdna4::QKQuantMode::INT8, 128, false>(bf16_ptr(Kc), nullptr, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
        else         rdna4::sage_prep_k<rdna4::QKQuantMode::INT8, 0,   false>(bf16_ptr(Kc), nullptr, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
    } else {
        if (had_128) rdna4::sage_prep_k<rdna4::QKQuantMode::FP8,  128, false>(bf16_ptr(Kc), nullptr, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
        else         rdna4::sage_prep_k<rdna4::QKQuantMode::FP8,  0,   false>(bf16_ptr(Kc), nullptr, u8_mut_ptr(Kq), f32_mut_ptr(sK), B, Hkv, Skv, st);
    }
    rdna4::sage_prep_v_blockscaled_fp8(bf16_ptr(Vc), u8_mut_ptr(Vq), f32_mut_ptr(sV), B, Hkv, Skv, st);
    return std::make_tuple(Kq, sK, Vq, sV);
}

// ============================================================================
// 4. L16 Fused FP16 / BF16 VAE GroupNorm + SiLU (+ Optional Residual)
// ============================================================================
torch::Tensor vae_groupnorm_silu_op(
    torch::Tensor X,
    std::optional<torch::Tensor> gamma_opt,
    std::optional<torch::Tensor> beta_opt,
    std::optional<torch::Tensor> residual_opt,
    int num_groups, double eps, bool fuse_silu) {
    TORCH_CHECK(X.is_cuda() && X.dim() == 4, "X must be 4D NCHW CUDA tensor");
    bool is_fp16 = (X.scalar_type() == torch::kFloat16);
    bool is_bf16 = (X.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_fp16 || is_bf16, "X must be float16 or bfloat16");
    auto Xc = X.contiguous();
    int B = (int)Xc.size(0), C = (int)Xc.size(1), H = (int)Xc.size(2), W = (int)Xc.size(3);
    auto Y = torch::empty_like(Xc);

    torch::Tensor gc, bc, rc;
    const uint16_t* gp = nullptr;
    const uint16_t* bp = nullptr;
    const uint16_t* rp = nullptr;
    bool has_res = false;
    if (gamma_opt.has_value() && gamma_opt->defined()) { gc = gamma_opt->contiguous(); gp = bf16_ptr(gc); }
    if (beta_opt.has_value()  && beta_opt->defined())  { bc = beta_opt->contiguous();  bp = bf16_ptr(bc); }
    if (residual_opt.has_value() && residual_opt->defined()) { rc = residual_opt->contiguous(); rp = bf16_ptr(rc); has_res = true; }

    hipStream_t st = cur_stream();
    if (is_fp16) {
        if (fuse_silu) {
            if (has_res) rdna4::vae_groupnorm_silu_fp16<true,  true> (bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
            else         rdna4::vae_groupnorm_silu_fp16<true,  false>(bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
        } else {
            if (has_res) rdna4::vae_groupnorm_silu_fp16<false, true> (bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
            else         rdna4::vae_groupnorm_silu_fp16<false, false>(bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
        }
    } else {
        if (fuse_silu) {
            if (has_res) rdna4::vae_groupnorm_silu_bf16<true,  true> (bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
            else         rdna4::vae_groupnorm_silu_bf16<true,  false>(bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
        } else {
            if (has_res) rdna4::vae_groupnorm_silu_bf16<false, true> (bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
            else         rdna4::vae_groupnorm_silu_bf16<false, false>(bf16_ptr(Xc), gp, bp, rp, bf16_mut_ptr(Y), B, C, H, W, num_groups, (float)eps, st);
        }
    }
    return Y;
}

torch::Tensor vae_rmsnorm_silu_op(
    torch::Tensor X,
    std::optional<torch::Tensor> gamma_opt,
    std::optional<torch::Tensor> bias_opt,
    double eps, bool fuse_silu) {
    TORCH_CHECK(X.is_cuda() && X.dim() == 4, "X must be 4D NCHW CUDA tensor");
    bool is_fp16 = (X.scalar_type() == torch::kFloat16);
    bool is_bf16 = (X.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_fp16 || is_bf16, "X must be float16 or bfloat16");
    auto Xc = X.contiguous();
    int B = (int)Xc.size(0), C = (int)Xc.size(1), H = (int)Xc.size(2), W = (int)Xc.size(3);
    auto Y = torch::empty_like(Xc);
    torch::Tensor gc, bc;
    const uint16_t* gp = nullptr;
    const uint16_t* bp = nullptr;
    if (gamma_opt.has_value() && gamma_opt->defined()) { gc = gamma_opt->contiguous(); gp = bf16_ptr(gc); }
    if (bias_opt.has_value()  && bias_opt->defined())  { bc = bias_opt->contiguous();  bp = bf16_ptr(bc); }
    hipStream_t st = cur_stream();
    if (is_fp16) {
        if (fuse_silu) rdna4::vae_rmsnorm_silu_fp16<true> (bf16_ptr(Xc), gp, bp, bf16_mut_ptr(Y), B, C, H, W, (float)eps, st);
        else           rdna4::vae_rmsnorm_silu_fp16<false>(bf16_ptr(Xc), gp, bp, bf16_mut_ptr(Y), B, C, H, W, (float)eps, st);
    } else {
        if (fuse_silu) rdna4::vae_rmsnorm_silu_bf16<true> (bf16_ptr(Xc), gp, bp, bf16_mut_ptr(Y), B, C, H, W, (float)eps, st);
        else           rdna4::vae_rmsnorm_silu_bf16<false>(bf16_ptr(Xc), gp, bp, bf16_mut_ptr(Y), B, C, H, W, (float)eps, st);
    }
    return Y;
}

// ============================================================================
// 5. L17 Inkling-2-Mini Native NVFP4 (4/6) & MXFP8 (ue8m0) Sparse MoE Decode
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp8_op(torch::Tensor X) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16, "X must be CUDA BF16");
    auto Xc = X.contiguous();
    int K = (int)Xc.size(-1), M = (int)(Xc.numel() / K);
    auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto X_fp8 = torch::empty({M, K}, opts_u8);
    auto sX    = torch::empty({M, K / 32}, opts_u8);
    rdna4::quantize_mxfp8_1x32(bf16_ptr(Xc), u8_mut_ptr(X_fp8), u8_mut_ptr(sX), M, K, cur_stream());
    return std::make_tuple(X_fp8, sX);
}

torch::Tensor moe_decode_nvfp4_op(
    torch::Tensor X_bf16, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor W13_fp4, torch::Tensor sW13, std::optional<torch::Tensor> gs_w13_opt,
    torch::Tensor W2_fp4, torch::Tensor sW2, std::optional<torch::Tensor> gs_w2_opt,
    double gscale_x, double gscale_h, double gate_cap, double up_cap) {
    auto Xc = X_bf16.contiguous();
    auto ids = topk_ids.to(torch::kInt32).contiguous();
    auto wts = topk_weights.to(torch::kFloat32).contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1), TOPK = (int)ids.size(1);
    int N = (int)W13_fp4.size(1) / 2;
    auto opts_u8   = torch::TensorOptions().dtype(torch::kUInt8).device(Xc.device());
    auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(Xc.device());
    auto opts_f32  = torch::TensorOptions().dtype(torch::kFloat32).device(Xc.device());
    auto opts_i32  = torch::TensorOptions().dtype(torch::kInt32).device(Xc.device());
    auto X_fp4 = torch::empty({M, K / 2}, opts_u8);
    auto sX    = torch::empty({M, K / 16}, opts_u8);
    auto sXtok = torch::empty({M}, opts_f32);
    auto H     = torch::empty({M * TOPK, N}, opts_bf16);
    auto H_fp4 = torch::empty({M * TOPK, N / 2}, opts_u8);
    auto sH    = torch::empty({M * TOPK, N / 16}, opts_u8);
    auto sHtok = torch::empty({M * TOPK}, opts_f32);
    auto Y     = torch::empty({M, K}, opts_bf16);
    torch::Tensor g13c, g2c;
    const float *p13 = nullptr, *p2 = nullptr;
    if (gs_w13_opt.has_value() && gs_w13_opt->defined()) { g13c = gs_w13_opt->contiguous(); p13 = f32_ptr(g13c); }
    if (gs_w2_opt.has_value()  && gs_w2_opt->defined())  { g2c  = gs_w2_opt->contiguous();  p2  = f32_ptr(g2c); }
    hipStream_t st = cur_stream();
    bool use_pertok = (gscale_x <= 0.0);
    if (use_pertok) {
        rdna4::quantize_nvfp4_pertoken_1x16(bf16_ptr(Xc), u8_mut_ptr(X_fp4), u8_mut_ptr(sX), f32_mut_ptr(sXtok), M, K, 0, st);
    } else {
        rdna4::quantize_nvfp4_1x16(bf16_ptr(Xc), u8_mut_ptr(X_fp4), u8_mut_ptr(sX), M, K, (float)gscale_x, 0, st);
    }
    const float* sx_tok_p = use_pertok ? f32_ptr(sXtok) : nullptr;
    const float* sh_tok_p = use_pertok ? f32_ptr(sHtok) : nullptr;
    float gx_eff = use_pertok ? 1.0f : (float)gscale_x;
    float gh_eff = use_pertok ? 1.0f : (float)gscale_h;

    if (M >= 2 && M <= 8 && M * TOPK <= 128) {
        int tot = M * TOPK;
        auto d_num  = torch::empty({1}, opts_i32);
        auto d_uexp = torch::empty({tot}, opts_i32);
        auto d_ucnt = torch::empty({tot}, opts_i32);
        auto d_umk  = torch::empty({tot * 8}, opts_i32);
        auto Y_f32  = torch::empty({M, K}, opts_f32);
        rdna4::moe_group_active_experts(ids.data_ptr<int32_t>(), d_num.data_ptr<int32_t>(),
                                        d_uexp.data_ptr<int32_t>(), d_ucnt.data_ptr<int32_t>(),
                                        d_umk.data_ptr<int32_t>(), M, TOPK, st);
        rdna4::moe_spec_w13_swiglu_nvfp4(u8_ptr(X_fp4), u8_ptr(sX), d_num.data_ptr<int32_t>(),
                                         d_uexp.data_ptr<int32_t>(), d_ucnt.data_ptr<int32_t>(), d_umk.data_ptr<int32_t>(),
                                         u8_ptr(W13_fp4), u8_ptr(sW13), p13, bf16_mut_ptr(H),
                                         M, TOPK, N, K, gx_eff, st, sx_tok_p, (float)gate_cap, (float)up_cap);
        if (use_pertok) {
            rdna4::quantize_nvfp4_pertoken_1x16(bf16_ptr(H), u8_mut_ptr(H_fp4), u8_mut_ptr(sH), f32_mut_ptr(sHtok), tot, N, 0, st);
        } else {
            rdna4::quantize_nvfp4_1x16(bf16_ptr(H), u8_mut_ptr(H_fp4), u8_mut_ptr(sH), tot, N, (float)gscale_h, 0, st);
        }
        rdna4::moe_spec_w2_accum_nvfp4(u8_ptr(H_fp4), u8_ptr(sH), d_num.data_ptr<int32_t>(),
                                       d_uexp.data_ptr<int32_t>(), d_ucnt.data_ptr<int32_t>(), d_umk.data_ptr<int32_t>(),
                                       f32_ptr(wts), u8_ptr(W2_fp4), u8_ptr(sW2), p2,
                                       f32_mut_ptr(Y_f32), bf16_mut_ptr(Y), M, TOPK, K, N, gh_eff, st, sh_tok_p);
    } else {
        rdna4::moe_decode_w13_swiglu_nvfp4(u8_ptr(X_fp4), u8_ptr(sX), ids.data_ptr<int32_t>(), u8_ptr(W13_fp4), u8_ptr(sW13), p13, bf16_mut_ptr(H), M, TOPK, N, K, gx_eff, st, sx_tok_p, (float)gate_cap, (float)up_cap);
        if (use_pertok) {
            rdna4::quantize_nvfp4_pertoken_1x16(bf16_ptr(H), u8_mut_ptr(H_fp4), u8_mut_ptr(sH), f32_mut_ptr(sHtok), M * TOPK, N, 0, st);
        } else {
            rdna4::quantize_nvfp4_1x16(bf16_ptr(H), u8_mut_ptr(H_fp4), u8_mut_ptr(sH), M * TOPK, N, (float)gscale_h, 0, st);
        }
        rdna4::moe_decode_w2_accum_nvfp4(u8_ptr(H_fp4), u8_ptr(sH), ids.data_ptr<int32_t>(), f32_ptr(wts), u8_ptr(W2_fp4), u8_ptr(sW2), p2, bf16_mut_ptr(Y), M, TOPK, K, N, gh_eff, st, sh_tok_p);
    }
    return Y;
}

torch::Tensor moe_decode_mxfp8_op(
    torch::Tensor X_bf16, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor W13_fp8, torch::Tensor sW13,
    torch::Tensor W2_fp8, torch::Tensor sW2,
    double gate_cap, double up_cap) {
    auto Xc = X_bf16.contiguous();
    auto ids = topk_ids.to(torch::kInt32).contiguous();
    auto wts = topk_weights.to(torch::kFloat32).contiguous();
    int M = (int)Xc.size(0), K = (int)Xc.size(1), TOPK = (int)ids.size(1);
    int N = (int)W13_fp8.size(1) / 2;
    auto opts_u8   = torch::TensorOptions().dtype(torch::kUInt8).device(Xc.device());
    auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(Xc.device());
    auto opts_f32  = torch::TensorOptions().dtype(torch::kFloat32).device(Xc.device());
    auto opts_i32  = torch::TensorOptions().dtype(torch::kInt32).device(Xc.device());
    auto X_fp8 = torch::empty({M, K}, opts_u8);
    auto sX    = torch::empty({M, K / 32}, opts_u8);
    auto H     = torch::empty({M * TOPK, N}, opts_bf16);
    auto H_fp8 = torch::empty({M * TOPK, N}, opts_u8);
    auto sH    = torch::empty({M * TOPK, N / 32}, opts_u8);
    auto Y     = torch::empty({M, K}, opts_bf16);
    hipStream_t st = cur_stream();
    rdna4::quantize_mxfp8_1x32(bf16_ptr(Xc), u8_mut_ptr(X_fp8), u8_mut_ptr(sX), M, K, st);
    if (M >= 2 && M <= 8 && M * TOPK <= 128) {
        int tot = M * TOPK;
        auto d_num  = torch::empty({1}, opts_i32);
        auto d_uexp = torch::empty({tot}, opts_i32);
        auto d_ucnt = torch::empty({tot}, opts_i32);
        auto d_umk  = torch::empty({tot * 8}, opts_i32);
        auto Y_f32  = torch::empty({M, K}, opts_f32);
        rdna4::moe_group_active_experts(ids.data_ptr<int32_t>(), d_num.data_ptr<int32_t>(),
                                        d_uexp.data_ptr<int32_t>(), d_ucnt.data_ptr<int32_t>(),
                                        d_umk.data_ptr<int32_t>(), M, TOPK, st);
        rdna4::moe_spec_w13_swiglu_mxfp8(u8_ptr(X_fp8), u8_ptr(sX), d_num.data_ptr<int32_t>(),
                                         d_uexp.data_ptr<int32_t>(), d_ucnt.data_ptr<int32_t>(), d_umk.data_ptr<int32_t>(),
                                         u8_ptr(W13_fp8), u8_ptr(sW13), bf16_mut_ptr(H), M, TOPK, N, K, st, (float)gate_cap, (float)up_cap);
        rdna4::quantize_mxfp8_1x32(bf16_ptr(H), u8_mut_ptr(H_fp8), u8_mut_ptr(sH), tot, N, st);
        rdna4::moe_spec_w2_accum_mxfp8(u8_ptr(H_fp8), u8_ptr(sH), d_num.data_ptr<int32_t>(),
                                       d_uexp.data_ptr<int32_t>(), d_ucnt.data_ptr<int32_t>(), d_umk.data_ptr<int32_t>(),
                                       f32_ptr(wts), u8_ptr(W2_fp8), u8_ptr(sW2),
                                       f32_mut_ptr(Y_f32), bf16_mut_ptr(Y), M, TOPK, K, N, st);
    } else {
        rdna4::moe_decode_w13_swiglu_mxfp8(u8_ptr(X_fp8), u8_ptr(sX), ids.data_ptr<int32_t>(), u8_ptr(W13_fp8), u8_ptr(sW13), bf16_mut_ptr(H), M, TOPK, N, K, st, (float)gate_cap, (float)up_cap);
        rdna4::quantize_mxfp8_1x32(bf16_ptr(H), u8_mut_ptr(H_fp8), u8_mut_ptr(sH), M * TOPK, N, st);
        rdna4::moe_decode_w2_accum_mxfp8(u8_ptr(H_fp8), u8_ptr(sH), ids.data_ptr<int32_t>(), f32_ptr(wts), u8_ptr(W2_fp8), u8_ptr(sW2), bf16_mut_ptr(Y), M, TOPK, K, N, st);
    }
    return Y;
}

} // anonymous namespace

PYBIND11_MODULE(_rdna4_ops, m) {
    m.doc() = "Zero-Spill RDNA 4 (gfx1200) HIP/ROCm Kernel Engine for PyTorch";
    m.def("quantize_act_deepgemm_fp8", &quantize_act_deepgemm_fp8,
          py::arg("X"), py::arg("had_size") = 0);
    m.def("quantize_weight_deepgemm_fp8", &quantize_weight_deepgemm_fp8,
          py::arg("W"), py::arg("had_size") = 0);
    m.def("quantize_nvfp4", &quantize_nvfp4,
          py::arg("X"), py::arg("global_scale") = 1.0, py::arg("had_size") = 0);
    m.def("quantize_nvfp4_pertoken", &quantize_nvfp4_pertoken,
          py::arg("X"), py::arg("had_size") = 128);
    m.def("swiglu_quant_nvfp4_pertoken", &swiglu_quant_nvfp4_pertoken_op,
          py::arg("GU"), py::arg("had_size") = 128, py::arg("act_id") = 1);
    m.def("adaln_quant_nvfp4_pertoken", &adaln_quant_nvfp4_pertoken_op,
          py::arg("H"), py::arg("mod_sc"), py::arg("delta") = py::none(),
          py::arg("gate") = py::none(), py::arg("eps") = 1e-6, py::arg("had_size") = 128);
    m.def("fwht_inplace", &fwht_inplace,
          py::arg("X"), py::arg("had_size") = 128);
    m.def("swiglu_quant_deepgemm_fp8", &swiglu_quant_deepgemm_fp8,
          py::arg("GU"), py::arg("had_size") = 128, py::arg("act_id") = 1);
    m.def("adaln_quant_deepgemm_fp8", &adaln_quant_deepgemm_fp8_op,
          py::arg("H"), py::arg("mod_sc"), py::arg("delta") = py::none(),
          py::arg("gate") = py::none(), py::arg("eps") = 1e-6);
    m.def("gated_residual_add_bf16", &gated_residual_add_bf16_op,
          py::arg("H"), py::arg("delta"), py::arg("gate"));

    m.def("gemm_bf16", &gemm_bf16_op, py::arg("A"), py::arg("B"));
    m.def("gemm_deepgemm_fp8", &gemm_deepgemm_fp8_op,
          py::arg("A_fp8"), py::arg("scaleA"), py::arg("W_fp8"), py::arg("scaleW"),
          py::arg("bias") = py::none(), py::arg("act_id") = 0);
    m.def("gemm_adaln_residual_deepgemm_fp8", &gemm_adaln_residual_deepgemm_fp8_op,
          py::arg("A_fp8"), py::arg("scaleA"), py::arg("W_fp8"), py::arg("scaleW"),
          py::arg("bias") = py::none(), py::arg("gate") = py::none(),
          py::arg("residual"), py::arg("gate_mode") = 1);
    m.def("gemm_swiglu_deepgemm_fp8", &gemm_swiglu_deepgemm_fp8_op,
          py::arg("X_fp8"), py::arg("scaleX"), py::arg("Wg_fp8"), py::arg("scaleWg"),
          py::arg("Wu_fp8"), py::arg("scaleWu"), py::arg("had_size") = 0, py::arg("act_id") = 1);
    m.def("gemm_nvfp4", &gemm_nvfp4_op,
          py::arg("A_fp4"), py::arg("scaleA"), py::arg("W_fp4"), py::arg("scaleW"),
          py::arg("bias") = py::none(), py::arg("global_scale") = 1.0,
          py::arg("scaleA_tok") = py::none());

    m.def("flash_attention_bf16", &flash_attention_bf16_op,
          py::arg("Q"), py::arg("K"), py::arg("V"),
          py::arg("causal") = false, py::arg("sm_scale") = 0.0);
    m.def("sage_attention_bf16", &sage_attention_bf16_op,
          py::arg("Q"), py::arg("K"), py::arg("V"),
          py::arg("causal") = false, py::arg("sm_scale") = 0.0,
          py::arg("k_smooth") = true, py::arg("had_128") = true,
          py::arg("v_per_block") = false, py::arg("fp8_qk") = false);
    m.def("qkv_sage_prep_deepgemm_fp8", &qkv_sage_prep_deepgemm_fp8_op,
          py::arg("X_fp8"), py::arg("scaleX"), py::arg("W_qkv_fp8"), py::arg("scaleW"),
          py::arg("q_norm_w") = py::none(), py::arg("k_norm_w") = py::none(),
          py::arg("cos_table"), py::arg("sin_table"),
          py::arg("q_cols"), py::arg("k_cols"), py::arg("eps") = 1e-6,
          py::arg("had_128") = true, py::arg("fp8_qk") = false,
          py::arg("K_buf") = py::none(), py::arg("sK_buf") = py::none(),
          py::arg("V_buf") = py::none(), py::arg("sV_buf") = py::none(),
          py::arg("kv_prefix") = 0);
    m.def("sage_attention_prequant", &sage_attention_prequant_op,
          py::arg("Q_q"), py::arg("sQ"), py::arg("K_q"), py::arg("sK"),
          py::arg("V_fp8"), py::arg("sV"),
          py::arg("causal") = false, py::arg("sm_scale") = 0.0,
          py::arg("v_per_block") = true, py::arg("fp8_qk") = false);
    m.def("sage_attention_prequant_bshd_fp8", &sage_attention_prequant_bshd_fp8_op,
          py::arg("Q_q"), py::arg("sQ"), py::arg("K_q"), py::arg("sK"),
          py::arg("V_fp8"), py::arg("sV"),
          py::arg("causal") = false, py::arg("sm_scale") = 0.0,
          py::arg("v_per_block") = true, py::arg("fp8_qk") = false);
    m.def("sage_prep_kv_prequant", &sage_prep_kv_prequant_op,
          py::arg("K"), py::arg("V"),
          py::arg("had_128") = true, py::arg("fp8_qk") = false);

    m.def("vae_groupnorm_silu", &vae_groupnorm_silu_op,
          py::arg("X"), py::arg("gamma") = py::none(), py::arg("beta") = py::none(),
          py::arg("residual") = py::none(), py::arg("num_groups") = 32,
          py::arg("eps") = 1e-6, py::arg("fuse_silu") = true);
    m.def("vae_rmsnorm_silu", &vae_rmsnorm_silu_op,
          py::arg("X"), py::arg("gamma") = py::none(), py::arg("bias") = py::none(),
          py::arg("eps") = 1e-12, py::arg("fuse_silu") = true);

    m.def("quantize_mxfp8", &quantize_mxfp8_op, py::arg("X"));
    m.def("moe_decode_nvfp4", &moe_decode_nvfp4_op,
          py::arg("X_bf16"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("W13_fp4"), py::arg("sW13"), py::arg("gs_w13") = py::none(),
          py::arg("W2_fp4"), py::arg("sW2"), py::arg("gs_w2") = py::none(),
          py::arg("gscale_x") = 0.0, py::arg("gscale_h") = 0.0,
          py::arg("gate_cap") = 0.0, py::arg("up_cap") = 0.0);
    m.def("moe_decode_mxfp8", &moe_decode_mxfp8_op,
          py::arg("X_bf16"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("W13_fp8"), py::arg("sW13"), py::arg("W2_fp8"), py::arg("sW2"),
          py::arg("gate_cap") = 0.0, py::arg("up_cap") = 0.0);
}
