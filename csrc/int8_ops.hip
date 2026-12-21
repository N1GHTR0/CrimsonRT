// PyTorch bindings for the INT8 engine (L18, L19)
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include "rdna4/19_int8_transposed_attention.hpp"
namespace {
using T = torch::Tensor;
using TT = std::tuple<T, T>;
using Opt = c10::optional<T>;
hipStream_t stream() { return c10::hip::getCurrentHIPStream().stream(); }
uint16_t* bf(const T& t) { return (uint16_t*)t.data_ptr(); }
uint8_t* u8(const T& t) { return (uint8_t*)t.data_ptr(); }
float* fl(const T& t) { return (float*)t.data_ptr(); }
T make(const T& like, at::IntArrayRef shape, torch::ScalarType type) {
    return torch::empty(shape, torch::TensorOptions().dtype(type).device(like.device()));
}
void check_bf16(const T& x, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, name,
                " must be a contiguous BF16 tensor on the GPU");
}
void check_gemm(const T& A, const T& sA, const T& W, const T& sW) {
    const int64_t K = A.size(1), N = sW.size(0);
    TORCH_CHECK(A.dim() == 2 && sA.dim() == 1 && A.size(0) == (sA.size(0) + 255) / 256 * 256,
                "A and sA must come from int8_quantize_act or int8_adaln_quantize");
    TORCH_CHECK(N % 256 == 0 && K % 128 == 0 && W.numel() == N * K && W.scalar_type() == torch::kUInt8 &&
                    sW.scalar_type() == torch::kFloat32,
                "weight must come from pack_int8_weight, N a multiple of 256");
}
TT new_act(const T& x, int64_t M, int64_t K) {
    return {make(x, {(M + 255) / 256 * 256, K}, torch::kUInt8), make(x, {M}, torch::kFloat32)};
}
TT quantize_act(T X) {
    check_bf16(X, "X");
    const int64_t K = X.size(-1), M = X.numel() / K;
    auto [A, s] = new_act(X, M, K);
    TORCH_CHECK(rdna4::int8_quantize_act(bf(X), u8(A), fl(s), M, K, stream()),
                "K must be a multiple of 256, at most 16384");
    return {A, s};
}
TT adaln_quantize(T H, T scale, double eps) {
    check_bf16(H, "H");
    check_bf16(scale, "scale");
    const int64_t K = H.size(-1), M = H.numel() / K;
    TORCH_CHECK(K == 4096 && scale.numel() == K, "only K = 4096 is compiled");
    auto [A, s] = new_act(H, M, K);
    rdna4::int8_adaln_quantize_k4096(bf(H), bf(scale), u8(A), fl(s), M, (float)eps, stream());
    return {A, s};
}
void check_f32(const T& x, int64_t n, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32 && x.numel() == n, name,
                " must be a contiguous FP32 tensor on the GPU with one value per channel");
}
TT rms_quantize(T H, T mul, double eps) {
    check_bf16(H, "H");
    const int64_t K = H.size(-1), M = H.numel() / K;
    check_f32(mul, K, "mul");
    auto [A, s] = new_act(H, M, K);
    TORCH_CHECK(rdna4::int8_rms_quantize(bf(H), fl(mul), u8(A), fl(s), M, K, (float)eps, stream()),
                "K must be a multiple of 256, at most 8192");
    return {A, s};
}
std::vector<T> resnorm_quantize(T X, T D, T coef, Opt mul, double eps) {
    check_bf16(X, "x");
    check_bf16(D, "delta");
    const int64_t K = X.size(-1), M = X.numel() / K;
    TORCH_CHECK(D.numel() == X.numel(), "x and delta must have the same shape");
    check_f32(coef, K, "coef");
    std::vector<T> out;
    if (mul) {
        check_f32(*mul, K, "mul");
        auto [A, s] = new_act(X, M, K);
        out = {A, s};
    }
    TORCH_CHECK(
        rdna4::int8_resnorm_quantize(bf(X), bf(D), fl(coef), mul ? fl(*mul) : nullptr, mul ? u8(out[0]) : nullptr,
                                     mul ? fl(out[1]) : nullptr, M, K, (float)eps, stream()),
        "K must be a multiple of 256, at most 8192");
    return out;
}
T gemm(T A, T sA, T W, T sW, bool swiglu) {
    check_gemm(A, sA, W, sW);
    const int64_t M = sA.size(0), K = A.size(1), N = sW.size(0);
    T C = make(A, {M, swiglu ? N / 2 : N}, torch::kBFloat16);
    if (swiglu)
        rdna4::int8_gemm_swiglu(u8(A), fl(sA), u8(W), fl(sW), bf(C), M, N, K, stream());
    else
        rdna4::int8_gemm(u8(A), fl(sA), u8(W), fl(sW), bf(C), M, N, K, stream());
    return C;
}
T gemm_residual(T A, T sA, T W, T sW, T residual, T gate, Opt out) {
    check_gemm(A, sA, W, sW);
    check_bf16(residual, "residual");
    check_bf16(gate, "gate");
    const int64_t M = sA.size(0), K = A.size(1), N = sW.size(0);
    TORCH_CHECK(residual.numel() == M * N && gate.numel() == N, "residual must be [M, N] and gate [N]");
    T C = out ? *out : torch::empty_like(residual);
    check_bf16(C, "out");
    TORCH_CHECK(C.numel() == M * N);
    rdna4::int8_gemm_residual(u8(A), fl(sA), u8(W), fl(sW), bf(residual), bf(gate), bf(C), M, N, K, stream());
    return C;
}
std::vector<T> gemm_qkv(T A, T sA, T Wqk, T sWqk, T Wv, T sWv, T q_norm, T k_norm, T cos_t, T sin_t, int64_t H,
                        double eps) {
    check_gemm(A, sA, Wqk, sWqk);
    check_gemm(A, sA, Wv, sWv);
    check_bf16(q_norm, "q_norm");
    check_bf16(k_norm, "k_norm");
    const int64_t M = sA.size(0), K = A.size(1);
    TORCH_CHECK(M % 64 == 0 && H % 2 == 0 && sWqk.size(0) == 2 * H * 128 && sWv.size(0) == H * 128,
                "needs M % 64 == 0 and an even number of 128-dim heads");
    for (const T& t : {cos_t, sin_t})
        TORCH_CHECK(t.is_contiguous() && t.scalar_type() == torch::kFloat32 && t.numel() == M * 64,
                    "RoPE tables must be contiguous FP32 [M, 64]");
    TORCH_CHECK(q_norm.numel() == 128 && k_norm.numel() == 128);
    T Q = make(A, {H, M, 128}, torch::kUInt8), Kq = make(A, {H, M, 128}, torch::kUInt8),
      V = make(A, {H, 128, M}, torch::kUInt8);
    T sQ = make(A, {H, M}, torch::kFloat32), sK = make(A, {H, M / 16}, torch::kFloat32),
      sV = make(A, {H, M / 64}, torch::kFloat32);
    rdna4::int8_gemm_qkv(u8(A), fl(sA), u8(Wqk), fl(sWqk), u8(Wv), fl(sWv), bf(q_norm), bf(k_norm), fl(cos_t),
                         fl(sin_t), u8(Q), fl(sQ), u8(Kq), fl(sK), u8(V), fl(sV), H, M, K, (float)eps, stream());
    return {Q, sQ, Kq, sK, V, sV};
}
TT prep_q(T q) {
    check_bf16(q, "q");
    TORCH_CHECK(q.dim() == 3 && q.size(2) == 128, "q must be [H, S, 128]");
    const int64_t H = q.size(0), S = q.size(1);
    T Q = make(q, {H, S, 128}, torch::kUInt8), s = make(q, {H, S}, torch::kFloat32);
    rdna4::int8_attention_prep_q(bf(q), u8(Q), fl(s), H, S, stream());
    return {Q, s};
}
std::vector<T> prep_kv(T k, T v, bool per_token) {
    check_bf16(k, "k");
    check_bf16(v, "v");
    TORCH_CHECK(k.dim() == 3 && k.size(2) == 128 && k.sizes() == v.sizes(), "k and v must be [H, S, 128]");
    const int64_t H = k.size(0), S = k.size(1), SP = (S + 63) / 64 * 64;
    TORCH_CHECK(per_token || S == SP, "the tile-scaled operand needs S % 64 == 0");
    T K = make(k, {H, SP, 128}, torch::kUInt8), V = make(k, {H, 128, SP}, torch::kUInt8),
      sK = make(k, {H, SP / 16}, torch::kFloat32);
    T sV = make(k, {per_token ? 2 * H : H, per_token ? SP : SP / 64}, torch::kFloat32);
    rdna4::int8_attention_prep_kv(bf(k), bf(v), u8(K), fl(sK), u8(V), fl(sV), H, S, per_token, stream());
    return {K, sK, V, sV};
}
T attention(T Q, T sQ, std::vector<T> image, std::vector<T> text, bool token_major) {
    TORCH_CHECK(
        (image.empty() || image.size() == 4) && (text.empty() || text.size() == 4) && image.size() + text.size() > 0,
        "image and text are the lists returned by prep_kv");
    const int64_t H = Q.size(0), S = Q.size(1), M = image.empty() ? 0 : image[0].size(1),
                  TP = text.empty() ? 0 : text[0].size(1);
    TORCH_CHECK(text.empty() || text[3].size(0) == 2 * H, "text must use per_token scales");
    T O = token_major ? make(Q, {S, H * 128}, torch::kBFloat16) : make(Q, {H, S, 128}, torch::kBFloat16);
    auto p = [](std::vector<T>& a, int i) -> void* { return a.empty() ? nullptr : a[i].data_ptr(); };
    rdna4::int8_attention(u8(Q), fl(sQ), (uint8_t*)p(image, 0), (float*)p(image, 1), (uint8_t*)p(image, 2),
                          (float*)p(image, 3), (uint8_t*)p(text, 0), (float*)p(text, 1), (uint8_t*)p(text, 2),
                          (float*)p(text, 3), bf(O), H, S, M, TP, token_major, stream());
    return O;
}
}  // namespace
PYBIND11_MODULE(_int8_ops, m) {
    namespace py = pybind11;
    m.def("quantize_act", &quantize_act, py::arg("x"));
    m.def("adaln_quantize", &adaln_quantize, py::arg("h"), py::arg("scale"), py::arg("eps") = 1e-6);
    m.def("rms_quantize", &rms_quantize, py::arg("h"), py::arg("mul"), py::arg("eps") = 1e-5);
    m.def("resnorm_quantize", &resnorm_quantize, py::arg("x"), py::arg("delta"), py::arg("coef"),
          py::arg("mul") = py::none(), py::arg("eps") = 1e-5);
    m.def("gemm", &gemm, py::arg("A"), py::arg("sA"), py::arg("W"), py::arg("sW"), py::arg("swiglu") = false);
    m.def("gemm_residual", &gemm_residual, py::arg("A"), py::arg("sA"), py::arg("W"), py::arg("sW"),
          py::arg("residual"), py::arg("gate"), py::arg("out") = py::none());
    m.def("gemm_qkv", &gemm_qkv, py::arg("A"), py::arg("sA"), py::arg("Wqk"), py::arg("sWqk"), py::arg("Wv"),
          py::arg("sWv"), py::arg("q_norm"), py::arg("k_norm"), py::arg("cos"), py::arg("sin"), py::arg("heads"),
          py::arg("eps") = 1e-6);
    m.def("prep_q", &prep_q, py::arg("q"));
    m.def("prep_kv", &prep_kv, py::arg("k"), py::arg("v"), py::arg("per_token") = false);
    m.def("attention", &attention, py::arg("Q"), py::arg("sQ"), py::arg("image"), py::arg("text"),
          py::arg("token_major") = false);
}
