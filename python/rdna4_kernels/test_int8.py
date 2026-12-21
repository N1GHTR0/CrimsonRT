"""Accuracy and determinism tests of the INT8 engine (L18, L19) against FP32 math. Needs an RDNA 4 GPU.

    python python/rdna4_kernels/test_int8.py
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdna4_kernels import _int8_ops as i8  # noqa: E402
from rdna4_kernels.int8 import Int8Linear, hadamard256, int8_attention, pack_int8_weight  # noqa: E402

torch.set_grad_enabled(False)
D = "cuda"
failed = 0


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def check(name, value, limit):
    global failed
    ok = math.isfinite(value) and value < limit
    failed += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name:58s} {value:.4f} (limit {limit})", flush=True)


def randn(*shape, scale=1.0):
    return (torch.randn(*shape, device=D) * scale).bfloat16()


def unpack(a, s, m, k):
    a = a.view(torch.int8).view(-1, k // 64, 256, 64).transpose(1, 2).reshape(-1, k)[:m].float() * s[:, None]
    return (a.reshape(-1, k // 256, 256) @ hadamard256(D)).reshape(m, k)


def exact_attention(q, k, v):
    return torch.stack([torch.softmax(a.float() @ b.float().T / math.sqrt(128), -1) @ c.float() for a, b, c in zip(q, k, v)])


torch.manual_seed(0)
print("Linear")
for m, n, k in [(1, 256, 256), (257, 256, 256), (1000, 768, 512), (300, 512, 3840), (4140, 4096, 4096), (4096, 4096, 12288)]:
    w, x = randn(n, k, scale=0.02), torch.randn(m, k, device=D)
    x[:, torch.randperm(k, device=D)[:max(1, k // 512)]] *= 15
    x = x.bfloat16()
    check(f"M={m} N={n} K={k}, outlier channels", rel(Int8Linear(w)(x), x.float() @ w.float().T), 0.02)

print("Fused epilogues")
for m in (44, 4096):
    h, scale, gate = randn(m, 4096), randn(4096, scale=0.5), randn(4096, scale=0.5)
    a = i8.adaln_quantize(h, scale)
    ref = F.layer_norm(h.float(), (4096,), eps=1e-6) * (1 + scale.float())
    check(f"AdaLN + quantize, M={m}", rel(unpack(*a, m, 4096), ref), 0.02)
    g, u, w = randn(512, 4096, scale=0.02), randn(512, 4096, scale=0.02), randn(4096, 4096, scale=0.02)
    packed = pack_int8_weight(torch.stack([g.view(-1, 32, 4096), u.view(-1, 32, 4096)], 1).reshape(-1, 4096))
    check(f"GEMM + SwiGLU, M={m}", rel(i8.gemm(*a, *packed, True), F.silu(ref @ g.float().T) * (ref @ u.float().T)), 0.03)
    check(f"GEMM + gated residual, M={m}", rel(i8.gemm_residual(*a, *pack_int8_weight(w), h, gate),
                                             h.float() + torch.tanh(gate.float()) * (ref @ w.float().T)), 0.02)

print("QKV -> attention")
H, M = 32, 1024
x, ws, norms = randn(M, 4096), [randn(4096, 4096, scale=0.02) for _ in range(3)], [(1 + 0.2 * torch.randn(128, device=D)).bfloat16() for _ in range(2)]
ang = torch.rand(M, 64, device=D) * 2 * math.pi
q, k, v = [(x.float() @ w.float().T).view(M, H, 128) for w in ws]


def norm_rope(t, w):
    t = (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).view(M, H, 64, 2)
    return torch.view_as_real(torch.view_as_complex(t.contiguous()) * torch.polar(torch.ones_like(ang), ang)[:, None]).flatten(2)


q, k, v = [t.transpose(0, 1) for t in (norm_rope(q, norms[0]), norm_rope(k, norms[1]), v)]
p = i8.gemm_qkv(*i8.quantize_act(x), *pack_int8_weight(torch.cat(ws[:2])), *pack_int8_weight(ws[2]), *norms, ang.cos(), ang.sin(), H)
out = i8.attention(p[0], p[1], p[2:], [], True)
check("fused QKV + QK-norm + RoPE + attention", rel(out.view(M, H, 128).transpose(0, 1), exact_attention(q, k, v)), 0.04)

print("Attention")
for s_q, s_k, text in [(1024, 1024, 0), (4096, 4140, 44), (300, 77, 77), (64, 1, 1), (129, 1025, 1025)]:
    q, k, v = randn(4, s_q, 128), randn(4, s_k, 128), randn(4, s_k, 128)
    check(f"S_q={s_q} S_k={s_k} text={text}", rel(int8_attention(q, k, v, text), exact_attention(q, k, v)), 0.03)
# Attention sinks: two text tokens take most of the attention and have values ~20x smaller than everything else.
q, k, v = torch.randn(4, 1024, 128, device=D), torch.randn(4, 1064, 128, device=D), torch.randn(4, 1064, 128, device=D)
d = F.normalize(torch.randn(4, 1, 128, device=D), dim=-1) * math.sqrt(128)
q, v[:, 5:7] = q + d, v[:, 5:7] * 0.05
k[:, 5:7] += d * 1.2
q, k, v = [t.bfloat16() for t in (q, k, v)]
check("small-V attention sinks in the text", rel(int8_attention(q, k, v, 40), exact_attention(q, k, v)), 0.03)

print("RMSNorm blocks with a post-norm residual (Z-Image), K = 3840 and widths that are not a multiple of 2048")


def post_norm_checks(k, m):
    h, d = randn(m, k, scale=3.0) * torch.rand(m, 1, device=D).bfloat16(), randn(m, k, scale=5.0)
    mul, coef = torch.randn(k, device=D) * 0.5 + 1, torch.randn(k, device=D) * 0.3
    check(f"RMSNorm * mul + quantize, M={m} K={k}", rel(unpack(*i8.rms_quantize(h, mul, 1e-5), m, k), F.rms_norm(h.float(), (k,), None, 1e-5) * mul), 0.02)
    x, ref = h.clone(), (h.float() + coef * F.rms_norm(d.float(), (k,), None, 1e-5)).bfloat16()
    a = i8.resnorm_quantize(x, d, coef, mul, 1e-5)
    check(f"post-norm residual in place, M={m} K={k}", rel(x, ref), 1e-4)
    check(f"next pre-norm + quantize from it, M={m} K={k}", rel(unpack(*a, m, k), F.rms_norm(x.float(), (k,), None, 1e-5) * mul), 0.02)
    y = h.clone()
    check(f"residual only: differs from the fused call, M={m} K={k}", float(len(i8.resnorm_quantize(y, d, coef, None, 1e-5)) + (not torch.equal(x, y))), 0.5)


for size in ((3840, 4128), (3840, 33), (1024, 300), (4096, 256)):
    post_norm_checks(*size)


def wide_gemm_check():
    x, w = randn(4128, 3840), randn(11520, 3840, scale=0.02)
    check("GEMM M=4128 N=11520 K=3840", rel(Int8Linear(w)(x), x.float() @ w.float().T), 0.02)


wide_gemm_check()

print("Determinism")
first = [t.clone() for t in p]
runs = sum(any(not torch.equal(a, b) for a, b in zip(first, i8.gemm_qkv(*i8.quantize_act(x), *pack_int8_weight(torch.cat(ws[:2])), *pack_int8_weight(ws[2]), *norms, ang.cos(), ang.sin(), H))) for _ in range(50))
check("fused QKV: runs that differ, of 50", runs, 1)
q, k, v = randn(24, 4096, 128), randn(24, 4140, 128), randn(24, 4140, 128)
o = int8_attention(q, k, v, 44)
check("attention: runs that differ, of 100", sum(not torch.equal(o, int8_attention(q, k, v, 44)) for _ in range(100)), 1)
print("FAILED" if failed else "ALL PASSED")
sys.exit(bool(failed))
