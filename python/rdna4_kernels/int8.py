"""INT8 engine for Qwen-Image 2.1 (L18 fused GEMM, L19 transposed attention).

Every stage of an image block runs on register values inside five launches:
  AdaLN + H256 + INT8 -> GEMM(QKV) + QK-norm + RoPE + H64 + INT8 -> attention -> GEMM + gated residual
  -> AdaLN + H256 + INT8 -> GEMM(gate, up) + SwiGLU -> GEMM + gated residual
"""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _int8_ops as _i8
from .qwen_image_21 import RDNA4QwenImage21AttnProcessor

_HADAMARD = {}


def hadamard256(device) -> torch.Tensor:
    """Orthonormal 256 x 256 Sylvester Hadamard matrix."""
    key = str(device)
    if key not in _HADAMARD:
        h = torch.ones(1, 1, device=device)
        while h.shape[0] < 256:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HADAMARD[key] = h / 16
    return _HADAMARD[key]


@torch.no_grad()
def pack_int8_weight(w: torch.Tensor):
    """[N, K] weight -> (INT8 rotated by H256 in [N / 256][K / 64][256][64] order, one FP32 scale per output channel)."""
    n, k = w.shape
    if n % 256 or k % 256:
        raise ValueError(f"INT8 weights need both dimensions divisible by 256, got {n} x {k}")
    h = hadamard256(w.device)
    r = torch.empty(n, k, device=w.device)
    for i in range(0, n, 2048):
        r[i:i + 2048] = (w[i:i + 2048].float().reshape(-1, k // 256, 256) @ h).reshape(-1, k)
    s = r.abs().amax(1).clamp_min(1e-12) / 127
    q = (r / s[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q.view(n // 256, 256, k // 64, 64).transpose(1, 2).contiguous().view(torch.uint8).reshape(-1), s


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).contiguous()


class Int8Linear(nn.Module):
    """Bias-free linear: BF16 in and out, INT8 weights and activations. Both dimensions must be multiples of 256."""

    def __init__(self, *weights: torch.Tensor):
        super().__init__()
        w = torch.cat([x.data.to("cuda", torch.bfloat16) for x in weights])
        self.out_features, self.in_features = w.shape
        packed, scale = pack_int8_weight(w)
        self.register_buffer("w", packed)
        self.register_buffer("sw", scale)

    def raw(self, a, sa):
        return _i8.gemm(a, sa, self.w, self.sw)

    def residual(self, x, residual, gate, out=None):
        """residual + tanh(gate) * self(x)"""
        return _i8.gemm_residual(*_i8.quantize_act(x), self.w, self.sw, residual, gate, out)

    def forward(self, x):
        return self.raw(*_i8.quantize_act(_bf16(x))).view(*x.shape[:-1], self.out_features).to(x.dtype)


class Int8QKV(nn.Module):
    def __init__(self, q, k, v):
        super().__init__()
        self.qk, self.v = Int8Linear(q, k), Int8Linear(v)

    def forward(self, x):
        a = _i8.quantize_act(_bf16(x))
        qk = self.qk.raw(*a).view(*x.shape[:-1], -1)
        return (*qk.chunk(2, -1), self.v.raw(*a).view(*x.shape[:-1], -1))


class Int8SwiGLU(nn.Module):
    def __init__(self, gate, up, down):
        super().__init__()
        g, u = [w.data.to("cuda", torch.bfloat16) for w in (gate, up)]
        k = g.shape[1]
        # 32 gate rows, then their 32 up rows: both halves of a product end up in the same lane.
        self.gate_up = Int8Linear(torch.stack([g.view(-1, 32, k), u.view(-1, 32, k)], 1).reshape(-1, k))
        self.down = Int8Linear(down)

    def hidden(self, a, sa):
        return _i8.gemm(a, sa, self.gate_up.w, self.gate_up.sw, True)

    def residual(self, a, sa, residual, gate, out=None):
        return self.down.residual(self.hidden(a, sa), residual, gate, out)

    def forward(self, x):
        return self.down(self.hidden(*_i8.quantize_act(_bf16(x)))).view(x.shape).to(x.dtype)


def int8_attention(q, k, v, text_tokens: int = 0) -> torch.Tensor:
    """Non-causal INT8 attention on BF16 [H, S, 128] inputs.

    The first `text_tokens` keys get one V scale each; the rest share a scale per 64 tokens and must be a multiple of 64.
    Give text (or any tokens that can be attention sinks) the per-token path.
    """
    n = text_tokens if (k.shape[1] - text_tokens) % 64 == 0 else k.shape[1]
    text = _i8.prep_kv(k[:, :n].contiguous(), v[:, :n].contiguous(), True) if n else []
    image = _i8.prep_kv(k[:, n:].contiguous(), v[:, n:].contiguous(), False) if n < k.shape[1] else []
    return _i8.attention(*_i8.prep_q(q.contiguous()), image, text)


class Int8AttnProcessor(RDNA4QwenImage21AttnProcessor):
    """Fallback path for inputs the fused block does not take (reference images, padding masks, batches)."""

    def _run_attn(self, q, k, v, attn_mask=None):
        n = k.shape[1] - q.shape[1]
        if attn_mask is None and q.shape[0] == 1 and q.shape[1] >= 256 and q.dtype == torch.bfloat16 and n >= 0:
            return int8_attention(*[t[0].transpose(0, 1) for t in (q, k, v)], text_tokens=n).transpose(0, 1)[None]
        return super()._run_attn(q, k, v, attn_mask)


def _modulation_row(row):
    return [t.contiguous() for t in row.to(torch.bfloat16).chunk(4, -1)]


def _image_tokens(blk, h, row, cos, sin, cache, out=None):
    s1, g1, s2, g2 = row
    attn, m = blk.attn, blk.attn.rdna4_qkv
    pk, pv = cache.get()
    key = (pk.data_ptr(), pv.data_ptr(), pk.shape)
    if getattr(cache, "_int8_key", None) != key:
        cache._int8_text = _i8.prep_kv(_bf16(pk[0].transpose(0, 1)), _bf16(pv[0].transpose(0, 1)), True)
        cache._int8_key = key
    a = _i8.adaln_quantize(h, s1)
    p = _i8.gemm_qkv(*a, m.qk.w, m.qk.sw, m.v.w, m.v.sw, attn.rdna4_q_norm_w, attn.rdna4_k_norm_w, cos, sin,
                     attn.heads, attn.norm_q.eps)
    del a
    o = _i8.attention(p[0], p[1], p[2:], cache._int8_text, True)
    del p
    h = attn.to_out[0].residual(o, h, g1)
    return blk.img_mlp.residual(*_i8.adaln_quantize(h, s2), h, g2, out)


def _text_tokens(blk, h, row, rotary, cache, out):
    """Text prefix of the first step. It never attends to the image, so it runs alone and leaves its K/V in the cache."""
    from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen as rope
    s1, g1, s2, g2 = row
    attn, n, heads = blk.attn, h.shape[0], blk.attn.heads
    q, k, v = [t.view(1, n, heads, 128) for t in _qkv_from_quantized(attn.rdna4_qkv, *_i8.adaln_quantize(h, s1))]
    q, k = rope(attn.norm_q(q), rotary, use_real=False), rope(attn.norm_k(k), rotary, use_real=False)
    cache.store(k, v)
    o = F.scaled_dot_product_attention(*[t.transpose(1, 2) for t in (q, k, v)], is_causal=True)
    h = attn.to_out[0].residual(o.transpose(1, 2).reshape(n, -1).contiguous(), h, g1)
    blk.img_mlp.residual(*_i8.adaln_quantize(h, s2), h, g2, out)


def _qkv_from_quantized(m, a, sa):
    return (*[t.contiguous() for t in m.qk.raw(a, sa).chunk(2, -1)], m.v.raw(a, sa))


def _block_forward(blk, hidden_states, modulation, rotary_emb=None, attention_mask=None, target_token_mask=None,
                   layer_cache=None, kv_cache_mode=None, cache_write_slice=None, segments=None, key_valid=None):
    h, proc = hidden_states, blk.attn.processor
    simple = (h.size(0) == 1 and h.dtype == torch.bfloat16 and attention_mask is None and key_valid is None
              and layer_cache is not None and rotary_emb is not None and rotary_emb.is_complex())
    rows = modulation.view(-1, 4 * h.size(-1))
    if simple and kv_cache_mode == "cached" and segments is None and h.size(1) % 64 == 0:
        cos, sin = proc._get_cos_sin(rotary_emb)
        return _image_tokens(blk, h[0].contiguous(), _modulation_row(rows[0]), cos, sin, layer_cache)[None]
    if simple and kv_cache_mode == "extract" and segments and len(segments) == 1 and segments[0][2]:
        n = segments[0][1]
        if cache_write_slice == slice(0, n) and (h.size(1) - n) % 64 == 0:
            h, out = h[0].contiguous(), torch.empty_like(h[0])
            _text_tokens(blk, h[:n], _modulation_row(rows[-1]), rotary_emb[:n], layer_cache, out[:n])
            cos, sin = proc._get_cos_sin(rotary_emb[n:])
            _image_tokens(blk, h[n:], _modulation_row(rows[0]), cos, sin, layer_cache, out[n:])
            return out[None]
    mod1, mod2 = modulation.chunk(2, dim=-1)
    x, gate = blk._modulate(blk.img_norm1(h), mod1, target_token_mask)
    h = h + gate.tanh() * blk.attn(
        hidden_states=x, attention_mask=attention_mask, rotary_emb=rotary_emb, layer_cache=layer_cache,
        kv_cache_mode=kv_cache_mode, cache_write_slice=cache_write_slice, segments=segments, key_valid=key_valid)
    x, gate = blk._modulate(blk.img_norm2(h), mod2, target_token_mask)
    return h + gate.tanh() * blk.img_mlp(x)


@torch.no_grad()
def convert_transformer_int8(transformer: nn.Module) -> int:
    """Replace every QwenImage21TransformerBlock with the INT8 engine, in place. Returns the number of blocks."""
    proc, count = Int8AttnProcessor(use_sage=True, use_l13=False), 0
    for blk in transformer.modules():
        if type(blk).__name__ != "QwenImage21TransformerBlock":
            continue
        attn, mlp = blk.attn, blk.img_mlp
        if attn.to_q.in_features != 4096 or attn.inner_dim != attn.heads * 128:
            raise ValueError("the INT8 engine is compiled for hidden size 4096 and 128-dim heads")
        attn.rdna4_qkv = Int8QKV(attn.to_q.weight, attn.to_k.weight, attn.to_v.weight)
        del attn.to_q, attn.to_k, attn.to_v
        for name in ("q", "k"):
            attn.register_buffer(f"rdna4_{name}_norm_w", _bf16(getattr(attn, f"norm_{name}").weight.data.to("cuda")))
        attn.to_out[0] = Int8Linear(attn.to_out[0].weight)
        blk.img_mlp = Int8SwiGLU(mlp.gate_layer.weight, mlp.proj.weight, mlp.out.weight)
        attn.set_processor(proc)
        blk.forward = types.MethodType(_block_forward, blk)
        torch.cuda.empty_cache()
        count += 1
    return count
