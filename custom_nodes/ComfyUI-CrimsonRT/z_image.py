"""Z-Image and Ming-Image (ComfyUI's lumina2 model with 128-dim heads) on the CrimsonRT INT8 engine.

Fast path (plain text-to-image, any size and batch), per block on the image tokens:
  GEMM(Q, K) + QK-norm + RoPE + INT8 and GEMM(V) + INT8 -> attention -> INT8 -> GEMM
  -> post-norm residual + pre-norm + INT8 -> GEMM(w1, w3) + SwiGLU -> INT8 -> GEMM
  -> post-norm residual + the next block's pre-norm + INT8
The few caption tokens take the same GEMMs and join the attention as a second operand with one scale per token.
Everything else (reference images, ControlNet patches, tiling) runs ComfyUI's flow with INT8 linears.
"""
import logging
import re
import types

import comfy.ldm.lumina.model as lumina
import comfy.model_management as mm
import comfy.quant_ops
import comfy.sd
import torch
import torch.nn as nn
import torch.nn.functional as F
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention_masked
from rdna4_kernels import _int8_ops as i8
from rdna4_kernels.int8 import pack_int8_weight

from ._common import Int8Block, bf16 as _bf16, linear as _linear, conversion_device, read_cache, write_cache

FORMAT = "crimsonrt-int8-h256-lumina-v1"
STAGES = ("layers", "noise_refiner", "context_refiner")
NAMES = ("qk_w", "qk_s", "v_w", "v_s", "out_w", "out_s", "gu_w", "gu_s", "down_w", "down_s")
BIG = re.compile(r"(layers|noise_refiner|context_refiner)\.\d+\.(attention\.(qkv|out)|feed_forward\.w[123])\.weight$")


def _qk_eps(attn):
    return attn.q_norm.eps if attn.q_norm.eps is not None else torch.finfo(torch.float32).eps


def _convert_block(blk, device):
    def get(layer):
        return layer.weight.detach().to(device, torch.bfloat16)

    attn, ff, out = blk.attention, blk.feed_forward, {}
    q, k, v = get(attn.qkv).chunk(3)
    out["qk_w"], out["qk_s"] = pack_int8_weight(torch.cat([q, k]))
    out["v_w"], out["v_s"] = pack_int8_weight(v)
    out["out_w"], out["out_s"] = pack_int8_weight(get(attn.out))
    gate, up = get(ff.w1), get(ff.w3)  # 32 gate rows next to their 32 up rows
    n = gate.shape[1]
    out["gu_w"], out["gu_s"] = pack_int8_weight(torch.stack([gate.view(-1, 32, n), up.view(-1, 32, n)], 1).reshape(-1, n))
    out["down_w"], out["down_s"] = pack_int8_weight(get(ff.w2))
    return {name: out[name].cpu() for name in NAMES}


def _cached(path):
    """(model without block weights, INT8 block weights) from the cache file, or None."""
    found = read_cache(path, FORMAT)
    if found is None:
        return None
    model, data = found
    net = model.model.diffusion_model
    return model, {s: [{n: data[f"int8.{s}.{i}.{n}"] for n in NAMES} for i in range(len(getattr(net, s)))] for s in STAGES}


def _converted(path):
    """Load the BF16 model, convert its blocks to INT8 and write the cache file."""
    model = comfy.sd.load_diffusion_model(path, disable_dynamic=True)
    net = model.model.diffusion_model
    if not isinstance(net, lumina.NextDiT):
        raise RuntimeError("CrimsonRT: this node takes Z-Image and Ming-Image models")
    attn = net.layers[0].attention
    w = attn.qkv.weight
    if w.dtype != torch.bfloat16 or attn.head_dim != 128 or attn.n_local_heads != attn.n_local_kv_heads or attn.n_local_heads % 2 or w.shape[1] % 256 or net.layers[0].feed_forward.w1.weight.shape[0] % 128:
        raise RuntimeError("CrimsonRT: pick the BF16 file of Z-Image or Ming-Image (not an INT8, FP8 or GGUF one)")
    device = conversion_device()
    logging.info("[CrimsonRT] converting the transformer blocks to INT8 (one time)")
    blocks = {s: [_convert_block(blk, device) for blk in getattr(net, s)] for s in STAGES}
    write_cache(path, FORMAT, net, BIG, {f"int8.{s}.{i}.{n}": t for s, bs in blocks.items() for i, b in enumerate(bs) for n, t in b.items()})
    return model, blocks


def _generic_block(blk, x, x_mask, freqs_cis, adaln_input=None, timestep_zero_index=None, transformer_options={}):
    """ComfyUI's block flow with INT8 linears: any batch, masks, reference images, patches."""
    w, attn = blk.crimson, blk.attention
    b, n, _ = x.shape
    heads, mod = attn.n_local_heads, blk.modulation
    if mod:
        scale_msa, gate_msa, scale_mlp, gate_mlp = blk.adaLN_modulation(adaln_input).chunk(4, dim=1)
    h = blk.attention_norm1(x)
    if mod:
        h = lumina.modulate(h, scale_msa, timestep_zero_index=timestep_zero_index)
    qk_w, qk_s, v_w, v_s = w.on(x.device, "qk_w", "qk_s", "v_w", "v_s")
    a = i8.quantize_act(_bf16(h))
    qk = i8.gemm(*a, qk_w, qk_s).view(b, n, 2, heads, -1)
    v = i8.gemm(*a, v_w, v_s).view(b, n, heads, -1).to(x.dtype)
    q_norm, k_norm = [mm.cast_to(t.weight, dtype=x.dtype, device=x.device) for t in (attn.q_norm, attn.k_norm)]
    q, k = comfy.quant_ops.ck.rms_rope(qk[:, :, 0].contiguous().to(x.dtype), qk[:, :, 1].contiguous().to(x.dtype), freqs_cis, q_norm, k_norm, _qk_eps(attn))
    q, k, v = [AttentionTensorContainer(t.movedim(1, 2)) for t in (q, k, v)]
    o = optimized_attention_masked(q, k, v, heads, x_mask, skip_reshape=True, transformer_options=transformer_options, preferred_attention=attn.comfy_attention)
    d = blk.attention_norm2(_linear(w, o, "out_w", "out_s"))
    if mod:
        d = lumina.apply_gate(gate_msa.unsqueeze(1).tanh(), d, timestep_zero_index=timestep_zero_index)
    x = x + d
    h = blk.ffn_norm1(x)
    if mod:
        h = lumina.modulate(h, scale_mlp, timestep_zero_index=timestep_zero_index)
    d = blk.ffn_norm2(_linear(w, _linear(w, h, "gu_w", "gu_s", True), "down_w", "down_s"))
    if mod:
        d = lumina.apply_gate(gate_mlp.unsqueeze(1).tanh(), d, timestep_zero_index=timestep_zero_index)
    return x + d


def _rest_operands(w, a, sa, attn, cos, sin):
    """Tokens outside the 256-token tiles (caption, image remainder): Q and per-token K/V operands of the attention."""
    r, heads = sa.shape[0], attn.n_local_heads
    qk_w, qk_s, v_w, v_s = w.on(a.device, "qk_w", "qk_s", "v_w", "v_s")
    norm = torch.stack([attn.q_norm.weight, attn.k_norm.weight]).to(a.device, torch.float32)[:, None]
    qk = F.rms_norm(i8.gemm(a, sa, qk_w, qk_s).view(r, 2, heads, 128).float(), (128,), eps=_qk_eps(attn)) * norm
    x, y = qk.view(r, 2, heads, 64, 2).unbind(-1)
    c, s = cos[:, None, None], sin[:, None, None]
    q, k = torch.stack((x * c - y * s, y * c + x * s), -1).view(r, 2, heads, 128).to(torch.bfloat16).permute(1, 2, 0, 3).contiguous()
    v = i8.gemm(a, sa, v_w, v_s).view(r, heads, 128).transpose(0, 1).contiguous()
    return i8.prep_q(q), i8.prep_kv(k, v, True)


class Stack(nn.ModuleList):
    """The blocks of one stage. While the fused path is active, iterating it yields a single runner for all of them."""

    def __init__(self, blocks, state, kind):
        super().__init__(blocks)
        self.crimson = (state, kind)
        self.tables = None

    def __iter__(self):
        state, kind = self.crimson
        if not state["plain"]:
            return super().__iter__()
        return iter((self.run_context if kind == "context_refiner" else self.run,))

    def run_context(self, x, mask, freqs_cis, transformer_options={}):
        """The caption refiner does not depend on the timestep: once per prompt."""
        cache = self.crimson[0]["context"]
        for i, (key, out) in enumerate(cache):
            if key.shape == x.shape and torch.equal(key, x):
                cache.insert(0, cache.pop(i))
                return out.clone()
        out = x
        for blk in self._modules.values():
            out = blk(out, mask, freqs_cis, transformer_options=transformer_options)
        cache.insert(0, (x.clone(), out.clone()))
        del cache[4:]
        return out

    def norm_weights(self, device):
        if self.tables is None or self.tables.device != device:
            rows = [torch.stack([b.attention_norm1.weight, b.attention_norm2.weight, b.ffn_norm1.weight, b.ffn_norm2.weight]) for b in self._modules.values()]
            self.tables = torch.stack(rows).to(device, torch.float32)
        return self.tables

    def run(self, x, mask, freqs_cis, adaln_input=None, timestep_zero_index=None, transformer_options={}):
        state, kind = self.crimson
        blocks = list(self._modules.values())
        batch, n, _ = x.shape
        cap = state["cap"] if kind == "layers" else 0  # ComfyUI's order is [caption, image]; here the image comes first
        m0 = (n - cap) // 256 * 256
        pe = freqs_cis[0, :, 0]
        pe = torch.cat((pe[cap:], pe[:cap])) if cap else pe
        cos, sin = pe[:, :, 0, 0].float().contiguous(), pe[:, :, 1, 0].float().contiguous()
        norms, eps, out = self.norm_weights(x.device), blocks[0].attention_norm1.eps, torch.empty_like(x)
        attn = blocks[0].attention
        heads, qk_eps = attn.n_local_heads, _qk_eps(attn)
        for i in range(batch):
            mod = torch.stack([b.adaLN_modulation(adaln_input[i:i + 1]) for b in blocks]).float().view(len(blocks), 4, -1)
            pre_attn, post_attn = norms[:, 0] * (1 + mod[:, 0]), norms[:, 1] * mod[:, 1].tanh()
            pre_mlp, post_mlp = norms[:, 2] * (1 + mod[:, 2]), norms[:, 3] * mod[:, 3].tanh()
            h = torch.cat((x[i, cap:], x[i, :cap])) if cap else x[i].contiguous()
            a, sa = i8.rms_quantize(h, pre_attn[0], eps)
            for j, blk in enumerate(blocks):
                w = blk.crimson
                qk_w, qk_s, v_w, v_s, out_w, out_s, gu_w, gu_s, down_w, down_s = w.on(h.device)
                q_norm, k_norm = blk.attention.q_norm.weight, blk.attention.k_norm.weight
                image, text, o = [], [], []
                if n > m0:
                    rest_q, text = _rest_operands(w, a[m0:], sa[m0:], blk.attention, cos[m0:], sin[m0:])
                if m0:
                    p = i8.gemm_qkv(a[:m0], sa[:m0], qk_w, qk_s, v_w, v_s, q_norm, k_norm, cos[:m0], sin[:m0], heads, qk_eps)
                    image = p[2:]
                    o.append(i8.attention(p[0], p[1], image, text, True))
                if n > m0:
                    o.append(i8.attention(*rest_q, image, text, True))
                o = torch.cat(o) if len(o) > 1 else o[0]
                del image, text
                delta = i8.gemm(*i8.quantize_act(o), out_w, out_s)
                a, sa = i8.resnorm_quantize(h, delta, post_attn[j], pre_mlp[j], eps)
                delta = i8.gemm(*i8.quantize_act(i8.gemm(a, sa, gu_w, gu_s, True)), down_w, down_s)
                nxt = i8.resnorm_quantize(h, delta, post_mlp[j], pre_attn[j + 1] if j + 1 < len(blocks) else None, eps)
                if nxt:
                    a, sa = nxt
            if cap:
                out[i, cap:], out[i, :cap] = h[:n - cap], h[n - cap:]
            else:
                out[i] = h
        return out


def _embed(net, *args, **kwargs):
    state = net.crimson_state
    out = state["embed"](*args, **kwargs)
    state["cap"] = out[3][0]  # tokens in front of the image
    return out


def _fast_forward(net, x, timesteps, context, num_tokens, attention_mask=None, ref_latents=[], transformer_options={}, **kwargs):
    state = net.crimson_state
    blk = net.layers[0]
    state["plain"] = (not ref_latents and x.dtype == torch.bfloat16 and not transformer_options.get("patches") and not transformer_options.get("patches_replace")
                      and not transformer_options.get("seamless_tiling") and "optimized_attention_override" not in transformer_options
                      and blk.modulation and blk.attention.qk_norm and net.siglip_embedder is None)
    try:
        return state["forward"](x, timesteps, context, num_tokens, attention_mask, ref_latents=ref_latents, transformer_options=transformer_options, **kwargs)
    finally:
        state["plain"] = False


def load(path):
    """BF16 diffusion model file -> ModelPatcher whose transformer blocks run on the INT8 engine."""
    model, blocks = _cached(path) or _converted(path)
    net = model.model.diffusion_model
    state = net.crimson_state = {"plain": False, "cap": 0, "context": [], "forward": net._forward, "embed": net.patchify_and_embed}
    for stage in STAGES:
        for blk, weights in zip(getattr(net, stage), blocks[stage]):
            blk.crimson = Int8Block(weights)
            attn, ff = blk.attention, blk.feed_forward
            attn.qkv = attn.out = ff.w1 = ff.w2 = ff.w3 = None  # the BF16 weights are no longer needed
            blk.forward = types.MethodType(_generic_block, blk)
        setattr(net, stage, Stack(getattr(net, stage), state, stage))
    net.patchify_and_embed = types.MethodType(_embed, net)
    net._forward = types.MethodType(_fast_forward, net)
    model.size = 0  # recount: the blocks are now half the size
    model.cached_patcher_init = (load, (path,))
    return model
