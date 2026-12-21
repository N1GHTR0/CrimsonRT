"""Qwen-Image 2.1 in ComfyUI on the CrimsonRT INT8 engine.

Fast path (one image, plain text prompt): every stage of a block is fused, the text prefix is computed once per prompt.
Everything else (reference images, CFG batches, patches, tiling) runs ComfyUI's own forward with INT8 linears.
"""
import logging
import os
import re
import types

import comfy.ldm.qwen_image21.model as qwen
import comfy.model_management as mm
import comfy.quant_ops
import comfy.sd
import comfy.utils
import folder_paths
import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from comfy.ldm.flux.math import apply_rope1
from comfy.ldm.modules.attention import AttentionTensorContainer
from rdna4_kernels import _int8_ops as i8
from rdna4_kernels.int8 import pack_int8_weight

FORMAT = "crimsonrt-int8-h256-v2"
BIG = re.compile(r"transformer_blocks\.\d+\.(attn\.(to_[qkv]|to_out\.0)|img_mlp\.(gate_up|out))\.weight$")  # replaced by the INT8 copies
NAMES = ("qk_w", "qk_s", "v_w", "v_s", "out_w", "out_s", "gu_w", "gu_s", "down_w", "down_s", "q_norm", "k_norm")


class Int8Block(nn.Module):
    """INT8 weights of one block. They are parameters so that ComfyUI counts, loads and unloads them like any weight."""

    def __init__(self, tensors):
        super().__init__()
        for name in NAMES:
            setattr(self, name, nn.Parameter(tensors[name], requires_grad=False))

    def on(self, device, *names):
        out = [getattr(self, n) for n in names]
        return [t if t.device == device else t.to(device) for t in out]  # only differs when ComfyUI offloaded the block


def _bf16(x):
    return x.to(torch.bfloat16).contiguous()


def _linear(w, x, weight, scale, swiglu=False):
    """x [..., K] -> [..., N] through the INT8 GEMM."""
    ww, ss = w.on(x.device, weight, scale)
    return i8.gemm(*i8.quantize_act(_bf16(x)), ww, ss, swiglu).view(*x.shape[:-1], -1).to(x.dtype)


def _convert_block(blk, device):
    def get(layer):
        return layer.weight.detach().to(device, torch.bfloat16)

    attn, mlp, out = blk.attn, blk.img_mlp, {}
    out["qk_w"], out["qk_s"] = pack_int8_weight(torch.cat([get(attn.to_q), get(attn.to_k)]))
    out["v_w"], out["v_s"] = pack_int8_weight(get(attn.to_v))
    out["out_w"], out["out_s"] = pack_int8_weight(get(attn.to_out[0]))
    gate, up = get(mlp.gate_up).chunk(2)  # [gate; up] -> 32 gate rows next to their 32 up rows
    k = gate.shape[1]
    out["gu_w"], out["gu_s"] = pack_int8_weight(torch.stack([gate.view(-1, 32, k), up.view(-1, 32, k)], 1).reshape(-1, k))
    out["down_w"], out["down_s"] = pack_int8_weight(get(mlp.out))
    out["q_norm"], out["k_norm"] = _bf16(attn.norm_q.weight.detach()), _bf16(attn.norm_k.weight.detach())
    return {n: t.cpu() for n, t in out.items()}


def _cache_file(path):
    st = os.stat(path)
    name = f"{os.path.splitext(os.path.basename(path))[0]}.{st.st_size}.int8.safetensors"
    return os.path.join(folder_paths.models_dir, "crimsonrt", name), {"format": FORMAT, "source_size": str(st.st_size), "source_mtime": str(int(st.st_mtime))}


class _Quiet(logging.Filter):
    def filter(self, record):
        return not str(record.msg).startswith("unet missing")


def _cached(path):
    """(model without block weights, INT8 block weights) from the cache file, or None. The BF16 file is not read."""
    cache, meta = _cache_file(path)
    if not os.path.exists(cache):
        return None
    with safetensors.safe_open(cache, "pt") as f:
        if f.metadata() != meta:
            return None
    logging.info(f"[CrimsonRT] loading {cache}")
    data = comfy.utils.load_torch_file(cache)  # memory-mapped: read when ComfyUI moves the model to the GPU
    sd = {k[6:]: v for k, v in data.items() if k.startswith("model.")}
    # ComfyUI reads the MLP width from this shape. A broadcast scalar has the shape without the 200 MB.
    sd["transformer_blocks.0.img_mlp.gate_up.weight"] = torch.zeros(1, 1, dtype=torch.bfloat16).expand(int(data["gate_up_rows"]), sd["img_in.weight"].shape[0])
    quiet = _Quiet()
    logging.getLogger().addFilter(quiet)  # the block weights are missing on purpose
    try:
        model = comfy.sd.load_diffusion_model_state_dict(sd, disable_dynamic=True)
    finally:
        logging.getLogger().removeFilter(quiet)
    count = len(model.model.diffusion_model.transformer_blocks)
    return model, [{n: data[f"int8.{i}.{n}"] for n in NAMES} for i in range(count)]


def _converted(path):
    """Load the BF16 model, convert its blocks to INT8 and write the cache file."""
    model = comfy.sd.load_diffusion_model(path, disable_dynamic=True)
    net = model.model.diffusion_model
    if type(net).__name__ != "QwenImage21Transformer2DModel":
        raise RuntimeError("CrimsonRT: this node only takes Qwen-Image 2.1 models")
    first = net.transformer_blocks[0].attn.to_q
    if first.weight.dtype != torch.bfloat16 or first.weight.shape != (4096, 4096) or net.transformer_blocks[0].attn.heads != 32 or not net.transformer_blocks[0].img_mlp.fused:
        raise RuntimeError("CrimsonRT: pick the BF16 file of Qwen-Image 2.1 (not an INT8, FP8 or GGUF one)")
    device = mm.get_torch_device()
    mm.free_memory(4 * 1024 ** 3, device)
    logging.info(f"[CrimsonRT] converting {len(net.transformer_blocks)} blocks to INT8 (one time)")
    blocks = [_convert_block(blk, device) for blk in net.transformer_blocks]
    out = {f"model.{k}": v.detach().cpu().contiguous() for k, v in net.state_dict().items() if not BIG.search(k)}
    out.update({f"int8.{i}.{n}": t for i, b in enumerate(blocks) for n, t in b.items()})
    out["gate_up_rows"] = torch.tensor(net.transformer_blocks[0].img_mlp.gate_up.weight.shape[0])
    cache, meta = _cache_file(path)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    safetensors.torch.save_file(out, cache + ".tmp", metadata=meta)
    os.replace(cache + ".tmp", cache)
    logging.info(f"[CrimsonRT] saved {cache}")
    return model, blocks


def _generic_block(blk, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
    """ComfyUI's block with INT8 linears: any batch, reference images, patches."""
    w, attn = blk.crimson, blk.attn
    scale1, gate1, scale2, gate2, zero = mod
    b, n, _ = x.shape
    h = qwen._modulated_norm(blk.img_norm1, x, scale1, prefix_len, zero)
    qk_w, qk_s, v_w, v_s, q_norm, k_norm = w.on(x.device, "qk_w", "qk_s", "v_w", "v_s", "q_norm", "k_norm")
    a = i8.quantize_act(_bf16(h))
    qk = i8.gemm(*a, qk_w, qk_s).view(b, n, 2, attn.heads, -1)
    v = i8.gemm(*a, v_w, v_s).view(b, n, attn.heads, -1).to(x.dtype)
    q, k = comfy.quant_ops.ck.rms_rope(qk[:, :, 0].contiguous().to(x.dtype), qk[:, :, 1].contiguous().to(x.dtype), pe, q_norm.to(x.dtype), k_norm.to(x.dtype), attn.norm_q.eps)
    o = attn_fn(AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v), attn.heads, preferred_attention=attn.comfy_attention)
    x = qwen._gated_residual(x, _linear(w, o, "out_w", "out_s"), gate1, prefix_len)
    h = qwen._modulated_norm(blk.img_norm2, x, scale2, prefix_len, zero)
    return qwen._gated_residual(x, _linear(w, _linear(w, h, "gu_w", "gu_s", True), "down_w", "down_s"), gate2, prefix_len)


def _rows(row):
    return [t.contiguous() for t in row.to(torch.bfloat16).chunk(4, -1)]  # scale1, gate1, scale2, gate2; gates before tanh


def _text_block(blk, h, rows, pe):
    """Text prefix: causal over itself, t = 0 modulation. Returns its new hidden states and its K/V as attention operands."""
    w, attn, n = blk.crimson, blk.attn, h.shape[0]
    s1, g1, s2, g2 = rows
    qk_w, qk_s, v_w, v_s, out_w, out_s, gu_w, gu_s, down_w, down_s, q_norm, k_norm = w.on(h.device, *NAMES)
    a = i8.adaln_quantize(h, s1, blk.img_norm1.eps)
    q, k = i8.gemm(*a, qk_w, qk_s).view(n, 2, attn.heads, -1).float().unbind(1)
    v = i8.gemm(*a, v_w, v_s).view(n, attn.heads, -1)
    q, k = [apply_rope1(F.rms_norm(t, (t.shape[-1],), nw.float(), attn.norm_q.eps)[None], pe).to(torch.bfloat16)[0] for t, nw in ((q, q_norm), (k, k_norm))]
    q, k, v = [t.transpose(0, 1).contiguous() for t in (q, k, v)]  # [heads, n, 128]
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(n, -1).contiguous()
    h = i8.gemm_residual(*i8.quantize_act(o), out_w, out_s, h, g1)
    hid = i8.gemm(*i8.adaln_quantize(h, s2, blk.img_norm2.eps), gu_w, gu_s, True)
    return i8.gemm_residual(*i8.quantize_act(hid), down_w, down_s, h, g2), i8.prep_kv(k, v, True)


def _image_block(blk, h, rows, cos, sin, text):
    w, attn = blk.crimson, blk.attn
    s1, g1, s2, g2 = rows
    qk_w, qk_s, v_w, v_s, out_w, out_s, gu_w, gu_s, down_w, down_s, q_norm, k_norm = w.on(h.device, *NAMES)
    p = i8.gemm_qkv(*i8.adaln_quantize(h, s1, blk.img_norm1.eps), qk_w, qk_s, v_w, v_s, q_norm, k_norm, cos, sin, attn.heads, attn.norm_q.eps)
    o = i8.attention(p[0], p[1], p[2:], text, True)
    del p
    h = i8.gemm_residual(*i8.quantize_act(o), out_w, out_s, h, g1)
    hid = i8.gemm(*i8.adaln_quantize(h, s2, blk.img_norm2.eps), gu_w, gu_s, True)
    return i8.gemm_residual(*i8.quantize_act(hid), down_w, down_s, h, g2)


def _text_operands(net, state, context, hidden_text, zero_row, pe_text):
    """Attention operands of the text prefix for every block, cached per prompt (a few are kept for CFG)."""
    for i, (ctx, ops) in enumerate(state["text"]):
        if ctx.shape == context.shape and torch.equal(ctx, context):
            state["text"].insert(0, state["text"].pop(i))
            return ops
    h, rows, ops = hidden_text.contiguous(), _rows(zero_row), []
    for blk in net.transformer_blocks:  # the text never looks at the image, and its modulation is the t = 0 row
        op = []
        if h.shape[0]:
            h, op = _text_block(blk, h, rows, pe_text)
        ops.append(op)
    state["text"] = [(context.clone(), ops)] + state["text"][:3]
    return ops


def _fast_forward(net, x, timesteps, context, ref_latents=None, image_slots=None, transformer_options={}, prefix_cache=None, **kwargs):
    state = net.crimson_state
    b, _, hh, ww = x.shape
    patches = transformer_options.get("patches", {})
    plain = (not ref_latents and (hh * ww) % 64 == 0 and x.dtype == torch.bfloat16 and not patches
             and not transformer_options.get("patches_replace", {}).get("dit") and not transformer_options.get("seamless_tiling")
             and "optimized_attention_override" not in transformer_options and net.transformer_blocks[0].attn.heads % 2 == 0)
    if not plain:
        return state["forward"](x, timesteps, context, ref_latents, image_slots, transformer_options, prefix_cache=prefix_cache, **kwargs)
    hidden, pe, segments = net.build_sequence(x, context, [], [])
    n = hidden.shape[1] - hh * ww
    if len(segments) != (2 if n else 1):
        return state["forward"](x, timesteps, context, ref_latents, image_slots, transformer_options, prefix_cache=prefix_cache, **kwargs)
    t = (timesteps * 1000).to(x.dtype) / 1000  # the timestep is rounded in the compute dtype, like the reference pipeline
    temb = net.time_text_embed(torch.cat([t, t.new_zeros(1)]), x.dtype)
    rows = net.modulation(temb)  # one row per sample, then the t = 0 row
    cos, sin = pe[0, n:, 0, :, 0, 0].float().contiguous(), pe[0, n:, 0, :, 1, 0].float().contiguous()
    out = []
    for i in range(b):  # samples are independent: each one takes the fused path
        text = _text_operands(net, state, context[i:i + 1], hidden[i, :n], rows[-1], pe[:, :n])
        h, target = hidden[i, n:].contiguous(), _rows(rows[i])
        for blk, ops in zip(net.transformer_blocks, text):
            h = _image_block(blk, h, target, cos, sin, ops)
        out.append(h)
    out = net.proj_out(net.norm_out(torch.stack(out), temb[:-1]))
    return out.transpose(1, 2).reshape(b, net.out_channels, hh, ww)


def load(path):
    """BF16 diffusion model file -> ModelPatcher whose transformer blocks run on the INT8 engine."""
    model, blocks = _cached(path) or _converted(path)
    net = model.model.diffusion_model
    for blk, weights in zip(net.transformer_blocks, blocks):
        blk.crimson = Int8Block(weights)
        attn, mlp = blk.attn, blk.img_mlp
        attn.to_q = attn.to_k = attn.to_v = mlp.gate_up = mlp.out = None  # the BF16 weights are no longer needed
        attn.to_out[0] = nn.Identity()
        blk.forward = types.MethodType(_generic_block, blk)
    net.crimson_state = {"forward": net._forward, "text": []}
    net._forward = types.MethodType(_fast_forward, net)
    model.size = 0  # recount: the blocks are now half the size
    model.cached_patcher_init = (load, (path,))
    return model
