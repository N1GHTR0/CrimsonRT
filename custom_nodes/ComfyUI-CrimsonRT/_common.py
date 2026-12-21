"""Shared by the engines: INT8 weights that ComfyUI manages like any weight, and the cache file of a converted model."""
import logging
import os

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import folder_paths
import safetensors.torch
import torch
import torch.nn as nn
from rdna4_kernels import _int8_ops as i8


class Int8Block(nn.Module):
    """INT8 weights of one block. They are parameters so that ComfyUI counts, loads and unloads them itself."""

    def __init__(self, tensors):
        super().__init__()
        self.names = tuple(tensors)
        for name, tensor in tensors.items():
            setattr(self, name, nn.Parameter(tensor, requires_grad=False))

    def on(self, device, *names):
        out = [getattr(self, n) for n in names or self.names]
        return [t if t.device == device else t.to(device) for t in out]  # only differs when ComfyUI offloaded the block


def bf16(x):
    return x.to(torch.bfloat16).contiguous()


def linear(w, x, weight, scale, swiglu=False):
    """x [..., K] -> [..., N] through the INT8 GEMM."""
    ww, ss = w.on(x.device, weight, scale)
    return i8.gemm(*i8.quantize_act(bf16(x)), ww, ss, swiglu).view(*x.shape[:-1], -1).to(x.dtype)


def conversion_device():
    device = mm.get_torch_device()
    mm.free_memory(4 * 1024 ** 3, device)
    return device


def _cache_file(path, fmt):
    st = os.stat(path)
    name = f"{os.path.splitext(os.path.basename(path))[0]}.{st.st_size}.int8.safetensors"
    return os.path.join(folder_paths.models_dir, "crimsonrt", name), {"format": fmt, "source_size": str(st.st_size), "source_mtime": str(int(st.st_mtime))}


class _Quiet(logging.Filter):
    def filter(self, record):
        return not str(record.msg).startswith("unet missing")


def read_cache(path, fmt, extra=None):
    """(model without its block weights, tensors of the cache file) for a BF16 file converted earlier, else None.

    The BF16 file is not read. extra(data, state_dict) may add entries ComfyUI needs to recognize the model.
    """
    cache, meta = _cache_file(path, fmt)
    if not os.path.exists(cache):
        return None
    with safetensors.safe_open(cache, "pt") as f:
        if f.metadata() != meta:
            return None
    logging.info(f"[CrimsonRT] loading {cache}")
    data = comfy.utils.load_torch_file(cache)  # memory-mapped: read when ComfyUI moves the model to the GPU
    sd = {k[6:]: v for k, v in data.items() if k.startswith("model.")}
    if extra is not None:
        sd.update(extra(data, sd))
    quiet = _Quiet()
    logging.getLogger().addFilter(quiet)  # the block weights are missing on purpose
    try:
        return comfy.sd.load_diffusion_model_state_dict(sd, disable_dynamic=True), data
    finally:
        logging.getLogger().removeFilter(quiet)


def write_cache(path, fmt, net, replaced, tensors):
    """Save every weight of net except those matching the regex `replaced`, plus the converted tensors."""
    out = {f"model.{k}": v.detach().cpu().contiguous() for k, v in net.state_dict().items() if not replaced.search(k)}
    out.update(tensors)
    cache, meta = _cache_file(path, fmt)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    safetensors.torch.save_file(out, cache + ".tmp", metadata=meta)
    os.replace(cache + ".tmp", cache)
    logging.info(f"[CrimsonRT] saved {cache}")
