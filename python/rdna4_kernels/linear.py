"""Drop-in DeepGEMM (1x128 FP8) and NVFP4 (1x16 E2M1) nn.Linear modules for RDNA 4."""
from typing import Iterable, Optional
import torch
import torch.nn as nn
from . import _rdna4_ops as _ops


class RDNA4DeepGEMMLinear(nn.Module):
    """Drop-in replacement for nn.Linear using 1x128 x 128x128 Block-Scaled FP8 on RDNA 4.
    - 2x less weight VRAM than BF16 (~0.9995 CosineSim!)
    - Automatically dispatches L15 Decode GEMV (M <= 8) vs DeepGEMM WMMA (M > 8)
    - Optional offline/online FWHT Hadamard rotation (had_size in {0, 16, 32, 64, 128})
    """
    def __init__(self, in_features: int, out_features: int, has_bias: bool = True, had_size: int = 0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.had_size = had_size
        self.register_buffer("weight_fp8", torch.empty((out_features, in_features), dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.empty(((out_features + 127) // 128, in_features // 128), dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, mod: nn.Linear, had_size: int = 0) -> "RDNA4DeepGEMMLinear":
        w = mod.weight.data.to(dtype=torch.bfloat16, device="cuda").contiguous()
        out_f, in_f = w.shape
        layer = cls(in_f, out_f, has_bias=(mod.bias is not None), had_size=had_size).to("cuda")
        w_fp8, w_sc = _ops.quantize_weight_deepgemm_fp8(w, had_size)
        layer.weight_fp8.copy_(w_fp8)
        layer.weight_scale.copy_(w_sc)
        if mod.bias is not None:
            layer.bias.copy_(mod.bias.data.to(dtype=torch.bfloat16, device="cuda"))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        x_fp8, x_sc = _ops.quantize_act_deepgemm_fp8(x_bf16, self.had_size)
        out = _ops.gemm_deepgemm_fp8(x_fp8, x_sc, self.weight_fp8, self.weight_scale, self.bias, 0)
        out = out.view(*orig_shape, self.out_features)
        return out if x.dtype == torch.bfloat16 else out.to(x.dtype)


class RDNA4NVFP4Linear(nn.Module):
    """Drop-in replacement for nn.Linear using 1x16 NVFP4 (E2M1 + E4M3 + FP32) on RDNA 4.
    - 3.56x less weight VRAM than BF16!
    - Online/Offline FWHT Hadamard (default H128) flattens outliers for clean E2M1 accuracy.
    - Automatically dispatches L15 NVFP4 Decode GEMV (M <= 8, 450 GB/s) vs NVFP4 v3 WMMA (M > 8).
    """
    def __init__(self, in_features: int, out_features: int, has_bias: bool = True, had_size: int = 128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.had_size = had_size
        self.w_gscale = 1.0
        self.register_buffer("weight_fp4", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.empty((out_features, in_features // 16), dtype=torch.uint8))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, mod: nn.Linear, had_size: int = 128) -> "RDNA4NVFP4Linear":
        w = mod.weight.data.to(dtype=torch.bfloat16, device="cuda").contiguous()
        out_f, in_f = w.shape
        layer = cls(in_f, out_f, has_bias=(mod.bias is not None), had_size=had_size).to("cuda")
        # Choose global_scale so E4M3 micro-block scales sit cleanly in [0.1, 400]
        w_amax = float(w.abs().max().item())
        w_gs = max(w_amax / (6.0 * 256.0), 1e-4)
        layer.w_gscale = w_gs
        w_fp4, w_sc = _ops.quantize_nvfp4(w, w_gs, had_size)
        layer.weight_fp4.copy_(w_fp4)
        layer.weight_scale.copy_(w_sc)
        if mod.bias is not None:
            layer.bias.copy_(mod.bias.data.to(dtype=torch.bfloat16, device="cuda"))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        # Zero-CPU-sync per-token activation scaling (exact Inkling-2-Mini "per_token" + "4/6" spec!)
        x_fp4, x_sc, x_tok = _ops.quantize_nvfp4_pertoken(x_bf16, self.had_size)
        out = _ops.gemm_nvfp4(x_fp4, x_sc, self.weight_fp4, self.weight_scale, self.bias, self.w_gscale, x_tok)
        out = out.view(*orig_shape, self.out_features)
        return out if x.dtype == torch.bfloat16 else out.to(x.dtype)


def _should_skip(name: str, skip_substrings: Iterable[str]) -> bool:
    return any(s in name for s in skip_substrings)


@torch.no_grad()
def quantize_model_deepgemm_fp8(
    model: nn.Module,
    had_size: int = 0,
    min_dim: int = 256,
    skip_modules: Iterable[str] = ("proj_out", "img_in", "txt_in", "time_text_embed", "norm_out", "lm_head"),
    materialize: bool = True,
) -> int:
    """In-place replace eligible nn.Linear layers with RDNA4DeepGEMMLinear (returns count replaced).
    When materialize=False, creates empty skeleton modules on child.weight.device (e.g. 'meta') for
    direct loading from a pre-quantized safetensors checkpoint.
    """
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear):
                if _should_skip(full_name, skip_modules):
                    continue
                if (child.in_features % 128 == 0) and (child.out_features >= min_dim) and (child.in_features >= min_dim):
                    if materialize:
                        q_layer = RDNA4DeepGEMMLinear.from_linear(child, had_size=had_size)
                    else:
                        dev = child.weight.device
                        with torch.device(dev):
                            q_layer = RDNA4DeepGEMMLinear(
                                child.in_features, child.out_features,
                                has_bias=(child.bias is not None), had_size=had_size,
                            )
                    setattr(module, child_name, q_layer)
                    replaced += 1
    if materialize:
        torch.cuda.empty_cache()
    return replaced


@torch.no_grad()
def quantize_model_nvfp4(
    model: nn.Module,
    had_size: int = 128,
    min_dim: int = 512,
    skip_modules: Iterable[str] = ("proj_out", "img_in", "txt_in", "time_text_embed", "norm_out", "lm_head"),
    materialize: bool = True,
) -> int:
    """In-place replace eligible nn.Linear layers with RDNA4NVFP4Linear (returns count replaced).
    When materialize=False, creates empty skeleton modules on child.weight.device (e.g. 'meta') for
    direct loading from a pre-quantized safetensors checkpoint.
    """
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear):
                if _should_skip(full_name, skip_modules):
                    continue
                if (child.in_features % 128 == 0) and (child.out_features >= min_dim) and (child.in_features >= min_dim):
                    if materialize:
                        q_layer = RDNA4NVFP4Linear.from_linear(child, had_size=had_size)
                    else:
                        dev = child.weight.device
                        with torch.device(dev):
                            q_layer = RDNA4NVFP4Linear(
                                child.in_features, child.out_features,
                                has_bias=(child.bias is not None), had_size=had_size,
                            )
                    setattr(module, child_name, q_layer)
                    replaced += 1
    if materialize:
        torch.cuda.empty_cache()
    return replaced
