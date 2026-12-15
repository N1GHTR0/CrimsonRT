"""Fused FP16/BF16 VAE GroupNorm + SiLU accelerator for Diffusion/Video VAEs on RDNA 4."""
import torch
import torch.nn as nn
from . import _rdna4_ops as _ops


class RDNA4GroupNorm(nn.Module):
    """Drop-in replacement for nn.GroupNorm (and fused GroupNorm+SiLU) using L16 HIP kernel."""
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-6,
                 affine: bool = True, fuse_silu: bool = False):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.fuse_silu = fuse_silu
        if affine:
            self.weight = nn.Parameter(torch.ones(num_channels))
            self.bias   = nn.Parameter(torch.zeros(num_channels))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_groupnorm(cls, gn: nn.GroupNorm, fuse_silu: bool = False) -> "RDNA4GroupNorm":
        mod = cls(gn.num_groups, gn.num_channels, eps=gn.eps, affine=gn.affine, fuse_silu=fuse_silu)
        if gn.affine:
            mod.weight = nn.Parameter(gn.weight.data.clone())
            mod.bias   = nn.Parameter(gn.bias.data.clone())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
            if x.dim() == 4:
                return _ops.vae_groupnorm_silu(x, self.weight, self.bias, None,
                                               self.num_groups, self.eps, self.fuse_silu)
            if x.dim() == 5:
                # Video/Qwen-Image 5D VAE [B, C, T, H, W] -> reshape [B*T, C, H, W] cleanly!
                B, C, T, H, W = x.shape
                x4 = x.permute(0, 2, 1, 3, 4).contiguous().view(B * T, C, H, W)
                y4 = _ops.vae_groupnorm_silu(x4, self.weight, self.bias, None,
                                             self.num_groups, self.eps, self.fuse_silu)
                return y4.view(B, T, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
        y = nn.functional.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        return nn.functional.silu(y) if self.fuse_silu else y


class RDNA4SpatialRMSNorm(nn.Module):
    """Drop-in fused FP16/BF16 replacement for QwenImage21RMS_norm / WanRMS_norm (+ optional SiLU).
    Eliminates 6 separate FP32/FP16 memory passes in PyTorch with 1 zero-spill HIP kernel!
    """
    def __init__(self, gamma: torch.Tensor, bias=None, fuse_silu: bool = False):
        super().__init__()
        self.gamma = nn.Parameter(gamma.detach().clone().flatten())
        if isinstance(bias, torch.Tensor):
            self.bias = nn.Parameter(bias.detach().clone().flatten())
        else:
            self.register_parameter("bias", None)
        self.fuse_silu = fuse_silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
            if x.dim() == 4:
                return _ops.vae_rmsnorm_silu(x, self.gamma, self.bias, 1e-12, self.fuse_silu)
            if x.dim() == 5:
                B, C, T, H, W = x.shape
                if T == 1:
                    y4 = _ops.vae_rmsnorm_silu(x.squeeze(2), self.gamma, self.bias, 1e-12, self.fuse_silu)
                    return y4.unsqueeze(2)
                x4 = x.permute(0, 2, 1, 3, 4).contiguous().view(B * T, C, H, W)
                y4 = _ops.vae_rmsnorm_silu(x4, self.gamma, self.bias, 1e-12, self.fuse_silu)
                return y4.view(B, T, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
        # Fallback
        C = x.size(1)
        y = nn.functional.normalize(x.float(), dim=1).to(x.dtype) * (C ** 0.5)
        shape = [1, C] + [1] * (x.dim() - 2)
        y = y * self.gamma.view(shape)
        if self.bias is not None:
            y = y + self.bias.view(shape)
        return nn.functional.silu(y) if self.fuse_silu else y


@torch.no_grad()
def patch_vae_fp16_rdna4(vae: nn.Module, dtype: torch.dtype = torch.float16) -> int:
    """Convert a Diffusers VAE (SDXL/FLUX/Z-Image GroupNorm OR Qwen-Image 2.1 / Wan RMSNorm)
    to FP16 (or BF16) and fuse Norm + SiLU layers into our zero-spill L16 HIP kernels!
    """
    vae.to(dtype=dtype)
    replaced = 0

    def _is_spatial_rmsnorm(m: nn.Module) -> bool:
        return hasattr(m, "gamma") and hasattr(m, "channel_first") and getattr(m, "channel_first", False)

    # 1. Fuse ResNet blocks with (norm1, nonlinearity, norm2) -> skip separate SiLU kernel!
    for name, module in list(vae.named_modules()):
        has_silu = hasattr(module, "nonlinearity") and isinstance(module.nonlinearity, nn.SiLU)
        if hasattr(module, "norm1") and isinstance(module.norm1, nn.GroupNorm) and has_silu:
            module.norm1 = RDNA4GroupNorm.from_groupnorm(module.norm1, fuse_silu=True)
            replaced += 1
            if hasattr(module, "norm2") and isinstance(module.norm2, nn.GroupNorm):
                module.norm2 = RDNA4GroupNorm.from_groupnorm(module.norm2, fuse_silu=True)
                replaced += 1
            module.nonlinearity = nn.Identity()
        elif hasattr(module, "norm1") and _is_spatial_rmsnorm(module.norm1) and has_silu:
            b1 = module.norm1.bias if isinstance(module.norm1.bias, torch.Tensor) else None
            module.norm1 = RDNA4SpatialRMSNorm(module.norm1.gamma, b1, fuse_silu=True)
            replaced += 1
            if hasattr(module, "norm2") and _is_spatial_rmsnorm(module.norm2):
                b2 = module.norm2.bias if isinstance(module.norm2.bias, torch.Tensor) else None
                module.norm2 = RDNA4SpatialRMSNorm(module.norm2.gamma, b2, fuse_silu=True)
                replaced += 1
            module.nonlinearity = nn.Identity()

    # 2. Patch remaining standalone GroupNorm / QwenImage21RMS_norm (+ sequential [RMSNorm, SiLU] in head!)
    for name, module in list(vae.named_modules()):
        if isinstance(module, nn.Sequential) and len(module) >= 2:
            for idx in range(len(module) - 1):
                if _is_spatial_rmsnorm(module[idx]) and isinstance(module[idx + 1], nn.SiLU):
                    bm = module[idx].bias if isinstance(module[idx].bias, torch.Tensor) else None
                    module[idx] = RDNA4SpatialRMSNorm(module[idx].gamma, bm, fuse_silu=True)
                    module[idx + 1] = nn.Identity()
                    replaced += 1
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.GroupNorm):
                fuse_act = (child_name == "conv_norm_out" and hasattr(module, "conv_act") and isinstance(module.conv_act, nn.SiLU))
                setattr(module, child_name, RDNA4GroupNorm.from_groupnorm(child, fuse_silu=fuse_act))
                if fuse_act:
                    module.conv_act = nn.Identity()
                replaced += 1
            elif _is_spatial_rmsnorm(child):
                bm = child.bias if isinstance(child.bias, torch.Tensor) else None
                setattr(module, child_name, RDNA4SpatialRMSNorm(child.gamma, bm, fuse_silu=False))
                replaced += 1

    vae.to(dtype=dtype)
    return replaced
