"""Native AMD RDNA 4 (gfx1200 / gfx1201) Inference Engine for thinkingmachines/Inkling-2-Mini.

Architecture (verified from thinkingmachines/Inkling-2-Mini config.json & hf_quant_config.json):
  - 26.4B total parameters / 3.4B active parameters per token
  - 24 physical layers executed as 48 logical layer visits (3x Looped Core):
      * Prelude:      Layers 0..5   (1 pass  =  6 visits)
      * Looped Core:  Layers 6..17  (3 passes = 36 visits)
      * Coda:         Layers 18..23 (1 pass  =  6 visits)
  - Dimensions: hidden_size=2304, intermediate_size=1152, Hq=24, Hkv=8, head_dim=128
  - Sparse MoE: E=128 experts, Top-8 active per token:
      * Layers 0..19:  Native NVFP4 (1x16 E2M1 + E4M3 + Four-Over-Six MAE + per-token scale)
      * Layers 20..23: Native MXFP8 (1x32 E4M3 + OCP ue8m0 exponent scale)
  - Supports both M=1 autoregressive decode (direct 0-atomic L17) and M=2..8 DSpark MTP
    speculative verification (grouped-expert single-weight-read L17b)!
"""
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import _rdna4_ops as _ops
from .linear import RDNA4DeepGEMMLinear, RDNA4NVFP4Linear


class RDNA4Inkling2NVFP4MoE(nn.Module):
    """Native NVFP4 (1x16 E2M1 + E4M3 + Four-Over-Six + per-token) Top-K Sparse MoE layer.
    Matches Layers 0..19 of thinkingmachines/Inkling-2-Mini (573 MB/layer for E=128, K=2304, N=1152).
    """
    def __init__(self, num_experts: int = 128, hidden_size: int = 2304,
                 intermediate_size: int = 1152, top_k: int = 8):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        self.register_buffer("w13_fp4", torch.empty((num_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8))
        self.register_buffer("w13_sc",  torch.empty((num_experts, 2 * intermediate_size, hidden_size // 16), dtype=torch.uint8))
        self.register_buffer("w13_gs",  torch.ones((num_experts,), dtype=torch.float32))
        self.register_buffer("w2_fp4",  torch.empty((num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8))
        self.register_buffer("w2_sc",   torch.empty((num_experts, hidden_size, intermediate_size // 16), dtype=torch.uint8))
        self.register_buffer("w2_gs",   torch.ones((num_experts,), dtype=torch.float32))

    @torch.no_grad()
    def load_bf16_experts(self, w13_bf16: torch.Tensor, w2_bf16: torch.Tensor):
        """Quantize [E, 2*N, K] & [E, K, N] BF16 experts into Four-Over-Six NVFP4 in-place."""
        for e in range(self.num_experts):
            w13e = w13_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous()
            gs13 = max(float(w13e.abs().max().item()) / (6.0 * 256.0), 1e-4)
            q13, s13 = _ops.quantize_nvfp4(w13e, gs13, 0)
            self.w13_fp4[e].copy_(q13); self.w13_sc[e].copy_(s13); self.w13_gs[e] = gs13

            w2e = w2_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous()
            gs2 = max(float(w2e.abs().max().item()) / (6.0 * 256.0), 1e-4)
            q2, s2 = _ops.quantize_nvfp4(w2e, gs2, 0)
            self.w2_fp4[e].copy_(q2); self.w2_sc[e].copy_(s2); self.w2_gs[e] = gs2

    @torch.no_grad()
    def forward_routed(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.hidden_size)
        xb = x2d if x2d.dtype == torch.bfloat16 else x2d.to(torch.bfloat16)
        out = _ops.moe_decode_nvfp4(
            xb, topk_ids, topk_weights,
            self.w13_fp4, self.w13_sc, self.w13_gs,
            self.w2_fp4, self.w2_sc, self.w2_gs,
            0.0, 0.0,  # <= 0.0 activates exact per-token Four-Over-Six activation scaling!
        )
        out = out.view(*orig_shape, self.hidden_size)
        return out if x.dtype == torch.bfloat16 else out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x.reshape(-1, self.hidden_size)
        logits = self.router(x2d.to(self.router.weight.dtype)).float()
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        return self.forward_routed(x, topk_ids.to(torch.int32), topk_w)


class RDNA4Inkling2MXFP8MoE(nn.Module):
    """Native OCP MXFP8 (1x32 E4M3 + ue8m0 exponent scale) Top-K Sparse MoE layer.
    Matches Layers 20..23 of thinkingmachines/Inkling-2-Mini (1051 MB/layer for E=128, K=2304, N=1152).
    """
    def __init__(self, num_experts: int = 128, hidden_size: int = 2304,
                 intermediate_size: int = 1152, top_k: int = 8):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        self.register_buffer("w13_fp8", torch.empty((num_experts, 2 * intermediate_size, hidden_size), dtype=torch.uint8))
        self.register_buffer("w13_sc",  torch.empty((num_experts, 2 * intermediate_size, hidden_size // 32), dtype=torch.uint8))
        self.register_buffer("w2_fp8",  torch.empty((num_experts, hidden_size, intermediate_size), dtype=torch.uint8))
        self.register_buffer("w2_sc",   torch.empty((num_experts, hidden_size, intermediate_size // 32), dtype=torch.uint8))

    @torch.no_grad()
    def load_bf16_experts(self, w13_bf16: torch.Tensor, w2_bf16: torch.Tensor):
        """Quantize [E, 2*N, K] & [E, K, N] BF16 experts into OCP MXFP8 (ue8m0) in-place."""
        for e in range(self.num_experts):
            q13, s13 = _ops.quantize_mxfp8(w13_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous())
            self.w13_fp8[e].copy_(q13); self.w13_sc[e].copy_(s13)
            q2, s2 = _ops.quantize_mxfp8(w2_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous())
            self.w2_fp8[e].copy_(q2); self.w2_sc[e].copy_(s2)

    @torch.no_grad()
    def forward_routed(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.hidden_size)
        xb = x2d if x2d.dtype == torch.bfloat16 else x2d.to(torch.bfloat16)
        out = _ops.moe_decode_mxfp8(
            xb, topk_ids, topk_weights,
            self.w13_fp8, self.w13_sc,
            self.w2_fp8, self.w2_sc,
        )
        out = out.view(*orig_shape, self.hidden_size)
        return out if x.dtype == torch.bfloat16 else out.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x.reshape(-1, self.hidden_size)
        logits = self.router(x2d.to(self.router.weight.dtype)).float()
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        return self.forward_routed(x, topk_ids.to(torch.int32), topk_w)


def inkling2_logical_layer_schedule() -> list:
    """Exact 48-logical-layer 3x Looped Core execution schedule of Inkling-2-Mini (24 physical layers)."""
    prelude = list(range(0, 6))       # Layers 0..5   (1x)
    core    = list(range(6, 18)) * 3  # Layers 6..17  (3x looped!)
    coda    = list(range(18, 24))     # Layers 18..23 (1x: 18-19 NVFP4, 20-23 MXFP8)
    return prelude + core + coda


def inkling2_vram_footprint_gb(num_nvfp4_layers: int = 20, num_mxfp8_layers: int = 4,
                               E: int = 128, K: int = 2304, N: int = 1152) -> dict:
    """Calculate exact native VRAM footprint of Inkling-2-Mini 26.4B on 16 GB RX 9060 XT."""
    # MoE weights: E * (2*N*K + K*N) = E * 3*N*K elements/layer
    moe_elems = E * 3 * N * K
    nvfp4_layer_gb = moe_elems * (0.5 + 1.0 / 16.0) / 1e9
    mxfp8_layer_gb = moe_elems * (1.0 + 1.0 / 32.0) / 1e9
    # Attention GQA 24:8 (Wq: 3072x2304, Wk/Wv: 1024x2304, Wo: 2304x3072) in DeepGEMM FP8 (~12.2M params/layer)
    attn_fp8_gb = 24 * (3072 * K + 2 * 1024 * K + K * 3072) * 1.01 / 1e9
    moe_nvfp4_total = num_nvfp4_layers * nvfp4_layer_gb
    moe_mxfp8_total = num_mxfp8_layers * mxfp8_layer_gb
    return {
        "nvfp4_layer_mb": nvfp4_layer_gb * 1e3,
        "mxfp8_layer_mb": mxfp8_layer_gb * 1e3,
        "moe_nvfp4_20L_gb": moe_nvfp4_total,
        "moe_mxfp8_4L_gb": moe_mxfp8_total,
        "attn_24L_fp8_gb": attn_fp8_gb,
        "total_backbone_gb": moe_nvfp4_total + moe_mxfp8_total + attn_fp8_gb,
    }
