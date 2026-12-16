"""Native AMD RDNA 4 (gfx1200 / gfx1201) Inference Engine for thinkingmachines/Inkling-2-Mini.

Architecture (verified from thinkingmachines/Inkling-2-Mini & transformers Inkling2LoopForCausalLM):
  - 26.4B total parameters / 3.4B active parameters per token
  - 24 physical layers executed as 48 logical layer visits (3x Looped Core):
      * Prelude:      Layers 0..5   (1 pass  =  6 visits)
      * Looped Core:  Layers 6..17  (3 passes = 36 visits)
      * Coda:         Layers 18..23 (1 pass  =  6 visits)
  - Dimensions: hidden_size=2304, intermediate_size=1152, Hq=24, Hkv=8, head_dim=128
  - Exact Softcapped SwiGLU: (4.0 * tanh(g/4.0)) * sigmoid(g) * (25.0 * tanh(u/25.0))
  - Sparse MoE: E=128 experts, Top-8 active per token:
      * Native NVFP4 (1x16 E2M1 + E4M3 + Four-Over-Six MAE + per-token scale)
      * Native MXFP8 (1x32 E4M3 + OCP ue8m0 exponent scale)
  - Supports M=1 direct 0-atomic decode (L17), M=2..8 grouped DSpark MTP speculative decode (L17b),
    and arbitrary M>8 prompt prefill via chunked L17b!
  - Streaming BF16 safetensors loader (load_inkling2_rdna4): quantizes a 53.5 GB BF16 checkpoint
    layer-by-layer directly onto RX 9060 XT (16 GB VRAM) using < 4 GB system RAM!
"""
import gc
import os
import re
import time
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import _rdna4_ops as _ops
from .linear import RDNA4DeepGEMMLinear


class RDNA4Inkling2NVFP4MoE(nn.Module):
    """Native NVFP4 (1x16 E2M1 + E4M3 + Four-Over-Six + per-token) Top-K Sparse MoE experts.
    Drop-in replacement for transformers' Inkling2LoopExperts (573 MB/layer for E=128, K=2304, N=1152).
    """
    def __init__(self, num_experts: int = 128, hidden_size: int = 2304,
                 intermediate_size: int = 1152, top_k: int = 8,
                 gate_cap: float = 0.0, up_cap: float = 0.0, has_router: bool = True):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16) if has_router else None
        self.register_buffer("w13_fp4", torch.empty((num_experts, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8))
        self.register_buffer("w13_sc",  torch.empty((num_experts, 2 * intermediate_size, hidden_size // 16), dtype=torch.uint8))
        self.register_buffer("w13_gs",  torch.ones((num_experts,), dtype=torch.float32))
        self.register_buffer("w2_fp4",  torch.empty((num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8))
        self.register_buffer("w2_sc",   torch.empty((num_experts, hidden_size, intermediate_size // 16), dtype=torch.uint8))
        self.register_buffer("w2_gs",   torch.ones((num_experts,), dtype=torch.float32))

    @torch.no_grad()
    def load_w13_bf16(self, w13_bf16: torch.Tensor):
        """Quantize [E, 2*N, K] BF16 gate_up_proj into Four-Over-Six NVFP4 on GPU."""
        for e in range(self.num_experts):
            w13e = w13_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous()
            gs13 = max(float(w13e.abs().max().item()) / (6.0 * 256.0), 1e-4)
            q13, s13 = _ops.quantize_nvfp4(w13e, gs13, 0)
            self.w13_fp4[e].copy_(q13); self.w13_sc[e].copy_(s13); self.w13_gs[e] = gs13

    @torch.no_grad()
    def load_w2_bf16(self, w2_bf16: torch.Tensor):
        """Quantize [E, K, N] BF16 down_proj into Four-Over-Six NVFP4 on GPU."""
        for e in range(self.num_experts):
            w2e = w2_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous()
            gs2 = max(float(w2e.abs().max().item()) / (6.0 * 256.0), 1e-4)
            q2, s2 = _ops.quantize_nvfp4(w2e, gs2, 0)
            self.w2_fp4[e].copy_(q2); self.w2_sc[e].copy_(s2); self.w2_gs[e] = gs2

    @torch.no_grad()
    def load_bf16_experts(self, w13_bf16: torch.Tensor, w2_bf16: torch.Tensor):
        self.load_w13_bf16(w13_bf16)
        self.load_w2_bf16(w2_bf16)

    @torch.no_grad()
    def forward_routed(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.hidden_size)
        xb = x2d if x2d.dtype == torch.bfloat16 else x2d.to(torch.bfloat16)
        ids = topk_ids.reshape(-1, self.top_k).to(torch.int32)
        wts = topk_weights.reshape(-1, self.top_k).to(torch.float32)
        M = xb.size(0)
        if M <= 8:
            out = _ops.moe_decode_nvfp4(
                xb, ids, wts,
                self.w13_fp4, self.w13_sc, self.w13_gs,
                self.w2_fp4, self.w2_sc, self.w2_gs,
                0.0, 0.0, self.gate_cap, self.up_cap,
            )
        else:
            # Prompt prefill (M > 8): process in 8-token grouped-expert L17b chunks (0 extra VRAM!)
            out = torch.empty((M, self.hidden_size), dtype=torch.bfloat16, device=xb.device)
            for s in range(0, M, 8):
                e = min(s + 8, M)
                out[s:e] = _ops.moe_decode_nvfp4(
                    xb[s:e], ids[s:e], wts[s:e],
                    self.w13_fp4, self.w13_sc, self.w13_gs,
                    self.w2_fp4, self.w2_sc, self.w2_gs,
                    0.0, 0.0, self.gate_cap, self.up_cap,
                )
        out = out.view(*orig_shape, self.hidden_size)
        return out if x.dtype == torch.bfloat16 else out.to(x.dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: Optional[torch.Tensor] = None,
                top_k_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        if top_k_index is not None and top_k_weights is not None:
            return self.forward_routed(hidden_states, top_k_index, top_k_weights)
        x2d = hidden_states.reshape(-1, self.hidden_size)
        logits = self.router(x2d.to(self.router.weight.dtype)).float()
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        return self.forward_routed(hidden_states, topk_ids.to(torch.int32), topk_w)


class RDNA4Inkling2MXFP8MoE(nn.Module):
    """Native OCP MXFP8 (1x32 E4M3 + ue8m0 exponent scale) Top-K Sparse MoE experts.
    Drop-in replacement for transformers' Inkling2LoopExperts (1051 MB/layer for E=128, K=2304, N=1152).
    """
    def __init__(self, num_experts: int = 128, hidden_size: int = 2304,
                 intermediate_size: int = 1152, top_k: int = 8,
                 gate_cap: float = 0.0, up_cap: float = 0.0, has_router: bool = True):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16) if has_router else None
        self.register_buffer("w13_fp8", torch.empty((num_experts, 2 * intermediate_size, hidden_size), dtype=torch.uint8))
        self.register_buffer("w13_sc",  torch.empty((num_experts, 2 * intermediate_size, hidden_size // 32), dtype=torch.uint8))
        self.register_buffer("w2_fp8",  torch.empty((num_experts, hidden_size, intermediate_size), dtype=torch.uint8))
        self.register_buffer("w2_sc",   torch.empty((num_experts, hidden_size, intermediate_size // 32), dtype=torch.uint8))

    @torch.no_grad()
    def load_w13_bf16(self, w13_bf16: torch.Tensor):
        for e in range(self.num_experts):
            q13, s13 = _ops.quantize_mxfp8(w13_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous())
            self.w13_fp8[e].copy_(q13); self.w13_sc[e].copy_(s13)

    @torch.no_grad()
    def load_w2_bf16(self, w2_bf16: torch.Tensor):
        for e in range(self.num_experts):
            q2, s2 = _ops.quantize_mxfp8(w2_bf16[e].to(device="cuda", dtype=torch.bfloat16).contiguous())
            self.w2_fp8[e].copy_(q2); self.w2_sc[e].copy_(s2)

    @torch.no_grad()
    def load_bf16_experts(self, w13_bf16: torch.Tensor, w2_bf16: torch.Tensor):
        self.load_w13_bf16(w13_bf16)
        self.load_w2_bf16(w2_bf16)

    @torch.no_grad()
    def forward_routed(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.hidden_size)
        xb = x2d if x2d.dtype == torch.bfloat16 else x2d.to(torch.bfloat16)
        ids = topk_ids.reshape(-1, self.top_k).to(torch.int32)
        wts = topk_weights.reshape(-1, self.top_k).to(torch.float32)
        M = xb.size(0)
        if M <= 8:
            out = _ops.moe_decode_mxfp8(
                xb, ids, wts,
                self.w13_fp8, self.w13_sc, self.w2_fp8, self.w2_sc,
                self.gate_cap, self.up_cap,
            )
        else:
            out = torch.empty((M, self.hidden_size), dtype=torch.bfloat16, device=xb.device)
            for s in range(0, M, 8):
                e = min(s + 8, M)
                out[s:e] = _ops.moe_decode_mxfp8(
                    xb[s:e], ids[s:e], wts[s:e],
                    self.w13_fp8, self.w13_sc, self.w2_fp8, self.w2_sc,
                    self.gate_cap, self.up_cap,
                )
        out = out.view(*orig_shape, self.hidden_size)
        return out if x.dtype == torch.bfloat16 else out.to(x.dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: Optional[torch.Tensor] = None,
                top_k_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        if top_k_index is not None and top_k_weights is not None:
            return self.forward_routed(hidden_states, top_k_index, top_k_weights)
        x2d = hidden_states.reshape(-1, self.hidden_size)
        logits = self.router(x2d.to(self.router.weight.dtype)).float()
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        return self.forward_routed(hidden_states, topk_ids.to(torch.int32), topk_w)


class _CPUEmbeddingWrapper(nn.Module):
    """Keeps [201024, 2304] BF16 embedding table (926 MB) in CPU RAM to save ~1 GB VRAM on 16 GB GPUs!
    Stored outside nn.Module._modules so model.device cleanly reports cuda:0 for HF generate().
    """
    def __init__(self, orig_embed: nn.Module):
        super().__init__()
        self.__dict__["_cpu_embed"] = orig_embed.to("cpu")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.__dict__["_cpu_embed"](input_ids.to("cpu"))
        return out.to(device="cuda", non_blocking=True)


def inkling2_logical_layer_schedule() -> list:
    """Exact 48-logical-layer 3x Looped Core execution schedule of Inkling-2-Mini (24 physical layers)."""
    prelude = list(range(0, 6))       # Layers 0..5   (1x)
    core    = list(range(6, 18)) * 3  # Layers 6..17  (3x looped!)
    coda    = list(range(18, 24))     # Layers 18..23 (1x)
    return prelude + core + coda


def inkling2_vram_footprint_gb(num_nvfp4_layers: int = 20, num_mxfp8_layers: int = 4,
                               E: int = 128, K: int = 2304, N: int = 1152) -> dict:
    """Calculate exact native VRAM footprint of Inkling-2-Mini 26.4B on 16 GB RX 9060 XT."""
    moe_elems = E * 3 * N * K
    nvfp4_layer_gb = moe_elems * (0.5 + 1.0 / 16.0) / 1e9
    mxfp8_layer_gb = moe_elems * (1.0 + 1.0 / 32.0) / 1e9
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


@torch.no_grad()
def load_inkling2_rdna4(
    repo_or_path: str,
    mxfp8_tail_layers: int = 0,
    fp8_lm_head: bool = True,
    fp8_attn: bool = True,
    cpu_embeddings: bool = True,
    local_files_only: bool = True,
    verbose: bool = True,
):
    """Stream-load a full-precision BF16 Inkling-2-Mini checkpoint (53.5 GB) directly onto RDNA 4 GPU
    using < 4 GB system RAM by intercepting transformers' set_param_for_module!

    VRAM Budget on AMD RX 9060 XT (16 GB):
      - mxfp8_tail_layers=0 (default, all 24 MoE NVFP4 4/6 + FP8 Attn/LMHead + CPU Embed): ~14.6 GB VRAM!
      - mxfp8_tail_layers=4 (20 NVFP4 + 4 MXFP8, for 24-32 GB GPUs like RX 9070 / AI Pro R9700): ~16.6 GB VRAM!
    """
    from transformers import AutoConfig, Inkling2LoopForCausalLM
    from transformers import core_model_loading, modeling_utils

    t0 = time.perf_counter()
    full_cfg = AutoConfig.from_pretrained(repo_or_path, local_files_only=local_files_only)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    n_layers = text_cfg.num_hidden_layers
    mxfp8_start = n_layers - max(0, min(mxfp8_tail_layers, n_layers))
    gate_cap = float(getattr(text_cfg, "mlp_gate_softcap", 4.0))
    up_cap   = float(getattr(text_cfg, "mlp_up_softcap", 25.0))

    if verbose:
        mx_msg = f", MXFP8 layers {mxfp8_start}..{n_layers-1}" if mxfp8_start < n_layers else ""
        print(f"[RDNA4-Inkling2] Streaming {repo_or_path} -> GPU (NVFP4 layers 0..{mxfp8_start-1}{mx_msg}, "
              f"gate_cap={gate_cap}, up_cap={up_cap})")

    orig_set_param = core_model_loading.set_param_for_module
    orig_safe_open = modeling_utils.safe_open
    quantized_experts = {}
    quantized_linears = []
    expert_pat = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")

    def _streaming_set_param(model, target_name, param_value, loading_info, hf_quantizer):
        # 1. Intercept MoE experts -> quantize straight to GPU NVFP4/MXFP8 & drop BF16 CPU buffer!
        m = expert_pat.match(target_name)
        if m is not None:
            layer_idx = int(m.group(1))
            which = m.group(2)
            loading_info.missing_keys.discard(target_name)
            qmod = quantized_experts.get(layer_idx)
            if qmod is None:
                cls = RDNA4Inkling2MXFP8MoE if layer_idx >= mxfp8_start else RDNA4Inkling2NVFP4MoE
                qmod = cls(
                    num_experts=text_cfg.n_routed_experts,
                    hidden_size=text_cfg.hidden_size,
                    intermediate_size=text_cfg.moe_intermediate_size,
                    top_k=text_cfg.num_experts_per_tok,
                    gate_cap=gate_cap,
                    up_cap=up_cap,
                    has_router=False,
                ).cuda()
                quantized_experts[layer_idx] = qmod
            if which == "gate_up_proj":
                qmod.load_w13_bf16(param_value)
            else:
                qmod.load_w2_bf16(param_value)
            if verbose and which == "down_proj":
                kind = "MXFP8" if layer_idx >= mxfp8_start else "NVFP4"
                print(f"  [Layer {layer_idx:2d}/{n_layers-1}] Quantized 128 experts -> {kind} | "
                      f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")
            del param_value
            return

        # 2. Intercept large linear weights (lm_head + attention QKVO + o_proj.gate_proj) -> DeepGEMM FP8 on GPU!
        is_lm_head = (target_name == "lm_head.weight") and fp8_lm_head
        is_attn_lin = (
            fp8_attn
            and (target_name.endswith(".linear.weight") or target_name.endswith(".gate_proj.weight"))
            and ".self_attn." in target_name
            and param_value.dim() == 2
            and param_value.size(1) % 128 == 0
            and param_value.size(0) >= 256
        )
        if is_lm_head or is_attn_lin:
            loading_info.missing_keys.discard(target_name)
            mod_path = target_name[:-len(".weight")]
            w_gpu = param_value.to(device="cuda", dtype=torch.bfloat16).contiguous()
            out_f, in_f = w_gpu.shape
            qlin = RDNA4DeepGEMMLinear(in_f, out_f, has_bias=False, had_size=0).cuda()
            w8, ws = _ops.quantize_weight_deepgemm_fp8(w_gpu, 0)
            qlin.weight_fp8.copy_(w8); qlin.weight_scale.copy_(ws)
            quantized_linears.append((mod_path, qlin))
            del w_gpu, param_value
            return

        # 3. Keep giant embed_tokens on CPU if requested (saves 926 MB VRAM!)
        if cpu_embeddings and target_name == "model.embed_tokens.weight":
            orig_set_param(model, target_name, param_value.to(device="cpu", dtype=torch.bfloat16), loading_info, hf_quantizer)
            return

        # 4. All small weights (norms, routers, attn_res, short convs, message gates) -> GPU!
        dtype = torch.float32 if param_value.dtype == torch.float32 else torch.bfloat16
        orig_set_param(model, target_name, param_value.to(device="cuda", dtype=dtype), loading_info, hf_quantizer)

    prev_async_env = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    core_model_loading.set_param_for_module = _streaming_set_param
    # Use pread instead of mmap so 53 GB single-shard BF16 checkpoints stream cleanly on 30 GB RAM machines!
    modeling_utils.safe_open = lambda f, framework="pt", device="cpu", backend="pread", **kw: orig_safe_open(
        f, framework=framework, device=device, backend="pread", **kw
    )
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            repo_or_path,
            config=text_cfg,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=local_files_only,
        )
    finally:
        core_model_loading.set_param_for_module = orig_set_param
        modeling_utils.safe_open = orig_safe_open
        if prev_async_env is None:
            os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
        else:
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = prev_async_env

    # Attach quantized MoE experts & DeepGEMM FP8 linears onto the model tree
    for idx, qmod in quantized_experts.items():
        model.model.layers[idx].mlp.experts = qmod
    for mod_path, qlin in quantized_linears:
        parent_path, _, child_name = mod_path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, child_name, qlin)
    if cpu_embeddings:
        model.model.embed_tokens = _CPUEmbeddingWrapper(model.model.embed_tokens)

    # Ensure every remaining small parameter & buffer (norms, routers, biases, convs) is on CUDA!
    for _, p in model.named_parameters():
        if p.device.type != "cuda":
            p.data = p.data.to("cuda")
    for _, b in model.named_buffers():
        if b.device.type != "cuda":
            b.data = b.data.to("cuda")

    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    if verbose:
        print(f"[RDNA4-Inkling2] Ready in {time.perf_counter()-t0:.1f}s | "
              f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB | "
              f"MoE={len(quantized_experts)} layers | FP8-Linear={len(quantized_linears)}")
    return model
