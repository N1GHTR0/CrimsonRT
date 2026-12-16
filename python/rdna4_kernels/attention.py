"""RDNA 4 Turbo SageAttention-2++ helpers for PyTorch / Diffusers models."""
from typing import Optional
import torch
import torch.nn.functional as F
from . import _rdna4_ops as _ops


def rdna4_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    *,
    use_sage: bool = True,
    k_smooth: bool = True,
    had_128: bool = True,
    v_per_block: bool = False,
    fp8_qk: bool = False,
    min_seq_len: int = 256,
) -> torch.Tensor:
    """Drop-in replacement for torch.nn.functional.scaled_dot_product_attention on RDNA 4.
    Routes eligible (B, H, S, 128) BF16 attention calls to our zero-spill L12 Turbo
    SageAttention-2++ (up to 60.1 TFLOPS) or L11 BF16 FlashAttention-2, and cleanly falls
    back to PyTorch SDPA for arbitrary masks / non-128 head dims / tiny sequences.
    """
    if (
        attn_mask is None
        and dropout_p == 0.0
        and query.is_cuda
        and query.dim() == 4
        and query.size(-1) == 128
        and query.size(2) >= min_seq_len
        and key.size(2) >= min_seq_len
        and query.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and (query.size(1) % key.size(1) == 0)
    ):
        orig_dtype = query.dtype
        q_bf16 = query if orig_dtype == torch.bfloat16 else query.to(torch.bfloat16)
        k_bf16 = key if orig_dtype == torch.bfloat16 else key.to(torch.bfloat16)
        v_bf16 = value if orig_dtype == torch.bfloat16 else value.to(torch.bfloat16)
        sm_scale = 0.0 if scale is None else float(scale)
        if use_sage:
            out = _ops.sage_attention_bf16(
                q_bf16, k_bf16, v_bf16, is_causal, sm_scale,
                k_smooth, had_128, v_per_block, fp8_qk
            )
        else:
            out = _ops.flash_attention_bf16(q_bf16, k_bf16, v_bf16, is_causal, sm_scale)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
        is_causal=is_causal, scale=scale
    )


class SageAttentionSDPAContext:
    """Context manager that transparently routes F.scaled_dot_product_attention to RDNA 4 SageAttention-2++!"""
    def __init__(self, use_sage: bool = True, k_smooth: bool = True, had_128: bool = True,
                 v_per_block: bool = False, fp8_qk: bool = False, min_seq_len: int = 256):
        self.kwargs = dict(
            use_sage=use_sage, k_smooth=k_smooth, had_128=had_128,
            v_per_block=v_per_block, fp8_qk=fp8_qk, min_seq_len=min_seq_len
        )
        self._orig = None

    def __enter__(self):
        self._orig = F.scaled_dot_product_attention
        kw = self.kwargs
        orig = self._orig

        def _wrapped(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **extra):
            if extra.get("enable_gqa", False):
                # Our L12 SageAttention natively supports GQA (Hq % Hkv == 0)!
                pass
            if (
                attn_mask is None
                and dropout_p == 0.0
                and query.is_cuda
                and query.dim() == 4
                and query.size(-1) == 128
                and query.size(2) >= kw["min_seq_len"]
                and key.size(2) >= kw["min_seq_len"]
                and query.dtype in (torch.bfloat16, torch.float16)
                and key.dtype == query.dtype
                and value.dtype == query.dtype
                and (query.size(1) % key.size(1) == 0)
            ):
                orig_dtype = query.dtype
                q_bf16 = query if orig_dtype == torch.bfloat16 else query.to(torch.bfloat16)
                k_bf16 = key if orig_dtype == torch.bfloat16 else key.to(torch.bfloat16)
                v_bf16 = value if orig_dtype == torch.bfloat16 else value.to(torch.bfloat16)
                sm_scale = 0.0 if scale is None else float(scale)
                if kw["use_sage"]:
                    out = _ops.sage_attention_bf16(
                        q_bf16, k_bf16, v_bf16, is_causal, sm_scale,
                        kw["k_smooth"], kw["had_128"], kw["v_per_block"], kw["fp8_qk"]
                    )
                else:
                    out = _ops.flash_attention_bf16(q_bf16, k_bf16, v_bf16, is_causal, sm_scale)
                return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)
            return orig(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, scale=scale, **extra)

        F.scaled_dot_product_attention = _wrapped
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        F.scaled_dot_product_attention = self._orig
        return False
