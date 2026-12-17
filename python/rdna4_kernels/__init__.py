"""rdna4_kernels — Zero-Spill HIP/ROCm Kernel Engine for AMD RDNA 4 (gfx1200 / gfx1201)."""
from . import _rdna4_ops as _ops
from .linear import (
    RDNA4DeepGEMMLinear,
    RDNA4NVFP4Linear,
    quantize_model_deepgemm_fp8,
    quantize_model_nvfp4,
)
from .vae import RDNA4GroupNorm, RDNA4SpatialRMSNorm, patch_vae_fp16_rdna4
from .attention import rdna4_sdpa, SageAttentionSDPAContext
from .qwen_image_21 import (
    RDNA4DeepGEMMSwiGLU,
    RDNA4NVFP4SwiGLU,
    RDNA4FusedQKVNVFP4,
    RDNA4QwenImage21AttnProcessor,
    RDNA4AdaLNCache,
    set_qwen_image_21_sage_attention,
    optimize_qwen_image_21_transformer,
    optimize_qwen_image_21_vae,
    optimize_qwen_image_21_pipeline,
    enable_adaln_cache,
    reset_adaln_cache,
    disable_adaln_cache,
    save_quantized_qwen_image_21_transformer,
    load_quantized_qwen_image_21_transformer,
    optimize_qwen_image_21_text_encoder,
    save_quantized_qwen_image_21_text_encoder,
    load_quantized_qwen_image_21_text_encoder,
)
from .int8 import Int8Linear, int8_attention, pack_int8_weight, convert_transformer_int8
from .inkling2 import (
    RDNA4Inkling2NVFP4MoE,
    RDNA4Inkling2MXFP8MoE,
    inkling2_logical_layer_schedule,
    inkling2_vram_footprint_gb,
    load_inkling2_rdna4,
)

quantize_act_deepgemm_fp8    = _ops.quantize_act_deepgemm_fp8
quantize_weight_deepgemm_fp8 = _ops.quantize_weight_deepgemm_fp8
quantize_nvfp4               = _ops.quantize_nvfp4
quantize_nvfp4_pertoken      = _ops.quantize_nvfp4_pertoken
swiglu_quant_nvfp4_pertoken  = _ops.swiglu_quant_nvfp4_pertoken
adaln_quant_nvfp4_pertoken   = _ops.adaln_quant_nvfp4_pertoken
fwht_inplace                 = _ops.fwht_inplace
swiglu_quant_deepgemm_fp8    = _ops.swiglu_quant_deepgemm_fp8
adaln_quant_deepgemm_fp8     = _ops.adaln_quant_deepgemm_fp8
gated_residual_add_bf16      = _ops.gated_residual_add_bf16
gemm_bf16                    = _ops.gemm_bf16
gemm_deepgemm_fp8            = _ops.gemm_deepgemm_fp8
gemm_adaln_residual_deepgemm_fp8 = _ops.gemm_adaln_residual_deepgemm_fp8
gemm_nvfp4                   = _ops.gemm_nvfp4
flash_attention_bf16         = _ops.flash_attention_bf16
sage_attention_bf16          = _ops.sage_attention_bf16
qkv_sage_prep_deepgemm_fp8   = _ops.qkv_sage_prep_deepgemm_fp8
sage_attention_prequant      = _ops.sage_attention_prequant
sage_attention_prequant_bshd_fp8 = _ops.sage_attention_prequant_bshd_fp8
vae_groupnorm_silu           = _ops.vae_groupnorm_silu
vae_rmsnorm_silu             = _ops.vae_rmsnorm_silu
quantize_mxfp8               = _ops.quantize_mxfp8
moe_decode_nvfp4             = _ops.moe_decode_nvfp4
moe_decode_mxfp8             = _ops.moe_decode_mxfp8

__all__ = [
    "_ops",
    "quantize_act_deepgemm_fp8",
    "quantize_weight_deepgemm_fp8",
    "quantize_nvfp4",
    "quantize_nvfp4_pertoken",
    "swiglu_quant_nvfp4_pertoken",
    "adaln_quant_nvfp4_pertoken",
    "fwht_inplace",
    "swiglu_quant_deepgemm_fp8",
    "adaln_quant_deepgemm_fp8",
    "gated_residual_add_bf16",
    "gemm_bf16",
    "gemm_deepgemm_fp8",
    "gemm_adaln_residual_deepgemm_fp8",
    "gemm_nvfp4",
    "flash_attention_bf16",
    "sage_attention_bf16",
    "qkv_sage_prep_deepgemm_fp8",
    "sage_attention_prequant",
    "sage_attention_prequant_bshd_fp8",
    "vae_groupnorm_silu",
    "vae_rmsnorm_silu",
    "quantize_mxfp8",
    "moe_decode_nvfp4",
    "moe_decode_mxfp8",
    "RDNA4DeepGEMMLinear",
    "RDNA4NVFP4Linear",
    "quantize_model_deepgemm_fp8",
    "quantize_model_nvfp4",
    "RDNA4GroupNorm",
    "RDNA4SpatialRMSNorm",
    "patch_vae_fp16_rdna4",
    "rdna4_sdpa",
    "SageAttentionSDPAContext",
    "RDNA4DeepGEMMSwiGLU",
    "RDNA4NVFP4SwiGLU",
    "RDNA4FusedQKVNVFP4",
    "RDNA4QwenImage21AttnProcessor",
    "RDNA4AdaLNCache",
    "set_qwen_image_21_sage_attention",
    "optimize_qwen_image_21_transformer",
    "optimize_qwen_image_21_vae",
    "optimize_qwen_image_21_pipeline",
    "enable_adaln_cache",
    "reset_adaln_cache",
    "disable_adaln_cache",
    "save_quantized_qwen_image_21_transformer",
    "load_quantized_qwen_image_21_transformer",
    "optimize_qwen_image_21_text_encoder",
    "save_quantized_qwen_image_21_text_encoder",
    "load_quantized_qwen_image_21_text_encoder",
    "Int8Linear",
    "int8_attention",
    "pack_int8_weight",
    "convert_transformer_int8",
    "RDNA4Inkling2NVFP4MoE",
    "RDNA4Inkling2MXFP8MoE",
    "inkling2_logical_layer_schedule",
    "inkling2_vram_footprint_gb",
    "load_inkling2_rdna4",
]
