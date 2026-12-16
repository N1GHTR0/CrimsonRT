#!/usr/bin/env bash
# Reproducible Qwen/Qwen-Image-2.1-Turbo (1024x1024, 8-step) End-to-End silicon log collector.
# Covers:
#   [1/7] AOTriton BF16 baseline vs CrimsonRT (bench_qwen_image_21.py --layers 8)
#   [2/7] BEFORE: CPU BF16 text_encoder + online BF16->FP8 DiT + tiled BF16/L16b VAE
#   [3/7] AFTER Step 1: CPU BF16 text_encoder + pre-quantized DeepGEMM FP8 DiT safetensors
#   [4/7] AFTER Step 2: Pre-quantized FP8 GPU text_encoder + pre-quantized DeepGEMM FP8 DiT safetensors
#   [5/7] Low-VRAM NVFP4 (Per-Token 4/6 + H128 + tiled BF16/L16b VAE)
#   [6/7] 5-Prompt CPU cold vs RAM-hot + FP8 GPU text_encoder embedding & image PSNR/SSIM
#   [7/7] RDNA4AdaLNCache vs uncached PSNR/SSIM (8-step Turbo, warm tiled BF16/L16b VAE)
# Usage: ./scripts/run_qwen_e2e_bench.sh [output_log_path]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3 )}"
GPU_ARCH="${RDNA4_GPU_TARGET:-$($PYTHON_BIN -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])" 2>/dev/null || echo gfx1200)}"
GPU_NAME="$($PYTHON_BIN -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo unknown_gpu)"
SLUG="$(echo "${GPU_NAME}_${GPU_ARCH}" | tr '[:upper:] /' '[:lower:]__' | tr -cd 'a-z0-9_')"
OUT_LOG="${1:-benchmarks/results/${SLUG}_qwen21_e2e.txt}"
CACHE_DIR="${CRIMSONRT_CACHE_DIR:-$HOME/.cache/crimsonrt}"
DIT_FP8="${CACHE_DIR}/qwen_image_21_turbo_dit_deepgemm_fp8.safetensors"
TE_FP8="${CACHE_DIR}/qwen_image_21_turbo_te_deepgemm_fp8.safetensors"
mkdir -p "$(dirname "$OUT_LOG")" "$CACHE_DIR"

GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if git diff --quiet 2>/dev/null && git diff --cached --quiet 2>/dev/null; then
    GIT_TREE="clean"
else
    GIT_TREE="dirty"
fi

export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TQDM_DISABLE=1

{
    echo "===================================================================================================="
    echo "  CrimsonRT Reproducible Qwen-Image-2.1-Turbo E2E Log (1024x1024, 8-step, DiT+Tiled BF16/L16b VAE)"
    echo "  Date:      $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "  GPU:       ${GPU_NAME} (${GPU_ARCH})"
    echo "  Commit:    ${GIT_COMMIT} (${GIT_TREE})"
    echo "  PyTorch:   $($PYTHON_BIN -c 'import torch; print(torch.__version__, "HIP:", torch.version.hip)')"
    echo "  Diffusers: $($PYTHON_BIN -c 'import diffusers; print(diffusers.__version__)')"
    echo "===================================================================================================="
    echo ""

    echo ">>> [1/7] AOTriton BF16 Baseline vs CrimsonRT (TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python/bench_qwen_image_21.py --repo Qwen/Qwen-Image-2.1-Turbo --layers 8 --local-only)"
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 "$PYTHON_BIN" -W ignore python/bench_qwen_image_21.py \
        --repo Qwen/Qwen-Image-2.1-Turbo --layers 8 --local-only
    echo ""

    echo ">>> [2/7] BEFORE (Clean process): CPU BF16 text_encoder + online BF16->FP8 DiT + tiled BF16/L16b VAE"
    "$PYTHON_BIN" -W ignore python/run_qwen_image_21_turbo.py \
        --mode deepgemm_fp8 --bench-warm --local-only \
        --out /tmp/crimsonrt_e2e_before.png
    echo ""

    echo ">>> [3/7] AFTER Step 1 (Clean process): CPU BF16 text_encoder + pre-quantized FP8 DiT safetensors"
    "$PYTHON_BIN" -W ignore python/run_qwen_image_21_turbo.py \
        --mode deepgemm_fp8 --bench-warm --local-only \
        --quantized-dit "${DIT_FP8}" --save-quantized \
        --out /tmp/crimsonrt_e2e_after_dit.png
    "$PYTHON_BIN" -W ignore -c '
import numpy as np
from PIL import Image
a = np.array(Image.open("/tmp/crimsonrt_e2e_before.png"))
b = np.array(Image.open("/tmp/crimsonrt_e2e_after_dit.png"))
diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
print(f"[VERIFY BEFORE vs AFTER-DiT IMAGE] exact_equal={bool(np.array_equal(a, b))} | max_pixel_diff={int(diff.max())} | mean_abs_diff={float(diff.mean()):.6f}")
'
    echo ""

    echo ">>> [4/7] AFTER Step 2 (Clean process): Pre-quantized FP8 GPU text_encoder + pre-quantized FP8 DiT safetensors"
    "$PYTHON_BIN" -W ignore python/run_qwen_image_21_turbo.py \
        --mode deepgemm_fp8 --bench-warm --local-only \
        --quantized-te "${TE_FP8}" --quantized-dit "${DIT_FP8}" --save-quantized \
        --out /tmp/crimsonrt_e2e_after_both.png
    echo ""

    echo ">>> [5/7] Low-VRAM NVFP4 (Clean process): CPU BF16 text_encoder + online NVFP4 DiT + tiled BF16/L16b VAE"
    "$PYTHON_BIN" -W ignore python/run_qwen_image_21_turbo.py \
        --mode nvfp4 --bench-warm --local-only \
        --out /tmp/crimsonrt_e2e_nvfp4.png
    echo ""

    echo ">>> [6/7] 5-Prompt CPU Cold vs RAM-Hot & FP8 GPU Text Encoder Embedding + 1024x1024 Image PSNR/SSIM"
    "$PYTHON_BIN" -W ignore python/eval_fp8_text_encoder.py --local-only
    echo ""

    echo ">>> [7/7] RDNA4AdaLNCache vs Uncached PSNR/SSIM (8-step Turbo, warm tiled BF16+L16b VAE, pre-quantized DiT)"
    "$PYTHON_BIN" -W ignore -c '
import gc, math, os, time, numpy as np, torch, torch.nn.functional as F
from diffusers import QwenImage21Pipeline
import rdna4_kernels as r4

def compute_psnr(a, b):
    mse = np.mean((a[..., :3].astype(np.float64) - b[..., :3].astype(np.float64)) ** 2)
    return 99.99 if mse < 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))

def compute_ssim(a, b):
    x = torch.from_numpy(a[..., :3].astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    y = torch.from_numpy(b[..., :3].astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
    c = torch.arange(11, dtype=torch.float32) - 5.0
    g1 = torch.exp(-(c ** 2) / (2.0 * 1.5 ** 2)); g1 = g1 / g1.sum()
    w = (g1[:, None] @ g1[None, :]).unsqueeze(0).unsqueeze(0).expand(3, 1, 11, 11).contiguous()
    mx, my = F.conv2d(x, w, padding=5, groups=3), F.conv2d(y, w, padding=5, groups=3)
    sx2 = F.conv2d(x * x, w, padding=5, groups=3) - mx * mx
    sy2 = F.conv2d(y * y, w, padding=5, groups=3) - my * my
    sxy = F.conv2d(x * y, w, padding=5, groups=3) - mx * my
    C1, C2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    return float((((2*mx*my+C1)*(2*sxy+C2))/((mx*mx+my*my+C1)*(sx2+sy2+C2))).mean().item())

repo = "Qwen/Qwen-Image-2.1-Turbo"
prompt = "A cinematic ultra-detailed photograph of a cyberpunk samurai standing in rain-soaked neon Tokyo streets at night, reflections on wet asphalt, 85mm lens, shallow depth of field"
cache_dir = os.environ.get("CRIMSONRT_CACHE_DIR", os.path.expanduser("~/.cache/crimsonrt"))
dit_fp8 = os.path.join(cache_dir, "qwen_image_21_turbo_dit_deepgemm_fp8.safetensors")

pipe_te = QwenImage21Pipeline.from_pretrained(repo, transformer=None, vae=None, dtype=torch.bfloat16, local_files_only=True)
with torch.no_grad():
    pe, pm, _ = pipe_te.encode_prompt(prompt=prompt, device=torch.device("cpu"))
del pipe_te; gc.collect()

tr = r4.load_quantized_qwen_image_21_transformer(repo, dit_fp8, device="cuda", local_files_only=True)
pipe = QwenImage21Pipeline.from_pretrained(repo, text_encoder=None, transformer=tr, dtype=torch.bfloat16, local_files_only=True)
r4.optimize_qwen_image_21_vae(pipe.vae, dtype=torch.bfloat16)
pipe.vae.enable_tiling()
pipe.vae.to("cuda")
gc.collect(); torch.cuda.empty_cache()

pe_gpu = pe.to("cuda", dtype=torch.bfloat16)
pm_gpu = pm.to("cuda") if pm is not None else None
init_lat = torch.randn((1, 4096, tr.config.in_channels), generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)

with torch.no_grad():
    _ = pipe(prompt_embeds=pe_gpu, prompt_embeds_mask=pm_gpu, latents=init_lat.clone().to("cuda"), width=1024, height=1024, num_inference_steps=8, use_kv_cache=True).images[0]
torch.cuda.synchronize()

r4.disable_adaln_cache(pipe.transformer)
torch.cuda.synchronize(); t0 = time.perf_counter()
with torch.no_grad():
    img_uncached = np.array(pipe(prompt_embeds=pe_gpu, prompt_embeds_mask=pm_gpu, latents=init_lat.clone().to("cuda"), width=1024, height=1024, num_inference_steps=8, use_kv_cache=True).images[0])
torch.cuda.synchronize(); t_uncached = time.perf_counter() - t0
print(f"[Uncached 8-step Turbo]          DiT+VAE (warm) = {t_uncached:.2f}s (1.00x)")

for thresh in [0.12, 0.30]:
    cache = r4.enable_adaln_cache(pipe.transformer, rel_l1_thresh=thresh, warmup_steps=1, cooldown_steps=1, total_steps=7, max_consec_skip=2)
    cache.reset()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        img_cached = np.array(pipe(prompt_embeds=pe_gpu, prompt_embeds_mask=pm_gpu, latents=init_lat.clone().to("cuda"), width=1024, height=1024, num_inference_steps=8, use_kv_cache=True).images[0])
    torch.cuda.synchronize(); t_cached = time.perf_counter() - t0
    psnr = compute_psnr(img_cached, img_uncached)
    ssim = compute_ssim(img_cached, img_uncached)
    hr = cache.stats["hit_rate"] * 100.0
    print(f"[AdaLNCache th={thresh:.2f} 8-step Turbo] DiT+VAE (warm) = {t_cached:.2f}s ({t_uncached/t_cached:.2f}x vs uncached) | hits={cache.hits}/{cache.hits+cache.misses} ({hr:.1f}%) | vs Uncached: PSNR={psnr:.2f} dB | SSIM={ssim:.5f}")
'
} 2>&1 | tee "$OUT_LOG"

echo ""
echo "Raw Qwen E2E benchmark log saved to: $OUT_LOG"
