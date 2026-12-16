#!/usr/bin/env bash
# One-command reproducible CrimsonRT silicon benchmark & raw log collector.
# Runs ALL 10 C++/HIP benchmark suites + PyTorch extension verification.
# Works on AMD Radeon RX 9060 XT (gfx1200) and RX 9070 / 9070 XT (gfx1201).
# Usage: ./scripts/run_benchmarks.sh [output_log_path]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3 )}"
GPU_ARCH="${RDNA4_GPU_TARGET:-$($PYTHON_BIN -c "import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])" 2>/dev/null || echo gfx1200)}"
GPU_NAME="$($PYTHON_BIN -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo unknown_gpu)"
SLUG="$(echo "${GPU_NAME}_${GPU_ARCH}" | tr '[:upper:] /' '[:lower:]__' | tr -cd 'a-z0-9_')"
OUT_LOG="${1:-benchmarks/results/${SLUG}.txt}"
mkdir -p "$(dirname "$OUT_LOG")"

GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if git diff --quiet 2>/dev/null && git diff --cached --quiet 2>/dev/null; then
    GIT_TREE="clean"
else
    GIT_TREE="dirty"
fi

{
    echo "===================================================================================================="
    echo "  CrimsonRT Reproducible Silicon Benchmark Log (All 10 C++ Benchmarks + PyTorch Ops)"
    echo "  Date:    $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "  GPU:     ${GPU_NAME} (${GPU_ARCH})"
    echo "  Commit:  ${GIT_COMMIT} (${GIT_TREE})"
    echo "  hipcc:   $(hipcc --version | head -n 1)"
    echo "  PyTorch: $($PYTHON_BIN -c 'import torch; print(torch.__version__, "HIP:", torch.version.hip)')"
    echo "===================================================================================================="
    echo ""

    echo ">>> [1/12] Building all 10 C++ benchmarks for ${GPU_ARCH}..."
    cmake -B build -DRDNA4_GPU_TARGET="${GPU_ARCH}" -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1
    cmake --build build -j"$(nproc)" >/dev/null 2>&1
    echo "Build complete."
    echo ""

    echo ">>> [2/12] Running L01-L06 Fusions (bench_all_fusions)..."
    ./build/bench_all_fusions
    echo ""

    echo ">>> [3/12] Running L07-L11 Advanced Fusions & FlashAttention-2 (bench_advanced_fusions)..."
    ./build/bench_advanced_fusions
    echo ""

    echo ">>> [4/12] Running Block-Scaled Quantization Accuracy (bench_quant_accuracy)..."
    ./build/bench_quant_accuracy
    echo ""

    echo ">>> [5/12] Running L12 SageAttention-2++ Quality & 5x Swapped-Order Speed vs L11 FA2 (bench_sage_attention)..."
    ./build/bench_sage_attention
    echo ""

    echo ">>> [6/12] Running L13 7-in-1 QKV-SagePrep + L12 End-to-End Attention Block (bench_qkv_sage_e2e)..."
    ./build/bench_qkv_sage_e2e
    echo ""

    echo ">>> [7/12] Running L14 GQA Split-KV FlashDecoding (bench_flash_decoding)..."
    ./build/bench_flash_decoding
    echo ""

    echo ">>> [8/12] Running DeepGEMM 1x128 Block-Scaled FP8 Fusions (bench_deepgemm_fusions)..."
    ./build/bench_deepgemm_fusions
    echo ""

    echo ">>> [9/12] Running L15 Decode GEMV (bench_gemv_decode)..."
    ./build/bench_gemv_decode
    echo ""

    echo ">>> [10/12] Running L16 VAE GroupNorm+SiLU (bench_vae_groupnorm)..."
    ./build/bench_vae_groupnorm
    echo ""

    echo ">>> [11/12] Running L17/L17b Experimental Inkling-2-Mini Sparse MoE (bench_inkling2_moe)..."
    ./build/bench_inkling2_moe
    echo ""

    echo ">>> [12/12] Running PyTorch Extension Verification (python/rdna4_kernels/test_ops.py)..."
    "$PYTHON_BIN" -W ignore python/rdna4_kernels/test_ops.py
} 2>&1 | tee "$OUT_LOG"

echo ""
echo "Raw benchmark log saved to: $OUT_LOG"
