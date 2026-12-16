#!/usr/bin/env bash
# One-command reproducible CrimsonRT silicon benchmark & raw log collector.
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

{
    echo "===================================================================================================="
    echo "  CrimsonRT Reproducible Silicon Benchmark Log"
    echo "  Date:    $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "  GPU:     ${GPU_NAME} (${GPU_ARCH})"
    echo "  Commit:  $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "  hipcc:   $(hipcc --version | head -n 1)"
    echo "  PyTorch: $($PYTHON_BIN -c 'import torch; print(torch.__version__, "HIP:", torch.version.hip)')"
    echo "===================================================================================================="
    echo ""

    echo ">>> [1/5] Building C++ benchmarks for ${GPU_ARCH}..."
    cmake -B build -DRDNA4_GPU_TARGET="${GPU_ARCH}" -DCMAKE_BUILD_TYPE=Release >/dev/null 2>&1
    cmake --build build -j"$(nproc)" >/dev/null 2>&1
    echo "Build complete."
    echo ""

    echo ">>> [2/5] Running L01-L06 Fusions (bench_all_fusions)..."
    ./build/bench_all_fusions
    echo ""

    echo ">>> [3/5] Running L07-L11 Advanced Fusions & FlashAttention-2 (bench_advanced_fusions)..."
    ./build/bench_advanced_fusions
    echo ""

    echo ">>> [4/5] Running L12 SageAttention-2++ Quality & Speed vs L11 FA2 (bench_sage_attention)..."
    ./build/bench_sage_attention
    echo ""

    echo ">>> [5/5] Running PyTorch Extension Verification (python/rdna4_kernels/test_ops.py)..."
    "$PYTHON_BIN" -W ignore python/rdna4_kernels/test_ops.py
} 2>&1 | tee "$OUT_LOG"

echo ""
echo "Raw benchmark log saved to: $OUT_LOG"
