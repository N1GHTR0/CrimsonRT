"""Shared inputs of the ComfyUI comparison: prompts, reference file, schedule and the printed metrics."""
import os
import statistics
import time

import torch

REPO = os.environ.get("QWEN_REPO", "Qwen/Qwen-Image-2.1-Turbo")
REF = os.environ.get("CRIMSON_REF", os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.pt"))
LOAD = dict(torch_dtype=torch.bfloat16, local_files_only=bool(os.environ.get("QWEN_LOCAL_ONLY")))  # QWEN_LOCAL_ONLY=1: never contact the Hub
SIDE, STEPS, TOKENS = 1024, 8, 4096
PROMPTS = {
    "samurai": "A cinematic ultra-detailed photograph of a cyberpunk samurai standing in rain-soaked neon Tokyo streets at night, reflections on wet asphalt, dramatic lighting, 85mm lens",
    "portrait": "A close-up portrait of an elderly fisherman with deep wrinkles and a white beard, soft window light, film grain",
    "sign": "A wooden shop sign that reads \"OPEN DAILY 9-18\" above a small bakery window full of bread, morning sun",
    "landscape": "Aerial view of turquoise lakes between snowy mountains at sunrise, thin fog over pine forests, highly detailed",
    "drawing": "Flat vector illustration of a red fox reading a book under a tree, simple shapes, pastel colors, white background",
}


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def time_runs(run, warmup=2, runs=5):
    """Median, minimum and maximum seconds of `run()` after `warmup` untimed calls."""
    for _ in range(warmup):
        run()
    torch.cuda.reset_peak_memory_stats()
    t = []
    for _ in range(runs):
        t0 = sync_time()
        run()
        t.append(sync_time() - t0)
    return statistics.median(t), min(t), max(t)


def report(name, timing, steps_ms, peak, errors):
    med, lo, hi = timing
    print(f"SPEED {name}: {STEPS} steps {med:.3f} s [{lo:.3f}-{hi:.3f}] | first step {steps_ms[0]:.0f} ms, other steps {statistics.median(steps_ms[1:]):.1f} ms | peak {peak:.2f} GB", flush=True)
    if errors:
        every = [e for v in errors.values() for e in v]
        print(f"ERROR {name}: mean per-step relative L2 vs BF16 {sum(every) / len(every):.4f} | " + " | ".join(f"{k} " + " ".join(f"{e:.4f}" for e in v) for k, v in errors.items()), flush=True)
