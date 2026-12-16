#!/usr/bin/env python3
"""Example 02: Native Inkling-2-Mini (26.4B / 3.4B Active, 3x Looped MoE) on 16 GB RX 9060 XT.

Streams any full-precision BF16 Inkling-2-Mini HuggingFace checkpoint layer-by-layer onto RDNA 4 GPU
using < 4 GB system RAM and ~14.6 GB VRAM (L17/L17b NVFP4 4/6 Per-Token + DeepGEMM FP8).
"""
import argparse
import time
import torch
from transformers import AutoTokenizer
import rdna4_kernels as r4


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="DavidAU/Inkling-2-Mini-26B-Heretic-Uncensored-Turbo-Brilliance-v2.0-50X")
    ap.add_argument("--prompt", default="Write a concise CUDA/HIP kernel explanation of Wave32 warp shuffle reductions.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.repo)
    model = r4.load_inkling2_rdna4(args.repo, mxfp8_tail_layers=0, local_files_only=False)

    text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.6)
    torch.cuda.synchronize()
    gen = out[0, inputs["input_ids"].shape[1]:]
    print(tok.decode(gen, skip_special_tokens=True))
    print(f"\n[{gen.numel()} tokens in {time.perf_counter() - t0:.2f}s -> {gen.numel()/(time.perf_counter()-t0):.1f} tok/s]")


if __name__ == "__main__":
    main()
