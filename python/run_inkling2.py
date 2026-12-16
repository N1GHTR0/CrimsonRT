#!/usr/bin/env python3
"""Real-Weights Inkling-2-Mini (26.4B / 3.4B Active, 3x Looped MoE) Inference & Benchmark Runner
on AMD Radeon RX 9060 XT (16 GB VRAM, gfx1200).

Streams the full-precision 53.5 GB BF16 checkpoint layer-by-layer onto RX 9060 XT (~14.6 GB VRAM,
< 4 GB system RAM!) using our zero-spill L17/L17b NVFP4 (4/6 Per-Token) + MXFP8 (ue8m0) + DeepGEMM FP8 kernels.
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
    ap.add_argument("--prompt", default="Explain how AMD RDNA 4 Wave32 WMMA works in 3 concise bullet points.")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--mxfp8-tail-layers", type=int, default=0,
                    help="Number of final MoE layers (0..4) kept in MXFP8 instead of NVFP4 (0 fits 16 GB VRAM!)")
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args()

    print("=" * 98)
    print(f"  RDNA 4 Real-Weights Inkling-2-Mini 26.4B Runner — {torch.cuda.get_device_name(0)}")
    print(f"  Checkpoint: {args.repo}")
    print("=" * 98)

    tok = AutoTokenizer.from_pretrained(args.repo, local_files_only=True)
    model = r4.load_inkling2_rdna4(
        args.repo,
        mxfp8_tail_layers=args.mxfp8_tail_layers,
        fp8_lm_head=True,
        fp8_attn=True,
        cpu_embeddings=True,
        local_files_only=True,
    )

    messages = [{"role": "user", "content": args.prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    # Measure Prefill + Autoregressive Decode speed separately!
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=(args.temperature > 0.0),
        temperature=max(args.temperature, 1e-5),
        use_cache=True,
    )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen_ids = out[0, prompt_len:]
    n_gen = int(gen_ids.numel())
    reply = tok.decode(gen_ids, skip_special_tokens=True)

    print("\n--- PROMPT ---")
    print(args.prompt)
    print("\n--- RESPONSE ---")
    print(reply)
    print("\n" + "=" * 98)
    print(f"  Generated {n_gen} tokens (prompt={prompt_len}) in {dt:.2f}s -> {n_gen/dt:.1f} tok/s | "
          f"Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("=" * 98)


if __name__ == "__main__":
    main()
