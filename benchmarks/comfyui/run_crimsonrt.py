"""Speed and per-step error of a CrimsonRT engine. Usage: run_crimsonrt.py [int8 | deepgemm_fp8 | nvfp4] [--save latents.pt]"""
import argparse
import os
import sys

import torch
from common import LOAD, REF, REPO, SIDE, STEPS, TOKENS, rel_l2, report, sync_time, time_runs
from diffusers import AutoencoderKLQwenImage21, QwenImage21Pipeline, QwenImage21Transformer2DModel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
import rdna4_kernels as r4  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("mode", nargs="?", default="int8")
ap.add_argument("--save")
args = ap.parse_args()
torch.set_grad_enabled(False)
ref = torch.load(REF, weights_only=True)
transformer = QwenImage21Transformer2DModel.from_pretrained(REPO, subfolder="transformer", **LOAD).eval()
r4.optimize_qwen_image_21_transformer(transformer, mode=args.mode)
transformer.to("cuda")
vae = AutoencoderKLQwenImage21.from_pretrained(REPO, subfolder="vae", **LOAD).eval()  # stays on the CPU, never called
pipe = QwenImage21Pipeline.from_pretrained(REPO, text_encoder=None, transformer=transformer, vae=vae, **LOAD)
pipe.set_progress_bar_config(disable=True)
forward = transformer.forward


def run(name):
    d = ref["prompts"][name]
    return pipe(prompt_embeds=d["embeds"].to("cuda"), prompt_embeds_mask=None if d["mask"] is None else d["mask"].to("cuda"), latents=d["noise"].to("cuda"),
                width=SIDE, height=SIDE, num_inference_steps=STEPS, use_kv_cache=True, output_type="latent").images


first = next(iter(ref["prompts"]))
timing = time_runs(lambda: run(first))
peak, steps_ms, errors = torch.cuda.max_memory_allocated() / 1e9, [], {}


def timed(*a, **k):
    t = sync_time()
    out = forward(*a, **k)
    steps_ms.append((sync_time() - t) * 1e3)
    return out


transformer.forward = timed
run(first)
for name, d in ref["prompts"].items():
    errors[name] = []

    def forced(*a, **k):  # every step starts from the BF16 trajectory, so errors do not accumulate
        x, v = [t.to("cuda") for t in d["steps"][len(errors[name])]]
        k["hidden_states"] = x
        errors[name].append(rel_l2(forward(*a, **k)[0][:, -TOKENS:], v))
        return (v,)

    transformer.forward = forced
    run(name)
report(f"CrimsonRT {args.mode}", timing, steps_ms, peak, errors)
if args.save:
    transformer.forward = forward
    torch.save({n: run(n).cpu() for n in ref["prompts"]}, args.save)
