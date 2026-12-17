"""Speed and per-step error of ComfyUI on the same inputs.

Usage: run_comfyui.py <ComfyUI dir> <diffusion model file> [ComfyUI flags, e.g. --gpu-only]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
comfy_dir, model_file, flags = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3:]
sys.path[:0] = [comfy_dir, HERE]
sys.argv = ["main.py"] + flags
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import torch  # noqa: E402
from common import REF, rel_l2, report, sync_time, time_runs  # noqa: E402

torch.set_grad_enabled(False)
ref = torch.load(REF, weights_only=True)
model = comfy.sd.load_diffusion_model(model_file)
net = model.model.diffusion_model
forward, sigmas = net._forward, torch.tensor(ref["sigmas"], dtype=torch.float32)


def grid(tokens):  # [1, 4096, 64] -> [1, 64, 64, 64]
    return tokens.transpose(1, 2).reshape(1, 64, 64, 64)


def run(name):
    d = ref["prompts"][name]
    noise, cond = grid(d["noise"].float()), [[d["embeds"].float(), {}]]
    return comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object("euler"), sigmas, cond, cond, torch.zeros_like(noise), disable_pbar=True, seed=0)


first = next(iter(ref["prompts"]))
timing = time_runs(lambda: run(first))
peak, steps_ms, errors = torch.cuda.max_memory_allocated() / 1e9, [], {}


def timed(*a, **k):
    t = sync_time()
    out = forward(*a, **k)
    steps_ms.append((sync_time() - t) * 1e3)
    return out


net._forward = timed
run(first)
for name, d in ref["prompts"].items():
    errors[name] = []

    def forced(x, *a, **k):
        x_ref, v = [grid(t.to(x.device)) for t in d["steps"][len(errors[name])]]
        errors[name].append(rel_l2(forward(x_ref.to(x.dtype), *a, **k), v))
        return v.to(x.dtype)

    net._forward = forced
    run(name)
report(f"ComfyUI {os.path.basename(model_file)} {' '.join(flags)}".strip(), timing, steps_ms, peak, errors)
