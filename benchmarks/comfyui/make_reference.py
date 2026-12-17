"""Encode the prompts on the CPU and record every step of the exact BF16 trajectories (needs ~20 GB of RAM, a few minutes)."""
import gc

import torch
from common import LOAD, PROMPTS, REF, REPO, SIDE, STEPS, TOKENS
from diffusers import AutoencoderKLQwenImage21, QwenImage21Pipeline, QwenImage21Transformer2DModel

torch.set_grad_enabled(False)
pipe = QwenImage21Pipeline.from_pretrained(REPO, transformer=None, vae=None, **LOAD)
data = {}
for i, (name, text) in enumerate(PROMPTS.items()):
    embeds, mask, _ = pipe.encode_prompt(prompt=text, device=torch.device("cpu"))
    noise = torch.randn(1, TOKENS, 64, generator=torch.Generator().manual_seed(42 + i), dtype=torch.bfloat16)
    data[name] = dict(embeds=embeds, mask=mask, noise=noise)
del pipe
gc.collect()
transformer = QwenImage21Transformer2DModel.from_pretrained(REPO, subfolder="transformer", **LOAD).eval()
vae = AutoencoderKLQwenImage21.from_pretrained(REPO, subfolder="vae", **LOAD).eval()
pipe = QwenImage21Pipeline.from_pretrained(REPO, text_encoder=None, transformer=transformer, vae=vae, **LOAD)
pipe.enable_sequential_cpu_offload()
forward = transformer.forward
for name, d in data.items():
    steps = d["steps"] = []

    def record(*args, **LOADargs):
        out = forward(*args, **LOADargs)
        steps.append((kwargs["hidden_states"][:, -TOKENS:].cpu().clone(), out[0][:, -TOKENS:].cpu().clone()))
        return out

    transformer.forward = record
    d["latents"] = pipe(prompt_embeds=d["embeds"].to("cuda"), prompt_embeds_mask=None if d["mask"] is None else d["mask"].to("cuda"),
                        latents=d["noise"].to("cuda"), width=SIDE, height=SIDE, num_inference_steps=STEPS, use_kv_cache=True, output_type="latent").images.cpu()
    print("recorded", name, d["embeds"].shape[1], "text tokens", flush=True)
torch.save(dict(prompts=data, sigmas=[float(s) for s in pipe.scheduler.sigmas]), REF)
print("wrote", REF)
