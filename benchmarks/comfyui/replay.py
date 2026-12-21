"""Same-input comparison of diffusion models inside ComfyUI, for any model ComfyUI can load.

  replay.py record <ComfyUI> <ref.pt> <BF16 model> <text encoder> <clip type>     8-step runs of five prompts; every model call is saved
  replay.py fp32   <ComfyUI> <ref.pt> <BF16 model> [prompt,prompt]                same calls, BF16 weights, FP32 arithmetic (slow)
  replay.py run    <ComfyUI> <ref.pt> <model> [--crimsonrt <engine>] [--generic] [ComfyUI flags]

run replays the saved calls (same latent, timestep and text for every model) and prints the relative L2 error of each
output against BF16 and, where recorded, FP32. Then it samples two prompts three times for speed.
--crimsonrt loads the BF16 file through a CrimsonRT engine (z_image, qwen_image21); --generic forces its fallback path.
"""
import importlib.util
import os
import statistics
import sys
import time

mode, comfy_dir, ref_path, model_file, rest = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3], os.path.abspath(sys.argv[4]), sys.argv[5:]
engine = rest[rest.index("--crimsonrt") + 1] if "--crimsonrt" in rest else None
generic = "--generic" in rest
flags = [f for f in rest if f not in ("--crimsonrt", "--generic", engine)] if mode == "run" else []
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, comfy_dir)
os.chdir(comfy_dir)
sys.argv = ["main.py"] + flags
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.model_management as mm  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import nodes  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)
PROMPTS = {
    "samurai": "A samurai standing in a bamboo forest at dawn, cinematic lighting, highly detailed",
    "portrait": "Close-up portrait of an elderly fisherman with a weathered face, natural light, 85mm photo",
    "sign": 'A neon sign that says "OPEN 24 HOURS" above a diner at night, rain on the street',
    "landscape": "Wide landscape of snowy mountains reflected in a calm lake, golden hour",
    "drawing": "Pencil sketch of a cat sleeping on a stack of books, cross-hatching",
}
STEPS, SAMPLER, SCHEDULER, SIZE = 8, "res_multistep", "simple", 1024
NAMES = ("x", "timesteps", "context", "num_tokens", "attention_mask")


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def sample(model, cond, seed):
    latent = torch.zeros(1, model.model.latent_format.latent_channels, SIZE // 8, SIZE // 8)
    noise = comfy.sample.prepare_noise(latent, seed)
    return comfy.sample.sample(model, noise, STEPS, 1.0, SAMPLER, SCHEDULER, cond, cond, latent, denoise=1.0, disable_pbar=True, seed=seed)


def hook(net, fn):
    inner = net.forward
    net.forward = lambda *a, **k: fn(inner, a, k)


def call(net, c, device, dtype=None):
    cast = (lambda t: t.to(device)) if dtype is None else (lambda t: t.to(device, dtype))
    return net.forward(cast(c["x"]), cast(c["t"]), context=cast(c["context"]), num_tokens=c["num_tokens"], attention_mask=c["mask"], transformer_options={})


if mode == "record":
    clip = nodes.CLIPLoader().load_clip(rest[0], rest[1])[0]
    conds = {n: nodes.CLIPTextEncode().encode(clip, p)[0] for n, p in PROMPTS.items()}
    conds = {n: [[c[0].cpu(), {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in c[1].items()}] for c in cs] for n, cs in conds.items()}
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    model = comfy.sd.load_diffusion_model(model_file)
    calls = []

    def record(inner, a, k):
        out = inner(*a, **k)
        m = dict(zip(NAMES, a)) | k
        calls.append({"x": m["x"].cpu(), "t": m["timesteps"].cpu(), "context": m["context"].cpu(), "num_tokens": m.get("num_tokens"), "mask": m.get("attention_mask"), "out": out.cpu()})
        return out

    hook(model.model.diffusion_model, record)
    data = {"conds": conds, "calls": {}, "latents": {}}
    for i, n in enumerate(PROMPTS):
        calls.clear()
        data["latents"][n] = sample(model, conds[n], 100 + i).cpu()
        data["calls"][n] = list(calls)
        print(f"recorded {n}: {len(calls)} calls, context {tuple(calls[0]['context'].shape)}, timesteps {[round(float(c['t'][0]), 4) for c in calls]}", flush=True)
    torch.save(data, ref_path)
elif mode == "fp32":
    data = torch.load(ref_path, weights_only=False)
    model = comfy.sd.load_diffusion_model(model_file, disable_dynamic=True)
    net = model.model.diffusion_model
    for m in net.modules():  # weights stay BF16 on the GPU and are cast to the FP32 input in every layer
        if hasattr(m, "comfy_cast_weights"):
            m.comfy_cast_weights = True
    mm.load_models_gpu([model])
    for n in rest[0].split(",") if rest else data["calls"]:
        for c in data["calls"][n]:
            c["out32"] = call(net, c, mm.get_torch_device(), torch.float32).cpu()
        print(f"fp32 {n}: BF16 against FP32 " + " ".join(f"{rel(c['out'], c['out32']):.4f}" for c in data["calls"][n]), flush=True)
        torch.save(data, ref_path + ".tmp")
        os.replace(ref_path + ".tmp", ref_path)
else:
    data = torch.load(ref_path, weights_only=False)
    t0 = now()
    if engine:
        node_dir = os.path.join(HERE, "..", "..", "custom_nodes", "ComfyUI-CrimsonRT")
        spec = importlib.util.spec_from_file_location("crimsonrt_nodes", os.path.join(node_dir, "__init__.py"), submodule_search_locations=[node_dir])
        package = importlib.util.module_from_spec(spec)
        sys.modules["crimsonrt_nodes"] = package
        spec.loader.exec_module(package)
        model = sys.modules["crimsonrt_nodes." + engine].load(model_file)
    else:
        model = comfy.sd.load_diffusion_model(model_file)
    tag = " ".join([f"CrimsonRT {engine}" if engine else "ComfyUI", os.path.basename(model_file)] + (["generic path"] if generic else []) + flags)
    print(f"LOAD {tag}: {now() - t0:.1f} s", flush=True)
    net = model.model.diffusion_model
    mm.load_models_gpu([model])
    if generic:  # any patches_replace entry switches a CrimsonRT engine to its fallback
        fused = net._forward
        net._forward = lambda *a, **k: fused(*a, **{**k, "transformer_options": {**k.get("transformer_options", {}), "patches_replace": {"off": 1}}})
    errors = {n: [{k: rel(out, c[k]) for k in ("out", "out32") if k in c} for c in cs for out in [call(net, c, mm.get_torch_device()).cpu()]] for n, cs in data["calls"].items()}
    for name, key in (("BF16", "out"), ("FP32", "out32")):
        rows = {n: [e[key] for e in v] for n, v in errors.items() if key in v[0]}
        values = [e for v in rows.values() for e in v]
        if values:
            print(f"ERROR vs {name} {tag}: mean relative L2 {statistics.mean(values):.4f} over {len(values)} calls, worst {max(values):.4f} | " + " | ".join(f"{n} " + " ".join(f"{e:.4f}" for e in v) for n, v in rows.items()), flush=True)
    spent, rounds = [], []

    def timed(inner, a, k):
        t = now()
        out = inner(*a, **k)
        spent.append(now() - t)
        return out

    hook(net, timed)
    for r in range(4):  # the first round warms up
        for i, n in enumerate(list(PROMPTS)[:2]):
            spent.clear()
            torch.cuda.reset_peak_memory_stats()
            sample(model, data["conds"][n], 100 + i)
            if r:
                rounds.append((sum(spent), spent[0], statistics.mean(spent[1:]), torch.cuda.max_memory_allocated() / 1e9))
    med = [statistics.median(x[j] for x in rounds) for j in range(3)]
    print(f"SPEED {tag}: {STEPS} steps {med[0]:.3f} s [{min(x[0] for x in rounds):.3f}-{max(x[0] for x in rounds):.3f}] | first step {med[1] * 1e3:.0f} ms, other steps {med[2] * 1e3:.1f} ms | peak {max(x[3] for x in rounds):.2f} GB", flush=True)
    print(f"MEMORY ComfyUI counts {model.model_size() / 1e9:.2f} GB for the model", flush=True)
