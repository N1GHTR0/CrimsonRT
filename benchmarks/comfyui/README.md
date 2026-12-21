# CrimsonRT vs ComfyUI on the same inputs

Both engines get the same prompt embeddings, initial noise, sigma schedule, resolution (1024x1024) and step count (8, CFG 1).
Only the diffusion transformer is timed: no text encoder, no VAE. Two warm-up runs, then the median of five.

Image metrics such as PSNR are a poor quality test here: a tiny difference in an early step can lead to a different, equally
good picture. `ERROR` is therefore measured step by step. Every step of both engines starts from the exact BF16 trajectory, and
the predicted velocity is compared with the BF16 one. ComfyUI's own BF16 model gives the floor of this test.

```bash
python make_reference.py                         # once: prompts + BF16 trajectories -> reference.pt
python run_crimsonrt.py int8
python run_comfyui.py ~/ComfyUI ~/ComfyUI/models/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors --gpu-only
```

## Any other model: record and replay

`replay.py` works on the calls ComfyUI makes to the diffusion model, so it needs no model-specific code:

```bash
python replay.py record ~/ComfyUI ref.pt ~/ComfyUI/models/diffusion_models/z_image_turbo_bf16.safetensors qwen_3_4b.safetensors lumina2
python replay.py fp32   ~/ComfyUI ref.pt ~/ComfyUI/models/diffusion_models/z_image_turbo_bf16.safetensors samurai,sign   # optional, ~50 s per call
python replay.py run    ~/ComfyUI ref.pt ~/ComfyUI/models/diffusion_models/z_image_turbo_bf16.safetensors --crimsonrt z_image --gpu-only
python replay.py run    ~/ComfyUI ref.pt ~/ComfyUI/models/diffusion_models/z_image_turbo_int8_convrot.safetensors --gpu-only
```

`record` runs five prompts for 8 steps with the BF16 model and saves the input and output of every model call. `run` feeds
the same inputs to another model and reports the relative L2 error of each output, then times three sampling rounds.
`fp32` adds a second reference: the same BF16 weights with FP32 arithmetic. For Z-Image-Turbo, BF16 is 0.017 away from it,
so differences of a few thousandths between two INT8 engines are within the rounding noise of the BF16 reference.

`run_comfyui.py` needs ComfyUI's requirements and comfy-kitchen with its HIP backend built for the card
(`python -c "import comfy_kitchen; print(comfy_kitchen.list_backends())"` must list `hip`). Run the engines alternately, at
least three rounds, with nothing else on the GPU.
