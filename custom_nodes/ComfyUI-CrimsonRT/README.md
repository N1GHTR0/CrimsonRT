# ComfyUI-CrimsonRT

ComfyUI nodes that run diffusion transformers on CrimsonRT's INT8 engine for AMD RDNA 4 (`gfx1200` tested on an
RX 9060 XT 16 GB).

## Install

```bash
git clone https://github.com/N1GHTR0/CrimsonRT.git
cd CrimsonRT
pip install -e . --no-build-isolation        # into the Python environment ComfyUI uses; needs hipcc (ROCm 7.1+)
ln -s "$(pwd)/custom_nodes/ComfyUI-CrimsonRT" /path/to/ComfyUI/custom_nodes/ComfyUI-CrimsonRT
```

## Nodes

| Node | Use it in place of | Input file |
|---|---|---|
| **Load Qwen-Image 2.1 (CrimsonRT INT8)** | Load Diffusion Model | the **BF16** file, e.g. `qwen_image_2.1_turbo_bf16.safetensors` |

The first load converts the transformer blocks to INT8 (about a minute) and writes
`models/crimsonrt/<name>.int8.safetensors` (7.3 GB). Later loads read only that file. The BF16 file must stay in place
because the node is selected by its name, but it is no longer read.

## What to expect

Measured on an RX 9060 XT 16 GB, `Qwen-Image-2.1-Turbo`, 1024×1024, 8 steps, against ComfyUI `d01a947` with its own
`int8_convrot` model and comfy-kitchen `0.2.44`:

| | CrimsonRT node | ComfyUI INT8 |
|---|---:|---:|
| Transformer, 8 steps, CFG 1 | 4.6 s | 6.0 s |
| KSampler node, CFG 1 (includes moving the model to the GPU) | 7.1 s | 8.1 s |
| KSampler node, CFG 2.5 | 11.2–11.8 s | 13.9–14.2 s |
| Whole graph per image (text encode + sample + tiled VAE decode) | 17.1 s | 17.8 s |
| Mean per-step error vs BF16 | 0.0103 | 0.0103 |

On a 16 GB card the text encoder and the transformer do not fit together, so ComfyUI reloads the transformer for every
image, and the VAE needs tiled decoding. Those parts are the same for both and take most of the time per image.

## Limits

- Qwen-Image 2.1 with hidden size 4096 only. LoRAs are not supported: the BF16 block weights are replaced.
- The fused path covers text-to-image, any batch size and CFG. With reference images, model patches or seamless tiling the
  node falls back to ComfyUI's own block code with INT8 linears, which is correct but about as fast as ComfyUI's INT8 model.
- The latent must have a multiple of 64 tokens for the fused path (true for 1024×1024 and other multiples of 128 px).
