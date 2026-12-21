import comfy.sd
import folder_paths

from . import qwen_image21


class CrimsonRTLoadQwenImage21:
    """Loads a BF16 Qwen-Image 2.1 diffusion model and runs its transformer blocks on the CrimsonRT INT8 engine."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (folder_paths.get_filename_list("diffusion_models"), {"tooltip": "The BF16 file. It is converted once; the INT8 copy is kept in models/crimsonrt."})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "CrimsonRT"
    DESCRIPTION = "Qwen-Image 2.1 on the CrimsonRT INT8 engine (AMD RDNA 4). Use it in place of Load Diffusion Model. LoRAs are not supported."

    def load(self, unet_name):
        return (qwen_image21.load(folder_paths.get_full_path_or_raise("diffusion_models", unet_name)),)


NODE_CLASS_MAPPINGS = {"CrimsonRTLoadQwenImage21": CrimsonRTLoadQwenImage21}
NODE_DISPLAY_NAME_MAPPINGS = {"CrimsonRTLoadQwenImage21": "Load Qwen-Image 2.1 (CrimsonRT INT8)"}
