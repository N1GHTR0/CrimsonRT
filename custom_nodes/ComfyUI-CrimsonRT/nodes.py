import folder_paths

from . import qwen_image21, z_image


def _loader(engine, title, models):
    class Loader:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"unet_name": (folder_paths.get_filename_list("diffusion_models"), {"tooltip": "The BF16 file. It is converted once; the INT8 copy is kept in models/crimsonrt."})}}

        RETURN_TYPES = ("MODEL",)
        FUNCTION = "load"
        CATEGORY = "CrimsonRT"
        DESCRIPTION = f"{models} on the CrimsonRT INT8 engine (AMD RDNA 4). Use it in place of Load Diffusion Model. LoRAs are not supported."

        def load(self, unet_name):
            return (engine.load(folder_paths.get_full_path_or_raise("diffusion_models", unet_name)),)

    Loader.__name__ = title
    return Loader


CrimsonRTLoadQwenImage21 = _loader(qwen_image21, "CrimsonRTLoadQwenImage21", "Qwen-Image 2.1")
CrimsonRTLoadZImage = _loader(z_image, "CrimsonRTLoadZImage", "Z-Image and Ming-Image")

NODE_CLASS_MAPPINGS = {"CrimsonRTLoadQwenImage21": CrimsonRTLoadQwenImage21, "CrimsonRTLoadZImage": CrimsonRTLoadZImage}
NODE_DISPLAY_NAME_MAPPINGS = {"CrimsonRTLoadQwenImage21": "Load Qwen-Image 2.1 (CrimsonRT INT8)", "CrimsonRTLoadZImage": "Load Z-Image / Ming-Image (CrimsonRT INT8)"}
