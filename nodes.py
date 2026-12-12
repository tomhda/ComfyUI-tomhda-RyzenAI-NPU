from .runner import generate, upscale


def _fast_option():
    return ("BOOLEAN", {"default": False, "tooltip":
            "Keep MOSS feed-forward sessions across steps. Uses more NPU shared memory."})


def _common_inputs():
    return {
        "prompt": ("STRING", {"multiline": True}),
        "seed": ("INT", {"default": 0, "min": 0, "max": 2**64 - 1,
                         "control_after_generate": True}),
    }


class MossImageRyzenAINPU:
    CATEGORY = "Ryzen AI NPU"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_common_inputs(),
                             "size": (["512", "1024"], {"default": "512"})},
                "optional": {"fast": _fast_option()}}

    def generate(self, prompt, seed, size, fast=False):
        return (generate("moss_repo", prompt, seed, size=size, fast=fast),)


class MossImageAdvancedRyzenAINPU:
    CATEGORY = "Ryzen AI NPU"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    DESCRIPTION = ("Generate up to 1,048,576 pixels. Connect a single image for image-to-image. "
                   "Leave init_image disconnected to generate from text.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    **_common_inputs(),
                    "width": ("INT", {"default": 640, "min": 16, "max": 65536, "step": 16}),
                    "height": ("INT", {"default": 384, "min": 16, "max": 65536, "step": 16}),
                },
                "optional": {
                    "init_image": ("IMAGE", {"tooltip": "One source image. Resized and center-cropped to fit."}),
                    "strength": ("FLOAT", {"default": 0.90, "min": 0.001, "max": 1.0, "step": 0.01,
                                           "tooltip": "Only used with init_image. Lower values retain more of it."}),
                    "fast": _fast_option(),
                    "verify_attention": ("BOOLEAN", {"default": False,
                        "tooltip": "Run attention twice and retry on disagreement. Takes longer."}),
                    "single_thread_vae": ("BOOLEAN", {"default": False,
                        "tooltip": "Keep the CPU decoder on one thread even in fast mode."}),
                }}

    def generate(self, prompt, seed, width, height, init_image=None, strength=0.90, fast=False,
                 verify_attention=False, single_thread_vae=False):
        return (generate("moss_repo", prompt, seed, width=width, height=height,
                         init_image=init_image, strength=strength, fast=fast,
                         verify_attention=verify_attention, single_thread_vae=single_thread_vae),)


class MiniMaxH3ImageRyzenAINPU:
    CATEGORY = "Ryzen AI NPU"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_common_inputs(), **{
            key: ("INT", {"default": 1024, "min": 256, "max": 16384, "step": 32})
            for key in ("width", "height")
        }}, "optional": {
            "init_image": ("IMAGE", {"tooltip": "One source image, resized and center-cropped to fit."}),
            "strength": ("FLOAT", {"default": 0.75, "min": 0.001, "max": 1.0, "step": 0.01,
                                   "tooltip": "With a source image, snaps to the closest H3 noise level. "
                                              "1.0 starts from pure noise."}),
            "fast": ("BOOLEAN", {"default": False, "tooltip": "Skip empty projection tiles and reduce copies."}),
            "quality_2k": ("BOOLEAN", {"default": False,
                                      "tooltip": "Generate near 4 MP and downsample to the requested size. Slower."}),
            "cache_text": ("BOOLEAN", {"default": False,
                                       "tooltip": "Keep prompt embeddings in the H3 repository for repeat runs."}),
        }}

    def generate(self, prompt, seed, width, height, init_image=None, strength=0.75, fast=False,
                 quality_2k=False, cache_text=False):
        return (generate("h3_repo", prompt, seed, width=width, height=height,
                         init_image=init_image, strength=strength, fast=fast,
                         quality_2k=quality_2k, cache_text=cache_text),)


class UpscaleRyzenAINPU:
    CATEGORY = "Ryzen AI NPU"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",),
                             "model": (["4xNomosUni", "general-x4v3", "animevideov3"],
                                       {"default": "4xNomosUni"})}}

    def upscale(self, image, model):
        return (upscale(image, model),)
