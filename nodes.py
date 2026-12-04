from .runner import generate, upscale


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
                             "size": (["512", "1024"], {"default": "512"})}}

    def generate(self, prompt, seed, size):
        return (generate("moss_repo", prompt, seed, size=size),)


class MiniMaxH3ImageRyzenAINPU:
    CATEGORY = "Ryzen AI NPU"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_common_inputs(), **{
            key: ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 32})
            for key in ("width", "height")
        }}}

    def generate(self, prompt, seed, width, height):
        return (generate("h3_repo", prompt, seed, width=width, height=height),)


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
