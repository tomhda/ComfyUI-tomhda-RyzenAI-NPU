from .nodes import (MiniMaxH3ImageRyzenAINPU, MossImageAdvancedRyzenAINPU,
                    MossImageRyzenAINPU, UpscaleRyzenAINPU)

NODE_CLASS_MAPPINGS = {
    "MossImageRyzenAINPU": MossImageRyzenAINPU,
    "MossImageAdvancedRyzenAINPU": MossImageAdvancedRyzenAINPU,
    "MiniMaxH3ImageRyzenAINPU": MiniMaxH3ImageRyzenAINPU,
    "UpscaleRyzenAINPU": UpscaleRyzenAINPU,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MossImageRyzenAINPU": "MOSS-Image (Ryzen AI NPU)",
    "MossImageAdvancedRyzenAINPU": "MOSS-Image Advanced (Ryzen AI NPU)",
    "MiniMaxH3ImageRyzenAINPU": "MiniMax-H3-Image (Ryzen AI NPU)",
    "UpscaleRyzenAINPU": "4x Upscale (Ryzen AI NPU)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
