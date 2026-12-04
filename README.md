# ComfyUI nodes for image generation and upscaling on the AMD Ryzen AI NPU

Three ComfyUI nodes that run models on the AMD Ryzen AI NPU. Each node starts the command-line entry point of one of the repositories below as a separate process and returns the PNG it writes as an `IMAGE`.

| Node | Runs | Inputs |
|---|---|---|
| MOSS-Image (Ryzen AI NPU) | [moss-image-ryzen-ai-npu](https://github.com/tomhda/moss-image-ryzen-ai-npu) | `prompt`, `seed`, `size` (512 or 1024) |
| MiniMax-H3-Image (Ryzen AI NPU) | [minimax-h3-image-ryzen-ai-npu](https://github.com/tomhda/minimax-h3-image-ryzen-ai-npu) | `prompt`, `seed`, `width`, `height` |
| 4x Upscale (Ryzen AI NPU) | [super-resolution-ryzen-ai-npu](https://github.com/tomhda/super-resolution-ryzen-ai-npu) | `image`, `model` (`4xNomosUni`, `general-x4v3` or `animevideov3`) |

This repository contains no model code and no model files. The generation nodes do not connect to KSampler, LoRA or ControlNet nodes; connect their output to nodes that take an `IMAGE`. The upscale node takes any `IMAGE`, including the output of other models.

## Requirements

- Windows 11 on a PC with a Ryzen AI NPU. Each repository's README lists the hardware and software it needs.
- The repository for each node you use, with its `setup.ps1` finished, so that its entry point runs from a terminal.
- PowerShell 7 (`pwsh`) on `PATH`.
- ComfyUI. The nodes use ComfyUI's PyTorch only to hand over the finished image, so the CPU build of PyTorch is enough.

## Install

1. Clone this repository into `ComfyUI\custom_nodes`.
2. Copy `config.example.json` to `config.json` and set the folder of each repository. Leave a value empty if you do not use that node.

   ```json
   {
     "moss_repo": "C:/path/to/moss-image-ryzen-ai-npu",
     "h3_repo": "C:/path/to/minimax-h3-image-ryzen-ai-npu",
     "sr_repo": "C:/path/to/super-resolution-ryzen-ai-npu"
   }
   ```

3. Restart ComfyUI.

## Use

Open **Templates** and choose **ComfyUI-tomhda-RyzenAI-NPU**. The nodes are also in the node library under **Ryzen AI NPU**.

| Template | Workflow |
|---|---|
| `MOSS-Image` | MOSS-Image → Save Image |
| `MiniMax-H3-Image` | MiniMax-H3-Image → Save Image |
| `4x-Upscale` | Load Image → 4x Upscale → Save Image |
| `MOSS-Image-4x-Upscale` | MOSS-Image → 4x Upscale → Save Image |

- **MOSS-Image**: `size` is the side of the square image. The node shows progress in three stages: text encoder, DiT and VAE.
- **MiniMax-H3-Image**: `width` and `height` follow the generator's rules: multiples of 32, each at least 256, and `width` × `height` between 589,824 and 1,048,576. The node shows no progress while it runs.
- **4x Upscale**: the output is four times the input width and height. A batch of images is processed in one run. The node shows progress per 512×512 tile.
- Cancelling the run in ComfyUI stops the process the node started.
- Messages from the repositories, such as `Input error:` for a size outside the rules, appear as the node's error.

## Measured

Ryzen AI 7 PRO 350, 32 GB, Windows 11, Ryzen AI Software 1.8.0, ComfyUI 0.47.0. Time from queueing the workflow to the saved image, model loading included.

| Node | Size | Time |
|---|---|---|
| MOSS-Image | 512×512 | 136–213 s, 9 executions |
| MiniMax-H3-Image | 1024×1024 | 350 s and 367 s, 2 executions |
| MiniMax-H3-Image | 768×1344 | 361 s, 1 execution |
| 4x Upscale, `4xNomosUni` | 512×512 → 2048×2048 | 3.7 s, 1 execution |
| 4x Upscale, `4xNomosUni` | 768×768 → 3072×3072 | 3.2 s, and 12.5 s as the first run after starting ComfyUI |
| 4x Upscale, `general-x4v3` | 768×768 → 3072×3072 | 7.4 s, 1 execution |
| 4x Upscale, `animevideov3` | 768×768 → 3072×3072 | 4.6 s, 1 execution |

## License

MIT. The repositories the nodes run and their model files have their own licenses, listed in each repository.
