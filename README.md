# ComfyUI nodes for image generation and upscaling on the AMD Ryzen AI NPU

Four ComfyUI nodes that run models on the AMD Ryzen AI NPU. Each node starts a generator or upscaler in a separate process and returns its output as an `IMAGE`.

| Node | Runs | Inputs |
|---|---|---|
| MOSS-Image (Ryzen AI NPU) | [moss-image-ryzen-ai-npu](https://github.com/tomhda/moss-image-ryzen-ai-npu) | `prompt`, `seed`, `size` (512 or 1024), optional `fast` |
| MOSS-Image Advanced (Ryzen AI NPU) | [Same generator](https://github.com/tomhda/moss-image-ryzen-ai-npu#rectangular-images) | `prompt`, `seed`, `width`, `height`, optional source image and [generation options](#moss-image-advanced) |
| MiniMax-H3-Image (Ryzen AI NPU) | [minimax-h3-image-ryzen-ai-npu](https://github.com/tomhda/minimax-h3-image-ryzen-ai-npu) | `prompt`, `seed`, `width`, `height`, optional source image and [generation options](#minimax-h3-image) |
| 4x Upscale (Ryzen AI NPU) | [super-resolution-ryzen-ai-npu](https://github.com/tomhda/super-resolution-ryzen-ai-npu) | `image`, `model` (`4xNomosUni`, `general-x4v3` or `animevideov3`) |

This repository contains no model code or model files. Connect the output to nodes that accept an `IMAGE`, such as Save Image or 4x Upscale. The generation nodes do not provide model or latent connections for KSampler, LoRA or ControlNet.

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

### Updating an existing installation

Update this repository and the generator checkout you use (`moss_repo` or `h3_repo` in `config.json`). Restart ComfyUI and reload the page. The advanced controls require the updated [MOSS](https://github.com/tomhda/moss-image-ryzen-ai-npu/commit/90d8f07f62d7eea2e5624fdec8fa4dc65bb358ea) or [H3](https://github.com/tomhda/minimax-h3-image-ryzen-ai-npu#image-size) generator. Both reuse the installed model files. Existing workflows keep their prompts, seeds, dimensions and connections. The new switches default to off.

## Use

Open **Templates** and choose **ComfyUI-tomhda-RyzenAI-NPU**. The nodes are also in the node library under **Ryzen AI NPU**.

| Template | Workflow |
|---|---|
| `MOSS-Image` | MOSS-Image → Save Image |
| `MOSS-Image-Wide` | MOSS-Image Advanced → Save Image (640×384, fast mode) |
| `MOSS-Image-to-Image` | Load Image → MOSS-Image Advanced → Save Image (640×384, strength 0.90) |
| `MiniMax-H3-Image` | MiniMax-H3-Image → Save Image (1024×1024) |
| `MiniMax-H3-Image-2K` | MiniMax-H3-Image → Save Image (2048×2048, fast mode) |
| `MiniMax-H3-Image-to-Image` | Load Image → MiniMax-H3-Image → Save Image (1024×1024, strength 0.90) |
| `4x-Upscale` | Load Image → 4x Upscale → Save Image |
| `MOSS-Image-4x-Upscale` | MOSS-Image → 4x Upscale → Save Image |

- **MOSS-Image** generates a square image at the selected `size`. Turn on `fast` to reuse feed-forward sessions across steps. This [reduces setup time and increases peak shared memory](https://github.com/tomhda/moss-image-ryzen-ai-npu#fast-mode).
- **MiniMax-H3-Image** generates images up to 4,194,304 pixels. It reports progress through text encoding, optional source encoding, denoising and decoding.
- **4x Upscale**: the output is four times the input width and height. A batch of images is processed in one run. The node shows progress per 512×512 tile.
- Cancelling the run in ComfyUI stops the process the node started.
- Messages from the repositories, such as `Input error:` for a size outside the rules, appear as the node's error.

### MOSS-Image Advanced

Leave `init_image` disconnected to generate from text. To try image-to-image, run **MOSS-Image-Wide**, then open **MOSS-Image-to-Image** and select the saved PNG in **Load Image**. Replace the prompt to describe the desired result.

| Generated from text | Same image used as input, strength 0.90 |
|---|---|
| ![A white mug with black HI lettering](example_workflows/MOSS-Image-Wide.jpg) | ![The same mug in cobalt blue](example_workflows/MOSS-Image-to-Image.jpg) |

- **Dimensions** must be positive multiples of 16. Up to 262,144 pixels use the 512 attention files. Larger images up to 1,048,576 pixels use the 1024 files. Install both with `setup.ps1 -Size all` in the MOSS repository if you use both ranges. Only 1024×1024 uses the NPU decoder by default.
- **Source image** accepts one RGB or RGBA image. Alpha is ignored. The generator resizes and center-crops it to fit the requested dimensions. Lower `strength` keeps more of the source. The setting has no effect without an image. [Image-to-image is experimental](https://github.com/tomhda/moss-image-ryzen-ai-npu#image-to-image).
- **Fast mode** is enabled in both new templates. Each generation starts a fresh process with a temporary output folder, so it does not reuse a previous prompt's text cache.
- **Repeatability** can vary on the NPU at 512×512. `verify_attention` compares two attention outputs and requests a third on disagreement. `single_thread_vae` keeps CPU decoding on one thread in fast mode to avoid small differences from parallel decoding. The image-to-image template enables both options. [Limitations of the attention check](https://github.com/tomhda/moss-image-ryzen-ai-npu/blob/main/docs/how-it-works.md#attention-repeatability).

Both MOSS nodes report text encoding, diffusion and decoding progress. Connecting an input image adds a source encoding stage.

### MiniMax-H3-Image

Use **MiniMax-H3-Image-2K** for a native 2048×2048 PNG. To make a variation, open **MiniMax-H3-Image-to-Image** and choose a saved PNG in **Load Image**. Leave `init_image` disconnected for text-to-image.

| Source from the original template | Image-to-image at strength 0.90 |
|---|---|
| ![Café chalkboard in morning light](example_workflows/MiniMax-H3-Image.jpg) | ![Café board with a watercolor texture and flowers](example_workflows/MiniMax-H3-Image-to-Image.jpg) |

| Control | Effect |
|---|---|
| `width` and `height` | Both must be multiples of 32 and at least 256. Their product must be between 589,824 and 4,194,304. Examples include 768×1344, 2048×2048 and 2688×1536 |
| `fast` | Reduces copies, skips empty projection tiles and reads the next layer ahead. Enabled in both new templates |
| `quality_2k` | Generates on a canvas close to 4 MP and downsamples to the chosen output size. Allow more time for a 1024×1024 image |
| `cache_text` | Saves reusable prompt embeddings in `cache\text` under `h3_repo`. Leave it off for sensitive prompts |
| `init_image` | One RGB or RGBA image. The generator ignores alpha and center-crops the image to fit |
| `strength` | With an image connected, snaps to the closest of [six noise levels](https://github.com/tomhda/minimax-h3-image-ryzen-ai-npu#image-to-image). Lower values keep more of the source. The default 0.75 runs three steps. The template uses 0.90 for four steps. At 1.0 the source has no effect |

Above 1,048,576 generation pixels, the first run builds a shared attention graph in the H3 repository. It adds about 54 MB on disk. Image-to-image is experimental and can change the entire scene, including any text.

## Measured

Ryzen AI 7 PRO 350, 32 GB, Windows 11, Ryzen AI Software 1.8.0, ComfyUI 0.47.0.

### MOSS workflows

One successful run per row on NPU driver 32.0.20102.4480. Times run from ComfyUI's execution start to completion, including text encoding and saving the PNG. Time waiting in the queue is excluded.

| Workflow | Output | Time |
|---|---|---:|
| MOSS-Image, fast off | 512×512 | 194.1 s |
| MOSS-Image, fast on | 512×512 | 134.5 s |
| MOSS-Image-Wide | 640×384 | 116.8 s |
| MOSS-Image-to-Image, using the wide PNG | 640×384 | 141.4 s |
| MOSS-Image-4x-Upscale, fast off | 2048×2048 | 164.9 s |

The first two rows used the same café prompt and seed 42. Three pixels differed by at most one level per 8-bit channel. System load varied between runs, so the timings are examples. The upscaling workflow ran the generator again and used an existing 4xNomosUni cache.

### H3 image-to-image

The `MiniMax-H3-Image-to-Image` template took 297.4 s in one run on NPU driver 32.0.20102.4480. The input was the 1024×1024 café image above. The setting of 0.90 selected a noise level of 0.888 and four denoising steps. The time includes fresh text encoding, source encoding and saving the PNG. It excludes queue time.

### Earlier measurements

The earlier runs measured time from queueing to the saved image, including model loading.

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
