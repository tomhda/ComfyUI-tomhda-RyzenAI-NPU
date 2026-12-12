"""Run the public generators without importing their inference environments."""
import atexit
from collections import deque
import json
import logging
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np
import psutil
from PIL import Image
import torch

import folder_paths
from comfy import model_management
from comfy.utils import ProgressBar

NODE_FOLDER = Path(__file__).resolve().parent
_RUN_LOCK = threading.Lock()
_ACTIVE = set()


def _stop_tree(root):
    deadline = time.monotonic() + 5
    known = {root.pid: root}
    while True:
        # Retain parent identities after killing them, to find children born
        # between enumeration and kill even if their parent has already exited.
        snapshot = list(psutil.process_iter(["ppid", "create_time"]))
        changed = True
        while changed:
            changed = False
            for child in snapshot:
                parent = known.get(child.info["ppid"])
                if parent is not None and child.pid not in known:
                    if child.info["create_time"] >= parent.create_time():
                        known[child.pid] = child
                        changed = True
        remaining = [p for p in known.values() if p.is_running()]
        if not remaining:
            return
        for process in reversed(remaining):
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(remaining, timeout=max(0, min(0.05, deadline - time.monotonic())))
        if time.monotonic() >= deadline:
            raise RuntimeError("The generator process tree did not stop within 5 seconds.")


@atexit.register
def _stop_active():
    for process in tuple(_ACTIVE):
        _stop_tree(process)


def _generator(key):
    config_path = NODE_FOLDER / "config.json"
    if not config_path.is_file():
        raise RuntimeError(
            f"config.json was not found in {NODE_FOLDER}. Copy config.example.json to config.json "
            "and set the folder of each repository you use.")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    folder = config.get(key)
    if not isinstance(folder, str) or not folder.strip():
        name = {"moss_repo": "moss-image-ryzen-ai-npu", "h3_repo": "minimax-h3-image-ryzen-ai-npu",
                "sr_repo": "the super-resolution repository"}[key]
        raise RuntimeError(f'"{key}" is not set in {config_path}. Set it to the folder of {name}.')
    repo = Path(folder).expanduser()
    if not repo.is_absolute():
        repo = NODE_FOLDER / repo
    repo = repo.resolve()
    script = "upscale.ps1" if key == "sr_repo" else "gen.ps1"
    if not (repo / script).is_file():
        raise RuntimeError(f'{script} was not found in {repo}. Check "{key}" in {config_path}.')
    pwsh = shutil.which("pwsh")
    if not pwsh:
        raise RuntimeError("PowerShell 7 (pwsh) was not found. Install PowerShell 7 and restart ComfyUI.")
    return repo, pwsh


def _run(command, work, moss, *, batch_size=None):
    lines, reasons, stages = deque(maxlen=10), [], set()
    script = "upscale.ps1" if batch_size is not None else "gen.ps1"
    if batch_size is not None:
        progress = ProgressBar(batch_size * 1000)
    else:
        # One unit per host stage. H3 also reports individual denoising steps.
        dit_units = 1 if moss else 6
        progress = ProgressBar(dit_units + 2 + int("-InitImage" in command))
    image_index = 0
    output = queue.Queue()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    root = psutil.Process(process.pid)
    _ACTIVE.add(root)
    logging.info("[Ryzen AI NPU] %s PID %s; work %s", script, process.pid, work)

    def read_output():
        try:
            with process.stdout:
                for raw in process.stdout:
                    output.put(raw)
        except OSError as error:
            output.put(error)
        finally:
            output.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    stop_attempted = False
    try:
        reader.start()
        eof = False
        while not eof or process.poll() is None:
            if model_management.processing_interrupted():
                stop_attempted = True
                _stop_tree(root)
                model_management.throw_exception_if_processing_interrupted()
            try:
                raw = output.get(timeout=0.1)
            except queue.Empty:
                continue
            if raw is None:
                eof = True
                continue
            if isinstance(raw, OSError):
                raise raw
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                line = raw.decode("mbcs", errors="replace")
            line = line.rstrip("\r\n")
            line = re.sub(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "", line)
            if "[W:onnxruntime" in line:
                continue
            if batch_size is None or line.startswith(("Loading", "tile ", "Completed", "Input error:", "NpuBusy", "Failure:")):
                logging.info("[Ryzen AI NPU] %s", line)
            if line.strip():
                lines.append(line)
                if line.startswith(("Input error:", "SKIP ", "NpuBusy", "output is locked:",
                                    "Items not found:", "duplicate id+seed:", "configs/local.json",
                                    "NPU VAE requires", "Pass both -Width", "Pixel count exceeds",
                                    "Pass a source image", "Input image not found:", "-Strength requires")):
                    reasons.append(line)
            if batch_size is not None:
                match = re.fullmatch(r"tile (\d+)/(\d+)", line)
                if match:
                    done, total = map(int, match.groups())
                    if 0 < total and 0 <= done <= total and image_index < batch_size:
                        progress.update_absolute(round((image_index + done / total) * 1000))
                        if done == total:
                            image_index += 1
            else:
                if moss:
                    match = re.match(r"^=== (encode|text|dit|vae) done .* exit 0 ", line)
                else:
                    step = re.fullmatch(r"Denoising step ([1-6])/([1-6])", line)
                    if step and int(step[1]) <= int(step[2]):
                        progress.update_absolute(len(stages) + round(dit_units * int(step[1]) / int(step[2])))
                    match = re.fullmatch(r"Completed (encode|text|dit|vae)", line)
                if match:
                    stages.add(match[1])
                    progress.update_absolute(len(stages) + (dit_units - 1 if "dit" in stages else 0))
        code = process.wait()
        logging.info("[Ryzen AI NPU] %s exit code %s", script, code)
        if code in ((2,) if batch_size is not None else (2, 3)):
            raise RuntimeError("\n".join(reasons or list(lines)[-1:]))
        if code:
            raise RuntimeError(f"{script} ended with exit code {code}." +
                               ("\n" + "\n".join(lines) if lines else ""))
    finally:
        if not stop_attempted:
            _stop_tree(root)
        process.wait(timeout=0)
        _ACTIVE.discard(root)
        if reader.ident is not None:
            reader.join(timeout=1)
        else:
            process.stdout.close()


def _save_source(image, path, model):
    if (image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4)
            or not image.shape[1] or not image.shape[2]):
        raise ValueError(f"{model} init_image needs one RGB or RGBA image. Select one frame from a batch.")
    pixels = image[0, ..., :3].detach().float().cpu().numpy()
    if not np.isfinite(pixels).all():
        raise ValueError(f"{model} init_image contains non-finite pixels.")
    pixels = np.floor(np.clip(pixels, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def generate(key, prompt, seed, *, size=None, width=None, height=None, init_image=None,
             strength=0.90, fast=False, verify_attention=False, single_thread_vae=False,
             quality_2k=False, cache_text=False):
    repo, pwsh = _generator(key)
    moss = key == "moss_repo"
    options = []
    model = "MOSS" if moss else "H3"
    if moss:
        if size is not None:
            options.extend(["-Size", str(size)])
            width = height = int(size)
        else:
            if any(type(v) is not int or v <= 0 or v % 16 for v in (width, height)):
                raise ValueError("MOSS width and height must be positive multiples of 16.")
            if width * height > 1024 * 1024:
                raise ValueError("MOSS width × height must be at most 1,048,576 pixels.")
            options.extend(["-Width", str(width), "-Height", str(height)])
    else:
        if any(type(v) is not int or v < 256 or v % 32 for v in (width, height)):
            raise ValueError("H3 width and height must be multiples of 32 and at least 256.")
        if not 589824 <= width * height <= 4194304:
            raise ValueError("H3 width × height must be between 589,824 and 4,194,304 pixels.")
        if quality_2k:
            options.append("-Quality2K")
        if cache_text:
            options.extend(["-TextCache", str(repo / "cache" / "text")])
    if fast:
        options.append("-Fast")
    if moss:
        if verify_attention:
            options.extend(["-DitExtra", "--verify-attention"])
        if single_thread_vae:
            options.extend(["-VaeThreads", "1"])
    if init_image is not None and not 0 < strength <= 1:
        raise ValueError(f"{model} strength must be greater than 0 and at most 1.")
    while not _RUN_LOCK.acquire(timeout=0.2):
        model_management.throw_exception_if_processing_interrupted()
    try:
        model_management.throw_exception_if_processing_interrupted()
        root = Path(folder_paths.get_temp_directory()) / "ryzen_ai_npu"
        root.mkdir(parents=True, exist_ok=True)
        # Clean up the source and encoded latents on cancellation and errors too.
        with tempfile.TemporaryDirectory(prefix="run-", dir=root) as directory:
            work = Path(directory)
            item = {"id": "image", "prompt": prompt, "seed": seed}
            if key == "h3_repo":
                item.update(width=width, height=height)
            if init_image is not None:
                source = work / "source.png"
                _save_source(init_image, source, model)
                options.extend(["-InitImage", str(source), "-Strength", str(strength)])
            items = work / "items.json"
            items.write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")
            command = [pwsh, "-NoProfile", "-File", str(repo / "gen.ps1"),
                       "-Items", str(items), "-Out", str(work), *options]
            _run(command, work, moss)
            png = work / f"image_s{seed}.png"
            if not png.is_file():
                raise RuntimeError(f"gen.ps1 finished, but {png.name} was not created.")
            with Image.open(png) as image:
                if image.size != (width, height):
                    raise RuntimeError(f"Expected a {width}×{height} {model} image, got {image.width}×{image.height}.")
                array = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
            return torch.from_numpy(array).unsqueeze(0)
    finally:
        _RUN_LOCK.release()


def upscale(image, model):
    repo, pwsh = _generator("sr_repo")
    while not _RUN_LOCK.acquire(timeout=0.2):
        model_management.throw_exception_if_processing_interrupted()
    try:
        model_management.throw_exception_if_processing_interrupted()
        root = Path(folder_paths.get_temp_directory()) / "ryzen_ai_npu"
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="run-", dir=root))
        source, output = work / "in", work / "out"
        source.mkdir()
        for index, frame in enumerate(image):
            model_management.throw_exception_if_processing_interrupted()
            pixels = frame[..., :3].detach().cpu().numpy()
            pixels = np.floor(np.clip(pixels, 0, 1) * 255.0 + 0.5).astype(np.uint8)
            Image.fromarray(pixels).save(source / f"{index:05d}.png")
        command = [pwsh, "-NoProfile", "-File", str(repo / "upscale.ps1"),
                   "-In", str(source), "-Out", str(output), "-Model", model]
        _run(command, work, False, batch_size=len(image))
        summary = output / "upscale_summary.json"
        if not summary.is_file():
            raise RuntimeError("upscale.ps1 finished, but upscale_summary.json was not created.")
        rows = json.loads(summary.read_text(encoding="utf-8-sig"))["images"]
        frames = []
        for row in rows:
            model_management.throw_exception_if_processing_interrupted()
            png = output / Path(row["output"]).name
            if not png.is_file():
                raise RuntimeError(f"upscale.ps1 finished, but {png.name} was not created.")
            with Image.open(png) as result:
                frames.append(torch.from_numpy(np.array(result.convert("RGB"), dtype=np.float32) / 255.0))
        tensor = torch.stack(frames)
        if tensor.shape != (len(image), image.shape[1] * 4, image.shape[2] * 4, 3):
            raise RuntimeError("upscale.ps1 returned an unexpected image batch shape.")
        shutil.rmtree(work)
        return tensor
    finally:
        _RUN_LOCK.release()
