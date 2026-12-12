"""Exercise the ComfyUI to gen.ps1 interface without loading models."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]


def load_nodes():
    spec = importlib.util.spec_from_file_location("test_ryzen_nodes", ROOT / "__init__.py")
    plugin = importlib.util.module_from_spec(spec)
    manager = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
    with patch.dict(sys.modules, {
        spec.name: plugin,
        "folder_paths": SimpleNamespace(),
        "comfy": SimpleNamespace(model_management=manager),
        "comfy.utils": SimpleNamespace(ProgressBar=None),
    }):
        spec.loader.exec_module(plugin)
        return plugin.NODE_CLASS_MAPPINGS, plugin.runner


NODES, runner = load_nodes()


class MossTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        runner.folder_paths.get_temp_directory = lambda: temp.name
        self.root = Path(temp.name) / "ryzen_ai_npu"
        self.simple = NODES["MossImageRyzenAINPU"]()
        self.advanced = NODES["MossImageAdvancedRyzenAINPU"]()
        generator = patch.object(runner, "_generator", return_value=(ROOT, "pwsh"))
        generator.start()
        self.addCleanup(generator.stop)
        process = patch.object(runner, "_run", side_effect=self.render)
        self.run_mock = process.start()
        self.addCleanup(process.stop)

    def render(self, command, work, moss):
        self.assertTrue(moss)
        self.options = command[8:]
        if "-InitImage" in command:
            with Image.open(command[command.index("-InitImage") + 1]) as img:
                self.source_pixel = img.getpixel((0, 0))
        if "-Size" in command:
            dims = (int(self.options[1]),) * 2
        else:
            dims = (int(self.options[1]), int(self.options[3]))
        item, = json.loads((work / "items.json").read_text(encoding="utf-8"))
        Image.new("RGB", dims).save(work / f"image_s{item['seed']}.png")

    def test_saved_workflows_keep_their_square_size_and_default_path(self):
        for template in ("MOSS-Image", "MOSS-Image-4x-Upscale"):
            path = ROOT / "example_workflows" / (template + ".json")
            node = json.loads(path.read_text(encoding="utf-8"))["nodes"][0]
            prompt, seed, _, size = node["widgets_values"]
            output, = NODES[node["type"]]().generate(prompt, seed, size)
            self.assertEqual(output.shape, (1, 512, 512, 3))
            self.assertEqual(self.options, ["-Size", size])
        self.simple.generate("coffee", 7, "1024", fast=True)
        self.assertEqual(self.options, ["-Size", "1024", "-Fast"])

    def test_rectangular_text_prompt_omits_source_and_strength(self):
        output, = self.advanced.generate("coffee", 7, 640, 384, fast=True)
        self.assertEqual(self.options, ["-Width", "640", "-Height", "384", "-Fast"])
        self.assertEqual(output.shape, (1, 384, 640, 3))

    def test_image_options_and_rgb_conversion(self):
        image = torch.tensor([[[[1.1, 0.5, -0.1, 0.0]]]])
        self.advanced.generate("blue", 7, 384, 640, init_image=image, strength=0.57,
                               fast=True, verify_attention=True, single_thread_vae=True)
        self.assertEqual(self.source_pixel, (255, 128, 0))
        self.assertEqual(self.options[:10], ["-Width", "384", "-Height", "640", "-Fast",
                                             "-DitExtra", "--verify-attention", "-VaeThreads", "1", "-InitImage"])
        self.assertEqual(self.options[-2:], ["-Strength", "0.57"])
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_sizes_images_and_strengths_do_not_start_generation(self):
        for dims in [(0, 16), (512, 257), (1024, 1040)]:
            with self.assertRaises(ValueError):
                self.advanced.generate("coffee", 7, *dims)
        for source in [torch.zeros(2, 2, 2, 3), torch.zeros(1, 2, 2, 1),
                       torch.full((1, 2, 2, 3), float("nan"))]:
            with self.assertRaises(ValueError):
                self.advanced.generate("blue", 7, 640, 384, init_image=source)
        for strength in (0, -1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                self.advanced.generate("blue", 7, 640, 384, init_image=torch.zeros(1, 2, 2, 3),
                                       strength=strength)
        self.run_mock.assert_not_called()

    def test_interruption_removes_source_and_releases_lock(self):
        self.run_mock.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.advanced.generate("blue", 7, 640, 384, init_image=torch.zeros(1, 2, 2, 3))
        self.assertFalse(list(self.root.iterdir()))
        self.assertFalse(runner._RUN_LOCK.locked())
