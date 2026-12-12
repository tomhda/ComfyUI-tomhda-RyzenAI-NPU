"""Legacy H3 workflows, large canvases and optional source images."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from PIL import Image
import torch

from test_moss import ROOT, load_nodes

NODES, runner = load_nodes()


class ProgressTests(unittest.TestCase):
    def test_img2img_and_older_generators(self):
        for flags, messages, total, history in [
            (["-InitImage", "test.png"], ["Completed text", "Completed encode",
                                        "Denoising step 1/3", "Denoising step 2/3", "Denoising step 3/3",
                                        "Completed dit", "Completed vae"], 9, [1, 2, 4, 6, 8, 8, 9]),
            ([], ["Completed text", "Completed dit", "Completed vae"], 8, [1, 7, 8]),
        ]:
            process = Mock(pid=1, stdout=io.BytesIO(("\n".join(messages) + "\n").encode()))
            process.wait.return_value = process.poll.return_value = 0
            with (patch.object(runner, "ProgressBar") as bar,
                  patch.object(runner.subprocess, "CREATE_NO_WINDOW", 0, create=True),
                  patch.object(runner.subprocess, "Popen", return_value=process),
                  patch.object(runner.psutil, "Process"),
                  patch.object(runner, "_stop_tree"),
                  patch.object(runner.model_management, "processing_interrupted", return_value=False, create=True)):
                runner._run(["pwsh", *flags], ROOT, False)
            bar.assert_called_once_with(total)
            self.assertEqual(bar.return_value.update_absolute.call_args_list, [call(i) for i in history])


class H3Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)
        runner.folder_paths.get_temp_directory = lambda: tmp.name
        self.h3 = NODES["MiniMaxH3ImageRyzenAINPU"]()
        generator = patch.object(runner, "_generator", return_value=(ROOT, "pwsh"))
        generator.start()
        self.addCleanup(generator.stop)
        run = patch.object(runner, "_run", side_effect=self.render)
        self.run_mock = run.start()
        self.addCleanup(run.stop)

    def render(self, command, work, moss):
        self.assertFalse(moss)
        self.options = command[8:]
        if "-InitImage" in command:
            with Image.open(command[command.index("-InitImage") + 1]) as source:
                self.assertEqual(source.getpixel((0, 0)), (255, 128, 0))
        item, = json.loads((work / "items.json").read_text(encoding="utf-8"))
        Image.new("RGB", (item["width"], item["height"])).save(work / f"image_s{item['seed']}.png")

    def test_legacy_template_keeps_original_parameters(self):
        path = ROOT / "example_workflows" / "MiniMax-H3-Image.json"
        node = json.loads(path.read_text(encoding="utf-8"))["nodes"][0]
        prompt, seed, _, width, height = node["widgets_values"]
        image, = self.h3.generate(prompt, seed, width, height)
        self.assertEqual(tuple(image.shape), (1, 1024, 1024, 3))
        self.assertFalse(self.options)

    def test_new_templates_and_source_cleanup(self):
        for template in ("MiniMax-H3-Image-2K", "MiniMax-H3-Image-to-Image"):
            path = ROOT / "example_workflows" / (template + ".json")
            node = json.loads(path.read_text(encoding="utf-8"))["nodes"][-2]
            params = node["widgets_values"].copy()
            self.assertEqual(params.pop(2), "fixed")
            widgets = [v["name"] for v in node["inputs"] if "widget" in v]
            args = dict(zip(widgets, params, strict=True))
            if template.endswith("to-Image"):
                args["init_image"] = torch.tensor([[[[1.01, .5, -.1, .2]]]])
            image, = self.h3.generate(**args)
            self.assertEqual(image.shape[1:3], (args["height"], args["width"]))
            self.assertIn("-Fast", self.options)
            if template.endswith("to-Image"):
                self.assertEqual(self.options[-2:], ["-Strength", "0.9"])
            else:
                self.assertEqual(self.options, ["-Fast"])
            self.assertFalse(list((self.temp / "ryzen_ai_npu").iterdir()))

    def test_quality_and_cache_are_opt_in(self):
        self.h3.generate("coffee", 42, 1344, 768, quality_2k=True, cache_text=True)
        self.assertEqual(self.options, ["-Quality2K", "-TextCache", str(ROOT / "cache" / "text")])

    def test_invalid_settings_rejected_before_launch(self):
        for w, h in [(2048, 2080), (512, 512), (1024, 1055), (128, 8192)]:
            with self.assertRaises(ValueError):
                self.h3.generate("coffee", 42, w, h)
        for batch, strength in [(2, .5), (1, 0), (1, 1.1)]:
            with self.assertRaises(ValueError):
                self.h3.generate("cafe", 42, 768, 1344,
                                 init_image=torch.zeros(batch, 2, 2, 3), strength=strength)
        self.run_mock.assert_not_called()
        self.assertFalse(runner._RUN_LOCK.locked())
