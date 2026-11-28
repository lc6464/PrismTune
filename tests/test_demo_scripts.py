"""Image IO 与预览演示脚本的可复现运行测试，只使用合成图像和临时目录。"""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image, features

from prismtune.image.io import decode_image, encode_image
from scripts import demo_image_io, demo_preview

WEBP_AVAILABLE = features.check("webp")


@unittest.skipUnless(WEBP_AVAILABLE, "Pillow build has no WebP support")
class DemoPreviewTests(unittest.TestCase):
    def test_synthetic_preview_writes_decodable_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output_dir = Path(directory) / "preview"
            demo_preview.main(
                ["--synthetic", "--output-dir", str(output_dir), "--max-width", "240"]
            )

            for name in ("before.webp", "after.webp", "comparison.png"):
                with self.subTest(name=name):
                    self.assertTrue((output_dir / name).is_file())
            before = decode_image((output_dir / "before.webp").read_bytes())
            after = decode_image((output_dir / "after.webp").read_bytes())

        self.assertEqual(before.shape, (160, 240, 3))
        self.assertEqual(after.shape, before.shape)
        self.assertGreater(float(np.abs(after - before).max()), 1e-3)

    def test_synthetic_image_is_deterministic_and_valid(self) -> None:
        first = demo_preview.synthetic_image()

        np.testing.assert_array_equal(first, demo_preview.synthetic_image())
        self.assertEqual((first.shape, first.dtype), ((640, 960, 3), np.float32))
        self.assertTrue(np.all((first >= 0.0) & (first <= 1.0)))

    def test_missing_input_and_input_overwrite_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                demo_preview.main(
                    ["--input", str(root / "missing.png"), "--output-dir", str(root)]
                )
            source = root / "before.webp"
            source.write_bytes(
                encode_image(demo_preview.synthetic_image(8, 8), format="WEBP")
            )
            before = source.read_bytes()
            with self.assertRaises(ValueError):
                demo_preview.main(["--input", str(source), "--output-dir", str(root)])
            self.assertEqual(source.read_bytes(), before)


@unittest.skipUnless(WEBP_AVAILABLE, "Pillow build has no WebP support")
class BenchmarkScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from scripts import benchmark_render_service

        cls.benchmark = benchmark_render_service

    def test_small_benchmark_reports_every_stage(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            self.benchmark.main(
                ["--synthetic-size", "64x48", "--runs", "2", "--max-size", "32"]
            )

        text = output.getvalue()
        self.assertIn("Preview: 32x24", text)
        for stage in (
            "bilateral",
            "exposure",
            "gamma",
            "unsharp",
            "render_image",
            "metrics",
            "webp_encode",
            "render_preview_sync",
            "service_miss",
            "service_hit",
            "queue_wait",
            "queue_total",
        ):
            with self.subTest(stage=stage):
                self.assertRegex(text, rf"\n{stage}\s+\d")

    def test_noise_content_option_is_reported(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            self.benchmark.main(
                [
                    "--synthetic-size",
                    "40x30",
                    "--synthetic-content",
                    "noise",
                    "--runs",
                    "1",
                    "--max-size",
                    "20",
                ]
            )

        self.assertIn("synthetic noise 40x30", output.getvalue())

    def test_rejects_invalid_runs_and_missing_input(self) -> None:
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.benchmark.parse_args(["--runs", "0"])
        with self.assertRaises(FileNotFoundError):
            self.benchmark.main(["--input", "missing-file.png"])


class DemoImageIoTests(unittest.TestCase):
    def _write_input(self, root: Path) -> Path:
        path = root / "input.png"
        path.write_bytes(
            encode_image(demo_preview.synthetic_image(48, 32), format="PNG")
        )
        return path

    def test_parameters_reach_rendered_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = self._write_input(root)
            neutral = root / "neutral.png"
            brighter = root / "brighter.png"
            demo_image_io.main([str(source), str(neutral), "--format", "PNG"])
            demo_image_io.main(
                [str(source), str(brighter), "--format", "PNG", "--exposure", "1"]
            )

            original = decode_image(source.read_bytes())
            neutral_image = decode_image(neutral.read_bytes())
            brighter_image = decode_image(brighter.read_bytes())

        np.testing.assert_array_equal(neutral_image, original)
        self.assertGreater(float(brighter_image.mean()), float(original.mean()))

    def test_invalid_arguments_are_rejected_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self._write_input(root)
            output = root / "out.png"
            cases = (
                (FileNotFoundError, [str(root / "missing.png"), str(output)]),
                (ValueError, [str(source), str(source)]),
                (ValueError, [str(source), str(output), "--gamma", "9"]),
                (ValueError, [str(source), str(output), "--lossless-webp"]),
            )
            for error, argv in cases:
                with self.subTest(argv=argv[2:]), self.assertRaises(error):
                    demo_image_io.main([*argv, "--format", "PNG"])
            self.assertFalse(output.exists())
            with Image.open(source) as image:
                self.assertEqual(image.size, (48, 32))


if __name__ == "__main__":
    unittest.main()
