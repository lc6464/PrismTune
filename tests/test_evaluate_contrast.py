"""测试对比度实验脚本的数据处理和命令行行为"""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from prismtune.image.core import srgb_to_luma
from prismtune.image.metrics import compute_contrast_metrics
from scripts.evaluate_contrast import (
    calculate_statistics,
    load_rgb_image,
    main,
    parse_args,
    save_rgb_image,
    transform_contrast,
)


class ContrastTransformTests(unittest.TestCase):
    def test_alpha_one_is_exact_identity(self) -> None:
        image = np.array(
            [
                [[0.0, 0.2, 1.0], [0.3, 0.5, 0.7]],
                [[0.1, 0.4, 0.8], [0.25, 0.6, 0.9]],
            ],
            dtype=np.float32,
        )

        transformed, clipping_ratio = transform_contrast(image, 1.0)

        np.testing.assert_array_equal(transformed, image)
        self.assertEqual(clipping_ratio, 0.0)

    def test_alpha_point_six_matches_formula(self) -> None:
        image = np.array(
            [[[0.0, 0.5, 1.0], [0.25, 0.75, 0.4]]],
            dtype=np.float32,
        )
        expected = np.array(
            [[[0.2, 0.5, 0.8], [0.35, 0.65, 0.44]]],
            dtype=np.float32,
        )

        transformed, clipping_ratio = transform_contrast(image, 0.6)

        np.testing.assert_allclose(transformed, expected, rtol=0.0, atol=1e-7)
        self.assertEqual(clipping_ratio, 0.0)

    def test_clipping_ratio_counts_pixels_not_channels(self) -> None:
        image = np.array(
            [
                [[0.0, 0.5, 1.0], [0.5, 0.5, 0.5]],
                [[0.2, 0.8, 0.5], [0.1, 0.5, 0.5]],
            ],
            dtype=np.float32,
        )

        transformed, clipping_ratio = transform_contrast(image, 1.4)

        # 第一个像素有两个通道越界，第四个像素有一个通道越界；
        # 仍按 4 个像素中的 2 个计数，而不是按通道计数。
        self.assertEqual(clipping_ratio, 0.5)
        self.assertEqual(transformed.dtype, np.float32)
        self.assertGreaterEqual(float(transformed.min()), 0.0)
        self.assertLessEqual(float(transformed.max()), 1.0)


class ImageIoTests(unittest.TestCase):
    def test_save_then_load_preserves_contract_with_quantization_tolerance(self) -> None:
        image = np.array(
            [
                [[0.0, 0.25, 1.0], [0.1, 0.5, 0.9]],
                [[0.2, 0.4, 0.6], [0.3, 0.7, 0.8]],
            ],
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "round_trip.png"
            save_rgb_image(image, path)
            loaded = load_rgb_image(path)

        self.assertEqual(loaded.shape, image.shape)
        self.assertEqual(loaded.dtype, np.float32)
        self.assertTrue(np.all((loaded >= 0.0) & (loaded <= 1.0)))
        np.testing.assert_allclose(
            loaded,
            image,
            rtol=0.0,
            atol=0.5 / 255.0 + np.finfo(np.float32).eps,
        )

    def test_damaged_image_reports_path_and_preserves_cause(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "damaged.png"
            path.write_bytes(b"not a valid image")

            with self.assertRaisesRegex(ValueError, re.escape(str(path))) as context:
                load_rgb_image(path)

        self.assertIsNotNone(context.exception.__cause__)


class StatisticsTests(unittest.TestCase):
    def test_statistics_match_known_values_and_formal_metrics(self) -> None:
        image = np.zeros((20, 20, 3), dtype=np.float32)
        image[:, 10:, :] = 1.0

        statistics = calculate_statistics(
            image,
            label="split",
            filename="synthetic",
        )
        metrics = compute_contrast_metrics(srgb_to_luma(image))

        self.assertAlmostEqual(statistics.mean_luma, 0.5, delta=1e-7)
        self.assertAlmostEqual(statistics.p5, 0.0, delta=1e-7)
        self.assertAlmostEqual(statistics.p95, 1.0, delta=1e-7)
        self.assertEqual(statistics.luma_std, metrics.luma_std)
        self.assertEqual(statistics.luma_percentile_span, metrics.luma_percentile_span)


class CommandLineTests(unittest.TestCase):
    def test_missing_required_arguments_exits(self) -> None:
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                parse_args([])

        self.assertEqual(context.exception.code, 2)

    def test_missing_input_file_has_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing = Path(temporary_directory) / "missing.png"

            with self.assertRaisesRegex(FileNotFoundError, re.escape(str(missing))):
                main(
                    [
                        "--low",
                        str(missing),
                        "--normal",
                        str(missing),
                        "--high",
                        str(missing),
                    ]
                )

    def test_normal_cli_execution_writes_only_controlled_variants(self) -> None:
        image = np.array(
            [
                [[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]],
                [[0.2, 0.4, 0.6], [0.3, 0.5, 0.7]],
            ],
            dtype=np.float32,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source.png"
            output = root / "output"
            save_rgb_image(image, source)

            with redirect_stdout(io.StringIO()) as captured:
                main(
                    [
                        "--low",
                        str(source),
                        "--normal",
                        str(source),
                        "--high",
                        str(source),
                        "--output-dir",
                        str(output),
                    ]
                )

            self.assertIn("Real images", captured.getvalue())
            self.assertTrue((output / "normal_contrast_alpha_0_6.png").is_file())
            self.assertTrue((output / "normal_contrast_alpha_1_4.png").is_file())
            self.assertEqual(len(list(output.iterdir())), 2)

    def test_cli_refuses_to_overwrite_an_input_image(self) -> None:
        image = np.full((2, 2, 3), 0.5, dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "normal_contrast_alpha_0_6.png"
            save_rgb_image(image, source)
            before = source.read_bytes()

            with self.assertRaisesRegex(ValueError, "不能覆盖输入图片"):
                main(
                    [
                        "--low",
                        str(source),
                        "--normal",
                        str(source),
                        "--high",
                        str(source),
                        "--output-dir",
                        str(root),
                    ]
                )

            self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
