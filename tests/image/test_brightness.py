"""加权灰度统计、直方图与端点占比测试"""

import unittest

import numpy as np
from pydantic import ValidationError

from prismtune.image.core import srgb_to_luma
from prismtune.image.metrics import BrightnessMetrics, compute_brightness_metrics


class BrightnessMetricsTests(unittest.TestCase):
    def test_constant_image_concentrates_in_one_bin(self) -> None:
        metrics = compute_brightness_metrics(srgb_to_luma(np.full((4, 5, 3), 0.5, dtype=np.float32)))

        self.assertEqual(metrics.luma_mean, 0.5)
        self.assertEqual(metrics.luma_median, 0.5)
        self.assertEqual(metrics.luma_p5, 0.5)
        self.assertEqual(metrics.luma_p95, 0.5)
        self.assertEqual(metrics.luma_histogram[128], 20)
        self.assertEqual(sum(metrics.luma_histogram), 20)
        self.assertEqual(metrics.luma_black_pixel_ratio, 0.0)
        self.assertEqual(metrics.luma_white_pixel_ratio, 0.0)

    def test_black_and_white_images_have_expected_endpoints(self) -> None:
        for level, index in ((0.0, 0), (1.0, 255)):
            with self.subTest(level=level):
                metrics = compute_brightness_metrics(
                    srgb_to_luma(np.full((1, 1, 3), level, dtype=np.float32))
                )
                self.assertEqual(metrics.luma_mean, level)
                self.assertEqual(metrics.luma_median, level)
                self.assertEqual(metrics.luma_histogram[index], 1)
                self.assertEqual(sum(metrics.luma_histogram), 1)
                self.assertEqual(metrics.luma_black_pixel_ratio, 1.0 - level)
                self.assertEqual(metrics.luma_white_pixel_ratio, level)

    def test_black_white_split_uses_linear_percentile_interpolation(self) -> None:
        image = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]], dtype=np.float32)

        metrics = compute_brightness_metrics(srgb_to_luma(image))

        self.assertEqual(metrics.luma_mean, 0.5)
        self.assertEqual(metrics.luma_median, 0.5)
        self.assertAlmostEqual(metrics.luma_p5, 0.05)
        self.assertAlmostEqual(metrics.luma_p95, 0.95)
        self.assertEqual(metrics.luma_black_pixel_ratio, 0.5)
        self.assertEqual(metrics.luma_white_pixel_ratio, 0.5)

    def test_uniform_gradient_has_expected_quantiles_and_counts(self) -> None:
        levels = np.linspace(0.0, 1.0, 257, dtype=np.float32)
        image = np.repeat(levels[None, :, None], 3, axis=2)

        metrics = compute_brightness_metrics(srgb_to_luma(image))

        self.assertAlmostEqual(metrics.luma_mean, 0.5, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_median, 0.5, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_p5, 0.05, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_p95, 0.95, delta=1e-7)
        self.assertEqual(sum(metrics.luma_histogram), 257)
        self.assertAlmostEqual(metrics.luma_black_pixel_ratio, 1.0 / 257)
        self.assertAlmostEqual(metrics.luma_white_pixel_ratio, 1.0 / 257)

    def test_primary_colors_use_encoded_channel_weights(self) -> None:
        image = np.eye(3, dtype=np.float32).reshape(1, 3, 3)

        metrics = compute_brightness_metrics(srgb_to_luma(image))

        self.assertAlmostEqual(metrics.luma_mean, 1.0 / 3.0, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_median, 0.2126, delta=1e-7)
        self.assertEqual(metrics.luma_black_pixel_ratio, 0.0)
        self.assertEqual(metrics.luma_white_pixel_ratio, 0.0)

    def test_histogram_boundaries_and_endpoint_ratios_are_distinct(self) -> None:
        levels = np.array([0.0, 1 / 256, 0.5, 255 / 256, 1.0], dtype=np.float32)
        image = np.repeat(levels[None, :, None], 3, axis=2)

        metrics = compute_brightness_metrics(srgb_to_luma(image))

        expected = [0] * 256
        expected[0] = expected[1] = expected[128] = 1
        expected[255] = 2
        self.assertEqual(metrics.luma_histogram, tuple(expected))
        self.assertEqual(metrics.luma_black_pixel_ratio, 0.2)
        self.assertEqual(metrics.luma_white_pixel_ratio, 0.2)

    def test_readonly_strided_input_is_preserved(self) -> None:
        image = np.random.default_rng(2026).random((7, 11, 3), dtype=np.float32)[
            ::2, ::-2
        ]
        before = image.copy()
        image.flags.writeable = False

        metrics = compute_brightness_metrics(srgb_to_luma(image))

        self.assertEqual(metrics, compute_brightness_metrics(srgb_to_luma(before)))
        self.assertEqual(sum(metrics.luma_histogram), image.shape[0] * image.shape[1])
        np.testing.assert_array_equal(image, before)

    def test_invalid_images_are_rejected(self) -> None:
        for image in (
            np.zeros((2, 2, 3), dtype=np.float32),
            np.zeros((2, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float32),
            np.full((2, 2), np.nan, dtype=np.float32),
            np.full((2, 2), np.inf, dtype=np.float32),
            np.full((2, 2), -0.1, dtype=np.float32),
            np.full((2, 2), 1.1, dtype=np.float32),
        ):
            with self.subTest(shape=image.shape, dtype=image.dtype):
                with self.assertRaises(ValueError):
                    compute_brightness_metrics(image)

    def test_model_is_frozen_and_json_roundtrips(self) -> None:
        metrics = compute_brightness_metrics(srgb_to_luma(np.zeros((1, 1, 3), dtype=np.float32)))

        restored = BrightnessMetrics.model_validate_json(metrics.model_dump_json())

        self.assertEqual(restored, metrics)
        self.assertIsInstance(restored.luma_histogram, tuple)
        with self.assertRaises(ValidationError):
            restored.luma_mean = 1.0
        data = metrics.model_dump()
        for histogram in ((1,), (-1,) + (0,) * 255):
            with self.assertRaises(ValidationError):
                BrightnessMetrics.model_validate(data | {"luma_histogram": histogram})


if __name__ == "__main__":
    unittest.main()
