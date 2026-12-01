"""测试基于 sRGB 加权灰度的全局对比度指标"""

import unittest

import numpy as np

from prismtune.image.core import srgb_to_luma
from prismtune.image.metrics import ContrastMetrics, compute_contrast_metrics


def _grayscale_split(left: float, right: float, size: int = 20) -> np.ndarray:
    image = np.full((size, size, 3), left, dtype=np.float32)
    image[:, size // 2 :, :] = right
    return image


class ContrastMetricsTests(unittest.TestCase):
    def test_constant_image_has_zero_contrast(self) -> None:
        image = np.full((20, 20, 3), 0.5, dtype=np.float32)

        metrics = compute_contrast_metrics(srgb_to_luma(image))

        # float32 加权结果允许存在微小舍入误差，但必须数值上接近零。
        self.assertAlmostEqual(metrics.luma_std, 0.0, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_percentile_span, 0.0, delta=1e-7)

    def test_equal_black_white_split_matches_theoretical_values(self) -> None:
        image = _grayscale_split(0.0, 1.0)

        luma = srgb_to_luma(image).astype(np.float64)
        mean = float(np.mean(luma))
        p5, p95 = np.percentile(luma, (5, 95))
        metrics = compute_contrast_metrics(srgb_to_luma(image))

        self.assertAlmostEqual(mean, 0.5, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_std, 0.5, delta=1e-7)
        # 400 values contain 200 zeros and 200 ones, so both requested
        # percentiles lie inside their respective constant regions.
        self.assertAlmostEqual(float(p5), 0.0, delta=1e-7)
        self.assertAlmostEqual(float(p95), 1.0, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_percentile_span, 1.0, delta=1e-7)

    def test_metrics_scale_linearly_without_clipping(self) -> None:
        # [0.3, 0.7] 经 alpha=1.5 变换后仍为 [0.2, 0.8]，不会 clipping。
        values = np.linspace(0.3, 0.7, 400, dtype=np.float32).reshape(20, 20)
        original = np.repeat(values[..., np.newaxis], 3, axis=2)
        low = 0.5 + 0.5 * (original - 0.5)
        high = 0.5 + 1.5 * (original - 0.5)

        low_metrics = compute_contrast_metrics(srgb_to_luma(low.astype(np.float32)))
        normal_metrics = compute_contrast_metrics(srgb_to_luma(original))
        high_metrics = compute_contrast_metrics(srgb_to_luma(high.astype(np.float32)))

        self.assertLess(low_metrics.luma_std, normal_metrics.luma_std)
        self.assertLess(normal_metrics.luma_std, high_metrics.luma_std)
        self.assertLess(low_metrics.luma_percentile_span, normal_metrics.luma_percentile_span)
        self.assertLess(normal_metrics.luma_percentile_span, high_metrics.luma_percentile_span)

        self.assertAlmostEqual(
            low_metrics.luma_std,
            0.5 * normal_metrics.luma_std,
            delta=1e-7,
        )
        self.assertAlmostEqual(
            high_metrics.luma_std,
            1.5 * normal_metrics.luma_std,
            delta=1e-7,
        )
        self.assertAlmostEqual(
            low_metrics.luma_percentile_span,
            0.5 * normal_metrics.luma_percentile_span,
            delta=1e-7,
        )
        self.assertAlmostEqual(
            high_metrics.luma_percentile_span,
            1.5 * normal_metrics.luma_percentile_span,
            delta=1e-7,
        )

    def test_metrics_are_invariant_to_uniform_luma_shift(self) -> None:
        # 原始范围留有余量，整体增加 0.1 后不会 clipping。
        values = np.linspace(0.2, 0.7, 300, dtype=np.float32).reshape(15, 20)
        original = np.repeat(values[..., np.newaxis], 3, axis=2)
        shifted = (original + np.float32(0.1)).astype(np.float32)

        original_metrics = compute_contrast_metrics(srgb_to_luma(original))
        shifted_metrics = compute_contrast_metrics(srgb_to_luma(shifted))

        self.assertAlmostEqual(
            shifted_metrics.luma_std,
            original_metrics.luma_std,
            delta=1e-7,
        )
        self.assertAlmostEqual(
            shifted_metrics.luma_percentile_span,
            original_metrics.luma_percentile_span,
            delta=1e-7,
        )

    def test_high_contrast_exceeds_low_contrast(self) -> None:
        low = compute_contrast_metrics(srgb_to_luma(_grayscale_split(0.45, 0.55)))
        high = compute_contrast_metrics(srgb_to_luma(_grayscale_split(0.10, 0.90)))

        self.assertGreater(high.luma_std, low.luma_std)
        self.assertGreater(high.luma_percentile_span, low.luma_percentile_span)
        self.assertAlmostEqual(low.luma_std, 0.05, delta=1e-7)
        self.assertAlmostEqual(low.luma_percentile_span, 0.10, delta=1e-7)
        self.assertAlmostEqual(high.luma_std, 0.40, delta=1e-7)
        self.assertAlmostEqual(high.luma_percentile_span, 0.80, delta=1e-7)

    def test_luma_percentile_span_is_robust_to_rare_outliers(self) -> None:
        image = np.full((10, 10, 3), 0.5, dtype=np.float32)
        image[0, 0, :] = 0.0
        image[-1, -1, :] = 1.0

        luma = srgb_to_luma(image)
        metrics = compute_contrast_metrics(srgb_to_luma(image))

        luma_max_min = float(np.max(luma) - np.min(luma))
        self.assertAlmostEqual(luma_max_min, 1.0)
        self.assertAlmostEqual(metrics.luma_percentile_span, 0.0, delta=1e-12)
        self.assertLess(metrics.luma_percentile_span, luma_max_min)

    def test_color_contribution_uses_luma_not_rgb_channel_std(self) -> None:
        # Pure green and this red value have the same luma by construction,
        # despite very different RGB channel distributions.
        green_value = np.float32(0.2)
        red_value = np.float32(0.7152 * float(green_value) / 0.2126)
        image = np.empty((10, 20, 3), dtype=np.float32)
        image[:, :10, :] = np.array([0.0, green_value, 0.0], dtype=np.float32)
        image[:, 10:, :] = np.array([red_value, 0.0, 0.0], dtype=np.float32)

        metrics = compute_contrast_metrics(srgb_to_luma(image))
        direct_rgb_std = float(np.std(image.astype(np.float64)))

        self.assertGreater(direct_rgb_std, 0.1)
        self.assertAlmostEqual(metrics.luma_std, 0.0, delta=1e-7)
        self.assertAlmostEqual(metrics.luma_percentile_span, 0.0, delta=1e-7)

    def test_output_fields_are_python_floats(self) -> None:
        metrics = compute_contrast_metrics(srgb_to_luma(_grayscale_split(0.2, 0.8)))

        self.assertIsInstance(metrics, ContrastMetrics)
        self.assertIs(type(metrics.luma_std), float)
        self.assertIs(type(metrics.luma_percentile_span), float)

    def test_input_is_not_modified(self) -> None:
        image = np.random.default_rng(22).random((8, 9, 3), dtype=np.float32)
        before = image.copy()

        compute_contrast_metrics(srgb_to_luma(image))

        np.testing.assert_array_equal(image, before)

    def test_invalid_image_uses_image_core_validation(self) -> None:
        image = np.zeros((2, 2), dtype=np.float64)

        with self.assertRaisesRegex(ValueError, "dtype"):
            compute_contrast_metrics(image)


if __name__ == "__main__":
    unittest.main()
