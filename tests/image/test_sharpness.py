"""测试基于 sRGB 加权灰度的梯度与 Laplacian 清晰度指标"""

import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError
from scipy import ndimage

from prismtune.image.metrics import SharpnessMetrics, compute_sharpness_metrics
from prismtune.image.metrics import sharpness as sharpness_module


class SharpnessMetricsTests(unittest.TestCase):
    def test_constant_image_has_zero_sharpness(self) -> None:
        luma = np.full((32, 32), 0.5, dtype=np.float32)

        metrics = compute_sharpness_metrics(luma)

        self.assertIsInstance(metrics, SharpnessMetrics)
        self.assertIs(type(metrics.luma_gradient_magnitude_mean), float)
        self.assertIs(type(metrics.luma_laplacian_variance), float)
        self.assertEqual(metrics.luma_gradient_magnitude_mean, 0.0)
        self.assertEqual(metrics.luma_laplacian_variance, 0.0)

    def test_single_step_edge_blur_reduces_laplacian_variance(self) -> None:
        # 单个单调阶跃边缘模糊后总梯度近似守恒，应重点检验 Laplacian 方差显著下降
        sharp = np.full((64, 64), 0.25, dtype=np.float32)
        sharp[:, 32:] = 0.75
        blurred = ndimage.gaussian_filter(sharp, sigma=2.0).astype(np.float32)

        sharp_metrics = compute_sharpness_metrics(sharp)
        blurred_metrics = compute_sharpness_metrics(blurred)

        self.assertGreater(
            sharp_metrics.luma_laplacian_variance,
            blurred_metrics.luma_laplacian_variance * 10.0,
        )

    def test_periodic_stripes_blur_reduces_gradient_and_laplacian(self) -> None:
        # 高频周期条纹模糊后正负梯度相互抵消，平均梯度与 Laplacian 方差均大幅下降
        cols = np.arange(64)
        stripes = np.where((cols // 2) % 2 == 0, 0.2, 0.8).astype(np.float32)
        sharp = np.tile(stripes, (64, 1))
        blurred = ndimage.gaussian_filter(sharp, sigma=2.0).astype(np.float32)

        sharp_metrics = compute_sharpness_metrics(sharp)
        blurred_metrics = compute_sharpness_metrics(blurred)

        self.assertGreater(
            sharp_metrics.luma_gradient_magnitude_mean,
            blurred_metrics.luma_gradient_magnitude_mean * 2.0,
        )
        self.assertGreater(
            sharp_metrics.luma_laplacian_variance,
            blurred_metrics.luma_laplacian_variance * 10.0,
        )

    def test_uniform_brightness_shift_keeps_sharpness_invariant(self) -> None:
        base = np.linspace(0.1, 0.7, 32 * 32, dtype=np.float32).reshape(32, 32)
        shifted = (base + np.float32(0.15)).astype(np.float32)

        base_metrics = compute_sharpness_metrics(base)
        shifted_metrics = compute_sharpness_metrics(shifted)

        self.assertAlmostEqual(
            shifted_metrics.luma_gradient_magnitude_mean,
            base_metrics.luma_gradient_magnitude_mean,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            shifted_metrics.luma_laplacian_variance,
            base_metrics.luma_laplacian_variance,
            delta=1e-6,
        )

    def test_readonly_and_strided_input_is_not_modified(self) -> None:
        raw = np.random.default_rng(19).random((40, 48), dtype=np.float32)
        luma = raw[::2, ::-2]
        before = luma.copy()
        luma.flags.writeable = False

        metrics = compute_sharpness_metrics(luma)

        self.assertEqual(metrics, compute_sharpness_metrics(before))
        np.testing.assert_array_equal(luma, before)

    def test_validate_flag_controls_input_validation(self) -> None:
        luma = np.full((16, 16), 0.5, dtype=np.float32)

        with patch.object(
            sharpness_module, "validate_luma_image", side_effect=AssertionError
        ):
            metrics = compute_sharpness_metrics(luma, validate=False)
        self.assertEqual(metrics.luma_gradient_magnitude_mean, 0.0)

        for invalid in (
            [[0.5]],
            np.zeros((8, 8, 3), dtype=np.float32),
            np.zeros((8, 8), dtype=np.float64),
            np.full((8, 8), np.inf, dtype=np.float32),
            np.full((8, 8), -0.1, dtype=np.float32),
        ):
            with self.subTest(invalid=type(invalid)):
                with self.assertRaises((TypeError, ValueError)):
                    compute_sharpness_metrics(invalid)

    def test_model_is_frozen_strict_and_json_roundtrips(self) -> None:
        luma = np.linspace(0.0, 1.0, 256, dtype=np.float32).reshape(16, 16)
        metrics = compute_sharpness_metrics(luma)
        restored = SharpnessMetrics.model_validate_json(metrics.model_dump_json())

        self.assertEqual(restored, metrics)
        with self.assertRaises(ValidationError):
            metrics.luma_laplacian_variance = 0.0  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            SharpnessMetrics.model_validate(metrics.model_dump() | {"extra": 1})


if __name__ == "__main__":
    unittest.main()
