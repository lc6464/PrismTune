"""测试基于 sRGB 加权灰度的梯度与 Laplacian 清晰度指标"""

import math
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

    def test_unit_impulse_gradient_mean_and_population_variance(self) -> None:
        luma = np.zeros((5, 5), dtype=np.float32)
        luma[2, 2] = 1.0

        metrics = compute_sharpness_metrics(luma)

        # 四个正邻点的 Sobel 幅值为 2/8，四个对角点的两个分量绝对值均为 1/8
        expected = (4 * 2 + 4 * math.sqrt(2)) / (8 * luma.size)
        self.assertAlmostEqual(
            metrics.luma_gradient_magnitude_mean,
            expected,
            delta=expected * np.finfo(np.float32).eps,
        )
        # Laplacian 在中心为 -4，四个正邻点各为 1，其余为零，均值为零
        self.assertAlmostEqual(
            metrics.luma_laplacian_variance, (16 + 4) / luma.size, delta=1e-12
        )

    def test_step_gradient_in_each_direction(self) -> None:
        step = np.zeros((8, 16), dtype=np.float32)
        step[:, 8:] = 1.0

        # 阶跃两侧各一列（转置后为行）有 0.5 的梯度幅值
        for direction, luma in (("水平", step), ("垂直", step.T)):
            with self.subTest(direction=direction):
                metrics = compute_sharpness_metrics(luma)
                self.assertEqual(metrics.luma_gradient_magnitude_mean, 1 / 16)

    def test_single_step_edge_blur_reduces_laplacian_variance(self) -> None:
        # 单个单调阶跃边缘模糊后总梯度近似守恒，应重点检验 Laplacian 方差显著下降
        sharp = np.full((64, 64), 0.25, dtype=np.float32)
        sharp[:, 32:] = 0.75
        blurred = ndimage.gaussian_filter(sharp, sigma=2.0)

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
        blurred = ndimage.gaussian_filter(sharp, sigma=2.0)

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
        shifted = base + np.float32(0.15)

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

    def test_trusted_input_skips_validation_and_keeps_metrics(self) -> None:
        luma = np.eye(8, dtype=np.float32)
        expected = compute_sharpness_metrics(luma)

        with patch.object(
            sharpness_module, "validate_luma_image", side_effect=AssertionError
        ):
            metrics = compute_sharpness_metrics(luma, validate=False)
        self.assertEqual(metrics, expected)

    def test_default_validation_rejects_invalid_luma(self) -> None:
        with self.assertRaises(TypeError):
            compute_sharpness_metrics([[0.5]])

        for reason, invalid in (
            ("维度", np.zeros((8, 8, 3), dtype=np.float32)),
            ("数据类型", np.zeros((8, 8), dtype=np.float64)),
            ("非有限值", np.full((8, 8), np.inf, dtype=np.float32)),
            ("越界", np.full((8, 8), -0.1, dtype=np.float32)),
        ):
            with self.subTest(reason=reason):
                with self.assertRaises(ValueError):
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
        with self.assertRaises(ValidationError):
            SharpnessMetrics.model_validate(
                metrics.model_dump() | {"luma_laplacian_variance": "0.5"}
            )


if __name__ == "__main__":
    unittest.main()
