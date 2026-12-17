"""测试基于 sRGB 加权灰度的平坦区域噪声估计指标"""

import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from prismtune.image.metrics import NoiseMetrics, compute_noise_metrics
from prismtune.image.metrics import noise as noise_module


class NoiseMetricsTests(unittest.TestCase):
    def test_constant_image_returns_reliable_zero(self) -> None:
        luma = np.full((64, 64), 0.5, dtype=np.float32)

        metrics = compute_noise_metrics(luma)

        self.assertIsInstance(metrics, NoiseMetrics)
        self.assertTrue(metrics.is_reliable)
        self.assertIs(type(metrics.estimated_luma_noise_std), float)
        self.assertEqual(metrics.estimated_luma_noise_std, 0.0)
        self.assertAlmostEqual(metrics.flat_region_ratio, (62 * 62) / (64 * 64))

    def test_known_gaussian_noise_is_monotonic_and_accurate(self) -> None:
        rng = np.random.default_rng(2026)
        estimates: list[float] = []
        sigmas = (0.002, 0.005, 0.01, 0.02)

        for sigma in sigmas:
            luma = np.clip(
                0.5 + rng.normal(0.0, sigma, (256, 256)).astype(np.float32),
                0.0,
                1.0,
            )
            metrics = compute_noise_metrics(luma)
            self.assertTrue(metrics.is_reliable)
            assert metrics.estimated_luma_noise_std is not None
            self.assertAlmostEqual(
                metrics.estimated_luma_noise_std, sigma, delta=sigma * 0.05
            )
            estimates.append(metrics.estimated_luma_noise_std)

        self.assertEqual(estimates, sorted(estimates))
        self.assertEqual(len(set(estimates)), len(sigmas))

    def test_too_small_image_returns_unreliable_with_zero_ratio(self) -> None:
        for shape in ((2, 2), (2, 16), (16, 2)):
            with self.subTest(shape=shape):
                luma = np.full(shape, 0.5, dtype=np.float32)
                metrics = compute_noise_metrics(luma)
                self.assertFalse(metrics.is_reliable)
                self.assertIsNone(metrics.estimated_luma_noise_std)
                self.assertEqual(metrics.flat_region_ratio, 0.0)

    def test_insufficient_sample_count_returns_unreliable_keeping_ratio(self) -> None:
        # 12x12 排除一圈边界后仅剩 100 个内部像素，覆盖率 > 5% 但样本数 < 256
        luma = np.full((12, 12), 0.5, dtype=np.float32)

        metrics = compute_noise_metrics(luma)

        self.assertFalse(metrics.is_reliable)
        self.assertIsNone(metrics.estimated_luma_noise_std)
        self.assertAlmostEqual(metrics.flat_region_ratio, 100.0 / 144.0)

    def test_insufficient_coverage_returns_unreliable_keeping_ratio(self) -> None:
        # 左侧 8 列平坦区约有 1524 个候选像素（>= 256），但全图覆盖率仅约 2.33%（< 5%）
        checker = (0.1 + 0.8 * (np.indices((256, 256)).sum(axis=0) % 2)).astype(
            np.float32
        )
        checker[:, :8] = 0.5

        metrics = compute_noise_metrics(checker)

        self.assertFalse(metrics.is_reliable)
        self.assertIsNone(metrics.estimated_luma_noise_std)
        self.assertGreater(metrics.flat_region_ratio, 0.0)
        self.assertLess(metrics.flat_region_ratio, noise_module.MIN_FLAT_REGION_RATIO)

    def test_excessive_tail_ratio_rejects_and_preserves_flat_ratio(self) -> None:
        # 上半幅纯平、下半幅含高噪声，全局尾部比例约 50%（> 10%）
        rng = np.random.default_rng(7)
        top = np.full((64, 128), 0.5, dtype=np.float32)
        bottom = np.clip(
            0.5 + rng.normal(0.0, 0.015, (64, 128)).astype(np.float32), 0.0, 1.0
        )
        luma = np.vstack([top, bottom])

        metrics = compute_noise_metrics(luma)

        self.assertFalse(metrics.is_reliable)
        self.assertIsNone(metrics.estimated_luma_noise_std)
        self.assertGreater(metrics.flat_region_ratio, 0.9)

    def test_readonly_and_strided_input_is_not_modified(self) -> None:
        rng = np.random.default_rng(11)
        raw = np.clip(
            0.5 + rng.normal(0.0, 0.008, (128, 128)).astype(np.float32), 0.0, 1.0
        )
        luma = raw[::2, ::-2]
        before = luma.copy()
        luma.flags.writeable = False

        metrics = compute_noise_metrics(luma)

        self.assertEqual(metrics, compute_noise_metrics(before))
        np.testing.assert_array_equal(luma, before)

    def test_validate_flag_controls_input_validation(self) -> None:
        luma = np.full((32, 32), 0.5, dtype=np.float32)

        with patch.object(
            noise_module, "validate_luma_image", side_effect=AssertionError
        ):
            metrics = compute_noise_metrics(luma, validate=False)
        self.assertTrue(metrics.is_reliable)

        for invalid in (
            [[0.5]],
            np.zeros((8, 8, 3), dtype=np.float32),
            np.zeros((8, 8), dtype=np.float64),
            np.full((8, 8), np.nan, dtype=np.float32),
            np.full((8, 8), 1.2, dtype=np.float32),
        ):
            with self.subTest(invalid=type(invalid)):
                with self.assertRaises((TypeError, ValueError)):
                    compute_noise_metrics(invalid)

    def test_model_is_frozen_strict_and_json_roundtrips(self) -> None:
        metrics = compute_noise_metrics(np.full((32, 32), 0.4, dtype=np.float32))
        restored = NoiseMetrics.model_validate_json(metrics.model_dump_json())

        self.assertEqual(restored, metrics)
        with self.assertRaises(ValidationError):
            metrics.is_reliable = False  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            NoiseMetrics.model_validate(metrics.model_dump() | {"extra": 1})


if __name__ == "__main__":
    unittest.main()
