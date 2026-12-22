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
            # 每张图有 254x254 个内部残差，相邻四邻域共享像素，残差之间存在相关性
            # 固定随机种子时实测偏差低于 0.6%
            # 5% 是预留的回归容差，样本间的相关性限制了独立样本置信区间的适用性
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

    def test_minimum_flat_sample_count_is_inclusive(self) -> None:
        at_limit = np.full((18, 18), 0.5, dtype=np.float32)
        below_limit = at_limit.copy()
        below_limit[:2, :2] = 0.0

        for name, luma, candidate_count, reliable in (
            ("恰好 256 个候选像素", at_limit, 256, True),
            ("只有 253 个候选像素", below_limit, 253, False),
        ):
            with self.subTest(name=name):
                metrics = compute_noise_metrics(luma)
                self.assertEqual(metrics.flat_region_ratio, candidate_count / luma.size)
                self.assertIs(metrics.is_reliable, reliable)
                self.assertEqual(
                    metrics.estimated_luma_noise_std is None,
                    not reliable,
                )

    def test_minimum_flat_region_coverage_is_inclusive(self) -> None:
        rows, columns = np.indices((100, 100))
        checker = (0.1 + 0.8 * ((rows + columns) % 2)).astype(np.float32)

        for height, width, candidate_count, reliable in (
            (24, 24, 484, False),
            (22, 27, 500, True),
            (25, 24, 506, True),
        ):
            with self.subTest(height=height, width=width):
                luma = checker.copy()
                luma[30 : 30 + height, 30 : 30 + width] = 0.5

                metrics = compute_noise_metrics(luma)

                self.assertEqual(metrics.flat_region_ratio, candidate_count / 10_000)
                self.assertIs(metrics.is_reliable, reliable)
                self.assertEqual(
                    metrics.estimated_luma_noise_std is None,
                    not reliable,
                )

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

    def test_residual_tail_limit_is_inclusive_and_has_numerical_floor(self) -> None:
        cases = (
            ("恰好 10% 尾部", 8, 0.01, 0.5, True),
            ("超过 10% 尾部", 9, 0.01, 0.5, False),
            ("低于数值容差的残差", 9, 1e-7, 0.0, True),
        )

        for name, point_count, amplitude, background, reliable in cases:
            with self.subTest(name=name):
                luma = np.full((22, 22), background, dtype=np.float32)
                for index in range(point_count):
                    row = 2 + (index // 6) * 3
                    column = 2 + (index % 6) * 3
                    luma[row, column] += amplitude

                metrics = compute_noise_metrics(luma)

                self.assertEqual(metrics.flat_region_ratio, 400 / luma.size)
                self.assertIs(metrics.is_reliable, reliable)
                self.assertEqual(
                    metrics.estimated_luma_noise_std is None,
                    not reliable,
                )

    def test_robust_tail_sigma_rejects_distributed_outliers(self) -> None:
        rng = np.random.default_rng(41)
        luma = np.clip(
            0.5 + rng.normal(0.0, 0.001, (22, 22)).astype(np.float32),
            0.0,
            1.0,
        )
        # 11 个相互分离的脉冲使残差尾部刚超过 10%；固定底噪保留非零稳健尺度。
        for index in range(11):
            row = 2 + (index // 5) * 4
            column = 2 + (index % 5) * 4
            luma[row, column] += 0.0255

        metrics = compute_noise_metrics(luma)

        self.assertFalse(metrics.is_reliable)
        self.assertIsNone(metrics.estimated_luma_noise_std)

    def test_structured_region_does_not_bias_flat_noise_estimate(self) -> None:
        rng = np.random.default_rng(31)
        luma = np.full((256, 256), 0.5, dtype=np.float32)
        rows, columns = np.indices((256, 128))
        luma[:, :128] = (0.5 + 0.1 * ((rows + columns) % 2)).astype(np.float32)
        luma[:, 128:] = np.clip(
            0.5 + rng.normal(0.0, 0.005, (256, 128)).astype(np.float32),
            0.0,
            1.0,
        )

        metrics = compute_noise_metrics(luma)

        self.assertTrue(metrics.is_reliable)
        self.assertIsNotNone(metrics.estimated_luma_noise_std)
        self.assertAlmostEqual(metrics.estimated_luma_noise_std, 0.005, delta=0.0005)
        self.assertGreater(metrics.flat_region_ratio, 0.45)
        self.assertLess(metrics.flat_region_ratio, 0.55)

    def test_validate_flag_controls_input_validation(self) -> None:
        luma = np.full((32, 32), 0.5, dtype=np.float32)

        with patch.object(
            noise_module, "validate_luma_image", side_effect=AssertionError
        ):
            metrics = compute_noise_metrics(luma, validate=False)
        self.assertTrue(metrics.is_reliable)

        with self.assertRaises(TypeError):
            compute_noise_metrics([[0.5]])

        for invalid in (
            np.zeros((8, 8, 3), dtype=np.float32),
            np.zeros((8, 8), dtype=np.float64),
            np.full((8, 8), np.nan, dtype=np.float32),
            np.full((8, 8), 1.2, dtype=np.float32),
        ):
            with self.subTest(invalid=type(invalid)):
                with self.assertRaises(ValueError):
                    compute_noise_metrics(invalid)

    def test_model_is_frozen_strict_and_json_roundtrips(self) -> None:
        metrics = compute_noise_metrics(np.full((32, 32), 0.4, dtype=np.float32))
        restored = NoiseMetrics.model_validate_json(metrics.model_dump_json())

        self.assertEqual(restored, metrics)
        with self.assertRaises(ValidationError):
            metrics.is_reliable = False  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            NoiseMetrics.model_validate(metrics.model_dump() | {"extra": 1})
        for field, value in (
            ("estimated_luma_noise_std", "0.1"),
            ("is_reliable", 1),
            ("estimated_luma_noise_std", -0.01),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError):
                    NoiseMetrics.model_validate(metrics.model_dump() | {field: value})

        unreliable = NoiseMetrics(
            estimated_luma_noise_std=None,
            flat_region_ratio=0.2,
            is_reliable=False,
        )
        self.assertEqual(
            NoiseMetrics.model_validate_json(unreliable.model_dump_json()), unreliable
        )

    def test_model_rejects_inconsistent_reliability_and_estimate(self) -> None:
        for estimate, reliable in ((None, True), (0.01, False)):
            with self.subTest(estimate=estimate, reliable=reliable):
                with self.assertRaises(ValidationError):
                    NoiseMetrics(
                        estimated_luma_noise_std=estimate,
                        flat_region_ratio=0.2,
                        is_reliable=reliable,
                    )

        self.assertEqual(
            NoiseMetrics(
                estimated_luma_noise_std=0.0,
                flat_region_ratio=0.2,
                is_reliable=True,
            ).estimated_luma_noise_std,
            0.0,
        )
        self.assertIsNone(
            NoiseMetrics(
                estimated_luma_noise_std=None,
                flat_region_ratio=0.2,
                is_reliable=False,
            ).estimated_luma_noise_std
        )


if __name__ == "__main__":
    unittest.main()
