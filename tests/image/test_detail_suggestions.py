"""测试降噪、对比度与锐化的确定性参数建议逻辑"""

import unittest

import numpy as np
from pydantic import ValidationError

from prismtune.image.algorithms import adjust_contrast
from prismtune.image.metrics import (
    NoiseMetrics,
    SharpnessMetrics,
    compute_brightness_metrics,
    compute_contrast_metrics,
)
from prismtune.image.suggestions import (
    ContrastSuggestionConfig,
    DenoisingSuggestionConfig,
    SharpeningSuggestionConfig,
    suggest_contrast,
    suggest_denoising,
    suggest_sharpening,
)


def _gradient_metrics(low: float, high: float):
    luma = np.linspace(low, high, 64 * 64, dtype=np.float32).reshape(64, 64)
    return compute_contrast_metrics(luma), compute_brightness_metrics(luma), luma


class DenoisingSuggestionTests(unittest.TestCase):
    def test_unreliable_noise_skips_denoising_strictly(self) -> None:
        unreliable = NoiseMetrics(
            estimated_luma_noise_std=None,
            flat_region_ratio=0.93,
            is_reliable=False,
        )

        result = suggest_denoising(unreliable)

        self.assertEqual(result.denoising, 0.0)
        self.assertFalse(result.is_available)
        self.assertIsNone(result.estimated_luma_noise_std)

    def test_reliable_zero_and_low_noise_return_neutral(self) -> None:
        for sigma in (0.0, 0.002, 0.004):
            with self.subTest(sigma=sigma):
                metrics = NoiseMetrics(
                    estimated_luma_noise_std=sigma,
                    flat_region_ratio=0.9,
                    is_reliable=True,
                )
                result = suggest_denoising(metrics)
                self.assertEqual(result.denoising, 0.0)
                self.assertTrue(result.is_available)
                self.assertEqual(result.estimated_luma_noise_std, sigma)

    def test_higher_reliable_noise_increases_denoising_within_ceiling(self) -> None:
        low = suggest_denoising(
            NoiseMetrics(
                estimated_luma_noise_std=0.008, flat_region_ratio=0.8, is_reliable=True
            )
        )
        mid = suggest_denoising(
            NoiseMetrics(
                estimated_luma_noise_std=0.018, flat_region_ratio=0.8, is_reliable=True
            )
        )
        high = suggest_denoising(
            NoiseMetrics(
                estimated_luma_noise_std=0.050, flat_region_ratio=0.8, is_reliable=True
            )
        )

        self.assertTrue(low.is_available)
        self.assertLess(low.denoising, mid.denoising)
        self.assertLessEqual(mid.denoising, high.denoising)
        self.assertEqual(high.denoising, DenoisingSuggestionConfig().max_denoising)

    def test_rejects_invalid_config_and_input_type(self) -> None:
        with self.assertRaises(ValidationError):
            DenoisingSuggestionConfig(
                low_noise_threshold=0.02, high_noise_threshold=0.01
            )
        with self.assertRaises(TypeError):
            suggest_denoising({"is_reliable": False})  # type: ignore[arg-type]

    def test_non_step_multiple_ceiling_stays_quantized_within_bounds(self) -> None:
        config = DenoisingSuggestionConfig(max_denoising=0.63)
        high = suggest_denoising(
            NoiseMetrics(
                estimated_luma_noise_std=0.05, flat_region_ratio=0.9, is_reliable=True
            ),
            config,
        )
        self.assertEqual(high.denoising, 0.6)
        self.assertLessEqual(high.denoising, config.max_denoising)

    def test_rejects_unvalidated_model_copy_config(self) -> None:
        bad_config = DenoisingSuggestionConfig().model_copy(
            update={"max_denoising": 1.5}
        )
        metrics = NoiseMetrics(
            estimated_luma_noise_std=0.01, flat_region_ratio=0.8, is_reliable=True
        )
        with self.assertRaises(ValidationError):
            suggest_denoising(metrics, bad_config)


class ContrastSuggestionTests(unittest.TestCase):
    def test_flat_or_balanced_image_stays_neutral(self) -> None:
        flat_c, flat_b, _ = _gradient_metrics(0.5, 0.5)
        bal_c, bal_b, _ = _gradient_metrics(0.11, 0.89)

        self.assertEqual(suggest_contrast(flat_c, flat_b).contrast, 0.0)
        self.assertEqual(suggest_contrast(bal_c, bal_b).contrast, 0.0)

    def test_midtone_low_and_high_contrast_suggestions_have_expected_signs(
        self,
    ) -> None:
        low_c, low_b, _ = _gradient_metrics(0.45, 0.54)
        high_c, high_b, _ = _gradient_metrics(0.0, 1.0)

        low = suggest_contrast(low_c, low_b)
        high = suggest_contrast(high_c, high_b)

        self.assertGreater(low.contrast, 0.0)
        self.assertLess(high.contrast, 0.0)
        bounds = ContrastSuggestionConfig().contrast_bounds
        self.assertLessEqual(low.contrast, bounds[1])
        self.assertGreaterEqual(high.contrast, bounds[0])

    def test_extreme_dark_and_bright_gradients_do_not_clip_to_solid(self) -> None:
        # 极暗 [0.02, 0.11] 与极亮 [0.89, 0.98] 绕 0.5 正向拉伸会导致整图纯黑或纯白
        for low_v, high_v in ((0.02, 0.11), (0.89, 0.98)):
            with self.subTest(range=(low_v, high_v)):
                c_metrics, b_metrics, luma = _gradient_metrics(low_v, high_v)
                result = suggest_contrast(c_metrics, b_metrics)
                self.assertEqual(result.contrast, 0.0)
                rgb = np.repeat(luma[..., None], 3, axis=-1)
                adjusted = np.clip(adjust_contrast(rgb, result.contrast), 0.0, 1.0)
                self.assertGreater(float(adjusted.max() - adjusted.min()), 0.05)

    def test_clipping_guard_limits_added_black_or_white_pixels(self) -> None:
        # 暗部接近 0.05、高光超过 0.55 的偏暗窄幅分布：直接大幅拉伸会产生明显纯黑裁剪
        vals = np.concatenate(
            [
                np.linspace(0.04, 0.15, 2048, dtype=np.float32),
                np.linspace(0.40, 0.60, 2048, dtype=np.float32),
            ]
        ).reshape(64, 64)
        c_metrics = compute_contrast_metrics(vals)
        b_metrics = compute_brightness_metrics(vals)

        result = suggest_contrast(c_metrics, b_metrics)
        rgb = np.repeat(vals[..., None], 3, axis=-1)
        adjusted = np.clip(adjust_contrast(rgb, result.contrast), 0.0, 1.0)
        black_ratio = float(np.mean(adjusted[..., 0] <= 0.0))
        self.assertLessEqual(black_ratio, 0.02)

    def test_rejects_invalid_bounds_and_input_type(self) -> None:
        c_metrics, b_metrics, _ = _gradient_metrics(0.3, 0.7)
        with self.assertRaises(ValidationError):
            ContrastSuggestionConfig(contrast_bounds=(0.1, 0.5))
        with self.assertRaises(TypeError):
            suggest_contrast(None, b_metrics)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            suggest_contrast(c_metrics, None)  # type: ignore[arg-type]

    def test_non_step_multiple_contrast_bounds_stay_quantized_inside_bounds(
        self,
    ) -> None:
        low_c, low_b, _ = _gradient_metrics(0.45, 0.54)
        high_c, high_b, _ = _gradient_metrics(0.0, 1.0)
        config = ContrastSuggestionConfig(contrast_bounds=(-0.47, 0.68))

        low_res = suggest_contrast(low_c, low_b, config)
        high_res = suggest_contrast(high_c, high_b, config)

        self.assertEqual(low_res.contrast, 0.65)
        self.assertEqual(high_res.contrast, -0.45)
        self.assertLessEqual(low_res.contrast, 0.68)
        self.assertGreaterEqual(high_res.contrast, -0.47)


class SharpeningSuggestionTests(unittest.TestCase):
    def test_solid_flat_image_returns_zero_sharpening(self) -> None:
        flat = SharpnessMetrics(
            luma_gradient_magnitude_mean=0.0, luma_laplacian_variance=0.0
        )
        result = suggest_sharpening(flat)

        self.assertEqual(result.sharpening, 0.0)
        self.assertEqual(result.noise_damping_factor, 1.0)

    def test_already_sharp_image_returns_zero(self) -> None:
        sharp = SharpnessMetrics(
            luma_gradient_magnitude_mean=0.06, luma_laplacian_variance=0.02
        )
        result = suggest_sharpening(sharp)

        self.assertEqual(result.sharpening, 0.0)
        self.assertEqual(result.noise_damping_factor, 1.0)

    def test_blurred_edge_with_same_gradient_gets_higher_sharpening(self) -> None:
        crisp = SharpnessMetrics(
            luma_gradient_magnitude_mean=0.05, luma_laplacian_variance=0.015
        )
        blurred = SharpnessMetrics(
            luma_gradient_magnitude_mean=0.05, luma_laplacian_variance=0.0005
        )

        self.assertEqual(suggest_sharpening(crisp).sharpening, 0.0)
        self.assertGreater(suggest_sharpening(blurred).sharpening, 0.0)

    def test_soft_image_gets_positive_sharpening_and_high_noise_suppresses_it(
        self,
    ) -> None:
        soft = SharpnessMetrics(
            luma_gradient_magnitude_mean=0.010, luma_laplacian_variance=0.001
        )
        clean_noise = NoiseMetrics(
            estimated_luma_noise_std=0.0, flat_region_ratio=0.9, is_reliable=True
        )
        noisy = NoiseMetrics(
            estimated_luma_noise_std=0.020, flat_region_ratio=0.9, is_reliable=True
        )
        unreliable = NoiseMetrics(
            estimated_luma_noise_std=None, flat_region_ratio=0.9, is_reliable=False
        )

        on_clean = suggest_sharpening(soft, clean_noise)
        on_noisy = suggest_sharpening(soft, noisy)
        on_unreliable = suggest_sharpening(soft, unreliable)

        self.assertEqual(
            on_clean.sharpening, SharpeningSuggestionConfig().max_sharpening
        )
        self.assertEqual(on_noisy.sharpening, 0.0)
        self.assertEqual(on_noisy.noise_damping_factor, 0.0)
        self.assertLessEqual(
            on_unreliable.sharpening,
            SharpeningSuggestionConfig().max_sharpening_when_unreliable_noise,
        )

    def test_rejects_invalid_config_and_input_type(self) -> None:
        with self.assertRaises(ValidationError):
            SharpeningSuggestionConfig(
                low_gradient_threshold=0.05, high_gradient_threshold=0.02
            )
        with self.assertRaises(ValidationError):
            SharpeningSuggestionConfig(
                low_laplacian_variance_threshold=0.02,
                high_laplacian_variance_threshold=0.01,
            )
        with self.assertRaises(TypeError):
            suggest_sharpening(None)  # type: ignore[arg-type]

    def test_non_step_multiple_sharpening_ceiling_stays_quantized_in_bounds(
        self,
    ) -> None:
        soft = SharpnessMetrics(
            luma_gradient_magnitude_mean=0.005, luma_laplacian_variance=0.0005
        )
        config = SharpeningSuggestionConfig(max_sharpening=0.48)
        result = suggest_sharpening(soft, config=config)

        self.assertEqual(result.sharpening, 0.45)
        self.assertLessEqual(result.sharpening, config.max_sharpening)


if __name__ == "__main__":
    unittest.main()
