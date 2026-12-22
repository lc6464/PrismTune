"""测试图像侧确定性建议组合管线与组合安全性校验"""

import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError
from scipy import ndimage

from prismtune.image import pipeline as image_pipeline
from prismtune.image.core import srgb_to_luma
from prismtune.image.metrics import compute_image_metrics, compute_sharpness_metrics
from prismtune.image.pipeline import render_image
from prismtune.image.suggestions import (
    ContrastSuggestionConfig,
    SuggestionPipelineConfig,
    SuggestionPipelineResult,
    ToneSuggestionConfig,
)
from prismtune.image.suggestions import pipeline as suggestion_pipeline
from prismtune.image.suggestions import suggest_parameters
from prismtune.image.suggestions._clipping import measure_clipping_ratios
from prismtune.models.parameters import ImageParameters


def _make_gradient_rgb(
    low: float, high: float, height: int = 96, width: int = 128
) -> np.ndarray:
    ramp = np.linspace(low, high, width, dtype=np.float32)
    plane = np.tile(ramp, (height, 1))
    return np.repeat(plane[..., None], 3, axis=-1)


def _independent_added_clipping(
    source: np.ndarray, unclipped: np.ndarray
) -> tuple[float, float]:
    """用独立 NumPy 逻辑统计排除源图端点后的新增高光与暗部裁剪像素占比"""
    added_highlight = float(
        np.mean(np.any((unclipped > 1.0) & (source < 1.0), axis=-1))
    )
    added_shadow = float(np.mean(np.any((unclipped < 0.0) & (source > 0.0), axis=-1)))
    return added_highlight, added_shadow


class SuggestionPipelineTests(unittest.TestCase):
    def test_solid_flat_image_returns_all_neutral_parameters(self) -> None:
        source = np.full((96, 128, 3), 0.5, dtype=np.float32)

        result = suggest_parameters(source)

        self.assertIsInstance(result, SuggestionPipelineResult)
        self.assertEqual(result.parameters, ImageParameters())
        self.assertEqual(result.safety_adjustments, ())

    def test_dark_and_bright_images_receive_directional_tone_within_limits(
        self,
    ) -> None:
        config = SuggestionPipelineConfig()
        dark = _make_gradient_rgb(0.05, 0.25)
        bright = _make_gradient_rgb(0.75, 0.95)

        dark_res = suggest_parameters(dark, config=config)
        bright_res = suggest_parameters(bright, config=config)

        dark_unclipped = image_pipeline.apply_adjustments_in_place(
            dark.copy(), dark_res.parameters
        )
        bright_unclipped = image_pipeline.apply_adjustments_in_place(
            bright.copy(), bright_res.parameters
        )
        dark_hl, dark_sh = _independent_added_clipping(dark, dark_unclipped)
        bright_hl, bright_sh = _independent_added_clipping(bright, bright_unclipped)

        dark_out = render_image(dark, dark_res.parameters)
        bright_out = render_image(bright, bright_res.parameters)
        self.assertGreater(float(dark_out.mean()), float(dark.mean()))
        self.assertLess(float(bright_out.mean()), float(bright.mean()))
        self.assertLessEqual(dark_hl, config.max_added_highlight_clipping_ratio)
        self.assertLessEqual(dark_sh, config.max_added_shadow_clipping_ratio)
        self.assertLessEqual(bright_hl, config.max_added_highlight_clipping_ratio)
        self.assertLessEqual(bright_sh, config.max_added_shadow_clipping_ratio)

    def test_low_and_high_contrast_midtone_images_get_expected_contrast_direction(
        self,
    ) -> None:
        low_c = _make_gradient_rgb(0.42, 0.54)
        high_c = _make_gradient_rgb(0.02, 0.98)

        low_res = suggest_parameters(low_c)
        high_res = suggest_parameters(high_c)

        self.assertGreater(low_res.parameters.contrast, 0.0)
        self.assertLessEqual(high_res.parameters.contrast, 0.0)

    def test_known_noisy_image_enables_denoising_and_suppresses_sharpening(
        self,
    ) -> None:
        rng = np.random.default_rng(42)
        clean = _make_gradient_rgb(0.25, 0.75, 160, 160)
        noisy = np.clip(
            clean + rng.normal(0.0, 0.02, clean.shape).astype(np.float32), 0.0, 1.0
        )

        result = suggest_parameters(noisy)

        self.assertTrue(result.initial_denoising.is_available)
        self.assertGreater(result.parameters.denoising, 0.0)
        self.assertEqual(result.parameters.sharpening, 0.0)

    def test_unreliable_noise_skips_denoising_and_caps_sharpening(self) -> None:
        rng = np.random.default_rng(7)
        top = np.full((80, 160, 3), 0.5, dtype=np.float32)
        bottom = np.clip(
            0.5 + rng.normal(0.0, 0.02, (80, 160, 3)).astype(np.float32), 0.0, 1.0
        )
        mixed = np.vstack([top, bottom])

        result = suggest_parameters(mixed)

        self.assertEqual(result.parameters.denoising, 0.0)
        self.assertFalse(result.initial_denoising.is_available)
        self.assertLessEqual(
            result.parameters.sharpening,
            SuggestionPipelineConfig().sharpening.max_sharpening_when_unreliable_noise,
        )

    def test_blurred_edge_gets_higher_sharpening_than_high_frequency_texture(
        self,
    ) -> None:
        cols = np.arange(128)
        stripes = np.where((cols // 2) % 2 == 0, 0.25, 0.75).astype(np.float32)
        crisp = np.repeat(np.tile(stripes, (96, 1))[..., None], 3, axis=-1)

        step = np.full((96, 128), 0.3, dtype=np.float32)
        step[:, 64:] = 0.65
        blurred = np.repeat(
            ndimage.gaussian_filter(step, sigma=2.5).astype(np.float32)[..., None],
            3,
            axis=-1,
        )

        crisp_res = suggest_parameters(crisp)
        blurred_res = suggest_parameters(blurred)

        self.assertEqual(crisp_res.parameters.sharpening, 0.0)
        self.assertGreater(blurred_res.parameters.sharpening, 0.0)

    def test_existing_endpoints_do_not_count_as_added_clipping(self) -> None:
        # 源图一半纯黑 (0.0)、一半纯白 (1.0)，即使处理后分别越界到 -0.1 和 1.1，
        # 新增高光与暗部裁剪占比均必须为 0.0
        source = np.zeros((32, 32, 3), dtype=np.float32)
        source[:, 16:, :] = 1.0
        unclipped = np.full_like(source, -0.1)
        unclipped[:, 16:, :] = 1.1

        added_highlight, added_shadow = measure_clipping_ratios(
            source, unclipped
        )

        self.assertEqual(added_highlight, 0.0)
        self.assertEqual(added_shadow, 0.0)

        # 色调评分对原本为白色的像素继续增亮也计入惩罚
        self.assertEqual(
            measure_clipping_ratios(source, unclipped, include_white_endpoint=True),
            (0.5, 0.0),
        )

    def test_preview_scale_detects_thin_highlight_overflow(self) -> None:
        # 在 1280x852 渐变图中每隔 8 列插入一列近饱和红色细线
        # 最长边缩至 512 像素时细线会被平滑，需在预览图上复核并限制新增高光裁剪
        source = _make_gradient_rgb(0.35, 0.60, height=852, width=1280)
        source[:, ::8, 0] = 0.98

        config = SuggestionPipelineConfig()
        result = suggest_parameters(source, config=config)

        unclipped = image_pipeline.apply_adjustments_in_place(
            source.copy(), result.parameters
        )
        added_highlight, added_shadow = _independent_added_clipping(source, unclipped)

        self.assertLessEqual(added_highlight, config.max_added_highlight_clipping_ratio)
        self.assertLessEqual(added_shadow, config.max_added_shadow_clipping_ratio)
        self.assertTrue(len(result.safety_adjustments) > 0)

    def test_sharpening_gain_guard_reduces_excessive_amount(self) -> None:
        # 构造含中等边缘的软条纹图并收紧允许的 Laplacian 增益上限，验证锐化被确定性回调且最终增益达标
        cols = np.arange(128)
        stripes = np.where((cols // 16) % 2 == 0, 0.35, 0.65).astype(np.float32)
        blurred = np.repeat(
            ndimage.gaussian_filter(np.tile(stripes, (96, 1)), sigma=1.0).astype(
                np.float32
            )[..., None],
            3,
            axis=-1,
        )
        config = SuggestionPipelineConfig(max_sharpening_laplacian_gain=1.2)

        result = suggest_parameters(blurred, config=config)

        self.assertGreater(result.initial_sharpening.sharpening, 0.0)
        self.assertIn("sharpening_edge_gain_reduced", result.safety_adjustments)
        self.assertLess(
            result.parameters.sharpening, result.initial_sharpening.sharpening
        )

        pre_params = result.parameters.model_copy(update={"sharpening": 0.0})
        pre_lap = compute_sharpness_metrics(
            srgb_to_luma(render_image(blurred, pre_params))
        ).luma_laplacian_variance
        post_lap = compute_sharpness_metrics(
            srgb_to_luma(render_image(blurred, result.parameters))
        ).luma_laplacian_variance
        gain = (post_lap + 1e-4) / (pre_lap + 1e-4)
        self.assertLessEqual(gain, config.max_sharpening_laplacian_gain)

    def test_preview_scale_detects_thin_color_dot_sharpening_gain(self) -> None:
        # 在 1280x852 灰度渐变图中沿两个方向每隔 8 像素加入等加权灰度的红点
        # 最长边缩至 512 像素时红点会被平滑，需在预览图上复核锐化增益并限制在默认上限内
        source = _make_gradient_rgb(0.40, 0.56, height=852, width=1280)
        dot_y = slice(None, None, 8)
        dot_x = slice(None, None, 8)
        delta_r = np.float32(0.42)
        delta_g = np.float32(delta_r * (0.2126 / 0.7152))
        source[dot_y, dot_x, 0] = np.clip(source[dot_y, dot_x, 0] + delta_r, 0.0, 1.0)
        source[dot_y, dot_x, 1] = np.clip(source[dot_y, dot_x, 1] - delta_g, 0.0, 1.0)

        config = SuggestionPipelineConfig()
        result = suggest_parameters(source, config=config)

        self.assertIn("preview_sharpening_edge_gain_reduced", result.safety_adjustments)
        self.assertLess(
            result.parameters.sharpening, result.initial_sharpening.sharpening
        )

        pre_params = result.parameters.model_copy(update={"sharpening": 0.0})
        pre_lap = compute_sharpness_metrics(
            srgb_to_luma(render_image(source, pre_params, validate_input=False))
        ).luma_laplacian_variance
        post_lap = compute_sharpness_metrics(
            srgb_to_luma(render_image(source, result.parameters, validate_input=False))
        ).luma_laplacian_variance
        gain = (post_lap + 1e-4) / (pre_lap + 1e-4)
        self.assertLessEqual(gain, config.max_sharpening_laplacian_gain)

        unclipped = image_pipeline.apply_adjustments_in_place(
            source.copy(), result.parameters
        )
        added_highlight, added_shadow = _independent_added_clipping(source, unclipped)
        self.assertLessEqual(added_highlight, config.max_added_highlight_clipping_ratio)
        self.assertLessEqual(added_shadow, config.max_added_shadow_clipping_ratio)

    def test_clipping_fallback_rechecks_non_monotonic_sharpening_gain(self) -> None:
        # 构造等亮度三通道彩色点阵：锐化 0.50 时增益合格但裁剪超限，
        # 降至 0.25 时裁剪合格但增益反弹超限，验证分析尺度与预览尺度都会继续回退至同时满足两项上限
        def make_isoluminant_dots(height: int, width: int) -> np.ndarray:
            r_bg, g_bg, b_bg = 0.15, 0.34, 0.10
            r_dot, b_dot = 0.62, 1.0
            wave = (
                0.004
                * np.sin(np.arange(width, dtype=np.float32) * (2.0 * np.pi / 64.0))
            )[None, :]
            image = np.empty((height, width, 3), dtype=np.float32)
            image[:, :, 0] = r_bg + wave
            image[:, :, 1] = g_bg + wave
            image[:, :, 2] = b_bg + wave
            luma_bg = (
                0.2126 * image[:, :, 0]
                + 0.7152 * image[:, :, 1]
                + 0.0722 * image[:, :, 2]
            )
            r_dot_row = r_dot + wave[0, ::6]
            g_dot_row = (luma_bg[0, ::6] - 0.2126 * r_dot_row - 0.0722 * b_dot) / 0.7152
            image[::6, ::6, 0] = r_dot_row
            image[::6, ::6, 1] = g_dot_row
            image[::6, ::6, 2] = b_dot
            image.flags.writeable = False
            return image

        config = SuggestionPipelineConfig(
            tone=ToneSuggestionConfig(
                exposure_bounds=(0.0, 0.0), gamma_bounds=(1.0, 1.0)
            ),
            contrast=ContrastSuggestionConfig(contrast_bounds=(0.0, 0.0)),
        )

        cases = (
            (140, 280, "sharpening_clipping_reduced", "sharpening_edge_gain_reduced"),
            (
                852,
                1280,
                "preview_sharpening_clipping_reduced",
                "preview_sharpening_edge_gain_reduced",
            ),
        )
        for height, width, clipping_tag, gain_tag in cases:
            with self.subTest(size=(height, width)):
                source = make_isoluminant_dots(height, width)
                base_lap = compute_sharpness_metrics(
                    srgb_to_luma(source)
                ).luma_laplacian_variance

                # 先验证非单调前置条件：0.50 裁剪超限但增益合格，0.25 裁剪合格但增益超限
                at_050 = image_pipeline.apply_adjustments_in_place(
                    source.copy(), ImageParameters(sharpening=0.50)
                )
                hi_050, lo_050 = _independent_added_clipping(source, at_050)
                gain_050 = (
                    compute_sharpness_metrics(
                        srgb_to_luma(np.clip(at_050, 0.0, 1.0))
                    ).luma_laplacian_variance
                    + 1e-4
                ) / (base_lap + 1e-4)
                self.assertGreater(
                    max(hi_050, lo_050), config.max_added_shadow_clipping_ratio
                )
                self.assertLessEqual(gain_050, config.max_sharpening_laplacian_gain)

                at_025 = image_pipeline.apply_adjustments_in_place(
                    source.copy(), ImageParameters(sharpening=0.25)
                )
                hi_025, lo_025 = _independent_added_clipping(source, at_025)
                gain_025 = (
                    compute_sharpness_metrics(
                        srgb_to_luma(np.clip(at_025, 0.0, 1.0))
                    ).luma_laplacian_variance
                    + 1e-4
                ) / (base_lap + 1e-4)
                self.assertLessEqual(hi_025, config.max_added_highlight_clipping_ratio)
                self.assertLessEqual(lo_025, config.max_added_shadow_clipping_ratio)
                self.assertGreater(gain_025, config.max_sharpening_laplacian_gain)

                result = suggest_parameters(source, config=config)
                self.assertEqual(result.initial_sharpening.sharpening, 0.50)
                self.assertIn(clipping_tag, result.safety_adjustments)
                self.assertIn(gain_tag, result.safety_adjustments)
                self.assertLess(result.parameters.sharpening, 0.25)

                unclipped = image_pipeline.apply_adjustments_in_place(
                    source.copy(), result.parameters
                )
                added_highlight, added_shadow = _independent_added_clipping(
                    source, unclipped
                )
                self.assertLessEqual(
                    added_highlight, config.max_added_highlight_clipping_ratio
                )
                self.assertLessEqual(
                    added_shadow, config.max_added_shadow_clipping_ratio
                )

                post_lap = compute_sharpness_metrics(
                    srgb_to_luma(
                        render_image(source, result.parameters, validate_input=False)
                    )
                ).luma_laplacian_variance
                final_gain = (post_lap + 1e-4) / (base_lap + 1e-4)
                self.assertLessEqual(final_gain, config.max_sharpening_laplacian_gain)

    def test_tone_fallback_respects_clipping_limits(self) -> None:
        # 构造偏暗但含高光亮块的图像并关闭色调搜索裁剪惩罚，确保实际触发色调安全回退
        source = _make_gradient_rgb(0.08, 0.28, height=96, width=128)
        source[:16, :64, :] = 0.96
        config = SuggestionPipelineConfig(
            max_added_highlight_clipping_ratio=0.01,
            tone=ToneSuggestionConfig(
                clipping_weight=0.0,
                contrast_weight=0.0,
                gamma_bounds=(1.0, 1.0),
            ),
        )

        result = suggest_parameters(source, config=config)

        self.assertIn("tone_clipping_reduced", result.safety_adjustments)
        self.assertLess(result.parameters.exposure, result.initial_tone.exposure)

        unclipped = image_pipeline.apply_adjustments_in_place(
            source.copy(), result.parameters
        )
        added_highlight, added_shadow = _independent_added_clipping(source, unclipped)
        self.assertLessEqual(added_highlight, config.max_added_highlight_clipping_ratio)
        self.assertLessEqual(added_shadow, config.max_added_shadow_clipping_ratio)

    def test_denoising_is_reused_during_safety_fallback(self) -> None:
        # 带噪声的近饱和红色渐变图会触发连续安全回退；
        # 512 分析尺度与 1280 预览终检各最多执行一次双边滤波（总计 <= 2 次）
        rng = np.random.default_rng(42)
        ramp = np.linspace(0.0, 1.0, 1280, dtype=np.float32)
        base = np.stack(
            [
                np.tile(0.70 + 0.28 * ramp, (852, 1)),
                np.tile(0.20 + 0.12 * ramp, (852, 1)),
                np.tile(0.18 + 0.10 * ramp, (852, 1)),
            ],
            axis=-1,
        ).astype(np.float32)
        noisy = np.clip(
            base + rng.normal(0.0, 0.009, base.shape).astype(np.float32), 0.0, 1.0
        )
        metrics = compute_image_metrics(noisy, validate_input=False)
        config = SuggestionPipelineConfig()

        with patch.object(
            image_pipeline, "bilateral_filter", wraps=image_pipeline.bilateral_filter
        ) as bilateral:
            result = suggest_parameters(
                noisy, original_metrics=metrics, config=config, validate_input=False
            )

        self.assertGreater(result.parameters.denoising, 0.0)
        self.assertLessEqual(bilateral.call_count, 2)

        unclipped = image_pipeline.apply_adjustments_in_place(
            noisy.copy(), result.parameters
        )
        added_highlight, added_shadow = _independent_added_clipping(noisy, unclipped)
        self.assertLessEqual(added_highlight, config.max_added_highlight_clipping_ratio)
        self.assertLessEqual(added_shadow, config.max_added_shadow_clipping_ratio)

    def test_determinism_readonly_source_and_original_metrics_reuse(self) -> None:
        source = _make_gradient_rgb(0.15, 0.65, 120, 160)
        before = source.copy()
        source.flags.writeable = False
        metrics = compute_image_metrics(source)

        first = suggest_parameters(source)
        # 传入已有预览指标时，不得再次在全预览图上计算噪声与清晰度
        with (
            patch.object(
                suggestion_pipeline,
                "compute_noise_metrics",
                side_effect=AssertionError,
            ),
            patch.object(
                suggestion_pipeline, "validate_image", side_effect=AssertionError
            ),
        ):
            reused = suggest_parameters(
                source, original_metrics=metrics, validate_input=False
            )

        self.assertEqual(first, reused)
        np.testing.assert_array_equal(source, before)

    def test_invalid_config_or_model_copy_is_rejected_before_image_scan(self) -> None:
        source = np.full((32, 32, 3), 0.5, dtype=np.float32)
        bad_config = SuggestionPipelineConfig().model_copy(
            update={"analysis_max_size": 16}
        )

        with patch.object(suggestion_pipeline, "validate_image") as validate:
            with self.assertRaises(ValidationError):
                suggest_parameters(source, config=bad_config)
            with self.assertRaises(TypeError):
                suggest_parameters(source, config={"analysis_max_size": 512})  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                suggest_parameters(source, original_metrics={})  # type: ignore[arg-type]
        validate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
