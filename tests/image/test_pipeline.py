"""图像管线的执行顺序、末端裁剪和源图保护测试"""

import unittest
from unittest.mock import patch

import numpy as np

from prismtune.image.algorithms import (
    adjust_contrast,
    adjust_exposure,
    adjust_gamma,
    bilateral_filter,
    unsharp_mask,
)
from prismtune.image.pipeline import apply_adjustments_in_place, render_image
from prismtune.models.parameters import ImageParameters

STAGES = (
    "adjust_white_balance",
    "bilateral_filter",
    "adjust_exposure",
    "adjust_gamma",
    "adjust_contrast",
    "adjust_saturation",
    "unsharp_mask",
)


def _step_edge(height: int = 8, width: int = 8) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[:, width // 2 :, :] = 1.0
    return image


def _random_image(seed: int, height: int = 7, width: int = 8) -> np.ndarray:
    return np.random.default_rng(seed).random((height, width, 3), dtype=np.float32)


def _patch_stages() -> dict[str, object]:
    """用恒等变换记录各阶段的调用顺序"""
    return {
        name: patch(
            f"prismtune.image.pipeline.{name}",
            side_effect=lambda image, **_: image.copy(),
        )
        for name in STAGES
    }


class PipelineStageSelectionTests(unittest.TestCase):
    def test_neutral_parameters_skip_every_stage(self) -> None:
        patches = _patch_stages()
        mocks = {name: p.start() for name, p in patches.items()}
        self.addCleanup(patch.stopall)

        render_image(_random_image(1), ImageParameters())

        for name, mock in mocks.items():
            with self.subTest(stage=name):
                mock.assert_not_called()

    def test_each_enabled_stage_runs_alone(self) -> None:
        cases = {
            "adjust_white_balance": ImageParameters(green_gain=1.1),
            "adjust_saturation": ImageParameters(saturation=0.0),
            "bilateral_filter": ImageParameters(denoising=0.5),
            "adjust_exposure": ImageParameters(exposure=0.5),
            "adjust_gamma": ImageParameters(gamma=1.5),
            "adjust_contrast": ImageParameters(contrast=0.5),
            "unsharp_mask": ImageParameters(sharpening=0.25),
        }
        for expected_stage, params in cases.items():
            with self.subTest(stage=expected_stage):
                patches = _patch_stages()
                mocks = {name: p.start() for name, p in patches.items()}
                try:
                    render_image(_random_image(2), params)
                finally:
                    patch.stopall()
                for name, mock in mocks.items():
                    self.assertEqual(mock.call_count, int(name == expected_stage))

    def test_stages_run_in_fixed_order(self) -> None:
        calls: list[str] = []
        patches = {
            name: patch(
                f"prismtune.image.pipeline.{name}",
                side_effect=lambda image, _name=name, **_: (
                    calls.append(_name) or image.copy()
                ),
            )
            for name in STAGES
        }
        for p in patches.values():
            p.start()
        self.addCleanup(patch.stopall)

        render_image(
            _random_image(3),
            ImageParameters(
                denoising=0.5,
                sharpening=0.25,
                red_gain=1.2,
                saturation=1.3,
                exposure=0.5,
                gamma=1.5,
                contrast=0.4,
            ),
        )

        self.assertEqual(calls, list(STAGES))


class PipelineToneTests(unittest.TestCase):
    def test_neutral_parameters_return_identical_independent_copy(self) -> None:
        source = _random_image(4, 8, 9)
        before = source.copy()

        rendered = render_image(source, ImageParameters())

        np.testing.assert_array_equal(rendered, source)
        self.assertFalse(np.shares_memory(rendered, source))
        np.testing.assert_array_equal(source, before)

    def test_white_balance_preserves_highlights_until_exposure(self) -> None:
        source = np.array([[[0.95, 0.5, 0.2]]], dtype=np.float32)
        source.flags.writeable = False
        params = ImageParameters(red_gain=2, blue_gain=0.5, exposure=-1)
        expected = adjust_exposure(source, -1)
        expected[..., 0] = source[..., 0]
        expected[..., 2] = adjust_exposure(source, -2)[..., 2]
        np.testing.assert_allclose(render_image(source, params), expected, atol=1e-6)

    def test_saturation_preserves_luma_before_clipping(self) -> None:
        source = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]], dtype=np.float32)
        gray = render_image(source, ImageParameters(saturation=0))
        np.testing.assert_allclose(gray[0, :, 0], [0.2126, 0.7152, 0.0722], atol=1e-6)
        np.testing.assert_array_equal(gray, np.broadcast_to(gray[..., :1], gray.shape))

        vivid = apply_adjustments_in_place(source.copy(), ImageParameters(saturation=2))
        np.testing.assert_allclose(vivid, 2 * source - gray, atol=1e-6)
        self.assertLess(vivid.min(), 0)
        self.assertGreater(vivid.max(), 1)

    def test_exposure_direction(self) -> None:
        source = np.array([[[0.2, 0.5, 0.8]]], dtype=np.float32)

        brighter = render_image(source, ImageParameters(exposure=1.0))
        darker = render_image(source, ImageParameters(exposure=-1.0))

        np.testing.assert_allclose(
            brighter, [[[0.28538418, 0.68583614, 1.0]]], atol=1e-6
        )
        self.assertTrue(np.all(darker < source))

    def test_gamma_direction_above_and_below_one(self) -> None:
        source = np.array([[[0.25, 0.5, 0.81]]], dtype=np.float32)

        brighter = render_image(source, ImageParameters(gamma=2.0))
        darker = render_image(source, ImageParameters(gamma=0.5))

        np.testing.assert_allclose(brighter, [[[0.5, 0.70710677, 0.9]]], atol=1e-6)
        np.testing.assert_allclose(darker, [[[0.0625, 0.25, 0.6561]]], atol=1e-6)

    def test_exposure_overshoot_is_clipped_after_later_stages(self) -> None:
        source = np.full((4, 4, 3), 0.9, dtype=np.float32)

        rendered = render_image(source, ImageParameters(exposure=2.0, gamma=0.5))

        np.testing.assert_array_equal(rendered, 1.0)

    def test_combined_render_matches_manual_stage_composition(self) -> None:
        source = _random_image(8)
        params = ImageParameters(
            exposure=0.25, gamma=1.5, contrast=0.3, denoising=0.5, sharpening=0.2
        )

        rendered = render_image(source, params)

        expected = bilateral_filter(source, radius=2, sigma_space=2.0, sigma_color=0.1)
        expected = adjust_exposure(expected, exposure=0.25)
        expected = adjust_gamma(expected, gamma=1.5)
        expected = adjust_contrast(expected, contrast=0.3)
        expected = unsharp_mask(expected, sigma=1.0, amount=0.4)
        np.clip(expected, 0.0, 1.0, out=expected)
        self.assertEqual(rendered.dtype, np.float32)
        self.assertEqual(rendered.shape, source.shape)
        np.testing.assert_allclose(rendered, expected, rtol=0.0, atol=1e-6)

    def test_each_public_parameter_has_observable_effect(self) -> None:
        source = np.clip(_random_image(9, 16, 16) * 0.4 + 0.3, 0.0, 1.0)
        source[:, 8:] += 0.25
        np.clip(source, 0.0, 1.0, out=source)
        for name, value in (
            ("exposure", 0.5),
            ("gamma", 1.5),
            ("contrast", 0.5),
            ("denoising", 0.5),
            ("sharpening", 0.5),
        ):
            with self.subTest(name=name):
                rendered = render_image(source, ImageParameters(**{name: value}))
                self.assertGreater(float(np.abs(rendered - source).max()), 1e-3)


class PipelineStrengthTests(unittest.TestCase):
    def test_denoising_strength_maps_to_expected_color_scale(self) -> None:
        for strength, sigma_color in (
            (1e-6, 0.001),
            (0.1, 0.02),
            (0.25, 0.05),
            (0.5, 0.1),
            (0.75, 0.15),
            (1.0, 0.2),
        ):
            with (
                self.subTest(strength=strength),
                patch(
                    "prismtune.image.pipeline.bilateral_filter",
                    side_effect=lambda image, **_: image.copy(),
                ) as bilateral,
            ):
                render_image(_random_image(10), ImageParameters(denoising=strength))
                self.assertEqual(bilateral.call_args.kwargs["radius"], 2)
                self.assertEqual(bilateral.call_args.kwargs["sigma_space"], 2.0)
                self.assertAlmostEqual(
                    bilateral.call_args.kwargs["sigma_color"], sigma_color
                )

    def test_sharpening_strength_maps_to_expected_detail_amount(self) -> None:
        for strength, amount in ((0.25, 0.5), (0.5, 1.0), (0.75, 1.5), (1.0, 2.0)):
            with (
                self.subTest(strength=strength),
                patch(
                    "prismtune.image.pipeline.unsharp_mask",
                    side_effect=lambda image, **_: image.copy(),
                ) as unsharp,
            ):
                render_image(_random_image(11), ImageParameters(sharpening=strength))
                self.assertEqual(unsharp.call_args.kwargs["sigma"], 1.0)
                self.assertAlmostEqual(unsharp.call_args.kwargs["amount"], amount)

    def test_parameter_type_is_checked_before_image_scan(self) -> None:
        with (
            patch("prismtune.image.pipeline.validate_image") as validate,
            self.assertRaises(TypeError),
        ):
            render_image(_random_image(12), {"exposure": 0.5})
        validate.assert_not_called()


class PipelineOutputRangeTests(unittest.TestCase):
    def test_contrast_clipping_in_simulation_and_rendering(self) -> None:
        # 黑白端点裁剪后与输入相同，加入中间色值才能识别跳过对比度的情况。
        source = np.array([[[0.0, 0.5, 1.0], [0.25, 0.75, 0.875]]], dtype=np.float32)
        source.flags.writeable = False
        params = ImageParameters(contrast=1.0)

        # 相对中灰的偏差放大到 1.5 倍，建议模拟需要保留两端的越界值。
        work = source.copy()
        simulated = apply_adjustments_in_place(work, params)
        self.assertIs(simulated, work)
        np.testing.assert_array_equal(
            simulated, [[[-0.25, 0.5, 1.25], [0.125, 0.875, 1.0625]]]
        )

        expected = [[[0.0, 0.5, 1.0], [0.125, 0.875, 1.0]]]
        rendered = render_image(source, params)
        self.assertFalse(np.shares_memory(rendered, source))
        np.testing.assert_array_equal(rendered, expected)

        writable = source.copy()
        result = render_image(writable, params, in_place=True)
        self.assertIs(result, writable)
        np.testing.assert_array_equal(result, expected)

    def test_unsharp_overshoot_is_clipped_to_unit_range(self) -> None:
        source = _step_edge()
        params = ImageParameters(sharpening=1.0)

        with patch(
            "prismtune.image.pipeline.unsharp_mask",
            side_effect=lambda image, **_: image * np.float32(1.5) - np.float32(0.25),
        ):
            rendered = render_image(source, params)

        self.assertEqual(rendered.dtype, np.float32)
        self.assertTrue(np.all((rendered >= 0.0) & (rendered <= 1.0)))
        np.testing.assert_array_equal(rendered[0, 0], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(rendered[0, -1], [1.0, 1.0, 1.0])

    def test_real_unsharp_output_stays_in_unit_range(self) -> None:
        source = _step_edge()
        params = ImageParameters(sharpening=1.0)

        rendered = render_image(source, params)

        self.assertTrue(np.all((rendered >= 0.0) & (rendered <= 1.0)))

    def test_nan_from_stage_is_not_masked_by_clip(self) -> None:
        source = _step_edge()
        params = ImageParameters(sharpening=1.0)
        bad = np.full(source.shape, np.nan, dtype=np.float32)

        with (
            patch("prismtune.image.pipeline.unsharp_mask", return_value=bad),
            self.assertRaisesRegex(ValueError, "NaN 或 Inf"),
        ):
            render_image(source, params)

    def test_source_is_not_modified_by_clipping(self) -> None:
        source = _step_edge()
        before = source.copy()
        params = ImageParameters(sharpening=1.0)

        render_image(source, params)

        np.testing.assert_array_equal(source, before)


if __name__ == "__main__":
    unittest.main()
