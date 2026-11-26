"""Image Render Pipeline 的末端裁剪和输入不变性测试。"""

import unittest
from unittest.mock import patch

import numpy as np

from prismtune.image.algorithms import (
    adjust_exposure,
    adjust_gamma,
    bilateral_filter,
    unsharp_mask,
)
from prismtune.image.pipeline import render_image
from prismtune.image.render_params import DenoiseParams, RenderParams, SharpenParams
from prismtune.models.parameters import ImageParameters
from prismtune.parameter_mapping import to_render_params

STAGES = ("bilateral_filter", "adjust_exposure", "adjust_gamma", "unsharp_mask")


def _step_edge(height: int = 8, width: int = 8) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[:, width // 2 :, :] = 1.0
    return image


def _random_image(seed: int, height: int = 7, width: int = 8) -> np.ndarray:
    return np.random.default_rng(seed).random((height, width, 3), dtype=np.float32)


def _patch_stages() -> dict[str, object]:
    """替换四个阶段为恒等副本，只记录调用，便于检查跳过与顺序。"""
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

        render_image(_random_image(1), RenderParams())

        for name, mock in mocks.items():
            with self.subTest(stage=name):
                mock.assert_not_called()

    def test_each_enabled_stage_runs_alone(self) -> None:
        cases = {
            "bilateral_filter": RenderParams(denoise=DenoiseParams(enabled=True)),
            "adjust_exposure": RenderParams(exposure=0.5),
            "adjust_gamma": RenderParams(gamma=1.5),
            "unsharp_mask": RenderParams(sharpen=SharpenParams(enabled=True)),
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
            RenderParams(
                denoise=DenoiseParams(enabled=True),
                sharpen=SharpenParams(enabled=True),
                exposure=0.5,
                gamma=1.5,
            ),
        )

        self.assertEqual(calls, list(STAGES))


class PipelineToneTests(unittest.TestCase):
    def test_neutral_mapped_parameters_return_identical_independent_copy(self) -> None:
        source = _random_image(4, 8, 9)
        before = source.copy()

        rendered = render_image(source, to_render_params(ImageParameters()))

        np.testing.assert_array_equal(rendered, source)
        self.assertFalse(np.shares_memory(rendered, source))
        np.testing.assert_array_equal(source, before)

    def test_exposure_direction(self) -> None:
        source = np.array([[[0.2, 0.5, 0.8]]], dtype=np.float32)

        brighter = render_image(source, RenderParams(exposure=1.0))
        darker = render_image(source, RenderParams(exposure=-1.0))

        np.testing.assert_allclose(
            brighter, [[[0.28538418, 0.68583614, 1.0]]], atol=1e-6
        )
        self.assertTrue(np.all(darker < source))

    def test_gamma_direction_above_and_below_one(self) -> None:
        source = np.array([[[0.25, 0.5, 0.81]]], dtype=np.float32)

        brighter = render_image(source, RenderParams(gamma=2.0))
        darker = render_image(source, RenderParams(gamma=0.5))

        np.testing.assert_allclose(brighter, [[[0.5, 0.70710677, 0.9]]], atol=1e-6)
        np.testing.assert_allclose(darker, [[[0.0625, 0.25, 0.6561]]], atol=1e-6)

    def test_exposure_overshoot_is_clipped_after_later_stages(self) -> None:
        source = np.full((4, 4, 3), 0.9, dtype=np.float32)

        rendered = render_image(source, RenderParams(exposure=2.0, gamma=0.5))

        np.testing.assert_array_equal(rendered, 1.0)

    def test_combined_render_matches_manual_stage_composition(self) -> None:
        source = _random_image(8)
        params = to_render_params(
            ImageParameters(exposure=0.25, gamma=1.5, denoising=0.5, sharpening=0.2)
        )

        rendered = render_image(source, params)

        expected = bilateral_filter(source, radius=2, sigma_space=2.0, sigma_color=0.1)
        expected = adjust_exposure(expected, exposure=0.25)
        expected = adjust_gamma(expected, gamma=1.5)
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
            ("denoising", 0.5),
            ("sharpening", 0.5),
        ):
            with self.subTest(name=name):
                rendered = render_image(
                    source, to_render_params(ImageParameters(**{name: value}))
                )
                self.assertGreater(float(np.abs(rendered - source).max()), 1e-3)



class PipelineOutputRangeTests(unittest.TestCase):
    def test_unsharp_overshoot_is_clipped_to_unit_range(self) -> None:
        source = _step_edge()
        params = RenderParams(sharpen=SharpenParams(enabled=True, sigma=1.0, amount=3.0))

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
        params = RenderParams(sharpen=SharpenParams(enabled=True, sigma=1.0, amount=3.0))

        rendered = render_image(source, params)

        self.assertTrue(np.all((rendered >= 0.0) & (rendered <= 1.0)))

    def test_nan_from_stage_is_not_masked_by_clip(self) -> None:
        source = _step_edge()
        params = RenderParams(sharpen=SharpenParams(enabled=True, sigma=1.0, amount=3.0))
        bad = np.full(source.shape, np.nan, dtype=np.float32)

        with (
            patch("prismtune.image.pipeline.unsharp_mask", return_value=bad),
            self.assertRaisesRegex(ValueError, "NaN 或 Inf"),
        ):
            render_image(source, params)

    def test_source_is_not_modified_by_clipping(self) -> None:
        source = _step_edge()
        before = source.copy()
        params = RenderParams(sharpen=SharpenParams(enabled=True, sigma=1.0, amount=3.0))

        render_image(source, params)

        np.testing.assert_array_equal(source, before)


if __name__ == "__main__":
    unittest.main()
