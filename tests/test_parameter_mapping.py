"""用户参数到渲染执行参数的映射测试。"""

import unittest

from prismtune.image.render_params import DenoiseParams, RenderParams, SharpenParams
from prismtune.models.parameters import ImageParameters
from prismtune.parameter_limits import (
    DENOISING_MAX,
    MAPPED_DENOISE_SIGMA_COLOR_FLOOR,
    RENDER_RADIUS_MAX,
    RENDER_SIGMA_COLOR_MAX,
    RENDER_SIGMA_SPACE_MAX,
    RENDER_UNSHARP_AMOUNT_MAX,
    SHARPENING_MAX,
)
from prismtune.parameter_mapping import to_render_params


class ParameterMappingTests(unittest.TestCase):
    def test_neutral_parameters_map_to_canonical_render_params(self) -> None:
        mapped = to_render_params(ImageParameters())

        self.assertEqual(mapped, RenderParams())
        self.assertEqual(mapped.denoise, DenoiseParams())
        self.assertEqual(mapped.sharpen, SharpenParams())

    def test_zero_strength_disables_only_that_stage(self) -> None:
        mapped = to_render_params(ImageParameters(exposure=1.0, sharpening=0.5))

        self.assertEqual(mapped.denoise, DenoiseParams())
        self.assertTrue(mapped.sharpen.enabled)

    def test_mapping_is_deterministic(self) -> None:
        parameters = ImageParameters(
            exposure=0.5, gamma=1.5, denoising=0.3, sharpening=0.7
        )

        self.assertEqual(to_render_params(parameters), to_render_params(parameters))

    def test_exposure_and_gamma_pass_through_unchanged(self) -> None:
        for exposure, gamma in ((-3.0, 0.25), (1.25, 2.5), (3.0, 4.0)):
            with self.subTest(exposure=exposure, gamma=gamma):
                mapped = to_render_params(
                    ImageParameters(exposure=exposure, gamma=gamma)
                )
                self.assertEqual((mapped.exposure, mapped.gamma), (exposure, gamma))

    def test_denoising_mapping_values(self) -> None:
        for denoising, sigma_color in (
            (0.1, 0.02),
            (0.25, 0.05),
            (0.5, 0.1),
            (0.75, 0.15),
            (1.0, 0.2),
        ):
            with self.subTest(denoising=denoising):
                denoise = to_render_params(ImageParameters(denoising=denoising)).denoise
                self.assertTrue(denoise.enabled)
                self.assertEqual((denoise.radius, denoise.sigma_space), (2, 2.0))
                self.assertAlmostEqual(denoise.sigma_color, sigma_color)

    def test_sharpening_mapping_values(self) -> None:
        for sharpening, amount in ((0.25, 0.5), (0.5, 1.0), (0.75, 1.5), (1.0, 2.0)):
            with self.subTest(sharpening=sharpening):
                sharpen = to_render_params(
                    ImageParameters(sharpening=sharpening)
                ).sharpen
                self.assertTrue(sharpen.enabled)
                self.assertEqual(sharpen.sigma, 1.0)
                self.assertAlmostEqual(sharpen.amount, amount)

    def test_tiny_positive_denoising_uses_sigma_color_floor(self) -> None:
        denoise = to_render_params(ImageParameters(denoising=1e-6)).denoise

        self.assertTrue(denoise.enabled)
        self.assertEqual(denoise.sigma_color, MAPPED_DENOISE_SIGMA_COLOR_FLOOR)

    def test_maximum_strengths_stay_within_render_safety_limits(self) -> None:
        mapped = to_render_params(
            ImageParameters(denoising=DENOISING_MAX, sharpening=SHARPENING_MAX)
        )

        self.assertLessEqual(mapped.denoise.radius, RENDER_RADIUS_MAX)
        self.assertLessEqual(mapped.denoise.sigma_space, RENDER_SIGMA_SPACE_MAX)
        self.assertLessEqual(mapped.denoise.sigma_color, RENDER_SIGMA_COLOR_MAX)
        self.assertLessEqual(mapped.sharpen.amount, RENDER_UNSHARP_AMOUNT_MAX)

    def test_rejects_non_image_parameters(self) -> None:
        with self.assertRaises(TypeError):
            to_render_params({"exposure": 0.0})


if __name__ == "__main__":
    unittest.main()
