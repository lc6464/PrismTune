"""渲染执行参数的类型、范围和正式渲染安全上限测试。"""

import unittest

from prismtune.image.render_params import DenoiseParams, RenderParams, SharpenParams
from prismtune.parameter_limits import (
    EXPOSURE_MAX,
    EXPOSURE_MIN,
    GAMMA_MAX,
    GAMMA_MIN,
    RENDER_GAUSSIAN_SIGMA_MAX,
    RENDER_RADIUS_MAX,
    RENDER_SIGMA_COLOR_MAX,
    RENDER_SIGMA_SPACE_MAX,
    RENDER_UNSHARP_AMOUNT_MAX,
)


class RenderParamsToneTests(unittest.TestCase):
    def test_defaults_are_neutral(self) -> None:
        params = RenderParams()

        self.assertEqual((params.exposure, params.gamma), (0.0, 1.0))
        self.assertFalse(params.denoise.enabled)
        self.assertFalse(params.sharpen.enabled)

    def test_tone_boundaries_are_inclusive(self) -> None:
        for exposure, gamma in ((EXPOSURE_MIN, GAMMA_MIN), (EXPOSURE_MAX, GAMMA_MAX)):
            with self.subTest(exposure=exposure, gamma=gamma):
                params = RenderParams(exposure=exposure, gamma=gamma)
                self.assertEqual((params.exposure, params.gamma), (exposure, gamma))

    def test_rejects_out_of_range_and_non_finite_tone_values(self) -> None:
        cases = {
            "exposure": (EXPOSURE_MIN - 0.01, EXPOSURE_MAX + 0.01),
            "gamma": (GAMMA_MIN - 0.01, GAMMA_MAX + 0.01, 0.0),
        }
        for name, out_of_range in cases.items():
            for value in (*out_of_range, float("nan"), float("inf"), float("-inf")):
                with self.subTest(name=name, value=value), self.assertRaises(
                    ValueError
                ):
                    RenderParams(**{name: value})

    def test_rejects_bool_and_non_numeric_tone_values(self) -> None:
        for name in ("exposure", "gamma"):
            for value in (True, False, "1.0", None):
                with self.subTest(name=name, value=value), self.assertRaises(
                    TypeError
                ):
                    RenderParams(**{name: value})

    def test_positional_construction_remains_compatible(self) -> None:
        denoise = DenoiseParams(enabled=True)
        sharpen = SharpenParams(enabled=True)

        params = RenderParams(denoise, sharpen)

        self.assertEqual((params.denoise, params.sharpen), (denoise, sharpen))
        self.assertEqual((params.exposure, params.gamma), (0.0, 1.0))


class RenderSafetyLimitTests(unittest.TestCase):
    def test_limits_are_inclusive(self) -> None:
        DenoiseParams(
            radius=RENDER_RADIUS_MAX,
            sigma_space=RENDER_SIGMA_SPACE_MAX,
            sigma_color=RENDER_SIGMA_COLOR_MAX,
        )
        SharpenParams(sigma=RENDER_GAUSSIAN_SIGMA_MAX, amount=RENDER_UNSHARP_AMOUNT_MAX)

    def test_values_above_limits_are_rejected(self) -> None:
        cases = (
            (DenoiseParams, {"radius": RENDER_RADIUS_MAX + 1}),
            (DenoiseParams, {"sigma_space": RENDER_SIGMA_SPACE_MAX + 0.1}),
            (DenoiseParams, {"sigma_color": RENDER_SIGMA_COLOR_MAX + 0.1}),
            (SharpenParams, {"sigma": RENDER_GAUSSIAN_SIGMA_MAX + 0.1}),
            (SharpenParams, {"amount": RENDER_UNSHARP_AMOUNT_MAX + 0.1}),
        )
        for cls, kwargs in cases:
            with self.subTest(cls=cls.__name__, kwargs=kwargs), self.assertRaises(
                ValueError
            ):
                cls(**kwargs)

    def test_lower_bounds_keep_existing_semantics(self) -> None:
        DenoiseParams(radius=0, sigma_space=1e-6, sigma_color=1e-6)
        SharpenParams(sigma=1e-6, amount=0.0)
        for cls, kwargs in (
            (DenoiseParams, {"sigma_space": 0.0}),
            (DenoiseParams, {"sigma_color": 0.0}),
            (SharpenParams, {"sigma": 0.0}),
            (SharpenParams, {"amount": -0.1}),
            (DenoiseParams, {"radius": -1}),
        ):
            with self.subTest(cls=cls.__name__, kwargs=kwargs), self.assertRaises(
                ValueError
            ):
                cls(**kwargs)

    def test_amount_rejects_bool_and_non_finite_values(self) -> None:
        with self.assertRaises(TypeError):
            SharpenParams(amount=True)
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SharpenParams(amount=value)


if __name__ == "__main__":
    unittest.main()
