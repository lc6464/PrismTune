"""公共图像参数模型的默认值、边界、序列化和兼容性测试。"""

import unittest

from pydantic import ValidationError

from prismtune.models.parameters import ImageParameters
from prismtune.parameter_limits import (
    DENOISING_MAX,
    DENOISING_MIN,
    EXPOSURE_MAX,
    EXPOSURE_MIN,
    GAMMA_MAX,
    GAMMA_MIN,
    SHARPENING_MAX,
    SHARPENING_MIN,
)

BOUNDS = {
    "exposure": (EXPOSURE_MIN, EXPOSURE_MAX),
    "gamma": (GAMMA_MIN, GAMMA_MAX),
    "denoising": (DENOISING_MIN, DENOISING_MAX),
    "sharpening": (SHARPENING_MIN, SHARPENING_MAX),
}


class ImageParametersTests(unittest.TestCase):
    def test_defaults_are_neutral(self) -> None:
        parameters = ImageParameters()

        self.assertEqual(
            parameters.model_dump(),
            {"exposure": 0.0, "gamma": 1.0, "denoising": 0.0, "sharpening": 0.0},
        )

    def test_schema_bounds_come_from_shared_limits(self) -> None:
        properties = ImageParameters.model_json_schema()["properties"]

        for name, (minimum, maximum) in BOUNDS.items():
            with self.subTest(name=name):
                self.assertEqual(properties[name]["minimum"], minimum)
                self.assertEqual(properties[name]["maximum"], maximum)

    def test_boundaries_are_inclusive_and_outside_values_rejected(self) -> None:
        for name, (minimum, maximum) in BOUNDS.items():
            with self.subTest(name=name):
                for value in (minimum, maximum):
                    accepted = ImageParameters(**{name: value})
                    self.assertEqual(getattr(accepted, name), value)
                for value in (minimum - 0.01, maximum + 0.01):
                    with self.assertRaises(ValidationError):
                        ImageParameters(**{name: value})

    def test_rejects_bool_nan_inf_and_non_numeric_types(self) -> None:
        for name in BOUNDS:
            for value in (True, float("nan"), float("inf"), float("-inf"), "0.5", None):
                with self.subTest(name=name, value=value), self.assertRaises(
                    ValidationError
                ):
                    ImageParameters(**{name: value})

    def test_rejects_unknown_fields(self) -> None:
        with self.assertRaises(ValidationError):
            ImageParameters(radius=2.0)

    def test_integer_json_values_are_accepted(self) -> None:
        parameters = ImageParameters.model_validate_json(
            '{"exposure": -3, "gamma": 4, "denoising": 1, "sharpening": 0}'
        )

        self.assertEqual(
            (parameters.exposure, parameters.gamma),
            (-3.0, 4.0),
        )
        self.assertEqual((parameters.denoising, parameters.sharpening), (1.0, 0.0))

    def test_json_roundtrip(self) -> None:
        parameters = ImageParameters(
            exposure=-1.5, gamma=0.8, denoising=0.4, sharpening=0.6
        )

        restored = ImageParameters.model_validate_json(parameters.model_dump_json())

        self.assertEqual(restored, parameters)

    def test_legacy_payloads_fill_neutral_defaults(self) -> None:
        exposure_only = ImageParameters.model_validate({"exposure": 0.5})
        exposure_gamma = ImageParameters.model_validate({"exposure": 0.5, "gamma": 1.2})

        self.assertEqual(
            exposure_only,
            ImageParameters(exposure=0.5, gamma=1.0, denoising=0.0, sharpening=0.0),
        )
        self.assertEqual(
            exposure_gamma,
            ImageParameters(exposure=0.5, gamma=1.2, denoising=0.0, sharpening=0.0),
        )


if __name__ == "__main__":
    unittest.main()
