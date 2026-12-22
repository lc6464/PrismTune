"""公共图像参数模型的默认值、边界和序列化测试"""

import unittest

from pydantic import ValidationError

from prismtune.models.parameters import ImageParameters

BOUNDS = {
    "exposure": (-3.0, 3.0),
    "gamma": (0.25, 4.0),
    "contrast": (-1.0, 1.0),
    "red_gain": (0.5, 2.0),
    "green_gain": (0.5, 2.0),
    "blue_gain": (0.5, 2.0),
    "saturation": (0.0, 2.0),
    "denoising": (0.0, 1.0),
    "sharpening": (0.0, 1.0),
}


class ImageParametersTests(unittest.TestCase):
    def test_defaults_are_neutral(self) -> None:
        parameters = ImageParameters()

        self.assertEqual(
            parameters.model_dump(),
            {
                "exposure": 0.0,
                "gamma": 1.0,
                "contrast": 0.0,
                "red_gain": 1.0,
                "green_gain": 1.0,
                "blue_gain": 1.0,
                "saturation": 1.0,
                "denoising": 0.0,
                "sharpening": 0.0,
            },
        )

    def test_schema_describes_parameter_bounds(self) -> None:
        properties = ImageParameters.model_json_schema()["properties"]

        for name, (minimum, maximum) in BOUNDS.items():
            with self.subTest(name=name):
                self.assertEqual(properties[name]["minimum"], minimum)
                self.assertEqual(properties[name]["maximum"], maximum)

    def test_manual_parameter_definitions(self) -> None:
        definitions = ImageParameters.definitions()
        self.assertEqual(definitions.keys(), BOUNDS.keys())
        for name, default in ImageParameters().model_dump().items():
            with self.subTest(name=name):
                field = definitions[name]
                self.assertEqual((field["min"], field["max"]), BOUNDS[name])
                self.assertEqual(field["default"], default)
                self.assertEqual(field["step"], 0.05 if name == "exposure" else 0.01)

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
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaises(ValidationError),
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

    def test_partial_parameters_fill_neutral_defaults(self) -> None:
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
