"""曝光与 Gamma 变换的数值、输入保持及范围约定测试"""

import math
import unittest

import numpy as np
from pydantic import ValidationError

from prismtune.image.algorithms import adjust_exposure, adjust_gamma
from prismtune.models.parameters import ImageParameters
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot
from prismtune.session import ProjectSession


class ToneTransformTests(unittest.TestCase):
    def test_neutral_parameters_return_independent_exact_copy(self) -> None:
        image = np.array([[[-0.25, 0.5, 1.25]]], dtype=np.float32)
        before = image.copy()

        for function in (adjust_exposure, adjust_gamma):
            with self.subTest(function=function.__name__):
                actual = function(image)
                np.testing.assert_array_equal(actual, before)
                self.assertEqual(actual.dtype, np.float32)
                self.assertFalse(np.shares_memory(actual, image))
        np.testing.assert_array_equal(image, before)

    def test_exposure_matches_scalar_srgb_reference(self) -> None:
        image = np.array(
            [[[-0.1, 0.0, 0.02], [0.04, 0.18, 0.5], [0.8, 1.0, 1.2]]],
            dtype=np.float32,
        )
        before = image.copy()
        for exposure in (-3.0, -1.0, 1.0, 3.0):
            expected = np.empty_like(image)
            for index in np.ndindex(image.shape):
                value = float(image[index])
                linear = (
                    value / 12.92
                    if value <= 0.04045
                    else ((value + 0.055) / 1.055) ** 2.4
                )
                linear *= 2.0**exposure
                expected[index] = (
                    12.92 * linear
                    if linear <= 0.0031308
                    else 1.055 * linear ** (1.0 / 2.4) - 0.055
                )

            with self.subTest(exposure=exposure):
                actual = adjust_exposure(image, exposure)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
                self.assertEqual(actual.dtype, np.float32)
                self.assertFalse(np.shares_memory(actual, image))
        np.testing.assert_array_equal(image, before)

    def test_exposure_changes_linear_light_and_preserves_highlights(self) -> None:
        image = np.full((2, 3, 3), 0.5, dtype=np.float32)

        # 0.5 编码灰度在线性域加一档，再编码后约为 0.685836
        np.testing.assert_allclose(adjust_exposure(image, 1.0), 0.68583612, atol=1e-7)
        self.assertGreater(float(adjust_exposure(np.ones_like(image), 1.0).min()), 1.0)
        np.testing.assert_array_equal(adjust_exposure(np.zeros_like(image), 1.0), 0.0)

    def test_gamma_uses_reciprocal_power_with_signed_extension(self) -> None:
        image = np.array([[[-0.25, 0.25, 1.44], [0.0, 1.0, 0.0625]]], dtype=np.float32)
        before = image.copy()

        actual = adjust_gamma(image, 2.0)

        np.testing.assert_allclose(actual, [[[-0.5, 0.5, 1.2], [0.0, 1.0, 0.25]]], atol=1e-7)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(actual.dtype, np.float32)
        self.assertFalse(np.shares_memory(actual, image))
        np.testing.assert_allclose(adjust_gamma(actual, 0.5), before, atol=2e-7)

    def test_transforms_accept_readonly_strided_input(self) -> None:
        image = np.random.default_rng(2026).random((7, 11, 3), dtype=np.float32)[::2, ::-2]
        before = image.copy()
        image.flags.writeable = False

        for function, value in ((adjust_exposure, 1.0), (adjust_gamma, 2.0)):
            with self.subTest(function=function.__name__):
                actual = function(image, value)
                expected = function(before, value)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(image, before)
                self.assertFalse(np.shares_memory(actual, image))

    def test_transforms_validate_images_and_parameters(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.float32)
        for function in (adjust_exposure, adjust_gamma):
            with self.subTest(function=function.__name__):
                for value in (True, None, "1"):
                    with self.assertRaises(TypeError):
                        function(image, value)
                for value in (math.inf, -math.inf, math.nan):
                    with self.assertRaises(ValueError):
                        function(image, value)
                for invalid in (image.astype(np.float64), image[..., 0], image + np.inf):
                    with self.assertRaises(ValueError):
                        function(invalid)
        for gamma in (0.0, -1.0, math.ulp(0.0)):
            with self.subTest(gamma=gamma), self.assertRaises(ValueError):
                adjust_gamma(image, gamma)


class ToneParametersTests(unittest.TestCase):
    def test_defaults_bounds_and_json_roundtrip(self) -> None:
        defaults = ImageParameters()
        self.assertEqual((defaults.exposure, defaults.gamma), (0.0, 1.0))
        for gamma in (0.25, 4.0):
            parameters = ImageParameters(gamma=gamma)
            self.assertEqual(ImageParameters.model_validate_json(parameters.model_dump_json()), parameters)
        for gamma in (0.0, 0.24, 4.01, math.nan, math.inf, True):
            with self.subTest(gamma=gamma), self.assertRaises(ValidationError):
                ImageParameters(gamma=gamma)

    def test_gamma_patch_undo_and_snapshot_roundtrip(self) -> None:
        session = ProjectSession()
        snapshot = session.commit(
            ParameterUpdate(expected_revision=0, parameters={"gamma": 2.0})
        )
        self.assertEqual(snapshot.current_parameters.gamma, 2.0)
        self.assertEqual(snapshot.current_parameters.exposure, 0.0)
        restored = ParameterSnapshot.model_validate_json(snapshot.model_dump_json())
        self.assertEqual(restored, snapshot)

        unchanged = session.snapshot
        with self.assertRaises(ValidationError):
            session.commit(ParameterUpdate(expected_revision=1, parameters={"gamma": 0.0}))
        self.assertIs(session.snapshot, unchanged)
        snapshot = session.undo(RevisionRequest(expected_revision=1))
        self.assertEqual(snapshot.current_parameters.gamma, 1.0)
        self.assertEqual(snapshot.revision, 2)


if __name__ == "__main__":
    unittest.main()
