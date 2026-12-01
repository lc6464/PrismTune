"""测试 sRGB 图像到加权灰度和线性相对亮度的转换及数组约定"""

import unittest
from unittest.mock import patch

import numpy as np

from prismtune.image.core import srgb_to_luma, srgb_to_luminance


class SrgbToLumaTests(unittest.TestCase):
    def test_primary_colors_and_grayscale_endpoints_match_formula(self) -> None:
        image = np.array(
            [[
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]],
            dtype=np.float32,
        )
        expected = np.array(
            [[0.0, 1.0, 0.2126, 0.7152, 0.0722]],
            dtype=np.float32,
        )

        np.testing.assert_allclose(
            srgb_to_luma(image),
            expected,
            rtol=0.0,
            atol=1e-7,
        )

    def test_mixed_rgb_values_match_hand_calculated_oracle(self) -> None:
        image = np.array(
            [
                [[0.25, 0.50, 0.75], [0.90, 0.20, 0.40]],
                [[0.10, 0.80, 0.30], [0.60, 0.40, 0.20]],
            ],
            dtype=np.float32,
        )
        expected = np.array(
            [
                [
                    0.2126 * 0.25 + 0.7152 * 0.50 + 0.0722 * 0.75,
                    0.2126 * 0.90 + 0.7152 * 0.20 + 0.0722 * 0.40,
                ],
                [
                    0.2126 * 0.10 + 0.7152 * 0.80 + 0.0722 * 0.30,
                    0.2126 * 0.60 + 0.7152 * 0.40 + 0.0722 * 0.20,
                ],
            ],
            dtype=np.float32,
        )

        np.testing.assert_allclose(
            srgb_to_luma(image),
            expected,
            rtol=1e-6,
            atol=1e-7,
        )

    def test_output_contract_and_input_immutability(self) -> None:
        image = np.random.default_rng(21).random((4, 6, 3), dtype=np.float32)
        before = image.copy()

        luma = srgb_to_luma(image)

        self.assertEqual(luma.shape, (4, 6))
        self.assertEqual(luma.dtype, np.float32)
        self.assertTrue(np.all((luma >= 0.0) & (luma <= 1.0)))
        self.assertFalse(np.shares_memory(luma, image))
        np.testing.assert_array_equal(image, before)

    def test_reuses_image_core_validation(self) -> None:
        invalid_images = (
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 2, 3), dtype=np.float64),
            np.full((2, 2, 3), 1.01, dtype=np.float32),
        )

        for image in invalid_images:
            with self.subTest(shape=image.shape, dtype=image.dtype):
                with self.assertRaises(ValueError):
                    srgb_to_luma(image)

        with self.assertRaises(TypeError):
            srgb_to_luma([[[0.0, 0.0, 0.0]]])  # type: ignore[arg-type]


class SrgbToLuminanceTests(unittest.TestCase):
    def test_middle_gray_uses_linear_relative_luminance(self) -> None:
        image = np.full((2, 3, 3), 0.5, dtype=np.float32)
        before = image.copy()

        luminance = srgb_to_luminance(image)

        np.testing.assert_allclose(luminance, 0.21404114, rtol=0.0, atol=1e-7)
        self.assertEqual(luminance.shape, (2, 3))
        self.assertEqual(luminance.dtype, np.float32)
        self.assertFalse(np.shares_memory(luminance, image))
        np.testing.assert_array_equal(image, before)
        np.testing.assert_allclose(srgb_to_luma(image), 0.5, rtol=0.0, atol=1e-7)

    def test_primary_colors_and_endpoints_preserve_channel_weights(self) -> None:
        image = np.array(
            [[[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(
            srgb_to_luminance(image),
            [[0.0, 1.0, 0.2126, 0.7152, 0.0722]],
            rtol=0.0,
            atol=1e-7,
        )


class ConversionValidationTests(unittest.TestCase):
    def test_prevalidated_conversion_keeps_results_and_skips_scan(self) -> None:
        image = np.random.default_rng(1201).random((4, 7, 3), dtype=np.float32)
        for convert in (srgb_to_luma, srgb_to_luminance):
            expected = convert(image)
            with (
                self.subTest(convert=convert.__name__),
                patch("prismtune.image.core.luminance.validate_image", side_effect=AssertionError),
            ):
                np.testing.assert_array_equal(convert(image, validate=False), expected)


if __name__ == "__main__":
    unittest.main()
