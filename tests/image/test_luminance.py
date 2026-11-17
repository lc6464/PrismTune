"""测试公共 RGB 到亮度图转换的公式和输入输出契约。"""

import unittest

import numpy as np

from prismtune.image.core import rgb_to_luminance


class RgbToLuminanceTests(unittest.TestCase):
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
            rgb_to_luminance(image),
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
            rgb_to_luminance(image),
            expected,
            rtol=1e-6,
            atol=1e-7,
        )

    def test_output_contract_and_input_immutability(self) -> None:
        image = np.random.default_rng(21).random((4, 6, 3), dtype=np.float32)
        before = image.copy()

        luminance = rgb_to_luminance(image)

        self.assertEqual(luminance.shape, (4, 6))
        self.assertEqual(luminance.dtype, np.float32)
        self.assertTrue(np.all((luminance >= 0.0) & (luminance <= 1.0)))
        self.assertFalse(np.shares_memory(luminance, image))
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
                    rgb_to_luminance(image)

        with self.assertRaises(TypeError):
            rgb_to_luminance([[[0.0, 0.0, 0.0]]])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
