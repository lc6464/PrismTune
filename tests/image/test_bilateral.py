"""测试 RGB 双边滤波的输入约定、平滑效果与边缘保持。"""

import math
import unittest

import numpy as np

from prismtune.image.algorithms import bilateral_filter, gaussian_blur


class BilateralFilterTests(unittest.TestCase):
    def test_constant_image_is_preserved(self) -> None:
        image = np.full((4, 5, 3), 0.5, dtype=np.float32)
        np.testing.assert_allclose(bilateral_filter(image), image, atol=1e-7)

    def test_radius_zero_returns_independent_copy(self) -> None:
        image = np.random.default_rng(2).random((3, 4, 3), dtype=np.float32)
        output = bilateral_filter(image, radius=0)
        np.testing.assert_array_equal(output, image)
        self.assertFalse(np.shares_memory(output, image))
        output[0, 0, 0] = 0.0
        self.assertNotEqual(output[0, 0, 0], image[0, 0, 0])

    def test_output_shape_dtype_range_and_input_immutability(self) -> None:
        image = np.random.default_rng(3).random((5, 6, 3), dtype=np.float32)
        before = image.copy()
        output = bilateral_filter(image, radius=2, sigma_color=0.5)
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.all((output >= 0.0) & (output <= 1.0)))
        self.assertFalse(np.shares_memory(output, image))
        np.testing.assert_array_equal(image, before)

    def test_reflect_padding_handles_single_pixel_dimensions(self) -> None:
        image = np.array([[[0.2, 0.4, 0.6], [0.8, 0.6, 0.4]]], dtype=np.float32)
        output = bilateral_filter(image, radius=2, sigma_color=1.0)
        self.assertEqual(output.shape, image.shape)
        self.assertTrue(np.all((output >= 0.0) & (output <= 1.0)))
        self.assertGreater(output[0, 0, 0], image[0, 0, 0])

    def test_matches_small_manual_center_reference(self) -> None:
        image = np.full((3, 3, 3), 0.5, dtype=np.float32)
        image[1, 2, 0] = 0.6
        output = bilateral_filter(image, radius=1, sigma_space=1.0, sigma_color=0.2)
        spatial_weight = math.exp(-0.5)
        color_distance = float(image[1, 2, 0] - image[1, 1, 0])
        range_weight = math.exp(-0.5 * (color_distance / 0.2) ** 2)
        total_spatial_weight = (1.0 + 2.0 * spatial_weight) ** 2
        altered_weight = spatial_weight * range_weight
        expected_red = (
            0.5 * (total_spatial_weight - spatial_weight)
            + float(image[1, 2, 0]) * altered_weight
        ) / (total_spatial_weight - spatial_weight + altered_weight)
        self.assertAlmostEqual(float(output[1, 1, 0]), expected_red, delta=1e-7)
        self.assertAlmostEqual(float(output[1, 1, 1]), 0.5, delta=1e-7)

    def test_smooths_small_amplitude_noise(self) -> None:
        image = np.full((7, 7, 3), 0.5, dtype=np.float32)
        image[::2, ::2] = 0.55
        image[1::2, 1::2] = 0.45
        output = bilateral_filter(image, radius=2, sigma_space=1.0, sigma_color=0.2)
        self.assertLess(np.mean(np.abs(output - 0.5)), np.mean(np.abs(image - 0.5)))

    def test_preserves_edge_better_than_gaussian(self) -> None:
        image = np.zeros((7, 8, 3), dtype=np.float32)
        image[:, 4:] = 1.0
        bilateral = bilateral_filter(image, radius=2, sigma_space=1.0, sigma_color=0.1)
        gaussian = gaussian_blur(image, sigma=1.0)
        self.assertLess(float(bilateral[3, 3, 0]), float(gaussian[3, 3, 0]))
        self.assertGreater(float(bilateral[3, 4, 0]), float(gaussian[3, 4, 0]))

    def test_rejects_invalid_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "dtype"):
            bilateral_filter(np.zeros((2, 2, 3), dtype=np.float64))

    def test_rejects_invalid_radius(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "radius"):
            bilateral_filter(image, radius=-1)
        for radius in (True, 1.5, "2", None):
            with self.subTest(radius=radius), self.assertRaisesRegex(TypeError, "radius"):
                bilateral_filter(image, radius=radius)

    def test_rejects_invalid_sigmas_even_when_radius_zero(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.float32)
        for name in ("sigma_space", "sigma_color"):
            for sigma in (0, -1, float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, sigma=sigma), self.assertRaisesRegex(ValueError, name):
                    bilateral_filter(image, radius=0, **{name: sigma})
            for sigma in (True, False, "0.1", None):
                with self.subTest(name=name, sigma=sigma), self.assertRaisesRegex(TypeError, name):
                    bilateral_filter(image, radius=0, **{name: sigma})


if __name__ == "__main__":
    unittest.main()
