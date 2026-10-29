""" 对 prismtune.image.algorithms.gaussian_blur() 和 prismtune.image.algorithms.gaussian_kernel_1d() 函数的单元测试。"""

import unittest

import numpy as np

from prismtune.image.algorithms import gaussian_blur, gaussian_kernel_1d


class GaussianTests(unittest.TestCase):
    def test_kernel_has_expected_length_symmetry_and_normalization(self) -> None:
        kernel = gaussian_kernel_1d(1.0, radius=3)
        self.assertEqual(kernel.shape, (7,))
        self.assertEqual(kernel.dtype, np.float32)
        np.testing.assert_allclose(kernel, kernel[::-1], atol=1e-7)
        self.assertAlmostEqual(float(kernel.sum()), 1.0, delta=1e-6)

    def test_kernel_rejects_invalid_sigma(self) -> None:
        for sigma in (0, -1, float("inf"), float("nan")):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "sigma"):
                gaussian_kernel_1d(sigma)
        with self.assertRaises(TypeError):
            gaussian_kernel_1d(True)

    def test_kernel_rejects_invalid_radius(self) -> None:
        for radius in (-1, True, 1.5):
            with self.subTest(radius=radius), self.assertRaises((TypeError, ValueError)):
                gaussian_kernel_1d(1.0, radius=radius)

    def test_blur_preserves_constant_rgb_image(self) -> None:
        image = np.full((4, 5, 3), 0.37, dtype=np.float32)
        np.testing.assert_allclose(gaussian_blur(image, sigma=1.0), image, atol=1e-6)

    def test_blur_preserves_shape_dtype_and_input(self) -> None:
        image = np.random.default_rng(4).random((3, 5, 3), dtype=np.float32)
        original = image.copy()
        blurred = gaussian_blur(image, sigma=0.8)
        self.assertEqual(blurred.shape, image.shape)
        self.assertEqual(blurred.dtype, np.float32)
        np.testing.assert_array_equal(image, original)
        self.assertFalse(np.shares_memory(blurred, image))

    def test_blur_smooths_impulse_image(self) -> None:
        image = np.zeros((5, 5, 3), dtype=np.float32)
        image[2, 2, :] = 1.0
        blurred = gaussian_blur(image, sigma=1.0)
        self.assertTrue(0.0 < blurred[2, 2, 0] < 1.0)
        self.assertGreater(blurred[2, 1, 0], 0.0)
        np.testing.assert_array_equal(blurred[..., 0], blurred[..., 1])

    def test_blur_handles_single_pixel_dimensions(self) -> None:
        image = np.full((1, 2, 3), 0.5, dtype=np.float32)
        np.testing.assert_allclose(gaussian_blur(image, sigma=1.0), image, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
