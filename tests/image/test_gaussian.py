"""测试 Gaussian kernel 和可分离 Gaussian blur 的数值正确性。"""

import math
import unittest

import numpy as np

from prismtune.image.algorithms import gaussian_blur, gaussian_kernel_1d


def _naive_gaussian_reference(image: np.ndarray, sigma: float) -> np.ndarray:
    """用直接二维卷积提供与正式可分离实现独立的数值参考。"""
    radius = math.ceil(3 * sigma)
    positions = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel_1d = np.exp(-(positions * positions) / (2.0 * sigma * sigma))
    kernel_1d /= kernel_1d.sum()
    kernel_2d = np.outer(kernel_1d, kernel_1d)

    height, width, _ = image.shape
    padded = np.pad(
        image,
        ((radius, radius), (radius, radius), (0, 0)),
        mode="reflect",
    )
    output = np.empty_like(image, dtype=np.float32)

    for y in range(height):
        for x in range(width):
            neighborhood = padded[
                y : y + 2 * radius + 1,
                x : x + 2 * radius + 1,
            ].astype(np.float64)
            output[y, x] = np.sum(
                neighborhood * kernel_2d[..., np.newaxis],
                axis=(0, 1),
            )

    return output


class GaussianTests(unittest.TestCase):
    def test_kernel_has_expected_length_symmetry_and_normalization(self) -> None:
        kernel = gaussian_kernel_1d(1.0, radius=3)
        self.assertEqual(kernel.shape, (7,))
        self.assertEqual(kernel.dtype, np.float32)
        np.testing.assert_allclose(kernel, kernel[::-1], atol=1e-7)
        self.assertAlmostEqual(float(kernel.sum()), 1.0, delta=1e-6)

    def test_kernel_matches_gaussian_formula_and_default_radius(self) -> None:
        sigma = 0.7
        radius = math.ceil(3 * sigma)
        positions = np.arange(-radius, radius + 1, dtype=np.float64)
        expected = np.exp(-(positions * positions) / (2.0 * sigma * sigma))
        expected = (expected / expected.sum()).astype(np.float32)

        actual = gaussian_kernel_1d(sigma)

        self.assertEqual(actual.shape, (2 * radius + 1,))
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)

    def test_zero_radius_kernel_is_identity(self) -> None:
        np.testing.assert_array_equal(
            gaussian_kernel_1d(2.0, radius=0),
            np.array([1.0], dtype=np.float32),
        )

    def test_kernel_rejects_invalid_sigma(self) -> None:
        for sigma in (0, -1, float("inf"), -float("inf"), float("nan")):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "sigma"):
                gaussian_kernel_1d(sigma)

        for sigma in (True, False, "1.0", None):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(TypeError, "sigma"):
                gaussian_kernel_1d(sigma)  # type: ignore[arg-type]

    def test_tiny_sigma_produces_identity_kernel(self) -> None:
        for sigma in (1e-160, 1e-200, math.ulp(0.0)):
            for radius in (None, 0, 3):
                with self.subTest(sigma=sigma, radius=radius):
                    with np.errstate(all="raise"):
                        kernel = gaussian_kernel_1d(sigma, radius)

                    expected = np.zeros_like(kernel)
                    expected[len(kernel) // 2] = 1.0
                    self.assertEqual(kernel.dtype, np.float32)
                    np.testing.assert_array_equal(kernel, expected)

    def test_tiny_sigma_preserves_image_in_independent_result(self) -> None:
        image = np.array(
            [[[-0.25, 0.5, 1.25], [0.1, 0.3, 0.9]]], dtype=np.float32
        )
        before = image.copy()

        with np.errstate(all="raise"):
            actual = gaussian_blur(image, sigma=math.ulp(0.0))

        np.testing.assert_array_equal(actual, before)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(actual.dtype, np.float32)
        self.assertFalse(np.shares_memory(actual, image))

    def test_kernel_rejects_invalid_radius(self) -> None:
        with self.assertRaisesRegex(ValueError, "radius"):
            gaussian_kernel_1d(1.0, radius=-1)

        for radius in (True, False, 1.5, "2"):
            with (
                self.subTest(radius=radius),
                self.assertRaisesRegex(TypeError, "radius"),
            ):
                gaussian_kernel_1d(1.0, radius=radius)  # type: ignore[arg-type]

    def test_blur_matches_independent_two_dimensional_reference(self) -> None:
        image = np.array(
            [
                [[0.0, 0.2, 0.9], [0.2, 0.5, 0.7], [0.8, 0.1, 0.3]],
                [[0.1, 0.8, 0.4], [1.0, 0.3, 0.2], [0.4, 0.9, 0.6]],
            ],
            dtype=np.float32,
        )
        sigma = 0.7

        expected = _naive_gaussian_reference(image, sigma)
        actual = gaussian_blur(image, sigma)

        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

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
        image = np.zeros((9, 9, 3), dtype=np.float32)
        image[4, 4, :] = 1.0
        blurred = gaussian_blur(image, sigma=1.0)
        self.assertTrue(0.0 < blurred[4, 4, 0] < 1.0)
        self.assertGreater(blurred[4, 3, 0], 0.0)
        np.testing.assert_array_equal(blurred[..., 0], blurred[..., 1])

    def test_blur_handles_single_pixel_dimensions(self) -> None:
        image = np.full((1, 2, 3), 0.5, dtype=np.float32)
        np.testing.assert_allclose(gaussian_blur(image, sigma=1.0), image, atol=1e-6)

    def test_blur_preserves_intermediate_values(self) -> None:
        image = np.array(
            [[[-0.4, 0.2, 1.3], [-0.2, 0.6, 1.5], [-0.1, 0.4, 1.7]]],
            dtype=np.float32,
        )
        expected = _naive_gaussian_reference(image, sigma=0.7)

        actual = gaussian_blur(image, sigma=0.7)

        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        self.assertLess(float(actual.min()), 0.0)
        self.assertGreater(float(actual.max()), 1.0)

    def test_blur_handles_readonly_strided_input(self) -> None:
        image = np.random.default_rng(2026).random((7, 11, 3), dtype=np.float32)[
            ::2, 1::2
        ]
        before = image.copy()
        image.flags.writeable = False
        expected = _naive_gaussian_reference(image, sigma=0.7)

        actual = gaussian_blur(image, sigma=0.7)

        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(actual.dtype, np.float32)
        self.assertFalse(np.shares_memory(actual, image))

    def test_blur_reuses_array_validation(self) -> None:
        invalid_images = (
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 2, 3), dtype=np.float64),
            np.full((2, 2, 3), np.nan, dtype=np.float32),
            np.full((2, 2, 3), np.inf, dtype=np.float32),
        )

        for image in invalid_images:
            with self.subTest(shape=image.shape, dtype=image.dtype):
                with self.assertRaises(ValueError):
                    gaussian_blur(image, sigma=1.0)

    def test_matches_scipy_mirror_reference_including_tiny_axes(self) -> None:
        from scipy import ndimage

        rng = np.random.default_rng(0)
        for shape in ((1, 7, 3), (5, 1, 3), (2, 3, 3), (9, 11, 3)):
            image = rng.random(shape, dtype=np.float32)
            with self.subTest(shape=shape):
                kernel = gaussian_kernel_1d(1.5)
                reference = ndimage.convolve1d(image, kernel, axis=1, mode="mirror")
                reference = ndimage.convolve1d(
                    reference, kernel, axis=0, mode="mirror"
                )
                np.testing.assert_allclose(
                    gaussian_blur(image, sigma=1.5),
                    reference,
                    rtol=1e-5,
                    atol=1e-6,
                )


if __name__ == "__main__":
    unittest.main()
