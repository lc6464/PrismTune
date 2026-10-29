""" 对 prismtune.image.algorithms.unsharp_mask() 函数的单元测试。"""

import unittest

import numpy as np

from prismtune.image.algorithms import unsharp_mask


class UnsharpMaskTests(unittest.TestCase):
    def test_amount_zero_returns_equivalent_independent_image(self) -> None:
        image = np.random.default_rng(8).random((4, 5, 3), dtype=np.float32)
        output = unsharp_mask(image, amount=0.0)
        np.testing.assert_array_equal(output, image)
        self.assertEqual(output.dtype, np.float32)
        self.assertFalse(np.shares_memory(output, image))

    def test_constant_image_is_not_sharpened(self) -> None:
        image = np.full((4, 5, 3), 0.42, dtype=np.float32)
        np.testing.assert_allclose(unsharp_mask(image, sigma=1.0, amount=1.5), image, atol=1e-6)

    def test_output_shape_dtype_range_and_input_immutability(self) -> None:
        image = np.random.default_rng(12).random((5, 6, 3), dtype=np.float32)
        original = image.copy()
        output = unsharp_mask(image, sigma=1.0, amount=1.2)
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.all((output >= 0.0) & (output <= 1.0)))
        np.testing.assert_array_equal(image, original)

    def test_rejects_invalid_sigma_even_when_amount_is_zero(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.float32)
        for sigma in (0, -1, float("inf"), float("nan")):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "sigma"):
                unsharp_mask(image, sigma=sigma, amount=0)

    def test_rejects_invalid_amount(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.float32)
        for amount in (-0.1, float("inf"), float("nan")):
            with self.subTest(amount=amount), self.assertRaisesRegex(ValueError, "amount"):
                unsharp_mask(image, amount=amount)

    def test_sharpens_synthetic_edge(self) -> None:
        image = np.full((7, 7, 3), 0.3, dtype=np.float32)
        image[:, 4:, :] = 0.6
        output = unsharp_mask(image, sigma=1.0, amount=1.0)
        self.assertLess(output[3, 3, 0], image[3, 3, 0])
        self.assertGreater(output[3, 4, 0], image[3, 4, 0])


if __name__ == "__main__":
    unittest.main()
