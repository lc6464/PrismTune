"""USM 中间值与锐化过冲的边界测试"""

import unittest

import numpy as np

from prismtune.image.algorithms import unsharp_mask


class UnsharpMaskTests(unittest.TestCase):
    def test_zero_amount_preserves_intermediate_values_in_independent_result(
        self,
    ) -> None:
        image = np.array([[[-0.25, 0.5, 1.25]]], dtype=np.float32)
        before = image.copy()

        actual = unsharp_mask(image, amount=0.0)

        np.testing.assert_array_equal(actual, before)
        np.testing.assert_array_equal(image, before)
        self.assertFalse(np.shares_memory(actual, image))

    def test_step_edge_preserves_negative_values_and_highlight_overshoot(self) -> None:
        image = np.zeros((3, 8, 3), dtype=np.float32)
        image[:, 4:, :] = 1.0
        before = image.copy()

        actual = unsharp_mask(image, sigma=1.0, amount=1.0)

        self.assertLess(float(actual.min()), 0.0)
        self.assertGreater(float(actual.max()), 1.0)
        self.assertEqual(actual.shape, image.shape)
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        self.assertFalse(np.shares_memory(actual, image))
        np.testing.assert_array_equal(image, before)

    def test_non_finite_input_is_rejected(self) -> None:
        image = np.full((2, 2, 3), np.inf, dtype=np.float32)

        with self.assertRaises(ValueError):
            unsharp_mask(image)


if __name__ == "__main__":
    unittest.main()
