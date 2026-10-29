""" 测试 prismtune.image.core.validate_image() 函数。"""

import unittest

import numpy as np

from prismtune.image.core import validate_image


class ValidateImageTests(unittest.TestCase):
    def test_accepts_rgb_float32_image(self) -> None:
        self.assertIsNone(validate_image(np.zeros((2, 3, 3), dtype=np.float32)))

    def test_rejects_wrong_dtype(self) -> None:
        for dtype in (np.uint8, np.float64):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "dtype"):
                validate_image(np.zeros((2, 3, 3), dtype=dtype))

    def test_rejects_wrong_shape(self) -> None:
        for shape in ((2, 3), (2, 3, 4), (0, 3, 3), (2, 0, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                validate_image(np.zeros(shape, dtype=np.float32))

    def test_rejects_non_finite_values(self) -> None:
        for value in (np.nan, np.inf, -np.inf):
            image = np.zeros((1, 1, 3), dtype=np.float32)
            image[0, 0, 0] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "NaN 或 Inf"):
                validate_image(image)

    def test_rejects_values_outside_unit_range(self) -> None:
        for value in (-0.01, 1.01):
            image = np.zeros((1, 1, 3), dtype=np.float32)
            image[0, 0, 0] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "范围"):
                validate_image(image)

    def test_rejects_non_array_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "numpy.ndarray"):
            validate_image([[0.0, 0.0, 0.0]])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
