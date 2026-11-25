"""RGB 计算数组与标准图像的校验边界测试"""

import unittest

import numpy as np

from prismtune.image.core import validate_image, validate_rgb_array


class ImageValidationTests(unittest.TestCase):
    def test_standard_image_passes_both_validators(self) -> None:
        image = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
        before = image.copy()

        self.assertIsNone(validate_rgb_array(image))
        self.assertIsNone(validate_image(image))

        np.testing.assert_array_equal(image, before)

    def test_internal_values_pass_only_array_validation(self) -> None:
        image = np.array([[[-0.25, 0.5, 1.25]]], dtype=np.float32)
        before = image.copy()

        self.assertIsNone(validate_rgb_array(image))
        with self.assertRaises(ValueError):
            validate_image(image)

        np.testing.assert_array_equal(image, before)


if __name__ == "__main__":
    unittest.main()
