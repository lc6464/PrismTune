"""RGB 计算数组与标准图像的校验边界测试"""

import unittest

import numpy as np

from prismtune.image.core import (
    is_same_buffer,
    validate_buffer_overlap,
    validate_image,
    validate_rgb_array,
)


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


class BufferOverlapTests(unittest.TestCase):
    def test_independent_buffers_and_exact_overlap_policy(self) -> None:
        image = np.zeros((4, 5, 3), dtype=np.float32)[:, ::-1]
        validate_buffer_overlap("image", image, "output_buffer", np.empty_like(image))
        for output_buffer in (image, image.view()):
            with self.subTest(same_object=output_buffer is image):
                self.assertTrue(is_same_buffer(image, output_buffer))
                validate_buffer_overlap("image", image, "output_buffer", output_buffer, True)
                with self.assertRaisesRegex(ValueError, "input_A.*scratch_B"):
                    validate_buffer_overlap(
                        "input_A", image, "scratch_B", output_buffer,
                        allow_exact_overlap=False,
                    )

    def test_partial_overlap_and_different_layouts_are_rejected(self) -> None:
        storage = np.zeros((4, 4, 3), dtype=np.float32)
        for buffer_a, buffer_b in (
            (storage[:, :-1], storage[:, 1:]),
            (storage, storage[:, ::-1]),
            (storage, storage.transpose(1, 0, 2)),
            (storage, storage.view(np.uint8)),
        ):
            with self.subTest(shape=buffer_b.shape, strides=buffer_b.strides):
                self.assertFalse(is_same_buffer(buffer_a, buffer_b))
                with self.assertRaises(ValueError):
                    validate_buffer_overlap(
                        "buffer_a", buffer_a, "buffer_b", buffer_b, True
                    )


if __name__ == "__main__":
    unittest.main()
