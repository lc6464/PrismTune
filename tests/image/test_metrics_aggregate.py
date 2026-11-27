"""四类指标聚合模型的组成、校验与序列化测试。"""

import unittest

import numpy as np
from pydantic import ValidationError

from prismtune.image.metrics import (
    ImageMetrics,
    compute_brightness_metrics,
    compute_contrast_metrics,
    compute_image_metrics,
    compute_noise_metrics,
    compute_sharpness_metrics,
)


def _image() -> np.ndarray:
    rng = np.random.default_rng(5)
    image = np.linspace(0.1, 0.9, 32 * 48 * 3, dtype=np.float32).reshape(32, 48, 3)
    return np.clip(image + rng.normal(0.0, 0.02, image.shape), 0.0, 1.0).astype(
        np.float32
    )


class ImageMetricsTests(unittest.TestCase):
    def test_aggregate_equals_individual_metric_functions(self) -> None:
        image = _image()

        metrics = compute_image_metrics(image)

        self.assertEqual(metrics.brightness, compute_brightness_metrics(image))
        self.assertEqual(metrics.contrast, compute_contrast_metrics(image))
        self.assertEqual(metrics.noise, compute_noise_metrics(image))
        self.assertEqual(metrics.sharpness, compute_sharpness_metrics(image))

    def test_input_is_not_modified_and_readonly_input_is_accepted(self) -> None:
        image = _image()
        before = image.copy()
        image.flags.writeable = False

        compute_image_metrics(image)

        np.testing.assert_array_equal(image, before)

    def test_rejects_invalid_images(self) -> None:
        image = _image()
        for invalid in (image.astype(np.float64), image[..., 0], image + 1.0):
            with (
                self.subTest(shape=invalid.shape, dtype=invalid.dtype),
                self.assertRaises((TypeError, ValueError)),
            ):
                compute_image_metrics(invalid)

    def test_model_is_frozen_strict_and_json_roundtrips(self) -> None:
        metrics = compute_image_metrics(_image())

        restored = ImageMetrics.model_validate_json(metrics.model_dump_json())

        self.assertEqual(restored, metrics)
        with self.assertRaises(ValidationError):
            metrics.brightness = metrics.brightness  # type: ignore[misc]
        with self.assertRaises(ValidationError):
            ImageMetrics.model_validate(metrics.model_dump() | {"extra": 1})


if __name__ == "__main__":
    unittest.main()
