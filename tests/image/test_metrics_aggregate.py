"""图像指标聚合模型的组成、校验与序列化测试"""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from prismtune.image.core import srgb_to_luma
from prismtune.image.metrics import (
    ImageMetrics,
    aggregate,
    compute_brightness_metrics,
    compute_color_metrics,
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
    def test_aggregate_converts_once_and_skips_nested_validation(self) -> None:
        image = _image()
        with (
            patch.object(
                aggregate, "validate_image", wraps=aggregate.validate_image
            ) as validate,
            patch.object(aggregate, "srgb_to_luma", wraps=srgb_to_luma) as convert,
            ExitStack() as stack,
        ):
            for module in ("brightness", "contrast", "noise", "sharpness"):
                stack.enter_context(
                    patch(
                        f"prismtune.image.metrics.{module}.validate_luma_image",
                        side_effect=AssertionError,
                    )
                )
            stack.enter_context(
                patch(
                    "prismtune.image.core.luminance.validate_image",
                    side_effect=AssertionError,
                )
            )
            stack.enter_context(
                patch(
                    "prismtune.image.metrics.color.validate_image",
                    side_effect=AssertionError,
                )
            )
            compute_image_metrics(image)
        validate.assert_called_once_with(image)
        convert.assert_called_once_with(image, validate=False)

    def test_individual_metrics_preserve_readonly_strided_luma(self) -> None:
        luma = srgb_to_luma(_image())[::2, ::-1]
        before = luma.copy()
        luma.flags.writeable = False
        for operation in (
            compute_brightness_metrics,
            compute_contrast_metrics,
            compute_noise_metrics,
            compute_sharpness_metrics,
        ):
            with self.subTest(operation=operation.__name__):
                self.assertEqual(operation(luma), operation(before))
                np.testing.assert_array_equal(luma, before)

    def test_individual_metrics_reject_invalid_luma(self) -> None:
        for operation in (
            compute_brightness_metrics,
            compute_contrast_metrics,
            compute_noise_metrics,
            compute_sharpness_metrics,
        ):
            for luma in (
                [],
                np.zeros((2, 3, 3), dtype=np.float32),
                np.zeros((2, 3), dtype=np.float64),
                np.empty((0, 3), dtype=np.float32),
                np.full((2, 3), np.nan, dtype=np.float32),
                np.full((2, 3), np.inf, dtype=np.float32),
                np.full((2, 3), -0.1, dtype=np.float32),
                np.full((2, 3), 1.1, dtype=np.float32),
            ):
                with self.subTest(operation=operation.__name__, input_type=type(luma)):
                    with self.assertRaises((TypeError, ValueError)):
                        operation(luma)

    def test_aggregate_equals_individual_metric_functions(self) -> None:
        image = _image()

        metrics = compute_image_metrics(image)

        self.assertEqual(
            metrics.brightness, compute_brightness_metrics(srgb_to_luma(image))
        )
        self.assertEqual(metrics.color, compute_color_metrics(image))
        self.assertEqual(
            metrics.contrast, compute_contrast_metrics(srgb_to_luma(image))
        )
        self.assertEqual(metrics.noise, compute_noise_metrics(srgb_to_luma(image)))
        self.assertEqual(
            metrics.sharpness, compute_sharpness_metrics(srgb_to_luma(image))
        )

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
