"""图像算法与管线的工作缓冲区、入口校验和并行变换数值测试"""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from colour.models import eotf_inverse_sRGB, eotf_sRGB, gamma_function
from pydantic import ValidationError

from prismtune.image import pipeline
from prismtune.image.algorithms import (
    adjust_contrast,
    adjust_exposure,
    adjust_gamma,
    adjust_saturation,
    adjust_white_balance,
    bilateral_filter,
    gaussian_blur,
    unsharp_mask,
)
from prismtune.image.core import srgb_to_luma
from prismtune.models.parameters import ImageParameters


class PipelineBufferTests(unittest.TestCase):
    def test_stages_share_one_work_image_and_preserve_readonly_source(self) -> None:
        source = np.random.default_rng(17).random((8, 12, 3), dtype=np.float32)[:, ::-1]
        before = source.copy()
        source.flags.writeable = False
        buffer_pairs = []

        def stage(image, **kwargs):
            self.assertFalse(kwargs["validate"])
            buffer_pairs.append((image, kwargs["output_buffer"]))
            return image

        with (
            patch.object(pipeline, "adjust_white_balance", side_effect=stage),
            patch.object(pipeline, "bilateral_filter", side_effect=stage),
            patch.object(pipeline, "adjust_exposure", side_effect=stage),
            patch.object(pipeline, "adjust_gamma", side_effect=stage),
            patch.object(pipeline, "adjust_contrast", side_effect=stage),
            patch.object(pipeline, "adjust_saturation", side_effect=stage),
            patch.object(pipeline, "unsharp_mask", side_effect=stage),
        ):
            output = pipeline.render_image(
                source,
                ImageParameters(
                    red_gain=1.3,
                    saturation=1.5,
                    denoising=0.5,
                    exposure=0.5,
                    gamma=1.5,
                    contrast=0.4,
                    sharpening=0.5,
                ),
            )
        self.assertEqual(len(buffer_pairs), 7)
        self.assertTrue(
            all(
                image is output and output_buffer is output
                for image, output_buffer in buffer_pairs
            )
        )
        self.assertFalse(np.shares_memory(source, output))
        np.testing.assert_array_equal(source, before)

    def test_unvalidated_parameter_copy_is_rejected_before_image_scan(self) -> None:
        parameters = ImageParameters().model_copy(update={"gamma": 0.0})
        with (
            patch.object(pipeline, "validate_image") as validate,
            self.assertRaises(ValidationError),
        ):
            pipeline.render_image(np.zeros((1, 1, 3), dtype=np.float32), parameters)
        validate.assert_not_called()

    def test_real_stages_use_only_pipeline_boundary_scans(self) -> None:
        source = np.random.default_rng(18).random((6, 8, 3), dtype=np.float32)
        with (
            patch.object(
                pipeline, "validate_image", wraps=pipeline.validate_image
            ) as entry,
            patch.object(
                pipeline, "validate_rgb_array", wraps=pipeline.validate_rgb_array
            ) as final,
            patch("prismtune.image.core.buffers.validate_rgb_array", side_effect=AssertionError),
        ):
            pipeline.render_image(
                source,
                ImageParameters(
                    red_gain=1.3,
                    saturation=1.5,
                    denoising=0.5,
                    exposure=0.5,
                    gamma=1.5,
                    contrast=0.4,
                    sharpening=0.5,
                ),
            )
        self.assertEqual(entry.call_count, 1)
        self.assertEqual(final.call_count, 1)

    def test_convolutions_support_exact_aliases_and_small_axes(self) -> None:
        for shape in ((1, 7, 3), (7, 1, 3), (8, 10, 3)):
            source = (
                np.random.default_rng(19).random(shape, dtype=np.float32) * 2.0 - 0.5
            )
            with self.subTest(shape=shape):
                for operation, reference in (
                    (
                        lambda image: gaussian_blur(image, 1.0, output_buffer=image),
                        gaussian_blur(source, 1.0),
                    ),
                    (
                        lambda image: unsharp_mask(image, 1.0, 0.5, output_buffer=image),
                        unsharp_mask(source, 1.0, 0.5),
                    ),
                ):
                    image = source[:, ::-1].copy()[:, ::-1]
                    output = operation(image)
                    self.assertIs(output, image)
                    np.testing.assert_array_equal(output, reference)

    def test_parallel_tone_matches_colour_and_luma_transforms(self) -> None:
        source = np.linspace(-0.2, 1.4, 9 * 5 * 3, dtype=np.float32).reshape(9, 5, 3)
        # 覆盖 Colour 的编码域分段点及其两侧的相邻 float32 值
        threshold = np.float32(0.0031308 * 12.92)
        source[0, 0] = np.nextafter(threshold, np.array([0, threshold, 1], dtype=np.float32))
        linear = eotf_sRGB(source)
        balanced = eotf_inverse_sRGB(linear * [0.5, 1, 2]).astype(np.float32)
        linear *= 2.0
        exposure = eotf_inverse_sRGB(linear).astype(np.float32)
        gamma = gamma_function(
            source, exponent=0.5, negative_number_handling="Mirror"
        ).astype(np.float32)
        luma = srgb_to_luma(source, validate=False)[..., None]
        saturated = luma + np.float32(1.5) * (source - luma)
        for operation, reference in (
            (lambda image: adjust_exposure(image, 1.0, output_buffer=image), exposure),
            (lambda image: adjust_gamma(image, 2.0, output_buffer=image), gamma),
            (
                lambda image: adjust_white_balance(image, 0.5, 1, 2, output_buffer=image),
                balanced,
            ),
            (
                lambda image: adjust_saturation(image, 1.5, output_buffer=image),
                saturated,
            ),
        ):
            image = source.copy()
            self.assertIs(operation(image), image)
            np.testing.assert_array_equal(image, reference)

    def test_parallel_tone_reports_float32_overflow(self) -> None:
        source = np.zeros((32, 8, 3), dtype=np.float32)
        source[15, 3, 0] = np.finfo(np.float32).max
        for operation, value in ((adjust_exposure, 1.0), (adjust_gamma, 0.5)):
            with self.subTest(operation=operation.__name__), self.assertRaises(FloatingPointError):
                operation(source, value)

    def test_render_image_in_place_rejects_invalid_type_and_readonly_source(
        self,
    ) -> None:
        source = np.full((6, 8, 3), 0.4, dtype=np.float32)
        params = ImageParameters(exposure=0.25, contrast=0.2)

        for bad_in_place in (1, 0, "true", None):
            with self.subTest(in_place=bad_in_place):
                with patch("prismtune.image.pipeline.validate_image") as validate:
                    with self.assertRaises(TypeError):
                        pipeline.render_image(source, params, in_place=bad_in_place)
                validate.assert_not_called()

        readonly = source.copy()
        readonly.flags.writeable = False
        before = readonly.copy()
        with patch.object(pipeline, "validate_image", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "in_place=True"):
                pipeline.render_image(readonly, params, in_place=True)
            with self.assertRaises(TypeError):
                pipeline.render_image(None, params, in_place=True)
        np.testing.assert_array_equal(readonly, before)

        writable = source.copy()
        expected = pipeline.render_image(source, params)
        actual = pipeline.render_image(writable, params, in_place=True)
        self.assertIs(actual, writable)
        np.testing.assert_array_equal(actual, expected)


OPERATIONS = (
    (bilateral_filter, {"radius": 1}, "bilateral", "validate_bilateral_parameters"),
    (gaussian_blur, {"sigma": 1.0}, "gaussian", "validate_gaussian_parameters"),
    (unsharp_mask, {"amount": 0.5}, "unsharp", "validate_unsharp_parameters"),
    (adjust_exposure, {"exposure": 0.5}, "tone", "validate_exposure_parameters"),
    (adjust_white_balance, {"blue_gain": 1.2}, "tone", "validate_white_balance_parameters"),
    (adjust_saturation, {"saturation": 1.4}, "tone", "validate_saturation_parameters"),
    (adjust_gamma, {"gamma": 1.2}, "tone", "validate_gamma_parameters"),
    (adjust_contrast, {"contrast": 0.4}, "contrast", "validate_contrast_parameters"),
)


class AlgorithmBufferTests(unittest.TestCase):
    def test_allocated_supplied_and_inplace_outputs_match(self) -> None:
        source = np.random.default_rng(20).random((8, 10, 3), dtype=np.float32) * 1.6 - 0.2
        source.flags.writeable = False
        before = source.copy()
        for operation, parameters, _, _ in OPERATIONS:
            with self.subTest(operation=operation.__name__):
                expected = operation(source, **parameters)
                self.assertFalse(np.shares_memory(source, expected))

                # 输出旧值可未初始化或非有限，只检查其存储条件
                output_buffer = np.full_like(source, np.nan)
                actual = operation(source, **parameters, output_buffer=output_buffer)
                self.assertIs(actual, output_buffer)
                np.testing.assert_array_equal(actual, expected)

                image = source[:, ::-1].copy()[:, ::-1]
                actual = operation(image, **parameters, output_buffer=image)
                self.assertIs(actual, image)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(source, before)

                image = source.copy()
                output_view = image.view()
                self.assertIs(
                    operation(image, **parameters, output_buffer=output_view), output_view
                )
                np.testing.assert_array_equal(image, expected)

    def test_neutral_operations_honor_output_selection(self) -> None:
        image = np.random.default_rng(21).random((3, 5, 3), dtype=np.float32)
        for operation, parameters in (
            (bilateral_filter, {"radius": 0}),
            (unsharp_mask, {"amount": 0}),
            (adjust_exposure, {"exposure": 0}),
            (adjust_gamma, {"gamma": 1}),
            (adjust_white_balance, {}),
            (adjust_saturation, {"saturation": 1}),
            (adjust_contrast, {"contrast": 0}),
        ):
            with self.subTest(operation=operation.__name__):
                result = operation(image, **parameters)
                self.assertFalse(np.shares_memory(image, result))
                np.testing.assert_array_equal(result, image)
                for output_buffer in (np.empty_like(image), image):
                    self.assertIs(
                        operation(image, **parameters, output_buffer=output_buffer),
                        output_buffer,
                    )
                    np.testing.assert_array_equal(output_buffer, image)

    def test_invalid_output_storage_is_rejected_before_writing(self) -> None:
        image = np.zeros((3, 5, 3), dtype=np.float32)
        readonly = np.empty_like(image)
        readonly.flags.writeable = False
        for operation, parameters, _, _ in OPERATIONS:
            for output_buffer in (
                [],
                np.empty_like(image, dtype=np.float64),
                np.empty((3, 4, 3), dtype=np.float32),
                readonly,
            ):
                with self.subTest(
                    operation=operation.__name__, output_type=type(output_buffer)
                ):
                    with self.assertRaises((TypeError, ValueError)):
                        operation(image, **parameters, output_buffer=output_buffer)
            np.testing.assert_array_equal(image, 0.0)

    def test_partial_overlap_and_readonly_inplace_output_are_rejected(self) -> None:
        storage = np.zeros((3, 6, 3), dtype=np.float32)
        image, overlapping_output = storage[:, :-1], storage[:, 1:]
        for operation, parameters, _, _ in OPERATIONS:
            with self.subTest(operation=operation.__name__):
                with self.assertRaisesRegex(ValueError, "内存独立"):
                    operation(image, **parameters, output_buffer=overlapping_output)
                readonly = image.copy()
                readonly.flags.writeable = False
                with self.assertRaisesRegex(ValueError, "可写"):
                    operation(readonly, **parameters, output_buffer=readonly)

    def test_validate_false_skips_all_explicit_checks(self) -> None:
        image = np.random.default_rng(22).random((3, 5, 3), dtype=np.float32)
        for operation, parameters, module, validator in OPERATIONS:
            expected = operation(image, **parameters)
            output_buffer = np.empty_like(image)
            with self.subTest(operation=operation.__name__), ExitStack() as stack:
                # 高斯核生成和 USM 嵌套高斯调用也须遵守跳过校验的约定
                checks = {
                    f"algorithms.{module}.{validator}",
                    "algorithms.gaussian.validate_gaussian_parameters",
                    "core.buffers.validate_rgb_array",
                    "core.buffers.validate_image_buffer",
                    "core.buffers.validate_buffer_overlap",
                }
                for check in checks:
                    stack.enter_context(
                        patch(f"prismtune.image.{check}", side_effect=AssertionError)
                    )
                actual = operation(
                    image, **parameters, output_buffer=output_buffer, validate=False
                )
                self.assertIs(actual, output_buffer)
                np.testing.assert_array_equal(actual, expected)

    def test_unsharp_reuses_independent_scratch_for_both_output_modes(self) -> None:
        image = np.random.default_rng(23).random((8, 10, 3), dtype=np.float32)
        expected = unsharp_mask(image, amount=0.5)
        scratch_buffer = np.full_like(image, np.nan)
        for inplace in (False, True):
            source = image.copy()
            output_buffer = source if inplace else np.empty_like(source)
            with self.subTest(inplace=inplace):
                actual = unsharp_mask(
                    source, amount=0.5, output_buffer=output_buffer,
                    scratch_buffer=scratch_buffer,
                )
                self.assertIs(actual, output_buffer)
                np.testing.assert_array_equal(actual, expected)

    def test_unsharp_rejects_scratch_aliases_and_invalid_storage(self) -> None:
        image = np.zeros((3, 5, 3), dtype=np.float32)
        output_buffer = np.empty_like(image)
        readonly = np.empty_like(image)
        readonly.flags.writeable = False
        for scratch_buffer in (
            image, image.view(), output_buffer, output_buffer.view(), readonly,
            np.empty_like(image, dtype=np.float64),
            np.empty((3, 4, 3), dtype=np.float32),
        ):
            with self.subTest(shape=scratch_buffer.shape, dtype=scratch_buffer.dtype):
                with self.assertRaisesRegex(ValueError, "scratch_buffer"):
                    unsharp_mask(
                        image, output_buffer=output_buffer, scratch_buffer=scratch_buffer
                    )


if __name__ == "__main__":
    unittest.main()
