"""预览源图的尺寸缩放、数据独立性与渲染复用测试"""

import unittest
from io import BytesIO
from unittest.mock import patch

import imagecodecs
import numpy as np
from PIL import Image, features

from prismtune.image.core import validate_image
from prismtune.image.io import decode_image, encode_image
from prismtune.image.pipeline import render_image
from prismtune.image.preview import (
    _preview_size,
    prepare_preview_from_bytes,
    prepare_preview_source,
)
from prismtune.models.parameters import ImageParameters

WEBP_AVAILABLE = features.check("webp")


def _image(height: int, width: int) -> np.ndarray:
    values = np.arange(height * width * 3, dtype=np.float32).reshape(
        height,
        width,
        3,
    )
    return np.mod(values * np.float32(0.037), np.float32(1.0))


class PreviewSizeTests(unittest.TestCase):
    def test_expected_landscape_portrait_square_and_small_sizes(self) -> None:
        cases = (
            ((4000, 3000), (1200, 1200), (1200, 900)),
            ((1920, 1080), (1280, 1280), (1280, 720)),
            ((3000, 4000), (1200, 1200), (900, 1200)),
            ((2000, 2000), (800, 800), (800, 800)),
            ((800, 600), (1280, 1280), (800, 600)),
            ((16_384, 2_929), (1280, 1280), (1280, 229)),
            ((16_384, 1), (1280, 1280), (1280, 1)),
            ((1, 16_384), (1280, 1280), (1, 1280)),
            ((1280, 1280), (1280, 1280), (1280, 1280)),
        )
        for source_size, limits, expected_size in cases:
            with self.subTest(source_size=source_size, limits=limits):
                self.assertEqual(
                    _preview_size(*source_size, *limits),
                    expected_size,
                )

    def test_integer_rounding_preserves_limits_and_aspect_ratio(self) -> None:
        result = prepare_preview_source(_image(5, 7), max_width=4, max_height=4)

        self.assertEqual(result.shape, (3, 4, 3))
        self.assertLessEqual(result.shape[1], 4)
        self.assertLessEqual(result.shape[0], 4)
        self.assertLessEqual(abs(result.shape[1] / result.shape[0] - 7 / 5), 0.1)

    def test_one_pixel_limit_and_extreme_aspect_ratios(self) -> None:
        horizontal = prepare_preview_source(_image(1, 101), max_width=1, max_height=1)
        vertical = prepare_preview_source(_image(101, 1), max_width=1, max_height=1)

        self.assertEqual(horizontal.shape, (1, 1, 3))
        self.assertEqual(vertical.shape, (1, 1, 3))

    def test_limits_must_be_positive_non_bool_integers(self) -> None:
        source = _image(2, 2)
        for name, value, error in (
            ("max_width", 0, ValueError),
            ("max_height", -1, ValueError),
            ("max_width", True, TypeError),
            ("max_height", 1.5, TypeError),
        ):
            with self.subTest(name=name, value=value):
                options = {name: value}
                with self.assertRaises(error):
                    prepare_preview_source(source, **options)

    def test_invalid_limit_is_rejected_before_image_validation(self) -> None:
        source = _image(2, 2)
        with patch("prismtune.image.preview.validate_image") as validate:
            for options in ({"max_width": 0}, {"max_height": True}):
                with self.subTest(options=options):
                    with self.assertRaises((TypeError, ValueError)):
                        prepare_preview_source(source, **options)
        validate.assert_not_called()


class PreviewDataContractTests(unittest.TestCase):
    def test_small_image_is_copied_exactly_without_quantization(self) -> None:
        source = np.array(
            [[[0.001, 0.123456, 0.999], [0.2, 0.4, 0.6]]],
            dtype=np.float32,
        )

        result = prepare_preview_source(source)

        np.testing.assert_array_equal(result, source)
        self.assertFalse(np.shares_memory(result, source))
        result[0, 0] = 0.0
        self.assertNotEqual(float(source[0, 0, 1]), 0.0)

    def test_resized_output_keeps_image_core_contract_and_input(self) -> None:
        source = _image(19, 31)
        before = source.copy()

        with patch(
            "prismtune.image.preview.validate_image", wraps=validate_image
        ) as validate:
            result = prepare_preview_source(source, max_width=11, max_height=7)

        validate.assert_called_once_with(source)

        self.assertEqual(result.shape, (7, 11, 3))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(np.all((result >= 0.0) & (result <= 1.0)))
        self.assertFalse(np.shares_memory(result, source))
        np.testing.assert_array_equal(source, before)

    def test_repeated_calls_return_independent_buffers(self) -> None:
        source = _image(19, 31)

        first = prepare_preview_source(source, max_width=11, max_height=7)
        second = prepare_preview_source(source, max_width=11, max_height=7)
        expected = second.copy()
        first[:] = 0.0

        np.testing.assert_array_equal(second, expected)
        self.assertFalse(np.shares_memory(first, second))

    def test_non_contiguous_input_is_supported(self) -> None:
        base = _image(12, 30)
        source = base[:, ::2, :]
        self.assertFalse(source.flags.c_contiguous)

        result = prepare_preview_source(source, max_width=7, max_height=7)

        self.assertEqual(result.shape, (6, 7, 3))
        self.assertTrue(result.flags.c_contiguous)

    def test_invalid_source_reuses_image_core_validation(self) -> None:
        valid = _image(3, 4)
        invalid = (
            valid.astype(np.float64),
            valid[..., 0],
            np.full_like(valid, np.nan),
            np.full_like(valid, np.inf),
            np.full_like(valid, -0.1),
            np.full_like(valid, 1.1),
        )
        for source in invalid:
            with self.subTest(shape=source.shape, dtype=source.dtype):
                with self.assertRaises((TypeError, ValueError)):
                    prepare_preview_source(source)


class PreviewReuseTests(unittest.TestCase):
    def test_repeated_renders_are_independent_and_deterministic(self) -> None:
        preview_source = prepare_preview_source(
            _image(16, 20),
            max_width=10,
            max_height=10,
        )
        before = preview_source.copy()
        params_a = ImageParameters(sharpening=0.35)
        params_b = ImageParameters(denoising=0.5)

        result_a = render_image(preview_source, params_a)
        result_b = render_image(preview_source, params_b)
        repeated_b = render_image(preview_source, params_b)
        result_a[:] = 0.0

        np.testing.assert_array_equal(preview_source, before)
        np.testing.assert_array_equal(result_b, repeated_b)
        self.assertFalse(np.shares_memory(result_a, result_b))
        self.assertFalse(np.shares_memory(preview_source, result_b))

    def test_neutral_render_stays_disabled_and_independent(self) -> None:
        preview_source = prepare_preview_source(_image(4, 5))

        result = render_image(preview_source, ImageParameters())

        np.testing.assert_array_equal(result, preview_source)
        self.assertFalse(np.shares_memory(result, preview_source))

    def test_public_strength_reaches_pipeline_without_modification(self) -> None:
        preview_source = prepare_preview_source(_image(5, 6))
        params = ImageParameters(denoising=1.0)

        with patch(
            "prismtune.image.pipeline.bilateral_filter",
            side_effect=lambda image, **_: image.copy(),
        ) as bilateral:
            render_image(preview_source, params)

        bilateral.assert_called_once()
        self.assertEqual(bilateral.call_args.kwargs["sigma_color"], 0.2)
        self.assertEqual(bilateral.call_args.kwargs["radius"], 2)
        self.assertEqual(bilateral.call_args.kwargs["sigma_space"], 2.0)
        self.assertEqual(params.denoising, 1.0)


class PreviewIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(WEBP_AVAILABLE, "Pillow build has no WebP support")
    def test_decode_prepare_render_encode_webp(self) -> None:
        rgb8 = np.rint(_image(12, 18) * np.float32(255.0)).astype(np.uint8)
        with BytesIO() as buffer:
            Image.fromarray(rgb8).save(buffer, format="PNG")
            encoded_input = buffer.getvalue()

        original, _ = decode_image(encoded_input)
        before = original.copy()
        preview_source = prepare_preview_source(
            original,
            max_width=9,
            max_height=9,
        )
        rendered = render_image(preview_source, ImageParameters())
        webp = encode_image(rendered, format="WEBP", quality=80)

        with Image.open(BytesIO(webp)) as decoded:
            self.assertEqual(decoded.format, "WEBP")
            self.assertEqual(decoded.mode, "RGB")
            self.assertEqual(decoded.size, (9, 6))
            self.assertEqual(getattr(decoded, "n_frames", 1), 1)
        np.testing.assert_array_equal(original, before)


def _textured_rgb8(height: int = 40, width: int = 60) -> np.ndarray:
    """构造带梯度、阶跃边缘和噪声的确定性测试图像"""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.stack(
        [x / (width - 1), y / (height - 1), np.full_like(x, 0.35)], axis=-1
    )
    image[:, width // 2 :, 2] = 0.75
    noise = np.random.default_rng(11).normal(0.0, 0.04, image.shape)
    image = np.clip(image * 0.8 + 0.1 + noise, 0.0, 1.0)
    return np.rint(image * 255.0).astype(np.uint8)


class PreviewEndToEndTests(unittest.TestCase):
    """从原始图像字节到 WebP 预览的端到端集成测试"""

    def setUp(self) -> None:
        with BytesIO() as buffer:
            Image.fromarray(_textured_rgb8()).save(buffer, format="PNG")
            self.encoded_input = buffer.getvalue()
        self.original, _ = decode_image(self.encoded_input)
        self.original_before = self.original.copy()
        self.preview_source = prepare_preview_source(
            self.original, max_width=30, max_height=30
        )
        self.preview_before = self.preview_source.copy()

    def _render(self, **parameters: float) -> np.ndarray:
        return render_image(self.preview_source, ImageParameters(**parameters))

    def test_decoded_original_and_preview_follow_image_contract(self) -> None:
        cases = ((self.original, (40, 60, 3)), (self.preview_source, (20, 30, 3)))
        for image, shape in cases:
            with self.subTest(shape=shape):
                self.assertEqual(image.shape, shape)
                self.assertEqual(image.dtype, np.float32)
                self.assertTrue(np.isfinite(image).all())
                self.assertTrue(np.all((image >= 0.0) & (image <= 1.0)))
        self.assertFalse(np.shares_memory(self.original, self.preview_source))

    def test_each_public_parameter_changes_preview(self) -> None:
        neutral = self._render()
        np.testing.assert_array_equal(neutral, self.preview_source)

        for name, value in (
            ("exposure", 0.7),
            ("gamma", 1.6),
            ("denoising", 0.6),
            ("sharpening", 0.6),
        ):
            with self.subTest(name=name):
                rendered = self._render(**{name: value})
                self.assertGreater(float(np.abs(rendered - neutral).max()), 1e-3)
                self.assertTrue(np.all((rendered >= 0.0) & (rendered <= 1.0)))

    def test_exposure_and_gamma_direction_survive_full_chain(self) -> None:
        neutral_mean = float(self._render().mean())

        self.assertGreater(float(self._render(exposure=1.0).mean()), neutral_mean)
        self.assertLess(float(self._render(exposure=-1.0).mean()), neutral_mean)
        self.assertGreater(float(self._render(gamma=2.0).mean()), neutral_mean)
        self.assertLess(float(self._render(gamma=0.5).mean()), neutral_mean)

    def test_repeated_renders_start_from_unchanged_preview_source(self) -> None:
        combined = {"exposure": 0.5, "gamma": 1.3, "denoising": 0.5, "sharpening": 0.4}

        first = self._render(**combined)
        self._render(exposure=-2.0, sharpening=1.0)
        self._render(denoising=1.0)
        again = self._render(**combined)

        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(self.preview_source, self.preview_before)
        np.testing.assert_array_equal(self.original, self.original_before)

    def test_rendered_preview_encodes_and_decodes_independently(self) -> None:
        rendered = self._render(exposure=0.5, gamma=1.2, denoising=0.5, sharpening=0.3)
        expected_rgb8 = np.rint(rendered * np.float32(255.0)).astype(np.uint8)
        formats = [("PNG", {}), ("JPEG", {"quality": 92})]
        if WEBP_AVAILABLE:
            formats += [("WEBP", {"lossless": True}), ("WEBP", {"quality": 80})]

        for format, options in formats:
            with self.subTest(format=format, options=options):
                encoded = encode_image(rendered, format=format, **options)
                redecoded, _ = decode_image(encoded)
                actual = np.rint(redecoded * np.float32(255.0)).astype(np.uint8)
                self.assertEqual(redecoded.shape, rendered.shape)
                if format == "PNG" or options.get("lossless"):
                    np.testing.assert_array_equal(actual, expected_rgb8)
                else:
                    error = np.abs(actual.astype(np.int16) - expected_rgb8)
                    self.assertLess(float(error.mean()), 12.0)

    def test_full_resolution_and_preview_share_pipeline_semantics(self) -> None:
        params = ImageParameters(exposure=0.5, gamma=1.4)

        full = render_image(self.original, params)
        preview = render_image(self.preview_source, params)
        full_downsampled = prepare_preview_source(full, max_width=30, max_height=30)

        # 逐像素色调变换与缩放近似可交换，但缩放和裁剪不严格可交换，只比较统计量
        self.assertEqual(preview.shape, full_downsampled.shape)
        self.assertLess(float(np.abs(preview - full_downsampled).mean()), 0.01)

    def test_prepare_preview_from_bytes_matches_decode_then_prepare_exactly(
        self,
    ) -> None:
        # 校验 8 位查表路径、免缩放路径、灰度、RGBA、EXIF 旋转与 16 位高位深均与旧路径逐位一致
        rgba = np.zeros((32, 48, 4), dtype=np.uint8)
        rgba[..., :3] = _textured_rgb8(32, 48)
        rgba[:, :24, 3] = 128
        rgba[:, 24:, 3] = 255
        with BytesIO() as rgba_buf:
            Image.fromarray(rgba, mode="RGBA").save(rgba_buf, format="PNG")
            rgba_bytes = rgba_buf.getvalue()

        with BytesIO() as gray_buf:
            Image.fromarray(_textured_rgb8(32, 48)[..., 0], mode="L").save(
                gray_buf, format="PNG"
            )
            gray_bytes = gray_buf.getvalue()

        exif = Image.Exif()
        exif[274] = 6  # 顺时针旋转 90 度
        with BytesIO() as rot_buf:
            Image.fromarray(_textured_rgb8(30, 50)).save(
                rot_buf, format="JPEG", quality=95, exif=exif
            )
            rot_bytes = rot_buf.getvalue()

        rgb16 = (
            np.linspace(0, 65535, 32 * 48 * 3, dtype=np.float64)
            .round()
            .astype(np.uint16)
            .reshape(32, 48, 3)
        )
        png16_bytes = imagecodecs.png_encode(rgb16)

        cases = (
            ("png8_resize", self.encoded_input, 30, 30, (60, 40), 8),
            ("png8_no_resize", self.encoded_input, 1280, 1280, (60, 40), 8),
            ("gray8_resize", gray_bytes, 24, 24, (48, 32), 8),
            ("rgba8_resize", rgba_bytes, 24, 24, (48, 32), 8),
            ("exif_rotated_jpeg", rot_bytes, 20, 20, (30, 50), 8),
            ("png16_resize", png16_bytes, 24, 24, (48, 32), 16),
        )
        for label, raw, max_w, max_h, expected_size, expected_depth in cases:
            with self.subTest(case=label):
                decoded, depth = decode_image(raw)
                expected = prepare_preview_source(
                    decoded,
                    max_width=max_w,
                    max_height=max_h,
                    validate_input=False,
                )
                actual, orig_size, actual_depth = prepare_preview_from_bytes(
                    raw, max_width=max_w, max_height=max_h
                )
                self.assertEqual(orig_size, expected_size)
                self.assertEqual(actual_depth, depth)
                self.assertEqual(actual_depth, expected_depth)
                np.testing.assert_array_equal(actual, expected)

    def test_prepare_preview_from_bytes_validates_limits_before_decoding(self) -> None:
        with patch("prismtune.image.preview._prepare_srgb_integer_pixels") as decode_int:
            for options in ({"max_width": 0}, {"max_height": True}):
                with self.subTest(options=options):
                    with self.assertRaises((TypeError, ValueError)):
                        prepare_preview_from_bytes(b"not-a-valid-image", **options)
        decode_int.assert_not_called()


if __name__ == "__main__":
    unittest.main()
