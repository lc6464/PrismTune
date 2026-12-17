"""测试全局线性对比度调节算法与管线集成"""

import unittest
from unittest.mock import patch

import numpy as np

from prismtune.image.algorithms import adjust_contrast, validate_contrast_parameters
from prismtune.image.pipeline import render_image
from prismtune.models.parameters import ImageParameters


class ContrastAlgorithmTests(unittest.TestCase):
    def test_neutral_contrast_returns_independent_copy(self) -> None:
        source = np.linspace(0.2, 0.8, 12 * 16 * 3, dtype=np.float32).reshape(12, 16, 3)

        result = adjust_contrast(source, 0.0)

        np.testing.assert_array_equal(result, source)
        self.assertFalse(np.shares_memory(result, source))

    def test_positive_and_negative_contrast_scale_around_midpoint(self) -> None:
        source = np.full((4, 4, 3), 0.7, dtype=np.float32)

        boosted = adjust_contrast(source, 0.5)
        reduced = adjust_contrast(source, -0.5)

        # factor = 1.25 -> 0.5 + 1.25 * 0.2 = 0.75；factor = 0.75 -> 0.5 + 0.75 * 0.2 = 0.65
        np.testing.assert_allclose(boosted, 0.75, atol=1e-6)
        np.testing.assert_allclose(reduced, 0.65, atol=1e-6)

    def test_inplace_and_external_output_buffer_supported(self) -> None:
        source = np.linspace(0.1, 0.9, 6 * 8 * 3, dtype=np.float32).reshape(6, 8, 3)
        expected = adjust_contrast(source, 0.4)

        external = np.empty_like(source)
        returned = adjust_contrast(source, 0.4, output_buffer=external)
        self.assertIs(returned, external)
        np.testing.assert_array_equal(external, expected)

        inplace = source.copy()
        returned_inplace = adjust_contrast(inplace, 0.4, output_buffer=inplace)
        self.assertIs(returned_inplace, inplace)
        np.testing.assert_array_equal(inplace, expected)

    def test_validates_scalar_before_image_scan(self) -> None:
        source = np.full((4, 4, 3), 0.5, dtype=np.float32)
        with patch("prismtune.image.algorithms.contrast.validate_rgb_array") as check:
            for bad, err in (
                (True, TypeError),
                ("0.5", TypeError),
                (float("nan"), ValueError),
                (-1.1, ValueError),
                (1.1, ValueError),
            ):
                with self.subTest(bad=bad), self.assertRaises(err):
                    validate_contrast_parameters(bad)  # type: ignore[arg-type]
                with self.subTest(call_bad=bad), self.assertRaises(err):
                    adjust_contrast(source, bad)  # type: ignore[arg-type]
        check.assert_not_called()

    def test_pipeline_applies_contrast_between_gamma_and_sharpening(self) -> None:
        source = np.linspace(0.2, 0.8, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
        neutral = render_image(source, ImageParameters())
        boosted = render_image(source, ImageParameters(contrast=0.6))

        self.assertGreater(float(np.std(boosted)), float(np.std(neutral)))
        self.assertTrue(np.all((boosted >= 0.0) & (boosted <= 1.0)))


if __name__ == "__main__":
    unittest.main()
