"""曝光与 Gamma 建议的确定性、裁剪约束和受控退化测试"""

import unittest

import numpy as np
from pydantic import ValidationError

from prismtune.image.algorithms import adjust_exposure, adjust_gamma
from prismtune.image.core import srgb_to_luma
from prismtune.image.metrics import compute_brightness_metrics
from prismtune.image.suggestions import (
    ToneSuggestion,
    ToneSuggestionConfig,
    suggest_exposure_gamma,
)
from prismtune.image.suggestions._quantize import parameter_tick
from prismtune.image.suggestions.tone import _score_candidate
from prismtune.models.parameters import ImageParameters


class ToneSuggestionTests(unittest.TestCase):
    def setUp(self) -> None:
        levels = np.linspace(0.1, 0.8, 256, dtype=np.float32)
        self.image = np.repeat(np.tile(levels, (16, 1))[:, :, None], 3, axis=2)

    def test_balanced_gradient_keeps_neutral_parameters(self) -> None:
        suggestion = suggest_exposure_gamma(self.image)

        self.assertEqual((suggestion.exposure, suggestion.gamma), (0.0, 1.0))
        self.assertEqual(suggestion.score, suggestion.neutral_score)

    def test_controlled_exposure_errors_reduce_median_error(self) -> None:
        for exposure in (-2.0, 1.0):
            image = np.clip(adjust_exposure(self.image, exposure), 0.0, 1.0)
            before = compute_brightness_metrics(srgb_to_luma(image))

            with self.subTest(exposure=exposure):
                suggestion = suggest_exposure_gamma(image)
                output = adjust_gamma(
                    adjust_exposure(image, suggestion.exposure), suggestion.gamma
                )
                after = compute_brightness_metrics(
                    srgb_to_luma(np.clip(output, 0.0, 1.0))
                )
                self.assertLess(
                    abs(after.luma_median - 0.45), abs(before.luma_median - 0.45)
                )
                self.assertLess(suggestion.score, suggestion.neutral_score)
                parameters = ImageParameters(
                    exposure=suggestion.exposure, gamma=suggestion.gamma
                )
                self.assertEqual(parameters.exposure, suggestion.exposure)

    def test_highlight_penalty_protects_individual_rgb_channels(self) -> None:
        levels = np.linspace(0.1, 0.3, 256, dtype=np.float32)
        image = np.repeat(np.tile(levels, (16, 1))[:, :, None], 3, axis=2)
        image[:2, :, 0] = 1.0
        config = ToneSuggestionConfig(target_luma_median=0.6, gamma_bounds=(1.0, 1.0))
        unprotected_config = config.model_copy(update={"clipping_weight": 0.0})

        protected = suggest_exposure_gamma(image, config)
        unprotected = suggest_exposure_gamma(image, unprotected_config)
        protected_image = adjust_exposure(image, protected.exposure)
        unprotected_image = adjust_exposure(image, unprotected.exposure)

        self.assertFalse(np.any(protected_image > 1.0))
        self.assertTrue(np.any(unprotected_image > 1.0))

    def test_insufficient_luma_span_keeps_neutral_parameters(self) -> None:
        for pixel in (
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.2, 0.2, 0.2),
        ):
            image = np.empty((3, 5, 3), dtype=np.float32)
            image[:] = pixel

            with self.subTest(pixel=pixel):
                suggestion = suggest_exposure_gamma(image)
                self.assertEqual((suggestion.exposure, suggestion.gamma), (0.0, 1.0))
                self.assertEqual(suggestion.score, suggestion.neutral_score)

    def test_search_is_deterministic_and_parameters_are_quantized(self) -> None:
        image = adjust_exposure(self.image, -2.0)
        first = suggest_exposure_gamma(image)
        self.assertEqual(first, suggest_exposure_gamma(image))
        self.assertAlmostEqual(first.exposure / 0.05, round(first.exposure / 0.05))
        self.assertAlmostEqual(first.gamma / 0.01, round(first.gamma / 0.01))
        self.assertEqual(first.exposure, round(first.exposure, 2))
        self.assertEqual(first.gamma, round(first.gamma, 2))

    def test_readonly_intermediate_input_is_preserved(self) -> None:
        image = (self.image * 1.8 - 0.2)[::2, ::-2]
        before = image.copy()
        image.flags.writeable = False

        suggestion = suggest_exposure_gamma(image)

        np.testing.assert_array_equal(image, before)
        self.assertEqual(suggestion, suggest_exposure_gamma(before))
        self.assertLessEqual(suggestion.score, suggestion.neutral_score)
        self.assertEqual(
            ToneSuggestion.model_validate_json(suggestion.model_dump_json()), suggestion
        )
        with self.assertRaises(ValidationError):
            suggestion.exposure = 0.0

    def test_neutral_only_bounds_and_single_pixel_are_supported(self) -> None:
        config = ToneSuggestionConfig(
            exposure_bounds=(0.0, 0.0), gamma_bounds=(1.0, 1.0)
        )

        suggestion = suggest_exposure_gamma(self.image, config)
        self.assertEqual((suggestion.exposure, suggestion.gamma), (0.0, 1.0))
        single_pixel = suggest_exposure_gamma(self.image[:1, :1])
        self.assertEqual((single_pixel.exposure, single_pixel.gamma), (0.0, 1.0))

    def test_search_config_validates_weights_targets_and_project_bounds(self) -> None:
        for values in (
            {"target_luma_median": 0.0},
            {"target_luma_median": 1.0},
            {"clipping_weight": -1.0},
            {"contrast_weight": float("nan")},
            {"exposure_bounds": ()},
            {"exposure_bounds": (-3.0, 4.0)},
            {"exposure_bounds": (True, 3.0)},
            {"exposure_bounds": (1.0, 2.0)},
            {"exposure_bounds": (2.0, -2.0)},
            {"gamma_bounds": (0.0, 4.0)},
            {"gamma_bounds": (0.25, 5.0)},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                ToneSuggestionConfig(**values)

    def test_unaligned_bounds_keep_quantized_candidates_inside_range(self) -> None:
        config = ToneSuggestionConfig(
            exposure_bounds=(-0.023, 0.023), gamma_bounds=(0.995, 1.005)
        )
        suggestion = suggest_exposure_gamma(self.image, config)
        self.assertEqual((suggestion.exposure, suggestion.gamma), (0.0, 1.0))

    def test_quantization_keeps_exact_boundary_ticks(self) -> None:
        self.assertEqual(parameter_tick(0.35, 0.05, (-0.35, 0.35)), 7)
        self.assertEqual(parameter_tick(-0.35, 0.05, (-0.35, 0.35)), -7)
        self.assertEqual(parameter_tick(0.29, 0.01, (0.29, 1.0)), 29)

    def test_candidate_score_is_independent_of_search_bounds(self) -> None:
        metrics = compute_brightness_metrics(srgb_to_luma(self.image))
        span = metrics.luma_p95 - metrics.luma_p5
        candidate = adjust_gamma(adjust_exposure(self.image, 0.5), 1.5)
        scores = [
            _score_candidate(self.image, candidate.copy(), 0.5, 1.5, span, config)
            for config in (
                ToneSuggestionConfig(),
                ToneSuggestionConfig(exposure_bounds=(-1.0, 1.0)),
                ToneSuggestionConfig(gamma_bounds=(0.5, 2.0)),
            )
        ]
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(scores[0], scores[2])

    def test_suggestion_uses_project_parameter_constraints(self) -> None:
        for exposure, gamma in ((4.0, 1.0), (0.0, 5.0)):
            with (
                self.subTest(exposure=exposure, gamma=gamma),
                self.assertRaises(ValidationError),
            ):
                ToneSuggestion(
                    exposure=exposure, gamma=gamma, score=0.0, neutral_score=0.0
                )

    def test_invalid_analysis_arrays_are_rejected(self) -> None:
        for image in (
            self.image.astype(np.float64),
            self.image[..., 0],
            self.image[:0],
            self.image + np.inf,
        ):
            with self.subTest(shape=image.shape), self.assertRaises(ValueError):
                suggest_exposure_gamma(image)


if __name__ == "__main__":
    unittest.main()
