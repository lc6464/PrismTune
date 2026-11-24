"""精确测试 RGB Bilateral Filter 的数学正确性和边缘保持能力。"""

import math
import unittest

import numpy as np

from prismtune.image.algorithms import (
    bilateral_filter,
    bilateral_filter_numba,
    gaussian_blur,
)


def _naive_bilateral_reference(
    image: np.ndarray,
    radius: int,
    sigma_space: float,
    sigma_color: float,
) -> np.ndarray:
    """用于测试的朴素 Bilateral Filter 参考实现。

    该函数故意采用逐像素、逐邻域循环，
    与正式实现的 NumPy 向量化路径不同。

    它只用于小图测试，目标不是性能，而是作为独立的数值 oracle。
    """
    height, width, _ = image.shape

    padded = np.pad(
        image,
        (
            (radius, radius),
            (radius, radius),
            (0, 0),
        ),
        mode="reflect",
    )

    output = np.empty_like(image, dtype=np.float32)

    for y in range(height):
        for x in range(width):
            center = image[y, x].astype(np.float64)

            weighted_sum = np.zeros(3, dtype=np.float64)
            weight_sum = 0.0

            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    neighbor = padded[
                        y + radius + dy,
                        x + radius + dx,
                    ].astype(np.float64)

                    # 空间 Gaussian：
                    # 像素位置越远，空间权重越小。
                    spatial_distance_squared = dx * dx + dy * dy
                    spatial_weight = math.exp(
                        -spatial_distance_squared / (2.0 * sigma_space * sigma_space)
                    )

                    # Range Gaussian：
                    # RGB 颜色距离越大，颜色权重越小。
                    color_difference = neighbor - center
                    color_distance_squared = float(
                        np.dot(color_difference, color_difference)
                    )

                    range_weight = math.exp(
                        -color_distance_squared / (2.0 * sigma_color * sigma_color)
                    )

                    weight = spatial_weight * range_weight

                    weighted_sum += neighbor * weight
                    weight_sum += weight

            output[y, x] = weighted_sum / weight_sum

    return output


class BilateralFilterTests(unittest.TestCase):
    """验证 Bilateral Filter 的公式、接口和核心滤波性质。"""

    def test_matches_independent_naive_reference(self) -> None:
        """正式向量化实现应与独立朴素实现逐像素一致。"""
        image = np.array(
            [
                [
                    [0.10, 0.20, 0.30],
                    [0.12, 0.18, 0.32],
                    [0.80, 0.70, 0.60],
                    [0.82, 0.68, 0.58],
                ],
                [
                    [0.15, 0.25, 0.35],
                    [0.20, 0.22, 0.30],
                    [0.75, 0.72, 0.65],
                    [0.90, 0.80, 0.70],
                ],
                [
                    [0.08, 0.15, 0.25],
                    [0.18, 0.28, 0.38],
                    [0.70, 0.65, 0.55],
                    [0.85, 0.75, 0.65],
                ],
            ],
            dtype=np.float32,
        )

        radius = 1
        sigma_space = 1.1
        sigma_color = 0.25

        expected = _naive_bilateral_reference(
            image,
            radius=radius,
            sigma_space=sigma_space,
            sigma_color=sigma_color,
        )

        actual = bilateral_filter(
            image,
            radius=radius,
            sigma_space=sigma_space,
            sigma_color=sigma_color,
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_constant_image_is_preserved(self) -> None:
        """常量区域所有邻域颜色一致，加权平均后应保持原值。"""
        image = np.full(
            (7, 8, 3),
            0.5,
            dtype=np.float32,
        )

        output = bilateral_filter(
            image,
            radius=3,
            sigma_space=1.7,
            sigma_color=0.2,
        )

        np.testing.assert_allclose(
            output,
            image,
            rtol=0.0,
            atol=1e-7,
        )

    def test_radius_zero_is_exact_identity_with_independent_output(self) -> None:
        """radius=0 时邻域只有中心像素，因此应严格等于原图。"""
        image = np.random.default_rng(2).random(
            (4, 5, 3),
            dtype=np.float32,
        )

        output = bilateral_filter(
            image,
            radius=0,
            sigma_space=1.0,
            sigma_color=0.1,
        )

        np.testing.assert_array_equal(output, image)
        self.assertEqual(output.dtype, np.float32)
        self.assertFalse(np.shares_memory(output, image))

    def test_smooths_small_noise_inside_uniform_region(self) -> None:
        """同一区域内的小幅颜色扰动应该被平滑。"""
        image = np.full(
            (9, 9, 3),
            0.5,
            dtype=np.float32,
        )

        # 构造确定性的棋盘式小幅噪声，而不是随机噪声，
        # 使测试结果完全可复现。
        image[::2, ::2, :] = 0.55
        image[1::2, 1::2, :] = 0.45

        before_error = float(np.mean(np.abs(image - 0.5)))

        output = bilateral_filter(
            image,
            radius=2,
            sigma_space=1.2,
            sigma_color=0.15,
        )

        after_error = float(np.mean(np.abs(output - 0.5)))

        self.assertLess(after_error, before_error)

    def test_preserves_step_edge_better_than_gaussian(self) -> None:
        """明显阶跃边缘应比普通 Gaussian Blur 保留得更好。"""
        image = np.full(
            (11, 12, 3),
            0.20,
            dtype=np.float32,
        )
        image[:, 6:, :] = 0.80

        bilateral = bilateral_filter(
            image,
            radius=3,
            sigma_space=1.5,
            sigma_color=0.08,
        )

        gaussian = gaussian_blur(
            image,
            sigma=1.5,
        )

        row = image.shape[0] // 2

        bilateral_edge_contrast = float(bilateral[row, 6, 0] - bilateral[row, 5, 0])

        gaussian_edge_contrast = float(gaussian[row, 6, 0] - gaussian[row, 5, 0])

        original_edge_contrast = 0.60

        # Bilateral 应保留比 Gaussian 更强的边缘对比度。
        self.assertGreater(
            bilateral_edge_contrast,
            gaussian_edge_contrast,
        )

        # 在 sigma_color 很小时，Bilateral 应基本保持这条强边缘。
        self.assertGreater(
            bilateral_edge_contrast,
            original_edge_contrast * 0.95,
        )

    def test_small_sigma_color_blocks_cross_edge_mixing(self) -> None:
        """sigma_color 很小时，颜色差异巨大的邻域几乎不应互相影响。"""
        image = np.zeros(
            (7, 8, 3),
            dtype=np.float32,
        )
        image[:, 4:, :] = 1.0

        output = bilateral_filter(
            image,
            radius=2,
            sigma_space=2.0,
            sigma_color=0.01,
        )

        # 对于 0 与 1 的 RGB 差异，
        # sigma_color=0.01 时 range weight 几乎为 0，
        # 因此边缘附近也应基本保持原值。
        self.assertAlmostEqual(
            float(output[3, 3, 0]),
            0.0,
            delta=1e-6,
        )
        self.assertAlmostEqual(
            float(output[3, 4, 0]),
            1.0,
            delta=1e-6,
        )

    def test_preserves_output_contract_and_input_immutability(self) -> None:
        """标准范围输入的滤波结果保持数值范围，并与输入隔离"""
        image = np.random.default_rng(3).random(
            (6, 7, 3),
            dtype=np.float32,
        )
        before = image.copy()

        output = bilateral_filter(
            image,
            radius=2,
            sigma_space=1.4,
            sigma_color=0.3,
        )

        self.assertEqual(output.shape, image.shape)
        self.assertEqual(output.dtype, np.float32)
        self.assertFalse(np.shares_memory(output, image))

        self.assertTrue(np.all((output >= 0.0) & (output <= 1.0)))

        np.testing.assert_array_equal(image, before)

    def test_handles_image_boundaries_consistently_with_reference(self) -> None:
        """边缘和角落像素也必须符合 reflect-padding 的参考计算。"""
        image = np.array(
            [
                [
                    [0.1, 0.2, 0.3],
                    [0.3, 0.4, 0.5],
                    [0.8, 0.7, 0.6],
                ],
                [
                    [0.2, 0.3, 0.4],
                    [0.4, 0.5, 0.6],
                    [0.9, 0.8, 0.7],
                ],
            ],
            dtype=np.float32,
        )

        expected = _naive_bilateral_reference(
            image,
            radius=1,
            sigma_space=1.0,
            sigma_color=0.25,
        )

        actual = bilateral_filter(
            image,
            radius=1,
            sigma_space=1.0,
            sigma_color=0.25,
        )

        # 明确验证四个边角，而不仅仅验证中心区域。
        corner_indices = (
            (0, 0),
            (0, image.shape[1] - 1),
            (image.shape[0] - 1, 0),
            (
                image.shape[0] - 1,
                image.shape[1] - 1,
            ),
        )

        for y, x in corner_indices:
            with self.subTest(y=y, x=x):
                np.testing.assert_allclose(
                    actual[y, x],
                    expected[y, x],
                    rtol=1e-6,
                    atol=1e-6,
                )

    def test_handles_radius_larger_than_image_dimensions(self) -> None:
        """大窗口也应正确处理单像素维度和重复反射边界。"""
        image = np.array(
            [
                [
                    [0.1, 0.2, 0.3],
                    [0.4, 0.5, 0.6],
                    [0.8, 0.7, 0.6],
                ],
            ],
            dtype=np.float32,
        )

        expected = _naive_bilateral_reference(
            image,
            radius=4,
            sigma_space=1.3,
            sigma_color=0.4,
        )
        actual = bilateral_filter(
            image,
            radius=4,
            sigma_space=1.3,
            sigma_color=0.4,
        )

        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_larger_sigma_color_increases_cross_edge_mixing(self) -> None:
        """增大颜色尺度应降低颜色差异的阻隔作用。"""
        image = np.full((7, 8, 3), 0.2, dtype=np.float32)
        image[:, 4:, :] = 0.8

        edge_preserving = bilateral_filter(
            image,
            radius=2,
            sigma_space=1.5,
            sigma_color=0.05,
        )
        color_mixing = bilateral_filter(
            image,
            radius=2,
            sigma_space=1.5,
            sigma_color=1.0,
        )

        row = image.shape[0] // 2
        edge_preserving_contrast = float(
            edge_preserving[row, 4, 0] - edge_preserving[row, 3, 0]
        )
        color_mixing_contrast = float(color_mixing[row, 4, 0] - color_mixing[row, 3, 0])

        self.assertLess(color_mixing_contrast, edge_preserving_contrast)

    def test_both_paths_preserve_intermediate_values(self) -> None:
        image = np.array(
            [[[-0.4, 0.2, 1.3], [-0.2, 0.6, 1.5], [-0.1, 0.4, 1.7]]],
            dtype=np.float32,
        )
        before = image.copy()
        for radius in (0, 2):
            expected = _naive_bilateral_reference(
                image, radius=radius, sigma_space=1.2, sigma_color=0.5
            )
            for operation in (bilateral_filter, bilateral_filter_numba):
                with self.subTest(operation=operation.__name__, radius=radius):
                    actual = operation(
                        image, radius=radius, sigma_space=1.2, sigma_color=0.5
                    )
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
                    self.assertEqual(actual.dtype, np.float32)
                    self.assertFalse(np.shares_memory(actual, image))
                    self.assertLess(float(actual.min()), 0.0)
                    self.assertGreater(float(actual.max()), 1.0)
        np.testing.assert_array_equal(image, before)

    def test_numba_handles_readonly_strided_input(self) -> None:
        image = np.random.default_rng(2026).random((7, 11, 3), dtype=np.float32)[
            ::2, 1::2
        ]
        before = image.copy()
        image.flags.writeable = False
        expected = _naive_bilateral_reference(
            image, radius=3, sigma_space=1.2, sigma_color=0.3
        )

        actual = bilateral_filter_numba(
            image, radius=3, sigma_space=1.2, sigma_color=0.3
        )

        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(actual.dtype, np.float32)
        self.assertFalse(np.shares_memory(actual, image))

    def test_rejects_invalid_image(self) -> None:
        """Bilateral 应复用 Image Core 的输入校验。"""
        image = np.zeros(
            (2, 2, 3),
            dtype=np.float64,
        )

        with self.assertRaisesRegex(ValueError, "dtype"):
            bilateral_filter(image)

    def test_rejects_invalid_radius(self) -> None:
        """radius 必须是非负整数，并显式排除 bool。"""
        image = np.zeros(
            (2, 2, 3),
            dtype=np.float32,
        )

        with self.assertRaisesRegex(ValueError, "radius"):
            bilateral_filter(image, radius=-1)

        invalid_types = (
            True,
            False,
            1.5,
            "2",
            None,
        )

        for radius in invalid_types:
            with self.subTest(radius=radius):
                with self.assertRaisesRegex(TypeError, "radius"):
                    bilateral_filter(
                        image,
                        radius=radius,  # type: ignore[arg-type]
                    )

    def test_rejects_invalid_sigmas_even_when_radius_is_zero(self) -> None:
        """radius=0 不能绕过 sigma 参数校验。"""
        image = np.zeros(
            (2, 2, 3),
            dtype=np.float32,
        )

        for name in ("sigma_space", "sigma_color"):
            invalid_values = (
                0,
                -1,
                float("nan"),
                float("inf"),
                -float("inf"),
            )

            for sigma in invalid_values:
                with self.subTest(name=name, sigma=sigma):
                    with self.assertRaisesRegex(
                        ValueError,
                        name,
                    ):
                        bilateral_filter(
                            image,
                            radius=0,
                            **{name: sigma},
                        )

            invalid_types = (
                True,
                False,
                "0.1",
                None,
            )

            for sigma in invalid_types:
                with self.subTest(name=name, sigma=sigma):
                    with self.assertRaisesRegex(
                        TypeError,
                        name,
                    ):
                        bilateral_filter(
                            image,
                            radius=0,
                            **{name: sigma},
                        )


if __name__ == "__main__":
    unittest.main()
