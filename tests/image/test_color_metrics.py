"""颜色统计的通道顺序、饱和度区间与近中性色采样测试"""

import unittest

import numpy as np

from prismtune.image.metrics import compute_color_metrics


class ColorMetricsTests(unittest.TestCase):
    def test_rgb_histogram_boundaries(self) -> None:
        # 包含所有分桶边界和相邻浮点数，三个通道分别取渐变、暗部和高光
        edges = np.linspace(0, 1, 257, dtype=np.float32)
        red = np.concatenate((edges, np.nextafter(edges, 0), np.nextafter(edges, 1)))
        image = np.stack((red, red / 256, 1 - red / 256), axis=-1)[None, ::-1]
        image.flags.writeable = False
        metrics = compute_color_metrics(image)
        for index, histogram in enumerate(metrics.rgb_histogram):
            channel = image[..., index]
            expected, _ = np.histogram(channel, bins=256, range=(0, 1))
            np.testing.assert_array_equal(histogram, expected)
            self.assertEqual(sum(histogram), channel.size)
            self.assertEqual(metrics.rgb_zero_ratio[index], np.mean(channel == 0))
            self.assertEqual(metrics.rgb_one_ratio[index], np.mean(channel == 1))

    def test_channel_endpoints_and_saturation(self) -> None:
        image = np.array(
            [[[0, 0, 0], [1, 1, 1], [1, 0, 0], [1, 0.75, 0.75]]], dtype=np.float32
        )
        metrics = compute_color_metrics(image)
        self.assertEqual(metrics.rgb_mean, (0.75, 0.4375, 0.4375))
        self.assertEqual(metrics.rgb_zero_ratio, (0.25, 0.5, 0.5))
        self.assertEqual(metrics.rgb_one_ratio, (0.75, 0.25, 0.25))
        self.assertEqual(metrics.saturation_mean, 0.3125)
        self.assertEqual(metrics.low_saturation_ratio, 0.5)
        self.assertEqual(metrics.high_saturation_ratio, 0.25)
        self.assertEqual(metrics.neutral_sample_ratio, 0)
        self.assertIsNone(metrics.neutral_ab_mean)

    def test_d65_gray_and_warm_tint(self) -> None:
        gray = np.full((8, 8, 3), 0.5, dtype=np.float32)
        metrics = compute_color_metrics(gray)
        np.testing.assert_allclose(metrics.lab_mean, [53.39, 0, 0], atol=0.02)
        self.assertEqual(metrics.neutral_sample_ratio, 1)
        self.assertIsNone(compute_color_metrics(gray[:-1]).neutral_ab_mean)
        gray[..., 0] += 0.05
        tint = compute_color_metrics(gray).neutral_ab_mean
        assert tint is not None
        self.assertGreater(tint[0], 0)
        self.assertGreater(tint[1], 0)

    def test_neutral_sample_ratio_threshold(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.float32)
        image[0, :99] = 0.5
        self.assertIsNone(compute_color_metrics(image).neutral_ab_mean)
        image[0, 99] = 0.5
        self.assertIsNotNone(compute_color_metrics(image).neutral_ab_mean)

    def test_repeatable_sampling_with_fractional_stride(self) -> None:
        # 每个采样区间跨 1.5 个像素，提前取整区间边界会让黑色列占到一半样本
        stripes = np.ones((256, 384, 3), dtype=np.float32)
        stripes[:, ::3] = 0
        stripes.flags.writeable = False
        metrics = compute_color_metrics(stripes)
        self.assertEqual(metrics, compute_color_metrics(stripes))
        self.assertAlmostEqual(metrics.lab_mean[0], 100 * 2 / 3, delta=1)
