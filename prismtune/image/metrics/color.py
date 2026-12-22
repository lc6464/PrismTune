"""sRGB 通道、HSV 饱和度和 Lab 色彩分布统计"""

from typing import Annotated

import numpy as np
from colour import XYZ_to_Lab, sRGB_to_XYZ
from numba import jit
from pydantic import BaseModel, ConfigDict, Field

from ..core import validate_image

# 限制 Lab 转换的浮点临时数组，通道和饱和度仍统计全部像素
_LAB_SAMPLE_LIMIT = 65_536

type _Ratio = Annotated[float, Field(ge=0.0, le=1.0)]
type _Channels = tuple[_Ratio, _Ratio, _Ratio]
type _Histogram = Annotated[
    tuple[Annotated[int, Field(ge=0)], ...], Field(min_length=256, max_length=256)
]


class ColorMetrics(BaseModel):
    """按 R、G、B 顺序统计的通道指标及图像的饱和度和色彩偏向"""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )

    rgb_mean: _Channels
    rgb_histogram: tuple[_Histogram, _Histogram, _Histogram]
    rgb_zero_ratio: _Channels
    rgb_one_ratio: _Channels
    saturation_mean: _Ratio
    # HSV 饱和度 S < 0.25 和 S >= 0.9 的像素占比
    low_saturation_ratio: _Ratio
    high_saturation_ratio: _Ratio
    # D65 白点下的 L*、a*、b* 样本均值
    lab_mean: tuple[float, float, float]
    neutral_sample_ratio: _Ratio
    # 近中性色样本的 a*、b* 均值，样本不足时保留空值
    neutral_ab_mean: tuple[float, float] | None


@jit(nogil=True, cache=True)
def _color_statistics(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """一次遍历统计 RGB 通道均值、直方图、端点占比和 HSV 饱和度分布"""
    height, width = image.shape[:2]
    sums = np.zeros(3, dtype=np.float64)
    histograms = np.zeros((3, 256), dtype=np.int64)
    zeros = np.zeros(3, dtype=np.int64)
    ones = np.zeros(3, dtype=np.int64)

    saturation_sum = 0.0
    low_count = high_count = 0

    # 首尾区间还包含靠近端点的像素，精确端点单独计数
    for y in range(height):
        for x in range(width):
            for channel in range(3):
                value = image[y, x, channel]
                sums[channel] += value
                # 按 [0, 1] 内 256 个等宽区间分桶，最后一个区间包含 1
                index = max(0, min(int(value * 256), 255))
                histograms[channel, index] += 1
                zeros[channel] += value == 0
                ones[channel] += value == 1

            # HSV 饱和度为通道极差与最大值之比，纯黑的饱和度取零
            red, green, blue = image[y, x, 0], image[y, x, 1], image[y, x, 2]
            peak = max(red, green, blue)
            saturation = (
                (peak - min(red, green, blue)) / peak if peak else np.float32(0)
            )
            saturation_sum += saturation
            low_count += saturation < np.float32(0.25)
            high_count += saturation >= np.float32(0.9)

    size = height * width
    return (
        sums / size,
        histograms,
        zeros / size,
        ones / size,
        saturation_sum / size,
        low_count / size,
        high_count / size,
    )


def _sample_lab(image: np.ndarray) -> np.ndarray:
    """从编码 sRGB 图像确定性取样，解码至线性空间后经 XYZ 转为 D65 Lab"""
    height, width = image.shape[:2]
    size = height * width
    if size <= _LAB_SAMPLE_LIMIT:
        samples = image.reshape(-1, 3)
    else:
        # 按行序划分等宽区间，每段取一点后再向下取整，避免短段中的像素权重偏高
        # 固定种子使调节前后的采样位置一致，段内随机偏移减少周期纹理造成的偏差
        offsets = np.random.default_rng(0).random(_LAB_SAMPLE_LIMIT)
        positions = (np.arange(_LAB_SAMPLE_LIMIT) + offsets) * (
            size / _LAB_SAMPLE_LIMIT
        )
        indices = positions.astype(np.intp)
        samples = image[indices // width, indices % width]

    return XYZ_to_Lab(sRGB_to_XYZ(samples))


def compute_color_metrics(image: np.ndarray, *, validate: bool = True) -> ColorMetrics:
    """统计 sRGB 通道分布、HSV 饱和度分布和 Lab 样本均值

    输入为形状 (H, W, 3)、范围 [0, 1] 的 float32 编码 sRGB 图像。
    validate 默认校验输入，聚合入口可在校验后跳过此步骤。
    """
    if validate:
        validate_image(image)

    means, histograms, zeros, ones, saturation_mean, low_ratio, high_ratio = (
        _color_statistics(image)
    )

    # 过滤极暗、极亮和高彩度样本，单独描述近中性色的偏向
    # 全图均值容易受大面积天空、植被等主体色影响
    lab = _sample_lab(image)
    lightness, a, b = lab.T
    neutral = (lightness >= 20) & (lightness <= 90) & (a * a + b * b <= 12**2)
    count = np.count_nonzero(neutral)
    ratio = count / len(lab)
    neutral_ab = None
    if count >= 64 and ratio >= 0.01:
        neutral_ab = tuple(lab[neutral, 1:].mean(axis=0).tolist())

    return ColorMetrics(
        rgb_mean=tuple(means.tolist()),
        rgb_histogram=tuple(tuple(channel) for channel in histograms.tolist()),
        rgb_zero_ratio=tuple(zeros.tolist()),
        rgb_one_ratio=tuple(ones.tolist()),
        saturation_mean=saturation_mean,
        low_saturation_ratio=low_ratio,
        high_saturation_ratio=high_ratio,
        lab_mean=tuple(lab.mean(axis=0).tolist()),
        neutral_sample_ratio=ratio,
        neutral_ab_mean=neutral_ab,
    )
