"""基于 sRGB 加权灰度的明暗分布统计"""

from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..core import validate_luma_image


class BrightnessMetrics(BaseModel):
    """sRGB 加权灰度的集中趋势、分位数、直方图与端点占比"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    luma_mean: float = Field(ge=0.0, le=1.0, description="加权灰度的全图均值")
    luma_median: float = Field(ge=0.0, le=1.0, description="加权灰度的中位数")
    luma_p5: float = Field(ge=0.0, le=1.0, description="加权灰度第 5 百分位数")
    luma_p95: float = Field(ge=0.0, le=1.0, description="加权灰度第 95 百分位数")
    luma_histogram: tuple[Annotated[int, Field(ge=0)], ...] = Field(
        min_length=256,
        max_length=256,
        description="[0,1] 内 256 个等宽桶的像素计数，各桶左闭右开，最后一桶包含 1",
    )
    luma_black_pixel_ratio: float = Field(
        ge=0.0, le=1.0, description="加权灰度等于 0 的像素占全图像素的比例"
    )
    luma_white_pixel_ratio: float = Field(
        ge=0.0, le=1.0, description="加权灰度等于 1 的像素占全图像素的比例"
    )


def compute_brightness_metrics(
    luma: np.ndarray, *, validate: bool = True
) -> BrightnessMetrics:
    """统计 sRGB 编码图像的加权灰度分布

    输入为形状 (H, W)、范围 [0, 1] 的 float32 sRGB 编码域加权灰度图。
    分位数采用线性插值，直方图固定为 [0, 1] 内的 256 个等宽桶。
    黑白端点占比描述当前图像中灰度等于 0 或 1 的像素比例。
    validate 默认校验灰度图，关闭时由调用方保证输入有效。
    """
    # 校验编码域加权灰度图
    if validate:
        validate_luma_image(luma)

    # 统计灰度均值、中位数和第 5、95 百分位数
    # 均值使用 float64 累计，分位数复用 NumPy 的线性插值
    luma_mean = float(np.mean(luma, dtype=np.float64))
    p5, median, p95 = np.percentile(luma, (5, 50, 95), method="linear")

    # 按固定灰度区间计数，使用元组保存直方图结果
    counts, _ = np.histogram(luma, bins=256, range=(0.0, 1.0))
    histogram = tuple(counts.tolist())

    # 统计黑白端点像素，分母为全图像素数
    # 端点占比描述输入分布，变换产生的越界比例由管线在裁剪前另算
    black_pixel_ratio = float(np.count_nonzero(luma == 0.0) / luma.size)
    white_pixel_ratio = float(np.count_nonzero(luma == 1.0) / luma.size)

    return BrightnessMetrics(
        luma_mean=luma_mean,
        luma_median=float(median),
        luma_p5=float(p5),
        luma_p95=float(p95),
        luma_histogram=histogram,
        luma_black_pixel_ratio=black_pixel_ratio,
        luma_white_pixel_ratio=white_pixel_ratio,
    )
