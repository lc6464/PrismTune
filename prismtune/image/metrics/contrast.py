"""基于 sRGB 加权灰度的全局对比度指标"""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..core import validate_luma_image
from .brightness import BrightnessMetrics


class ContrastMetrics(BaseModel):
    """sRGB 加权灰度的两项全局对比度测量结果"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    luma_std: float = Field(
        ge=0.0,
        description="加权灰度的总体标准差，反映全图灰度分布的离散程度",
    )
    luma_percentile_span: float = Field(
        ge=0.0,
        description="加权灰度第 95 与第 5 百分位数之差",
    )


def compute_contrast_metrics(
    luma: np.ndarray,
    *,
    brightness: BrightnessMetrics | None = None,
    validate: bool = True,
) -> ContrastMetrics:
    """计算 sRGB 加权灰度的标准差和 P95-P5 跨度

    输入为形状 (H, W)、范围 [0, 1] 的 float32 编码域加权灰度图。
    brightness 可传入同一灰度图的明暗统计，复用其中的分位数。
    validate 默认校验灰度图，关闭时由调用方保证输入有效。
    """
    # 校验编码域加权灰度图
    if validate:
        validate_luma_image(luma)

    # 独立调用时按明暗统计相同的线性插值计算分位数
    if brightness is None:
        p5, p95 = np.percentile(luma, (5, 95), method="linear")
    else:
        p5, p95 = brightness.luma_p5, brightness.luma_p95

    # 使用 float64 累计标准差，输入保持原有精度
    return ContrastMetrics(
        luma_std=float(np.std(luma, dtype=np.float64)),
        luma_percentile_span=float(p95 - p5),
    )
