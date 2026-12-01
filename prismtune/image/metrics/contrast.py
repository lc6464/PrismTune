"""基于 sRGB 加权灰度的全局对比度指标"""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..core import validate_luma_image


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
    luma: np.ndarray, *, validate: bool = True
) -> ContrastMetrics:
    """计算 sRGB 加权灰度的标准差和 P95-P5 跨度

    输入为形状 (H, W)、范围 [0, 1] 的 float32 编码域加权灰度图。
    validate 默认校验灰度图，关闭时由调用方保证输入有效。
    """
    # 校验编码域加权灰度图
    if validate:
        validate_luma_image(luma)

    # 统计全图灰度的标准差及第 5、95 百分位数
    # 使用 float64 减少统计计算的舍入误差
    luma_for_statistics = luma.astype(np.float64, copy=False)
    luma_std = float(np.std(luma_for_statistics))
    p5, p95 = np.percentile(luma_for_statistics, (5, 95))

    # 汇总标准差和 P95-P5 灰度跨度
    return ContrastMetrics(
        luma_std=luma_std,
        luma_percentile_span=float(p95 - p5),
    )
