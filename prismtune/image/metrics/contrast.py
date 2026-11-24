"""基于 sRGB 加权灰度的全局对比度指标"""

from dataclasses import dataclass

import numpy as np

from ..core import srgb_to_luma


@dataclass(frozen=True)
class ContrastMetrics:
    """sRGB 加权灰度的两项全局对比度测量结果"""

    luma_std: float
    """加权灰度的总体标准差，反映全图灰度分布的离散程度"""

    luma_percentile_span: float
    """加权灰度第 95 与第 5 百分位数之差"""


def compute_contrast_metrics(image: np.ndarray) -> ContrastMetrics:
    """计算 sRGB 加权灰度的标准差和 P95-P5 跨度"""
    # 将 sRGB 编码图像转换为加权灰度图
    luma = srgb_to_luma(image)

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
