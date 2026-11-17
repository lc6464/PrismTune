"""可解释的全局亮度对比度指标。"""

from dataclasses import dataclass

import numpy as np

from ..core import rgb_to_luminance


@dataclass(frozen=True)
class ContrastMetrics:
    """全局对比度的原始测量结果，不包含经验评分或建议。"""

    luminance_std: float
    percentile_range: float


def compute_contrast_metrics(image: np.ndarray) -> ContrastMetrics:
    """计算亮度标准差以及 P95-P5 主体亮度动态范围。

    ``luminance_std`` 反映整张图亮度分布的整体离散程度；
    ``percentile_range`` 反映主体亮度动态范围，并比 max-min 更不易受
    极少量极亮或极暗像素影响。两者保留为独立原始指标，避免在缺少实验
    依据时合成为任意权重的单一分数。
    """
    luminance = rgb_to_luminance(image)

    # 亮度图的公共输出为 float32；统计阶段提升精度，避免累计舍入误差。
    luminance_for_statistics = luminance.astype(np.float64, copy=False)
    luminance_std = float(np.std(luminance_for_statistics))
    p5, p95 = np.percentile(luminance_for_statistics, (5, 95))

    return ContrastMetrics(
        luminance_std=luminance_std,
        percentile_range=float(p95 - p5),
    )
