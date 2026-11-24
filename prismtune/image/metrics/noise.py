"""基于 sRGB 加权灰度的平坦区域噪声估计

从局部灰度变化较小的区域提取 Laplacian 高频残差，通过中位数绝对偏差（MAD）估计灰度噪声标准差。
选择平坦区域是为了减少边缘和纹理的干扰。

候选像素需要达到最低数量，并覆盖足够比例的图像；明显偏离残差中位数的异常样本过多时，也会放弃本次估计。
这些检查未通过时，噪声估计值返回 None，is_reliable 为 False，供调用方决定是否采用该结果。
"""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..core import srgb_to_luma

# 平坦区筛选与估计可用性的经验阈值，灰度尺度为 [0, 1]
FLAT_STRUCTURE_RANGE_THRESHOLD = 0.08  # 判断局部灰度变化是否足够小
MIN_FLAT_PIXEL_COUNT = 256  # 至少需要256个候选样本
MIN_FLAT_REGION_RATIO = 0.05  # 候选平坦区域至少占整张图的 5%
MAX_RESIDUAL_TAIL_RATIO = 0.10  # 异常尾部样本比例不得超过 10%
ROBUST_TAIL_SIGMA = 4.5  # 偏离中位数超过 4.5 倍稳健标准差，算尾部样本
RESIDUAL_NUMERICAL_TOLERANCE = 1e-6  # 残差尾部判定阈值的下限

# 正态分布下的 MAD 换算系数和四邻域 Laplacian 的噪声增益
MAD_TO_GAUSSIAN_SIGMA = 1.4826
LAPLACIAN_NOISE_GAIN = math.sqrt(20.0)


class NoiseMetrics(BaseModel):
    """加权灰度噪声的估计结果与可用性状态"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    estimated_luma_noise_std: float | None = Field(
        ge=0.0,
        description="sRGB 加权灰度噪声的估计标准差，估计不可用时为 None",
    )
    flat_region_ratio: float = Field(
        ge=0.0,
        le=1.0,
        description="候选平坦像素占全图像素的比例",
    )
    is_reliable: bool = Field(
        description="本次估计是否通过平坦样本数量、覆盖比例和异常残差比例检查",
    )


def _cross_neighborhoods(array: np.ndarray) -> tuple[np.ndarray, ...]:
    """获取镜像填充后的中心及四邻域视图"""
    padded = np.pad(array, ((1, 1), (1, 1)), mode="reflect")
    return (
        padded[1:-1, 1:-1],
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    )


def _flat_mask(luma: np.ndarray) -> np.ndarray:
    """提取候选平坦区域，返回形状 (H-2, W-2) 的布尔掩码

    先对中心和四邻域取中值，再计算该中值图上相同十字邻域的范围。
    按固定阈值筛选局部范围较小的像素，并排除一像素边界。
    """
    # 提取中心及四邻域，并堆叠为形状 (5, H, W) 的数组
    cross = np.stack(_cross_neighborhoods(luma), axis=0)

    # 十字中值预滤波，降低随机噪声对结构判定的影响
    prefiltered = np.median(cross, axis=0).astype(np.float32, copy=False)

    # 计算预滤波图像的局部灰度跨度
    structure_cross = _cross_neighborhoods(prefiltered)
    local_max = np.maximum.reduce(structure_cross)
    local_min = np.minimum.reduce(structure_cross)
    local_structure_range = local_max - local_min

    # 按跨度阈值筛选平坦像素，排除一像素边界
    return local_structure_range[1:-1, 1:-1] <= np.float32(
        FLAT_STRUCTURE_RANGE_THRESHOLD
    )


def _laplacian_interior(luma: np.ndarray) -> np.ndarray:
    """计算灰度图内部像素的四邻域 Laplacian 残差"""
    return (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - np.float32(4.0) * luma[1:-1, 1:-1]
    )


def _noise_sigma_from_samples(samples: np.ndarray) -> tuple[float, float]:
    """从残差 MAD 估计灰度噪声及其 Laplacian 残差的标准差"""
    # 计算残差样本的中位数绝对偏差（MAD），使用 float64 提高统计精度
    samples64 = samples.astype(np.float64, copy=False)
    median = float(np.median(samples64))
    mad = float(np.median(np.abs(samples64 - median)))

    # 将 MAD 换算为残差标准差，再按 Laplacian 噪声增益还原灰度噪声标准差
    residual_sigma = MAD_TO_GAUSSIAN_SIGMA * mad
    return residual_sigma / LAPLACIAN_NOISE_GAIN, residual_sigma


def _residual_tail_ratio(samples: np.ndarray, residual_sigma: float) -> float:
    """计算偏离残差中位数超过尾部阈值的样本比例"""
    # 计算各样本与残差中位数的距离
    samples64 = samples.astype(np.float64, copy=False)
    median = float(np.median(samples64))
    deviations = np.abs(samples64 - median)

    # 确定尾部阈值，以数值容差作为阈值下限
    threshold = max(
        ROBUST_TAIL_SIGMA * residual_sigma,
        RESIDUAL_NUMERICAL_TOLERANCE,
    )

    # 统计超过阈值的样本比例
    return float(np.mean(deviations > threshold))


def compute_noise_metrics(image: np.ndarray) -> NoiseMetrics:
    """估计 sRGB 加权灰度中近似加性、独立的高斯噪声标准差

    从候选平坦像素的残差估计噪声，并检查样本是否足以支撑本次估计。
    图像过小、平坦样本不足、覆盖过小或异常残差过多时，返回的 is_reliable 为 False。
    """
    # 将 sRGB 编码图像转换为加权灰度图
    luma = srgb_to_luma(image)
    height, width = luma.shape

    # 检查最小尺寸
    if height < 3 or width < 3:
        return NoiseMetrics(
            estimated_luma_noise_std=None,
            flat_region_ratio=0.0,
            is_reliable=False,
        )

    # 寻找候选平坦区域并提取残差
    flat_mask = _flat_mask(luma)
    residual = _laplacian_interior(luma)
    samples = residual[flat_mask]

    # 计算候选区域覆盖比例，以全图像素数为分母
    # 候选区域已排除一像素边界
    flat_region_ratio = float(samples.size / luma.size)

    # 检查候选样本的数量和覆盖比例
    enough_samples = samples.size >= MIN_FLAT_PIXEL_COUNT
    enough_coverage = flat_region_ratio >= MIN_FLAT_REGION_RATIO

    if not enough_samples or not enough_coverage:
        return NoiseMetrics(
            estimated_luma_noise_std=None,
            flat_region_ratio=flat_region_ratio,
            is_reliable=False,
        )

    # 估计噪声标准差，并检查残差尾部样本比例
    estimated_sigma, residual_sigma = _noise_sigma_from_samples(samples)
    tail_ratio = _residual_tail_ratio(samples, residual_sigma)
    is_reliable = tail_ratio <= MAX_RESIDUAL_TAIL_RATIO

    return NoiseMetrics(
        estimated_luma_noise_std=estimated_sigma if is_reliable else None,
        flat_region_ratio=flat_region_ratio,
        is_reliable=is_reliable,
    )
