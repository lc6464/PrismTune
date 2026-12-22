"""基于 sRGB 加权灰度的平坦区域噪声估计

从局部灰度变化较小的区域提取 Laplacian 高频残差，通过中位数绝对偏差（MAD）估计灰度噪声标准差。
选择平坦区域是为了减少边缘和纹理的干扰。

候选像素需要达到最低数量，并覆盖足够比例的图像；明显偏离残差中位数的异常样本过多时，也会放弃本次估计。
这些检查未通过时，噪声估计值返回 None，is_reliable 为 False，供调用方决定是否采用该结果。
"""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import ndimage

from ..core import validate_luma_image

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

    @model_validator(mode="after")
    def validate_reliability(self) -> "NoiseMetrics":
        """校验噪声估计值与可靠性状态一致"""
        if self.is_reliable != (self.estimated_luma_noise_std is not None):
            raise ValueError("噪声估计值与可靠性状态不一致")
        return self


def _flat_mask(luma: np.ndarray) -> np.ndarray:
    """提取候选平坦区域，返回形状 (H-2, W-2) 的布尔掩码

    先对中心和四邻域取中值，再计算该中值图上相同十字邻域的范围。
    按固定阈值筛选局部范围较小的像素，并排除一像素边界。
    """
    # 定义中心和上下左右四邻域组成的十字采样范围
    footprint = np.array(
        [[False, True, False], [True, True, True], [False, True, False]],
        dtype=bool,
    )

    # 十字中值预滤波，降低随机噪声对结构判定的影响
    prefiltered = ndimage.median_filter(luma, footprint=footprint, mode="mirror")

    # 计算预滤波图像的局部灰度跨度，复用极值缓冲原地相减以减少临时分配
    local_max = ndimage.maximum_filter(prefiltered, footprint=footprint, mode="mirror")
    local_min = ndimage.minimum_filter(prefiltered, footprint=footprint, mode="mirror")
    del prefiltered
    np.subtract(local_max, local_min, out=local_max)
    del local_min

    # 按跨度阈值筛选平坦像素，排除一像素边界
    return local_max[1:-1, 1:-1] <= np.float32(FLAT_STRUCTURE_RANGE_THRESHOLD)


def _laplacian_interior(luma: np.ndarray) -> np.ndarray:
    """计算灰度图内部像素的四邻域 Laplacian 残差"""
    return (
        luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
        - np.float32(4.0) * luma[1:-1, 1:-1]
    )


def _estimate_noise_std_and_tail_ratio(samples: np.ndarray) -> tuple[float, float]:
    """从平坦区域的 Laplacian 残差估计灰度噪声标准差和尾部样本比例"""
    # 将残差复制到独立的 float64 数组，计算残差中位数后原地转为绝对偏差
    # MAD 和尾部检验共用这组偏差，省去重复的类型转换和中位数计算
    residuals = samples.astype(np.float64, copy=True)
    median = float(np.median(residuals))
    np.subtract(residuals, median, out=residuals)
    np.abs(residuals, out=residuals)
    mad = float(np.median(residuals))

    # 将 MAD 换算为残差标准差，再按 Laplacian 噪声增益还原灰度噪声标准差
    residual_std = MAD_TO_GAUSSIAN_SIGMA * mad
    noise_std = residual_std / LAPLACIAN_NOISE_GAIN

    # 确定尾部阈值，以数值容差作为阈值下限并统计超限样本比例
    tail_threshold = max(
        ROBUST_TAIL_SIGMA * residual_std,
        RESIDUAL_NUMERICAL_TOLERANCE,
    )
    tail_ratio = float(np.count_nonzero(residuals > tail_threshold) / residuals.size)
    return noise_std, tail_ratio


def compute_noise_metrics(luma: np.ndarray, *, validate: bool = True) -> NoiseMetrics:
    """估计 sRGB 加权灰度中近似加性、独立的高斯噪声标准差

    输入为形状 (H, W)、范围 [0, 1] 的 float32 sRGB 编码域加权灰度图。
    从候选平坦像素的残差估计噪声，并检查样本是否足以支撑本次估计。
    图像过小、平坦样本不足、覆盖过小或异常残差过多时，返回的 is_reliable 为 False。
    validate 默认校验灰度图，关闭时由调用方保证输入有效。
    """
    # 校验编码域加权灰度图
    if validate:
        validate_luma_image(luma)
    height, width = luma.shape

    # 四邻域残差至少需要一个具有完整邻域的中心像素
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
    # 布尔索引已复制选中的样本，在分配 float64 数组前释放掩码和残差图
    del flat_mask, residual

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

    # 估计灰度噪声标准差，用残差尾部比例判断估计是否可靠
    # 纹理或边缘可能产生大量异常残差，尾部比例超限时仅保留平坦区域占比
    noise_std, tail_ratio = _estimate_noise_std_and_tail_ratio(samples)
    is_reliable = tail_ratio <= MAX_RESIDUAL_TAIL_RATIO

    return NoiseMetrics(
        estimated_luma_noise_std=noise_std if is_reliable else None,
        flat_region_ratio=flat_region_ratio,
        is_reliable=is_reliable,
    )
