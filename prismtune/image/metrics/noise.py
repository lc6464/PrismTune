"""基于平坦区域、Laplacian 残差和 MAD 的亮度噪声估计。
输入一张 RGB 图片，估计图片中随机噪声的强度，并判断这个估计结果是否满足基本可靠性条件。
流程：
                                                    --> flat_mask(寻找平坦区域)
输入RGB image --> rag_to_luminance(转换为二维亮度图)                            -->residual[flat_mask] (提取平坦区域的残差) --> _noise_sigma_from_samples(计算噪声sigma) --> _residual_tail_ratio(计算残差尾部比例) --> NoiseMetrics(返回噪声指标)
                                                    --> residual(提取高频响应) 
"""

from dataclasses import dataclass
import math

import numpy as np

from ..core import rgb_to_luminance


# 平坦区结构判定基于 [0, 1] 亮度尺度上的绝对局部范围。十字中值预滤波
# 先抑制孤立噪声，再以固定阈值拒绝边缘和纹理；它不会像百分位规则那样
# 在满屏复杂纹理中强行选择固定数量的像素。

# 启发式规则设定
FLAT_STRUCTURE_RANGE_THRESHOLD = 0.08  # 判断局部亮度变化是否足够小
MIN_FLAT_PIXEL_COUNT = 256             # 至少需要256个候选样本
MIN_FLAT_REGION_RATIO = 0.05           # 候选平坦区域至少占整张图的 5%
MAX_RESIDUAL_TAIL_RATIO = 0.10         # 异常尾部样本比例不得超过 10%
ROBUST_TAIL_SIGMA = 4.5                # 偏离中位数超过 4.5 倍稳健标准差，算尾部样本
RESIDUAL_NUMERICAL_TOLERANCE = 1e-6    # 避免接近零噪声时出现数值不稳定

# 数学推导而来
MAD_TO_GAUSSIAN_SIGMA = 1.4826
LAPLACIAN_NOISE_GAIN = math.sqrt(20.0)


@dataclass(frozen=True)
class NoiseMetrics:
    """亮度噪声估计及其工程可靠性状态。"""
    # 这里的 estimated_noise_sigma 可以为none，表示无法可靠估计噪声（比较重要）
    # estimated_noise_sigma 是估计的噪声标准差，单位是亮度值（0到1之间），为0 表示没有噪声，越大表示噪声越强
    estimated_noise_sigma: float | None
    flat_region_ratio: float
    is_reliable: bool

# 算法
# np.ndarray 是一个多维数组对象，表示图像数据。它可以是二维或三维数组，具体取决于图像的通道数。
def _cross_neighborhoods(array: np.ndarray) -> tuple[np.ndarray, ...]:
    """返回 reflect padding 后的中心及四邻域视图。
       使用五个像素组成的十字邻域"""
    padded = np.pad(array, ((1, 1), (1, 1)), mode="reflect")
    return (
        padded[1:-1, 1:-1],
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    )


def _flat_mask(luminance: np.ndarray) -> np.ndarray:
    """返回对应于无边界内部像素的候选平坦区布尔掩码。

    先对中心和四邻域取中值，再计算该中值图上相同十字邻域的范围。
    中值能降低随机噪声对结构判定的影响，局部范围则能拒绝明显边缘、
    棋盘格和细条纹。返回值形状为 ``(H-2, W-2)``。

    从整张亮度图中，筛选出局部结构变化较小的像素。
    """
    # cross 是一个三维数组
    # 想象成一个三维的空间坐标系，x是与其他位置的关系，yz是图像高度宽度的投影，值就是
    cross = np.stack(_cross_neighborhoods(luminance), axis=0)
    
    # 对于每个亮度取中位数，axis = 0 表示 五个邻居这一维度
    # 也就是使用中值滤波来降低对平坦区域的影响
    prefiltered = np.median(cross, axis=0).astype(np.float32, copy=False)

    structure_cross = _cross_neighborhoods(prefiltered)
    local_max = np.maximum.reduce(structure_cross)
    local_min = np.minimum.reduce(structure_cross)
    # 局部亮度跨度多大
    local_structure_range = local_max - local_min
    return (
        local_structure_range[1:-1, 1:-1]
        <= np.float32(FLAT_STRUCTURE_RANGE_THRESHOLD)
    )


def _laplacian_interior(luminance: np.ndarray) -> np.ndarray:
    """计算四邻域 Laplacian，并排除受 padding 影响的一像素边界。
    计算像素与周围的差异，可以从平坦区域的 Laplacian 响应中，估计噪声的随机波动程度。
    L=Top+Bottom+Left+Right-4*Center
    """
    return (
        luminance[:-2, 1:-1]
        + luminance[2:, 1:-1]
        + luminance[1:-1, :-2]
        + luminance[1:-1, 2:]
        - np.float32(4.0) * luminance[1:-1, 1:-1]
    )


def _noise_sigma_from_samples(samples: np.ndarray) -> tuple[float, float]:
    """从残差估计噪声强度
    返回校准后的噪声 sigma 和稳健残差 sigma。
    """
    samples64 = samples.astype(np.float64, copy=False)
    median = float(np.median(samples64))
    # mad = median(|x - median(x)|)
    mad = float(np.median(np.abs(samples64 - median)))
    # 把 MAD 换算成 Laplacian 残差的标准差估计
    residual_sigma = MAD_TO_GAUSSIAN_SIGMA * mad
    return residual_sigma / LAPLACIAN_NOISE_GAIN, residual_sigma


def _residual_tail_ratio(samples: np.ndarray, residual_sigma: float) -> float:
    """计算偏离残差中位数超过稳健 4.5 sigma 的样本比例。"""
    samples64 = samples.astype(np.float64, copy=False)
    median = float(np.median(samples64))
    deviations = np.abs(samples64 - median)
    threshold = max(
        ROBUST_TAIL_SIGMA * residual_sigma,
        RESIDUAL_NUMERICAL_TOLERANCE,
    )
    return float(np.mean(deviations > threshold))


def compute_noise_metrics(image: np.ndarray) -> NoiseMetrics:
    """估计近似加性、独立 Gaussian 型的亮度噪声标准差。

    ``flat_region_ratio`` 的分母是整张图像的像素数；一像素边界不会参与
    候选样本，所以该比例通常小于 1。可靠性仅表示满足固定的样本数量、
    覆盖比例和残差尾部条件，不是经过校准的统计置信度。
    """
    # 转换亮度图
    luminance = rgb_to_luminance(image)
    height, width = luminance.shape
    #检查最小尺寸
    if height < 3 or width < 3:
        return NoiseMetrics(
            estimated_noise_sigma=None,
            flat_region_ratio=0.0,
            is_reliable=False,
        )
    # 寻找平坦区域并提取残差（核心）
    flat_mask = _flat_mask(luminance)
    residual = _laplacian_interior(luminance)
    samples = residual[flat_mask]
    # 计算平坦区域占整张图的比例
    flat_region_ratio = float(samples.size / luminance.size)
    # 可靠性判断
    enough_samples = samples.size >= MIN_FLAT_PIXEL_COUNT
    enough_coverage = flat_region_ratio >= MIN_FLAT_REGION_RATIO
    if not enough_samples or not enough_coverage:
        return NoiseMetrics(
            estimated_noise_sigma=None,
            flat_region_ratio=flat_region_ratio,
            is_reliable=False,
        )
    # 计算噪声并检查尾部
    estimated_sigma, residual_sigma = _noise_sigma_from_samples(samples)
    tail_ratio = _residual_tail_ratio(samples, residual_sigma)
    is_reliable = tail_ratio <= MAX_RESIDUAL_TAIL_RATIO

    return NoiseMetrics(
        estimated_noise_sigma=estimated_sigma if is_reliable else None,
        flat_region_ratio=flat_region_ratio,
        is_reliable=is_reliable,
    )
