"""基于 RGB 颜色距离与空间距离的双边滤波。
    对于中心像素，双边滤波公式为：
    F(x, y) = Σ(w_s(i, j) * w_c(i, j) * I(x + i, y + j)) / Σ(w_s(i, j) * w_c(i, j))
    其中，w_s 是空间权重，w_c 是颜色权重，I 是输入图像。
    模块保留 NumPy 向量化 baseline，并提供数学语义相同的 Serial Numba 路径。
    参考：
    - https://en.wikipedia.org/wiki/Bilateral_filter
    - https://en.wikipedia.org/wiki/Edge-preserving_smoothing
    - https://en.wikipedia.org/wiki/Non-linear_filter"""

import math

import numpy as np
from numba import njit

from ..core.validation import validate_image

# redius: 代表滤波器的半径，滤波器的大小为 (2 * radius + 1) x (2 * radius + 1)
# sigma_space: 控制空间权重的标准差，较大的值会导致更平滑的结果，但可能会模糊边缘
# sigma_color: 控制颜色权重的标准差，较大的值会导致更多的颜色混合，但可能会降低边缘保留效果
def bilateral_filter(
    image: np.ndarray,
    radius: int = 2,
    sigma_space: float = 2.0,
    sigma_color: float = 0.1,
) -> np.ndarray:
    """对 RGB float32 图像做双边滤波，返回独立的同尺寸图像。"""
    # 校验输入图像和参数
    validate_image(image)
    # 校验参数
    if isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数")
    if radius < 0:
        raise ValueError("radius 不能小于 0")
    for name, sigma in (("sigma_space", sigma_space), ("sigma_color", sigma_color)):
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
            raise TypeError(f"{name} 必须是有限正数")
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"{name} 必须大于 0 且为有限值")
    if radius == 0:
        return image.copy()

    # 计算空间权重矩阵
    # size : 计算窗口大小
    size = 2 * radius + 1
    # 计算空间权重矩阵
    spatial_weights = np.empty((size, size), dtype=np.float64)
    # 遍历每个像素位置，计算其空间权重
    for row_index, dy in enumerate(range(-radius, radius + 1)):
        for column_index, dx in enumerate(range(-radius, radius + 1)):
            scaled_distance = math.hypot(dy, dx) / sigma_space
            spatial_weights[row_index, column_index] = math.exp(
                -0.5 * scaled_distance * scaled_distance
            )
    # 获取图像大小
    height, width, _ = image.shape
    # 将图像进行边界填充，使用反射模式，以便在滤波时处理边缘像素
    # 因为Bilateral 是二维窗口，所以上下左右都需要填补，但是RGB不补
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    # 累加器，为（像素值 * 权重之后的总和）准备
    weighted_sum = np.zeros(image.shape, dtype=np.float64)
    weight_sum = np.zeros((height, width), dtype=np.float64)

    # Bilateral 滤波的核心计算，遍历每个像素位置，计算其邻域内的加权平均值
    for row_index in range(size):
        for column_index in range(size):
            # 获取邻域像素值
            neighbor = padded[
                row_index : row_index + height, column_index : column_index + width
            ]
            # 计算颜色差
            color_difference = np.subtract(neighbor, image, dtype=np.float64)
            # 计算颜色权重
            with np.errstate(over="ignore"):
                scaled_difference = color_difference / sigma_color
                distance_squared = np.sum(scaled_difference * scaled_difference, axis=2)
            weight = spatial_weights[row_index, column_index] * np.exp(
                -0.5 * distance_squared
            )
            weighted_sum += neighbor * weight[..., np.newaxis]
            weight_sum += weight
    # 最终归一化：也就是原始公式计算
    output = weighted_sum / weight_sum[..., np.newaxis]
    return np.clip(output, 0.0, 1.0).astype(np.float32)

# Numba JIT 加速的双边滤波内核
@njit
def _bilateral_filter_numba_kernel(
    image: np.ndarray,
    padded: np.ndarray,
    spatial_weights: np.ndarray,
    sigma_color: float,
) -> np.ndarray:
    """逐像素计算双边滤波；padding 和参数校验由外层包装函数负责。"""
    height, width, _ = image.shape
    size = spatial_weights.shape[0]
    output = np.empty(image.shape, dtype=np.float32)

    """使用 四个嵌套循环 遍历每个像素位置和其邻域，计算加权平均值
    1. 外层两个循环遍历图像的每个像素位置 (y, x)
    2. 内层两个循环遍历当前像素的邻域 (row_index, column_index)
    3. 对于每个邻域像素，计算其颜色差异和空间距离，进而计算颜色权重和空间权重
    4. 将邻域像素值乘以权重后累加到加权和，并累加权重总和
    5. 最终将加权和除以权重总和，得到滤波后的像素值
    因为有numba jit 进行加速，所以速度会快很多，并没有因为四个嵌套循环而变慢"""
    for y in range(height):
        for x in range(width):
            center_r = np.float64(image[y, x, 0])
            center_g = np.float64(image[y, x, 1])
            center_b = np.float64(image[y, x, 2])

            weighted_r = 0.0
            weighted_g = 0.0
            weighted_b = 0.0
            weight_sum = 0.0

            for row_index in range(size):
                for column_index in range(size):
                    neighbor_r = np.float64(
                        padded[y + row_index, x + column_index, 0]
                    )
                    neighbor_g = np.float64(
                        padded[y + row_index, x + column_index, 1]
                    )
                    neighbor_b = np.float64(
                        padded[y + row_index, x + column_index, 2]
                    )

                    scaled_r = (neighbor_r - center_r) / sigma_color
                    scaled_g = (neighbor_g - center_g) / sigma_color
                    scaled_b = (neighbor_b - center_b) / sigma_color
                    distance_squared = (
                        scaled_r * scaled_r
                        + scaled_g * scaled_g
                        + scaled_b * scaled_b
                    )
                    range_weight = math.exp(-0.5 * distance_squared)
                    weight = spatial_weights[row_index, column_index] * range_weight

                    weighted_r += neighbor_r * weight
                    weighted_g += neighbor_g * weight
                    weighted_b += neighbor_b * weight
                    weight_sum += weight

            output_r = weighted_r / weight_sum
            output_g = weighted_g / weight_sum
            output_b = weighted_b / weight_sum

            output[y, x, 0] = min(1.0, max(0.0, output_r))
            output[y, x, 1] = min(1.0, max(0.0, output_g))
            output[y, x, 2] = min(1.0, max(0.0, output_b))

    return output

# Numba JIT 加速的双边滤波
def bilateral_filter_numba(
    image: np.ndarray,
    radius: int = 2,
    sigma_space: float = 2.0,
    sigma_color: float = 0.1,
) -> np.ndarray:
    """使用 Serial Numba JIT 对 RGB float32 图像执行双边滤波。"""
    validate_image(image)
    if isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数")
    if radius < 0:
        raise ValueError("radius 不能小于 0")
    for name, sigma in (("sigma_space", sigma_space), ("sigma_color", sigma_color)):
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
            raise TypeError(f"{name} 必须是有限正数")
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"{name} 必须大于 0 且为有限值")
    if radius == 0:
        return image.copy()

    size = 2 * radius + 1
    spatial_weights = np.empty((size, size), dtype=np.float64)
    for row_index, dy in enumerate(range(-radius, radius + 1)):
        for column_index, dx in enumerate(range(-radius, radius + 1)):
            scaled_distance = math.hypot(dy, dx) / sigma_space
            spatial_weights[row_index, column_index] = math.exp(
                -0.5 * scaled_distance * scaled_distance
            )

    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    return _bilateral_filter_numba_kernel(
        image,
        padded,
        spatial_weights,
        float(sigma_color),
    )
