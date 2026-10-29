"""基于 RGB 颜色距离与空间距离的双边滤波。
    对于中心像素，双边滤波公式为：
    F(x, y) = Σ(w_s(i, j) * w_c(i, j) * I(x + i, y + j)) / Σ(w_s(i, j) * w_c(i, j))
    其中，w_s 是空间权重，w_c 是颜色权重，I 是输入图像。
    该实现使用了 numpy 的向量化操作，避免了 Python 层的循环，从而提高了性能。
    参考：
    - https://en.wikipedia.org/wiki/Bilateral_filter
    - https://en.wikipedia.org/wiki/Edge-preserving_smoothing
    - https://en.wikipedia.org/wiki/Non-linear_filter"""

import math

import numpy as np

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
