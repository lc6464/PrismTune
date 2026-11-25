"""基于空间距离和 RGB 颜色距离的双边滤波

对中心像素 p，将邻域像素 q 按空间权重和颜色权重的乘积进行归一化加权：
F(p) = sum(w_space(p, q) * w_color(p, q) * I(q)) / sum(w_space(p, q) * w_color(p, q))
空间权重随像素距离增大而减小，颜色权重随 RGB 差异增大而减小，以减少跨边缘混合。

Numba 内核按行并行，逐像素遍历邻域。
处理有限的 RGB float32 中间数组，保留 [0, 1] 之外的值。
最终裁剪由完整管线的输出边界承担。

参考：https://en.wikipedia.org/wiki/Bilateral_filter
"""

import math

import numpy as np
from numba import njit, prange

from ..core.validation import validate_rgb_array


def _validate_filter_arguments(
    image: np.ndarray,
    radius: int,
    sigma_space: float,
    sigma_color: float,
) -> None:
    validate_rgb_array(image)
    if isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数")
    if radius < 0:
        raise ValueError("radius 不能小于 0")
    for name, sigma in (("sigma_space", sigma_space), ("sigma_color", sigma_color)):
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
            raise TypeError(f"{name} 必须是数字")
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"{name} 必须大于 0 且为有限值")


def _spatial_weights(radius: int, sigma_space: float) -> np.ndarray:
    size = 2 * radius + 1
    spatial_weights = np.empty((size, size), dtype=np.float64)
    for row_index, dy in enumerate(range(-radius, radius + 1)):
        for column_index, dx in enumerate(range(-radius, radius + 1)):
            scaled_distance = math.hypot(dy, dx) / sigma_space
            spatial_weights[row_index, column_index] = math.exp(
                -0.5 * scaled_distance * scaled_distance
            )
    return spatial_weights


def bilateral_filter(
    image: np.ndarray,
    radius: int = 2,
    sigma_space: float = 2.0,
    sigma_color: float = 0.1,
) -> np.ndarray:
    """对 RGB 中间数组执行手写 Numba 内核的双边滤波

    输入为有限的 (H, W, 3) float32 数组，允许数值超出 [0, 1]。
    radius 为像素邻域半径，sigma_space 为像素距离的标准差，
    sigma_color 为 RGB 颜色距离的标准差。
    邻域大小为 (2 * radius + 1) 的平方；增大 sigma_space 会扩大空间影响，
    增大 sigma_color 会减弱颜色差异对像素混合的抑制。
    返回同尺寸的独立 float32 加权结果，保留中间数值范围。
    """
    _validate_filter_arguments(image, radius, sigma_space, sigma_color)
    if radius == 0:
        return image.copy()

    spatial_weights = _spatial_weights(radius, sigma_space)

    # 沿空间轴镜像填充，为边界像素补齐邻域，保留 RGB 通道
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")

    # 由并行内核计算独立的 float32 加权结果
    return _bilateral_filter_kernel(
        image,
        padded,
        spatial_weights,
        float(sigma_color),
    )


# 小图（如 64×96）上并行调度开销大于计算收益，因此大图才明显更快
@njit(nogil=True, cache=True, parallel=True)
def _bilateral_filter_kernel(
    image: np.ndarray,
    padded: np.ndarray,
    spatial_weights: np.ndarray,
    sigma_color: float,
) -> np.ndarray:
    """逐像素计算双边加权结果，返回 float32 中间数组

    接收外层已校验的图像、镜像填充结果和空间权重。
    外层按行并行，每个像素独立累加其邻域的颜色与空间联合权重，
    再归一化得到三个颜色通道的输出。像素内部按固定顺序使用 float64 累计。
    """
    height, width, _ = image.shape
    size = spatial_weights.shape[0]
    output = np.empty(image.shape, dtype=np.float32)

    # 并行处理各行，每个像素使用独立的累加器并写入自己的输出位置
    for y in prange(height):
        for x in range(width):
            center_r = np.float64(image[y, x, 0])
            center_g = np.float64(image[y, x, 1])
            center_b = np.float64(image[y, x, 2])

            # 加权颜色及权重和以 float64 累计
            weighted_r = 0.0
            weighted_g = 0.0
            weighted_b = 0.0
            weight_sum = 0.0

            # 遍历填充图像中对应的邻域，读取各邻居的 RGB 值
            for row_index in range(size):
                for column_index in range(size):
                    neighbor_y = y + row_index
                    neighbor_x = x + column_index
                    neighbor_r = np.float64(padded[neighbor_y, neighbor_x, 0])
                    neighbor_g = np.float64(padded[neighbor_y, neighbor_x, 1])
                    neighbor_b = np.float64(padded[neighbor_y, neighbor_x, 2])

                    # 计算归一化 RGB 距离，再转换为颜色高斯权重
                    scaled_r = (neighbor_r - center_r) / sigma_color
                    scaled_g = (neighbor_g - center_g) / sigma_color
                    scaled_b = (neighbor_b - center_b) / sigma_color
                    distance_squared = (
                        scaled_r * scaled_r + scaled_g * scaled_g + scaled_b * scaled_b
                    )
                    range_weight = math.exp(-0.5 * distance_squared)

                    # 与预计算的空间权重相乘，累加三个通道的加权颜色
                    weight = spatial_weights[row_index, column_index] * range_weight

                    weighted_r += neighbor_r * weight
                    weighted_g += neighbor_g * weight
                    weighted_b += neighbor_b * weight
                    weight_sum += weight

            # 归一化三个颜色通道并保存中间结果
            output_r = weighted_r / weight_sum
            output_g = weighted_g / weight_sum
            output_b = weighted_b / weight_sum

            output[y, x, 0] = output_r
            output[y, x, 1] = output_g
            output[y, x, 2] = output_b

    return output
