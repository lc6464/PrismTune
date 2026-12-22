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
from numba import jit, prange

from ..core.validation import (
    is_same_buffer,
    validate_buffer_overlap,
    validate_image_buffer,
    validate_rgb_array,
)


def validate_bilateral_parameters(
    radius: int, sigma_space: float, sigma_color: float
) -> None:
    """校验双边滤波的邻域半径与两类高斯尺度"""
    # 校验邻域半径和两类高斯尺度
    if isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数")
    if radius < 0:
        raise ValueError("radius 不能小于 0")
    for name, sigma in (("sigma_space", sigma_space), ("sigma_color", sigma_color)):
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
            raise TypeError(f"{name} 必须是有限正数")
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"{name} 必须大于 0 且为有限值")


def bilateral_filter(
    image: np.ndarray,
    radius: int = 2,
    sigma_space: float = 2.0,
    sigma_color: float = 0.1,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """通过空间和颜色距离联合加权，对 RGB 中间数组执行双边滤波

    image 为有限的 (H, W, 3) float32 数组，允许数值超出 [0, 1]。
    radius 为像素邻域半径，邻域边长为 2 * radius + 1。
    sigma_space、sigma_color 分别为空间和颜色距离的标准差；
    增大前者扩大空间影响，增大后者减弱颜色差异对像素混合的抑制。
    output_buffer 缺省时创建新数组，指定时须为同形状可写 float32 数组，
    可复用 image 进行原位处理，或使用内存独立的数组；返回实际输出数组。
    validate=True 时校验参数、图像和缓冲区；False 时由调用方保证这些前置条件。
    """
    # 在处理前校验参数、RGB 中间数组和调用方提供的输出存储
    if validate:
        validate_bilateral_parameters(radius, sigma_space, sigma_color)
        validate_rgb_array(image)
        if output_buffer is not None:
            validate_image_buffer("output_buffer", output_buffer, image.shape)
            validate_buffer_overlap(
                "image",
                image,
                "output_buffer",
                output_buffer,
                allow_exact_overlap=True,
            )

    # 准备输出，零半径直接复制输入
    if output_buffer is None:
        output_buffer = np.empty_like(image)
    if radius == 0:
        if not is_same_buffer(output_buffer, image):
            np.copyto(output_buffer, image)
        return output_buffer

    # 预计算每个邻域偏移的空间高斯权重，供整图共用
    kernel_size = 2 * radius + 1
    spatial_weights = np.empty((kernel_size, kernel_size), dtype=np.float64)
    for row_index, dy in enumerate(range(-radius, radius + 1)):
        for column_index, dx in enumerate(range(-radius, radius + 1)):
            scaled_distance = math.hypot(dy, dx) / sigma_space
            spatial_weights[row_index, column_index] = math.exp(
                -0.5 * scaled_distance * scaled_distance
            )

    # 填充结果独立保存全部读取像素，原位写入不会改变其他像素的邻域
    padded_image = np.pad(
        image, ((radius, radius), (radius, radius), (0, 0)), mode="reflect"
    )

    # 由并行内核将 float32 加权结果写入指定缓冲区
    return _bilateral_filter_kernel(
        padded_image,
        spatial_weights,
        float(sigma_color),
        output_buffer,
    )


# 基准对照 381c3a6：i7-13700H、内存 48GB、Numba 0.68.1、20 线程
# radius=2、sigma_space=2、sigma_color=0.1，六类 float32 RGB 图像各测三轮
# 1024x768 图像的函数耗时中位数约 35 ms，原 NumPy 约 1189 ms，更大的图片差异更显著
# 96x64 小图慢于原串行 JIT，存在并行调度开销
@jit(nogil=True, cache=True, parallel=True)
def _bilateral_filter_kernel(
    padded_image: np.ndarray,
    spatial_weights: np.ndarray,
    sigma_color: float,
    output_buffer: np.ndarray,
) -> np.ndarray:
    """逐像素计算双边加权结果，写入并返回 output_buffer

    padded_image 为外层准备的独立镜像填充快照，spatial_weights 为奇数阶空间权重。
    output_buffer 为原图尺寸的可写 RGB float32 数组，与 padded_image 内存独立。
    外层按行并行，每个像素独立累加其邻域的颜色与空间联合权重，
    再归一化得到三个颜色通道的输出。像素内部按固定顺序使用 float64 累计。
    """
    height, width, _ = output_buffer.shape
    kernel_size = spatial_weights.shape[0]
    # 奇数阶权重的中心索引也是原图像素在填充快照中的偏移
    radius = kernel_size // 2

    # 并行处理各行，每个像素使用独立的累加器并写入自己的输出位置
    for y in prange(height):
        for x in range(width):
            center_r = np.float64(padded_image[y + radius, x + radius, 0])
            center_g = np.float64(padded_image[y + radius, x + radius, 1])
            center_b = np.float64(padded_image[y + radius, x + radius, 2])

            # 加权颜色及权重和以 float64 累计
            weighted_r = 0.0
            weighted_g = 0.0
            weighted_b = 0.0
            weight_sum = 0.0

            # 遍历填充图像中对应的邻域，读取各邻居的 RGB 值
            for row_index in range(kernel_size):
                for column_index in range(kernel_size):
                    neighbor_r = np.float64(
                        padded_image[y + row_index, x + column_index, 0]
                    )
                    neighbor_g = np.float64(
                        padded_image[y + row_index, x + column_index, 1]
                    )
                    neighbor_b = np.float64(
                        padded_image[y + row_index, x + column_index, 2]
                    )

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

            output_buffer[y, x, 0] = output_r
            output_buffer[y, x, 1] = output_g
            output_buffer[y, x, 2] = output_b

    return output_buffer
