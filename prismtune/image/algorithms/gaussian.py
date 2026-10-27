"""基于一维卷积核的可分离 Gaussian Blur。
    unsharp mask 算法的核心基础。
    主要功能：
        把原图进行 Gaussian Blur（高斯模糊），得到一个“低频版本”的图像。
    核心实现算法：
        1. 生成归一化的一维 Gaussian Kernel
        2. 沿水平和垂直方向卷积图像，使用 reflect padding 保留边界值
        3. 返回独立的 float32 数组，不修改输入
"""

import math

import numpy as np

# 使用约束好的参数
from ..core.validation import validate_image


def gaussian_kernel_1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """生成归一化的一维 Gaussian Kernel，
        离中心越近，权重越大。默认截断半径为 ceil(3*sigma)。
    """
    # sigma: 决定了高斯函数的宽度，sigma 越大，模糊效果越明显
    # radius: 决定了卷积核的大小，radius 越大，卷积核越宽，模糊效果越明显
    # 校验 sigma 和 radius 的有效性
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError("sigma 必须是有限正数")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须大于 0 且为有限值")
    if radius is None:
        radius = math.ceil(3 * sigma)
    elif isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数或 None")
    if radius < 0:
        raise ValueError("radius 不能小于 0")
    
    # 生成一维 Gaussian Kernel
    # 位置范围 [-radius, radius]，计算对应的权重
    # positions: 代表每一个kernel 元素距离中心的距离
    positions = np.arange(-radius, radius + 1, dtype=np.float64)
    # guassian 函数公式: exp(-x^2 / (2*sigma^2))
    weights = np.exp(-(positions * positions) / (2.0 * sigma * sigma))
    weights /= weights.sum()
    return weights.astype(np.float32)


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """沿指定空间轴卷积；reflect padding 保留常量图像的边界值。
    返回一张沿某个方向已经模糊过的图像，独立于输入图像。"""
    # 算kernel的半径，决定了卷积时需要在图像边界外补多少行/列
    radius = len(kernel) // 2
    # 根据卷积轴决定补边的方式，axis=1表示水平卷积，axis=0表示垂直卷积
    pad_width = ((0, 0), (radius, radius), (0, 0)) if axis == 1 else (
        (radius, radius), (0, 0), (0, 0)
    )
    padded = np.pad(image, pad_width, mode="reflect") if radius else image
    result = np.zeros_like(image, dtype=np.float32)
    for index, weight in enumerate(kernel):
        # 计算卷积窗口的偏移量
        offset = index
        if axis == 1:
            window = padded[:, offset : offset + image.shape[1], :]
        else:
            window = padded[offset : offset + image.shape[0], :, :]
        result += window * weight
    return result


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """以水平和垂直一维卷积执行 RGB 图像 Gaussian Blur。

    输入按 Image Core 约定校验；返回独立的 float32 数组，不修改输入。
    """
    # 校验输入图像
    validate_image(image)
    # 生成kernel
    kernel = gaussian_kernel_1d(sigma)
    # 先水平卷积，再垂直卷积，得到最终模糊图像
    horizontal = _convolve_axis(image, kernel, axis=1)
    return _convolve_axis(horizontal, kernel, axis=0)
