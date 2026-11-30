"""自行生成高斯核并通过可分离卷积平滑 RGB 中间数组

高斯平滑提取图像的低频信息，为 USM 的高频细节提取提供基础。
二维高斯核可分解为水平核与垂直核的乘积，因此依次执行两次一维卷积，
即可得到二维平滑结果，并将每个像素的核计算量从平方级降为线性级。
镜像填充处理图像边界，卷积只沿空间轴进行，RGB 通道分别计算。
"""

import math

import numpy as np
from scipy import ndimage

from ..core.validation import (
    validate_buffer_overlap,
    validate_image_buffer,
    validate_rgb_array,
)


def validate_gaussian_parameters(sigma: float, radius: int | None = None) -> None:
    """校验高斯尺度和可选的截断半径"""
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError("sigma 必须是有限正数")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须大于 0 且为有限值")
    if radius is not None:
        if isinstance(radius, bool) or not isinstance(radius, int):
            raise TypeError("radius 必须是非负整数或 None")
        if radius < 0:
            raise ValueError("radius 不能小于 0")


def gaussian_kernel_1d(
    sigma: float, radius: int | None = None, *, validate: bool = True
) -> np.ndarray:
    """生成归一化的一维高斯卷积核

    sigma 是以像素为单位的标准差，决定权重分布的宽度。
    radius 控制截断范围及核长度，默认取 ceil(3 * sigma)，核长度为 2 * radius + 1。
    在对称采样位置计算 exp(-x^2 / (2 * sigma^2))，再将权重和归一化为 1。
    validate=True 时校验参数；False 时由调用方保证参数有效。
    """
    # 校验参数并确定截断半径
    if validate:
        validate_gaussian_parameters(sigma, radius)

    if radius is None:
        radius = math.ceil(3 * sigma)

    # 生成从 -radius 到 radius 的对称采样位置，零点对应核中心
    positions = np.arange(-radius, radius + 1, dtype=np.float64)

    # 计算各采样位置的高斯权重，先按 sigma 缩放以避免 sigma 平方下溢
    # 极小尺度下，远离中心的距离可溢出为无穷，其权重按 exp(-inf)=0 处理
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-0.5 * np.square(positions / sigma))

    # 归一化权重，输出统一为 float32
    weights /= weights.sum()
    return weights.astype(np.float32)


def gaussian_blur(
    image: np.ndarray,
    sigma: float,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """通过水平和垂直卷积平滑 RGB 中间数组

    输入为有限的 (H, W, 3) float32 数组，允许数值超出 [0, 1]。
    sigma 为像素尺度，平滑结果保留中间数值范围。
    output_buffer 缺省时创建新数组，指定时须为同形状可写 float32 数组，
    可与 image 完全重合进行原位处理，或使用内存独立的数组；返回实际输出数组。
    validate=True 时校验参数、图像和缓冲区；False 时由调用方保证这些前置条件。
    最终图像的范围裁剪由调用方在完整处理链结束后执行。
    """
    # 校验高斯尺度、RGB 中间数组和输出存储
    if validate:
        validate_gaussian_parameters(sigma)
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

    # 生成高斯核，准备承接两次卷积的输出数组
    kernel = gaussian_kernel_1d(sigma, validate=False)
    if output_buffer is None:
        output_buffer = np.empty_like(image)

    # 由 SciPy 管理卷积读取缓冲，RGB 通道分别处理
    ndimage.convolve1d(image, kernel, axis=1, output=output_buffer, mode="mirror")
    return ndimage.convolve1d(
        output_buffer, kernel, axis=0, output=output_buffer, mode="mirror"
    )
