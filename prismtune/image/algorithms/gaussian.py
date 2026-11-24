"""自行生成高斯核并通过可分离卷积平滑 RGB 中间数组

高斯平滑提取图像的低频信息，为 USM 的高频细节提取提供基础。
二维高斯核可分解为水平核与垂直核的乘积，因此依次执行两次一维卷积，
即可得到二维平滑结果，并将每个像素的核计算量从平方级降为线性级。
镜像填充处理图像边界，卷积只沿空间轴进行，RGB 通道分别计算。
"""

import math

import numpy as np

from ..core.validation import validate_rgb_array


def gaussian_kernel_1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """生成归一化的一维高斯卷积核

    sigma 是以像素为单位的标准差，决定权重分布的宽度。
    radius 控制截断范围及核长度，默认取 ceil(3 * sigma)，核长度为 2 * radius + 1。
    在对称采样位置计算 exp(-x^2 / (2 * sigma^2))，再将权重和归一化为 1。
    """
    # 校验高斯尺度及截断半径，缺省半径取三个标准差向上取整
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

    # 生成从 -radius 到 radius 的对称采样位置，零点对应核中心
    positions = np.arange(-radius, radius + 1, dtype=np.float64)

    # 按高斯公式计算权重，再归一化；以 float64 生成，输出统一为 float32
    weights = np.exp(-(positions * positions) / (2.0 * sigma * sigma))
    weights /= weights.sum()
    return weights.astype(np.float32)


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """沿指定空间轴使用对称高斯核执行一维卷积

    axis=1 表示水平方向，axis=0 表示垂直方向。
    为每个核位置提取同尺寸窗口并加权累加，返回与输入独立的 float32 数组。
    镜像填充配合归一化核，使常量输入在图像边界处仍保持原值。
    """
    # 根据核半径确定补边宽度，为边界像素提供完整的卷积窗口
    radius = len(kernel) // 2
    # 只在当前空间轴两端镜像填充，另一个空间轴和 RGB 通道保持原样
    pad_width = (
        ((0, 0), (radius, radius), (0, 0))
        if axis == 1
        else ((radius, radius), (0, 0), (0, 0))
    )
    padded = np.pad(image, pad_width, mode="reflect") if radius else image

    # 逐个核位置提取整图窗口，累加该位置的加权贡献
    result = np.zeros_like(image, dtype=np.float32)
    for index, weight in enumerate(kernel):
        # 将核位置映射到填充数组中的窗口起点
        offset = index
        if axis == 1:
            window = padded[:, offset : offset + image.shape[1], :]
        else:
            window = padded[offset : offset + image.shape[0], :, :]
        result += window * weight
    return result


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """通过水平和垂直卷积平滑 RGB 中间数组

    输入为有限的 (H, W, 3) float32 数组，允许数值超出 [0, 1]。
    返回同尺寸的独立 float32 平滑结果，保留中间数值范围。
    最终图像的范围裁剪由调用方在完整处理链结束后执行。
    """
    # 校验 RGB 中间数组的格式和数值有限性
    validate_rgb_array(image)

    # 生成一维高斯核
    kernel = gaussian_kernel_1d(sigma)
    # 利用高斯核的可分离性，先水平平滑，再垂直平滑
    horizontal = _convolve_axis(image, kernel, axis=1)
    return _convolve_axis(horizontal, kernel, axis=0)
