"""RGB 与加权灰度图像的格式和数值校验"""

import numpy as np


def validate_rgb_array(image: np.ndarray) -> None:
    """校验 RGB 计算数组的格式和数值有限性

    数组采用 RGB 通道顺序、float32 类型和 (H, W, 3) 形状，高和宽均大于零。
    允许包含 [0, 1] 之外的有限中间计算值。
    """
    # 检查数组类型、RGB 布局和图像尺寸
    if not isinstance(image, np.ndarray):
        raise TypeError("image 必须是 numpy.ndarray")
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image 的形状必须为 (H, W, 3)，通道顺序为 RGB")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image 的高度和宽度必须大于 0")

    # 检查通道数据类型和数值有限性
    if image.dtype != np.float32:
        raise ValueError("image 的 dtype 必须为 numpy.float32")
    if not np.isfinite(image).all():
        raise ValueError("image 不能包含 NaN 或 Inf")


def validate_image(image: np.ndarray) -> None:
    """校验标准图像的 RGB 数组格式和 [0, 1] 数值范围"""
    # 校验数组格式和数值有限性
    validate_rgb_array(image)

    # 检查标准图像的数值范围
    if np.any(image < 0.0) or np.any(image > 1.0):
        raise ValueError("image 的值必须位于 [0.0, 1.0] 范围内")


def validate_luma_image(luma: np.ndarray) -> None:
    """校验非空二维 float32 加权灰度图及其 [0, 1] 有限数值范围"""
    # 检查加权灰度图的数组类型、布局和尺寸
    if not isinstance(luma, np.ndarray):
        raise TypeError("luma 必须是 numpy.ndarray")
    if luma.ndim != 2 or 0 in luma.shape:
        raise ValueError("luma 的形状必须为非空 (H, W)")
    if luma.dtype != np.float32:
        raise ValueError("luma 的 dtype 必须为 numpy.float32")

    # 检查灰度数值有限性和标准范围
    if not np.isfinite(luma).all():
        raise ValueError("luma 不能包含 NaN 或 Inf")
    if np.any(luma < 0.0) or np.any(luma > 1.0):
        raise ValueError("luma 的值必须位于 [0.0, 1.0] 范围内")
