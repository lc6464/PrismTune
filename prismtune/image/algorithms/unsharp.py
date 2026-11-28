"""通过高斯低频分离提取细节的全局 Unsharp Mask 锐化"""

import math

import numpy as np

from ..core.validation import validate_rgb_array
from .gaussian import gaussian_blur


def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.0,
    amount: float = 0.5,
) -> np.ndarray:
    """将高频细节按强度叠加到 RGB 中间数组

    输入为有限的 (H, W, 3) float32 数组，允许数值超出 [0, 1]。
    sigma 是高斯平滑的像素尺度，amount 是细节增强倍率。
    返回同尺寸的独立 float32 结果，保留锐化产生的负值和高光越界值。
    完整管线应在全部处理结束后校验有限性并裁剪，再计算指标和编码。
    """
    # 校验高斯平滑尺度和细节增强倍率
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError("sigma 必须是有限正数")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须大于 0 且为有限值")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise TypeError("amount 必须是有限非负数")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("amount 必须大于或等于 0 且为有限值")

    # 校验 RGB 中间数组，中性强度返回独立副本
    validate_rgb_array(image)
    if amount == 0:
        return image.copy()

    # 计算高斯低频结果，复用其独立缓冲区保存后续细节与增强结果
    output = gaussian_blur(image, sigma)

    # 从原图减去低频结果，提取高频细节
    np.subtract(image, output, out=output)

    # 按强度叠加细节，返回保留中间数值范围的结果
    np.multiply(output, amount, out=output)
    np.add(image, output, out=output)
    return output
