"""sRGB 编码图像的全局线性对比度调节"""

import math

import numpy as np

from ..core.validation import (
    is_same_buffer,
    validate_buffer_overlap,
    validate_image_buffer,
    validate_rgb_array,
)

# 对比度参数 [-1, 1] 线性映射到以中灰 0.5 为支点的倍率 [0.5, 1.5]
_CONTRAST_PIVOT = np.float32(0.5)
_CONTRAST_SCALE = 0.5


def validate_contrast_parameters(contrast: float) -> None:
    """校验全局对比度调节参数"""
    if isinstance(contrast, bool) or not isinstance(contrast, (int, float)):
        raise TypeError("contrast 必须是有限数值")
    if not math.isfinite(contrast) or contrast < -1.0 or contrast > 1.0:
        raise ValueError("contrast 必须位于 [-1.0, 1.0]")


def adjust_contrast(
    image: np.ndarray,
    contrast: float = 0.0,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """对 sRGB 编码图像进行以 0.5 为支点的线性对比度调节

    image 为有限的 (H, W, 3) float32 sRGB 编码数组，允许包含越界中间值。
    contrast 位于 [-1.0, 1.0]，0 为中性值，正值增强对比度，负值降低对比度。
    三个通道与支点的距离按同一倍率缩放，通道间的差值也随之变化。
    后续饱和度调节需考虑对比度带来的色彩变化。
    输出保留中间越界值，由渲染管线末尾统一校验并裁剪。
    output_buffer 缺省时创建新数组，指定时须为同形状的可写 float32 数组。
    输出缓冲区可与 image 完全重合或相互独立，函数返回实际写入的数组。
    validate 默认校验参数、图像和缓冲区，关闭时由调用方保证这些输入有效。
    """
    # 先校验对比度，再检查图像和输出缓冲区的重叠范围
    if validate:
        validate_contrast_parameters(contrast)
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

    if output_buffer is None:
        output_buffer = np.empty_like(image)

    # 中性参数只需为独立的输出缓冲区复制输入
    if contrast == 0.0:
        if not is_same_buffer(output_buffer, image):
            np.copyto(output_buffer, image)
        return output_buffer

    # 原地执行 0.5 + (1 + 0.5 * contrast) * (image - 0.5)，避免额外整图临时数组
    factor = np.float32(1.0 + _CONTRAST_SCALE * contrast)
    np.subtract(image, _CONTRAST_PIVOT, out=output_buffer)
    np.multiply(output_buffer, factor, out=output_buffer)
    np.add(output_buffer, _CONTRAST_PIVOT, out=output_buffer)
    return output_buffer
