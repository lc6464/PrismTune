"""sRGB 图像的加权灰度与线性相对亮度转换"""

import numpy as np
from colour import RGB_COLOURSPACES
from colour.models import eotf_sRGB

from .validation import validate_image

# 从线性 sRGB -> XYZ 矩阵取 Y 行，灰度、相对亮度与饱和度调节共用通道权重
LUMINANCE_WEIGHTS = RGB_COLOURSPACES["sRGB"].matrix_RGB_to_XYZ[1].astype(np.float32)
LUMINANCE_WEIGHTS.flags.writeable = False


def srgb_to_luma(image: np.ndarray, *, validate: bool = True) -> np.ndarray:
    """将 sRGB 编码图像转换为加权灰度图

    输入为形状 (H, W, 3)、范围 [0, 1] 的 float32 sRGB 编码数组。
    直接按 sRGB 亮度权重对编码后的通道值加权，
    输出形状 (H, W)、范围 [0, 1] 的 float32 编码域灰度图。
    validate 默认校验标准图像，关闭时由调用方保证输入有效。
    """
    if validate:
        validate_image(image)

    # 直接对 sRGB 编码通道加权，计算灰度图
    return np.matmul(image, LUMINANCE_WEIGHTS)


def srgb_to_luminance(image: np.ndarray, *, validate: bool = True) -> np.ndarray:
    """将 sRGB 编码图像转换为线性相对亮度图

    输入为形状 (H, W, 3)、范围 [0, 1] 的 float32 sRGB 编码数组。
    先通过标准 sRGB 传递函数解码为线性 sRGB，再按亮度权重加权，
    输出形状 (H, W)、范围 [0, 1] 的 float32 线性相对亮度图。
    validate 默认校验标准图像，关闭时由调用方保证输入有效。
    """
    if validate:
        validate_image(image)

    # 使用标准 sRGB 传递函数将输入解码为线性 sRGB
    linear_rgb = eotf_sRGB(image)
    # 对线性 sRGB 通道加权，计算线性相对亮度图
    return np.matmul(linear_rgb, LUMINANCE_WEIGHTS).astype(np.float32)
