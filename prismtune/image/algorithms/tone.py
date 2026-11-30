"""sRGB 编码图像的曝光补偿与 Gamma 色调变换"""

import math

import numpy as np
from colour.models import eotf_inverse_sRGB, eotf_sRGB, gamma_function

from ..core.validation import (
    is_same_buffer,
    validate_buffer_overlap,
    validate_image_buffer,
    validate_rgb_array,
)

# Colour 转换保留 float64 计算精度，按行分块限制其临时数组规模
_TRANSFORM_BLOCK_PIXELS = 65_536


def validate_exposure_parameters(exposure: float) -> None:
    """校验以 EV 为单位的有限曝光补偿值"""
    # 校验曝光补偿值
    if isinstance(exposure, bool) or not isinstance(exposure, (int, float)):
        raise TypeError("exposure 必须是有限数值")
    if not math.isfinite(exposure):
        raise ValueError("exposure 必须是有限数值")


def validate_gamma_parameters(gamma: float) -> None:
    """校验正 Gamma 值及其倒数的有限性"""
    # 校验 Gamma 调节值及其对应指数
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise TypeError("gamma 必须是有限正数")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma 必须大于 0 且为有限值")
    exponent = 1.0 / gamma
    if not math.isfinite(exponent):
        raise ValueError("gamma 过小，倒数超出有限数值范围")


def adjust_exposure(
    image: np.ndarray,
    exposure: float = 0.0,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """在线性 sRGB 域按 2^exposure 进行曝光补偿

    image 为有限的 (H, W, 3) float32 sRGB 编码数组，允许包含越界中间值。
    exposure 以 EV 为单位，正值提亮，负值压暗，0 为中性值。
    使用 Colour 解码、线性缩放和重新编码，负值沿用其 sRGB 传递函数扩展。
    output_buffer 缺省时创建新数组，指定时须为同形状可写 float32 数组，
    可与 image 完全重合进行原位处理，或使用内存独立的数组；返回实际输出数组。
    validate=True 时校验参数、图像和缓冲区；False 时由调用方保证这些前置条件。
    高光越界值保留至管线最终裁剪。
    """
    # 校验曝光参数、RGB 中间数组和输出存储
    if validate:
        validate_exposure_parameters(exposure)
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

    # 准备输出，中性曝光直接复制输入
    if output_buffer is None:
        output_buffer = np.empty_like(image)
    if exposure == 0:
        if not is_same_buffer(output_buffer, image):
            np.copyto(output_buffer, image)
        return output_buffer

    gain = math.exp2(exposure)
    block_rows = max(1, _TRANSFORM_BLOCK_PIXELS // image.shape[1])
    # 每块独立解码、缩放、编码，完成后即可覆盖对应输入行
    with np.errstate(over="raise", invalid="raise"):
        for start_row in range(0, image.shape[0], block_rows):
            image_block = image[start_row : start_row + block_rows]
            linear_rgb = eotf_sRGB(image_block)
            np.multiply(linear_rgb, gain, out=linear_rgb)
            output_buffer[start_row : start_row + block_rows] = eotf_inverse_sRGB(
                linear_rgb
            ).astype(np.float32)
    return output_buffer


def adjust_gamma(
    image: np.ndarray,
    gamma: float = 1.0,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """在 sRGB 编码域应用指数为 1/gamma 的 Gamma 色调调节

    image 为有限的 (H, W, 3) float32 sRGB 编码数组，允许包含越界中间值。
    gamma 为有限正数，中性值为 1；在 (0, 1) 内，增大 gamma 提亮，减小 gamma 压暗。
    通过 Colour 计算 sign(x) * abs(x)^(1/gamma)，保留负值和高光越界值。
    output_buffer 缺省时创建新数组，指定时须为同形状可写 float32 数组，
    可与 image 完全重合进行原位处理，或使用内存独立的数组；返回实际输出数组。
    validate=True 时校验参数、图像和缓冲区；False 时由调用方保证这些前置条件。
    """
    # 校验 Gamma 及其倒数、RGB 中间数组和输出存储
    if validate:
        validate_gamma_parameters(gamma)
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

    # 准备输出，中性 Gamma 直接复制输入
    if output_buffer is None:
        output_buffer = np.empty_like(image)
    if gamma == 1:
        if not is_same_buffer(output_buffer, image):
            np.copyto(output_buffer, image)
        return output_buffer

    exponent = 1.0 / gamma
    block_rows = max(1, _TRANSFORM_BLOCK_PIXELS // image.shape[1])
    # 保留 Colour 的负值扩展和 float64 精度，缩小每次转换的临时数组
    with np.errstate(over="raise", invalid="raise"):
        for start_row in range(0, image.shape[0], block_rows):
            output_buffer[start_row : start_row + block_rows] = gamma_function(
                image[start_row : start_row + block_rows],
                exponent=exponent,
                negative_number_handling="Mirror",
            ).astype(np.float32)
    return output_buffer
