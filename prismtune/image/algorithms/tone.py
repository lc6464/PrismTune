"""sRGB 编码图像的色调与颜色调节"""

import math

import numpy as np
from colour.models import eotf_inverse_sRGB, eotf_sRGB, gamma_function

from ..core import copy_image, prepare_output_buffer, srgb_to_luma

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


def validate_white_balance_parameters(
    red_gain: float, green_gain: float, blue_gain: float
) -> None:
    """校验白平衡的三个线性通道增益"""
    for name, gain in (
        ("red_gain", red_gain),
        ("green_gain", green_gain),
        ("blue_gain", blue_gain),
    ):
        if isinstance(gain, bool) or not isinstance(gain, (int, float)):
            raise TypeError(f"{name} 必须是有限正数")
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError(f"{name} 必须大于 0 且为有限值")


def validate_saturation_parameters(saturation: float) -> None:
    """校验饱和度倍率"""
    if isinstance(saturation, bool) or not isinstance(saturation, (int, float)):
        raise TypeError("saturation 必须是有限非负数")
    if not math.isfinite(saturation) or saturation < 0:
        raise ValueError("saturation 必须非负且为有限值")


def _apply_linear_gain(
    image: np.ndarray,
    gain: float | tuple[float, float, float],
    output_buffer: np.ndarray,
) -> np.ndarray:
    """在线性 sRGB 域应用统一曝光倍率或按 RGB 顺序分别缩放三个通道"""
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


def adjust_white_balance(
    image: np.ndarray,
    red_gain: float = 1.0,
    green_gain: float = 1.0,
    blue_gain: float = 1.0,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """通过线性 RGB 通道增益调节白平衡

    三个增益均为正数，1 表示保留对应通道。增益同时影响画面亮度。
    输入与输出均为 sRGB 编码数组，保留高光越界值供后续曝光调节。
    output_buffer 缺省时返回独立数组，传入 image 可原地处理。
    validate 默认校验参数、图像和缓冲区，关闭时由调用方保证这些输入有效。
    """
    if validate:
        validate_white_balance_parameters(red_gain, green_gain, blue_gain)
    output_buffer = prepare_output_buffer(image, output_buffer, validate)
    if red_gain == green_gain == blue_gain == 1:
        return copy_image(image, output_buffer)

    return _apply_linear_gain(image, (red_gain, green_gain, blue_gain), output_buffer)


def adjust_saturation(
    image: np.ndarray,
    saturation: float = 1.0,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """在 sRGB 编码域缩放各通道相对加权灰度的偏差

    倍率 0 输出灰度图，1 保留原色，大于 1 时增强色彩。
    对比度已改变通道间距，倍率作用于调节后的画面，越界值留到管线末端裁剪。
    output_buffer 缺省时返回独立数组，传入 image 可原地处理。
    validate 默认校验参数、图像和缓冲区，关闭时由调用方保证这些输入有效。
    """
    if validate:
        validate_saturation_parameters(saturation)
    output_buffer = prepare_output_buffer(image, output_buffer, validate)
    if saturation == 1:
        return copy_image(image, output_buffer)

    # 覆盖输入前先计算整块的加权灰度 Y′，按通道广播 Y′ + s(C − Y′)
    block_rows = max(1, _TRANSFORM_BLOCK_PIXELS // image.shape[1])
    for start_row in range(0, image.shape[0], block_rows):
        rows = slice(start_row, start_row + block_rows)
        luma = srgb_to_luma(image[rows], validate=False)[..., None]
        block = output_buffer[rows]
        if saturation == 0:
            block[:] = luma
        else:
            np.subtract(image[rows], luma, out=block)
            np.multiply(block, saturation, out=block)
            np.add(block, luma, out=block)
    return output_buffer


def adjust_exposure(
    image: np.ndarray,
    exposure: float = 0.0,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """对 sRGB 编码图像进行曝光补偿

    image 为有限的 (H, W, 3) float32 sRGB 编码数组，允许包含越界中间值。
    exposure 以 EV 为单位，正值提亮，负值压暗，0 为中性值。
    使用 Colour 将图像解码到线性 sRGB 域，乘以 2^exposure 后重新编码。
    负值沿用 Colour 的 sRGB 传递函数扩展，输出保留高光越界值。
    output_buffer 缺省时创建新数组，指定时须为同形状的可写 float32 数组。
    输出缓冲区可与 image 完全重合或相互独立，函数返回实际写入的数组。
    validate 默认校验参数、图像和缓冲区，关闭时由调用方保证这些输入有效。
    """
    # 校验曝光参数、RGB 中间数组和输出存储
    if validate:
        validate_exposure_parameters(exposure)
    output_buffer = prepare_output_buffer(image, output_buffer, validate)
    if exposure == 0:
        return copy_image(image, output_buffer)

    return _apply_linear_gain(image, math.exp2(exposure), output_buffer)


def adjust_gamma(
    image: np.ndarray,
    gamma: float = 1.0,
    *,
    output_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """对 sRGB 编码图像进行 Gamma 色调调节

    image 为有限的 (H, W, 3) float32 sRGB 编码数组，允许包含越界中间值。
    gamma 为有限正数，中性值为 1。对 (0, 1) 内的通道值，增大 gamma 提亮，减小 gamma 压暗。
    在 sRGB 编码域通过 Colour 计算 sign(x) * abs(x)^(1/gamma)，保留负值和高光越界值。
    output_buffer 缺省时创建新数组，指定时须为同形状的可写 float32 数组。
    输出缓冲区可与 image 完全重合或相互独立，函数返回实际写入的数组。
    validate 默认校验参数、图像和缓冲区，关闭时由调用方保证这些输入有效。
    """
    # 校验 Gamma 及其倒数、RGB 中间数组和输出存储
    if validate:
        validate_gamma_parameters(gamma)
    output_buffer = prepare_output_buffer(image, output_buffer, validate)
    if gamma == 1:
        return copy_image(image, output_buffer)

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
