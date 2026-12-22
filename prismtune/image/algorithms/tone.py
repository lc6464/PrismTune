"""sRGB 编码图像的色调与颜色调节"""

import math

import numpy as np
from numba import jit, prange

from ..core import copy_image, prepare_output_buffer
from ..core.luminance import LUMINANCE_WEIGHTS

# 沿用 Colour 的 sRGB 分段点，编码域阈值由线性域阈值换算
_LINEAR_THRESHOLD = 0.0031308
_ENCODED_THRESHOLD = 12.92 * _LINEAR_THRESHOLD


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


@jit(nogil=True, cache=True, parallel=True)
def _apply_linear_gain(
    image: np.ndarray,
    gains: tuple[float, float, float],
    output_buffer: np.ndarray,
) -> np.ndarray:
    """按行并行应用线性 RGB 增益，曝光补偿时三个通道使用同一倍率

    每个通道以 float64 完成 sRGB 解码、缩放和编码，写回时转换为 float32。
    负值沿用传递函数的线性段，越界高光仍可由后续调节恢复。
    """
    overflow_count = 0
    for y in prange(image.shape[0]):
        for x in range(image.shape[1]):
            for channel in range(3):
                value = np.float64(image[y, x, channel])
                if value <= _ENCODED_THRESHOLD:
                    linear = value / 12.92
                else:
                    linear = ((value + 0.055) / 1.055) ** 2.4

                linear *= gains[channel]
                if linear <= _LINEAR_THRESHOLD:
                    encoded = linear * 12.92
                else:
                    encoded = 1.055 * linear ** (1.0 / 2.4) - 0.055

                result = np.float32(encoded)
                output_buffer[y, x, channel] = result
                overflow_count += int(not math.isfinite(result))

    # 在并行循环外统一报告溢出，避免额外扫描整幅图像
    if overflow_count > 0:
        raise FloatingPointError("线性增益调节结果超出 float32 有限范围")
    return output_buffer


@jit(nogil=True, cache=True, parallel=True)
def _apply_gamma(
    image: np.ndarray, exponent: float, output_buffer: np.ndarray
) -> np.ndarray:
    """按行计算带符号的幂函数，保持 Colour 的镜像负值扩展"""
    overflow_count = 0
    for y in prange(image.shape[0]):
        for x in range(image.shape[1]):
            for channel in range(3):
                value = np.float64(image[y, x, channel])
                result = np.float32(math.copysign(abs(value) ** exponent, value))
                output_buffer[y, x, channel] = result
                overflow_count += int(not math.isfinite(result))

    if overflow_count:
        raise FloatingPointError("Gamma 调节结果超出 float32 有限范围")
    return output_buffer


@jit(nogil=True, cache=True, parallel=True)
def _apply_saturation(
    image: np.ndarray, saturation: np.float32, output_buffer: np.ndarray
) -> np.ndarray:
    """按像素缩放各通道与加权灰度的差值，复用灰度转换的通道权重"""
    for y in prange(image.shape[0]):
        for x in range(image.shape[1]):
            # 原地处理时须在覆盖任何通道前算出该像素的加权灰度 Y′
            luma = (
                image[y, x, 0] * LUMINANCE_WEIGHTS[0]
                + image[y, x, 1] * LUMINANCE_WEIGHTS[1]
                + image[y, x, 2] * LUMINANCE_WEIGHTS[2]
            )
            for channel in range(3):
                value = image[y, x, channel]
                # 零倍率直接写灰度，避免极端越界输入在求差时溢出
                output_buffer[y, x, channel] = (
                    luma if saturation == 0 else luma + saturation * (value - luma)
                )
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

    # 统一整数与浮点实参的类型，与曝光补偿共用同一个编译签名
    gains = (float(red_gain), float(green_gain), float(blue_gain))
    return _apply_linear_gain(image, gains, output_buffer)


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

    return _apply_saturation(image, np.float32(saturation), output_buffer)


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
    将图像解码到线性 sRGB 域，乘以 2^exposure 后重新编码。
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

    gain = math.exp2(exposure)
    return _apply_linear_gain(image, (gain, gain, gain), output_buffer)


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
    在 sRGB 编码域计算 sign(x) * abs(x)^(1/gamma)，保留负值和高光越界值。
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

    return _apply_gamma(image, 1.0 / gamma, output_buffer)
