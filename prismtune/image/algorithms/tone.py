"""sRGB 编码图像的曝光补偿与 Gamma 色调变换"""

import math

import numpy as np
from colour.models import eotf_inverse_sRGB, eotf_sRGB, gamma_function

from ..core.validation import validate_rgb_array


def adjust_exposure(image: np.ndarray, exposure: float = 0.0) -> np.ndarray:
    """在线性 sRGB 域按 2^exposure 进行曝光补偿

    输入为有限的 (H, W, 3) float32 sRGB 编码数组，允许包含越界中间值。
    exposure 以 EV 为单位，正值提亮，负值压暗，0 为中性值。
    使用 Colour 解码、线性缩放和重新编码，返回独立的 float32 编码数组。
    负值沿用 Colour 的 sRGB 传递函数扩展，高光越界值保留至管线最终裁剪。
    """
    # 校验曝光补偿值
    if isinstance(exposure, bool) or not isinstance(exposure, (int, float)):
        raise TypeError("exposure 必须是有限数值")
    if not math.isfinite(exposure):
        raise ValueError("exposure 必须是有限数值")

    # 校验输入数组，中性参数返回独立副本
    validate_rgb_array(image)
    if exposure == 0:
        return image.copy()

    # 解码为线性 sRGB，复用解码结果按 EV 缩放，再编码回 sRGB
    # Colour 的转换结果采用 float64，最终输出统一为 float32
    gain = math.exp2(exposure)
    with np.errstate(over="raise", invalid="raise"):
        linear_rgb = eotf_sRGB(image)
        np.multiply(linear_rgb, gain, out=linear_rgb)
        output = eotf_inverse_sRGB(linear_rgb).astype(np.float32)
    return output


def adjust_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """在 sRGB 编码域应用指数为 1/gamma 的 Gamma 色调调节

    输入为有限的 (H, W, 3) float32 sRGB 编码数组，允许包含越界中间值。
    gamma 为有限正数，中性值为 1；在 (0, 1) 内，增大 gamma 提亮，减小 gamma 压暗。
    使用 Colour 的镜像扩展计算 sign(x) * abs(x)^(1/gamma)，
    返回独立的 float32 编码数组，保留负值和高光越界值至管线最终裁剪。
    """
    # 校验 Gamma 调节值及其对应指数
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise TypeError("gamma 必须是有限正数")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma 必须大于 0 且为有限值")
    exponent = 1.0 / gamma
    if not math.isfinite(exponent):
        raise ValueError("gamma 过小，倒数超出有限数值范围")

    # 校验输入数组，中性参数返回独立副本
    validate_rgb_array(image)
    if gamma == 1:
        return image.copy()

    # 复用幂变换与负值镜像扩展，Gamma 调节与 sRGB 编解码分别执行
    with np.errstate(over="raise", invalid="raise"):
        output = gamma_function(
            image, exponent=exponent, negative_number_handling="Mirror"
        ).astype(np.float32)
    return output
