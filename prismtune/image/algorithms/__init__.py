"""全局图像调节算法

图像调节函数接收有限的 (H, W, 3) float32 sRGB 编码数组，保留超出 [0, 1] 的中间值。
默认返回独立数组，也可通过 output_buffer 指定输出缓冲区或传入原数组进行原地处理。
各算法提供独立的参数校验函数，供管线在处理前集中调用。
调节函数默认校验参数、图像和缓冲区。设置 validate=False 时由调用方保证这些输入有效。
"""

from .bilateral import bilateral_filter, validate_bilateral_parameters
from .contrast import adjust_contrast, validate_contrast_parameters
from .gaussian import gaussian_blur, gaussian_kernel_1d, validate_gaussian_parameters
from .tone import (
    adjust_exposure,
    adjust_gamma,
    adjust_saturation,
    adjust_white_balance,
    validate_exposure_parameters,
    validate_gamma_parameters,
    validate_saturation_parameters,
    validate_white_balance_parameters,
)
from .unsharp import unsharp_mask, validate_unsharp_parameters

__all__ = [
    "adjust_contrast",
    "adjust_exposure",
    "adjust_gamma",
    "adjust_saturation",
    "adjust_white_balance",
    "bilateral_filter",
    "gaussian_blur",
    "gaussian_kernel_1d",
    "unsharp_mask",
    "validate_bilateral_parameters",
    "validate_contrast_parameters",
    "validate_exposure_parameters",
    "validate_gamma_parameters",
    "validate_gaussian_parameters",
    "validate_saturation_parameters",
    "validate_unsharp_parameters",
    "validate_white_balance_parameters",
]
