"""全局图像调节算法

图像处理函数接受有限的 RGB float32 中间数组，保留可能超出 [0, 1] 的计算结果。
调节入口默认校验输入并创建独立结果，output_buffer 可指定同形状可写输出数组，也可传入输入数组进行原位处理；
validate=False 由调用方保证参数、图像和缓冲区有效。
各算法参数校验方法供管线在处理前集中调用。
完整管线在全部调节结束后使用 validate_rgb_array 检查有限性，
再统一裁剪到 [0, 1]，将同一份最终图像交给指标计算及预览、导出编码。
所有调节关闭时也应执行该输出收尾；指标和保存入口继续使用严格图像校验。
"""

from .bilateral import bilateral_filter, validate_bilateral_parameters
from .gaussian import gaussian_blur, gaussian_kernel_1d, validate_gaussian_parameters
from .tone import (
    adjust_exposure,
    adjust_gamma,
    validate_exposure_parameters,
    validate_gamma_parameters,
)
from .unsharp import unsharp_mask, validate_unsharp_parameters

__all__ = [
    "adjust_exposure",
    "adjust_gamma",
    "bilateral_filter",
    "gaussian_blur",
    "gaussian_kernel_1d",
    "unsharp_mask",
    "validate_bilateral_parameters",
    "validate_exposure_parameters",
    "validate_gamma_parameters",
    "validate_gaussian_parameters",
    "validate_unsharp_parameters",
]
