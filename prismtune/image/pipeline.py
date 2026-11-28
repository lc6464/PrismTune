"""根据统一图像参数执行固定顺序的全局图像处理"""

import numpy as np

from ..models.parameters import ImageParameters
from .algorithms import adjust_exposure, adjust_gamma, bilateral_filter, unsharp_mask
from .core import validate_image, validate_rgb_array

# 降噪和锐化的初始映射，后续根据图像实验校准
_DENOISE_RADIUS = 2
_DENOISE_SIGMA_SPACE = 2.0
_DENOISE_SIGMA_COLOR_SCALE = 0.2
_DENOISE_SIGMA_COLOR_FLOOR = 0.001
_SHARPEN_SIGMA = 1.0
_SHARPEN_AMOUNT_SCALE = 2.0


def render_image(source: np.ndarray, parameters: ImageParameters) -> np.ndarray:
    """按统一参数依次进行降噪、曝光、Gamma 和锐化，返回标准图像

    输入为范围 [0, 1] 的 (H, W, 3) float32 sRGB 编码图像。
    每次从源图重新处理，返回独立数组，所有阶段关闭时返回原图副本。
    降噪强度映射到颜色尺度，锐化强度映射到细节倍率；0 表示关闭。
    中间越界值保留至全部调节结束，再校验有限性并统一裁剪。
    """
    # 校验参数模型和标准源图
    if not isinstance(parameters, ImageParameters):
        raise TypeError("parameters 必须是 ImageParameters")
    validate_image(source)

    # 各阶段可能返回新数组，但这里先复制一次，保证任何情况下都不改动 source
    result = source.copy()

    # 按用户强度映射双边滤波颜色尺度，正强度保留原有最小尺度
    if parameters.denoising > 0.0:
        result = bilateral_filter(
            result,
            radius=_DENOISE_RADIUS,
            sigma_space=_DENOISE_SIGMA_SPACE,
            sigma_color=max(
                _DENOISE_SIGMA_COLOR_FLOOR,
                _DENOISE_SIGMA_COLOR_SCALE * parameters.denoising,
            ),
        )

    # 先在线性域调整曝光，再在编码域调整 Gamma
    if parameters.exposure != 0.0:
        result = adjust_exposure(result, exposure=parameters.exposure)

    if parameters.gamma != 1.0:
        result = adjust_gamma(result, gamma=parameters.gamma)

    # 根据参数决定是否执行 Unsharp Mask 锐化
    if parameters.sharpening > 0.0:
        result = unsharp_mask(
            result,
            sigma=_SHARPEN_SIGMA,
            amount=_SHARPEN_AMOUNT_SCALE * parameters.sharpening,
        )

    # 中间结果允许超出 [0, 1]；先检查有限性和布局，再统一裁剪
    validate_rgb_array(result)
    np.clip(result, 0.0, 1.0, out=result)
    validate_image(result)
    return result
