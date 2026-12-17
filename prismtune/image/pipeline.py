"""根据统一图像参数执行固定顺序的全局图像处理"""

import numpy as np

from ..models.parameters import ImageParameters
from .algorithms import (
    adjust_contrast,
    adjust_exposure,
    adjust_gamma,
    bilateral_filter,
    unsharp_mask,
    validate_bilateral_parameters,
    validate_contrast_parameters,
    validate_exposure_parameters,
    validate_gamma_parameters,
    validate_unsharp_parameters,
)
from .core import validate_image, validate_rgb_array

# 降噪和锐化的初始映射，后续根据图像实验校准
_DENOISE_RADIUS = 2
_DENOISE_SIGMA_SPACE = 2.0
_DENOISE_SIGMA_COLOR_SCALE = 0.2
_DENOISE_SIGMA_COLOR_FLOOR = 0.001
_SHARPEN_SIGMA = 1.0
_SHARPEN_AMOUNT_SCALE = 2.0


def _stage_strengths(parameters: ImageParameters) -> tuple[float, float]:
    """将公开降噪与锐化强度映射为底层算法参数"""
    denoise_sigma_color = max(
        _DENOISE_SIGMA_COLOR_FLOOR,
        _DENOISE_SIGMA_COLOR_SCALE * parameters.denoising,
    )
    sharpen_amount = _SHARPEN_AMOUNT_SCALE * parameters.sharpening
    return denoise_sigma_color, sharpen_amount


def _apply_pipeline_stages(
    working_image: np.ndarray,
    parameters: ImageParameters,
) -> np.ndarray:
    """按固定顺序在工作图上原地执行所有已启用的处理阶段，保留中间越界值"""
    denoise_sigma_color, sharpen_amount = _stage_strengths(parameters)

    if parameters.denoising > 0.0:
        working_image = bilateral_filter(
            working_image,
            radius=_DENOISE_RADIUS,
            sigma_space=_DENOISE_SIGMA_SPACE,
            sigma_color=denoise_sigma_color,
            output_buffer=working_image,
            validate=False,
        )

    if parameters.exposure != 0.0:
        working_image = adjust_exposure(
            working_image,
            exposure=parameters.exposure,
            output_buffer=working_image,
            validate=False,
        )

    if parameters.gamma != 1.0:
        working_image = adjust_gamma(
            working_image,
            gamma=parameters.gamma,
            output_buffer=working_image,
            validate=False,
        )

    if parameters.contrast != 0.0:
        working_image = adjust_contrast(
            working_image,
            contrast=parameters.contrast,
            output_buffer=working_image,
            validate=False,
        )

    if parameters.sharpening > 0.0:
        working_image = unsharp_mask(
            working_image,
            sigma=_SHARPEN_SIGMA,
            amount=sharpen_amount,
            output_buffer=working_image,
            validate=False,
        )
    return working_image


def render_image(
    source: np.ndarray, parameters: ImageParameters, *, validate_input: bool = True
) -> np.ndarray:
    """按统一参数依次进行降噪、曝光、Gamma、对比度和锐化，返回标准图像

    输入为范围 [0, 1] 的 (H, W, 3) float32 sRGB 编码图像。
    validate_input 默认校验源图，关闭时由调用方保证源图符合上述约定。
    每次从源图重新处理，返回独立数组，所有阶段关闭时返回原图副本。
    降噪强度映射到颜色尺度，锐化强度映射到细节倍率；0 表示关闭。
    中间越界值保留至全部调节结束，再校验有限性并统一裁剪。
    """
    # 校验统一参数快照，model_copy 的更新也在此处重新校验
    if not isinstance(parameters, ImageParameters):
        raise TypeError("parameters 必须是 ImageParameters")
    parameters = ImageParameters.model_validate(parameters.model_dump())

    # 在图像扫描与分配前完成强度映射及各启用阶段的参数校验
    denoise_sigma_color, sharpen_amount = _stage_strengths(parameters)
    if parameters.denoising > 0.0:
        validate_bilateral_parameters(
            _DENOISE_RADIUS, _DENOISE_SIGMA_SPACE, denoise_sigma_color
        )
    if parameters.exposure != 0.0:
        validate_exposure_parameters(parameters.exposure)
    if parameters.gamma != 1.0:
        validate_gamma_parameters(parameters.gamma)
    if parameters.contrast != 0.0:
        validate_contrast_parameters(parameters.contrast)
    if parameters.sharpening > 0.0:
        validate_unsharp_parameters(_SHARPEN_SIGMA, sharpen_amount)
    if validate_input:
        validate_image(source)

    # 原图只读，后续各阶段写回本次渲染独有的工作图
    working_image = source.copy()
    working_image = _apply_pipeline_stages(working_image, parameters)

    # 中间结果允许超出 [0, 1]；先检查有限性和布局，再统一裁剪
    validate_rgb_array(working_image)
    np.clip(working_image, 0.0, 1.0, out=working_image)
    return working_image
