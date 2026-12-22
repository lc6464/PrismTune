"""根据统一图像参数执行固定顺序的全局图像处理"""

import numpy as np

from ..models.parameters import ImageParameters
from .algorithms import (
    adjust_contrast,
    adjust_exposure,
    adjust_gamma,
    adjust_saturation,
    adjust_white_balance,
    bilateral_filter,
    unsharp_mask,
    validate_bilateral_parameters,
    validate_contrast_parameters,
    validate_exposure_parameters,
    validate_gamma_parameters,
    validate_saturation_parameters,
    validate_unsharp_parameters,
    validate_white_balance_parameters,
)
from .core import validate_image, validate_rgb_array

# 降噪和锐化的强度映射采用初始值，后续根据图像实验校准
# 双边滤波的邻域半径和空间标准差，单位为像素
_DENOISE_RADIUS = 2
_DENOISE_SIGMA_SPACE = 2.0
# 降噪强度按比例映射到颜色标准差，为极小的正强度保留下限
_DENOISE_SIGMA_COLOR_SCALE = 0.2
_DENOISE_SIGMA_COLOR_FLOOR = 0.001
# USM 使用固定的高斯模糊尺度，锐化强度决定细节叠加倍率
_SHARPEN_SIGMA = 1.0
_SHARPEN_AMOUNT_SCALE = 2.0


def _map_detail_strengths(parameters: ImageParameters) -> tuple[float, float]:
    """将降噪与锐化强度映射为双边滤波的颜色标准差和 USM 细节倍率"""
    denoise_sigma_color = max(
        _DENOISE_SIGMA_COLOR_FLOOR,
        _DENOISE_SIGMA_COLOR_SCALE * parameters.denoising,
    )
    sharpen_amount = _SHARPEN_AMOUNT_SCALE * parameters.sharpening
    return denoise_sigma_color, sharpen_amount


def apply_adjustments_in_place(
    working_image: np.ndarray,
    parameters: ImageParameters,
) -> np.ndarray:
    """在工作图上原地应用调节参数，返回裁剪前的结果

    调用方提供已校验的参数和可写的 (H, W, 3) float32 sRGB 编码数组。
    启用的调节按与 render_image 相同的顺序执行，结果写回 working_image。
    分阶段处理时允许传入越界中间值，便于建议管线评估最终裁剪比例。
    """
    denoise_sigma_color, sharpen_amount = _map_detail_strengths(parameters)
    return _run_pipeline(working_image, parameters, denoise_sigma_color, sharpen_amount)


def _run_pipeline(
    working_image: np.ndarray,
    parameters: ImageParameters,
    denoise_sigma_color: float,
    sharpen_amount: float,
) -> np.ndarray:
    """使用已映射的滤波参数，按固定顺序将各项调节写回工作图"""
    # 先校正通道增益，再按校正后的颜色距离降噪
    if (parameters.red_gain, parameters.green_gain, parameters.blue_gain) != (1, 1, 1):
        working_image = adjust_white_balance(
            working_image,
            red_gain=parameters.red_gain,
            green_gain=parameters.green_gain,
            blue_gain=parameters.blue_gain,
            output_buffer=working_image,
            validate=False,
        )

    # 在色调变换放大暗部噪声前执行双边滤波
    if parameters.denoising > 0.0:
        working_image = bilateral_filter(
            working_image,
            radius=_DENOISE_RADIUS,
            sigma_space=_DENOISE_SIGMA_SPACE,
            sigma_color=denoise_sigma_color,
            output_buffer=working_image,
            validate=False,
        )

    # 先调整曝光，再通过 Gamma 改变中间调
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

    # 对比度作用于色调变换后的通道值，保留越界值供后续处理
    if parameters.contrast != 0.0:
        working_image = adjust_contrast(
            working_image,
            contrast=parameters.contrast,
            output_buffer=working_image,
            validate=False,
        )

    # 对比度会改变通道间距，饱和度以调整后的加权灰度为基准
    if parameters.saturation != 1.0:
        working_image = adjust_saturation(
            working_image,
            saturation=parameters.saturation,
            output_buffer=working_image,
            validate=False,
        )

    # 从调节后的画面提取细节并锐化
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
    source: np.ndarray,
    parameters: ImageParameters,
    *,
    validate_input: bool = True,
    in_place: bool = False,
) -> np.ndarray:
    """按统一参数依次进行白平衡、降噪、曝光、Gamma、对比度、饱和度和锐化，返回标准图像

    输入为范围 [0, 1] 的 (H, W, 3) float32 sRGB 编码图像。
    validate_input 默认校验源图，关闭时由调用方保证源图符合上述约定。
    默认返回独立数组，所有阶段关闭时返回原图副本。
    仅当调用方独占可写源图时，才可传入 in_place=True 将结果写回源图。
    降噪强度映射到颜色尺度，锐化强度映射到细节倍率。两项强度均以 0 表示关闭。
    中间越界值保留至全部调节结束，再校验有限性并统一裁剪。
    """
    # 校验统一参数快照，model_copy 的更新也在此处重新校验
    if not isinstance(parameters, ImageParameters):
        raise TypeError("parameters 必须是 ImageParameters")
    if not isinstance(in_place, bool):
        raise TypeError("in_place 必须是 bool")
    parameters = ImageParameters.model_validate(parameters.model_dump())

    # 在图像扫描与分配前完成强度映射及各启用阶段的参数校验
    denoise_sigma_color, sharpen_amount = _map_detail_strengths(parameters)
    validate_white_balance_parameters(
        parameters.red_gain, parameters.green_gain, parameters.blue_gain
    )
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
    if parameters.saturation != 1.0:
        validate_saturation_parameters(parameters.saturation)
    if parameters.sharpening > 0.0:
        validate_unsharp_parameters(_SHARPEN_SIGMA, sharpen_amount)

    if in_place:
        if not isinstance(source, np.ndarray):
            raise TypeError("原地渲染要求输入为 numpy.ndarray")
        if not source.flags.writeable:
            raise ValueError("in_place=True 要求输入数组可写")

    # 已校验的预览源图可跳过整图扫描
    if validate_input:
        validate_image(source)

    # 预览保留源图，导出可复用本次独占的解码数组
    working_image = source if in_place else source.copy()
    working_image = _run_pipeline(
        working_image, parameters, denoise_sigma_color, sharpen_amount
    )

    # 检查最终结果的有限性和布局，再统一裁剪
    validate_rgb_array(working_image)
    np.clip(working_image, 0.0, 1.0, out=working_image)
    return working_image
