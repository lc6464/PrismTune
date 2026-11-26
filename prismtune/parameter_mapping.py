"""将用户参数转换为图像执行参数。"""

from .image.render_params import DenoiseParams, RenderParams, SharpenParams
from .models.parameters import ImageParameters
from .parameter_limits import (
    MAPPED_DENOISE_RADIUS,
    MAPPED_DENOISE_SIGMA_COLOR_FLOOR,
    MAPPED_DENOISE_SIGMA_COLOR_SCALE,
    MAPPED_DENOISE_SIGMA_SPACE,
    MAPPED_SHARPEN_AMOUNT_SCALE,
    MAPPED_SHARPEN_SIGMA,
)


def to_render_params(parameters: ImageParameters) -> RenderParams:
    """将扁平用户参数映射为确定性的底层执行参数。

    降噪和锐化映射是第一阶段的初始策略，依据当前算法默认配置和安全边界，
    尚未经过真实图像实验校准。强度为零时使用关闭状态的默认参数，使中性用户
    参数的映射结果等于 ``RenderParams()``。
    """
    if not isinstance(parameters, ImageParameters):
        raise TypeError("parameters 必须是 ImageParameters")

    denoising = parameters.denoising
    if denoising > 0.0:
        # 极小的正强度会被下限抬到 0.001，结果几乎等于原图，但仍付出完整的
        # 双边滤波计算成本；这里保留该行为，不额外设置死区。
        denoise = DenoiseParams(
            enabled=True,
            radius=MAPPED_DENOISE_RADIUS,
            sigma_space=MAPPED_DENOISE_SIGMA_SPACE,
            sigma_color=max(
                MAPPED_DENOISE_SIGMA_COLOR_FLOOR,
                MAPPED_DENOISE_SIGMA_COLOR_SCALE * denoising,
            ),
        )
    else:
        denoise = DenoiseParams()

    sharpening = parameters.sharpening
    if sharpening > 0.0:
        sharpen = SharpenParams(
            enabled=True,
            sigma=MAPPED_SHARPEN_SIGMA,
            amount=MAPPED_SHARPEN_AMOUNT_SCALE * sharpening,
        )
    else:
        sharpen = SharpenParams()

    return RenderParams(
        denoise=denoise,
        sharpen=sharpen,
        exposure=parameters.exposure,
        gamma=parameters.gamma,
    )
