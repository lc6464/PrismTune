"""确定性图像指标的聚合结果"""

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..core import srgb_to_luma, validate_image
from .brightness import BrightnessMetrics, compute_brightness_metrics
from .color import ColorMetrics, compute_color_metrics
from .contrast import ContrastMetrics, compute_contrast_metrics
from .noise import NoiseMetrics, compute_noise_metrics
from .sharpness import SharpnessMetrics, compute_sharpness_metrics


class ImageMetrics(BaseModel):
    """同一张图像的灰度与颜色统计、噪声和清晰度指标

    指标与输入图像的分辨率相关。
    原图指标和当前指标应在相同尺寸的预览图上计算，便于直接比较。
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    brightness: BrightnessMetrics
    contrast: ContrastMetrics
    noise: NoiseMetrics
    sharpness: SharpnessMetrics
    color: ColorMetrics


def compute_image_metrics(
    image: np.ndarray, *, validate_input: bool = True
) -> ImageMetrics:
    """计算并汇总 sRGB 图像的灰度与颜色统计、噪声和清晰度指标

    输入为范围 [0, 1] 的 (H, W, 3) float32 sRGB 编码图像。
    validate_input 默认校验输入图像，关闭时由调用方保证图像符合上述约定。
    """
    if validate_input:
        validate_image(image)

    # 灰度相关指标共享同一份编码域加权灰度，颜色统计直接使用输入图像
    luma = srgb_to_luma(image, validate=False)

    brightness = compute_brightness_metrics(luma, validate=False)
    return ImageMetrics(
        brightness=brightness,
        contrast=compute_contrast_metrics(luma, brightness=brightness, validate=False),
        noise=compute_noise_metrics(luma, validate=False),
        sharpness=compute_sharpness_metrics(luma, validate=False),
        color=compute_color_metrics(image, validate=False),
    )
