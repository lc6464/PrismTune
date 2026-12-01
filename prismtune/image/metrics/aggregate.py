"""四类确定性指标的聚合结果"""

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..core import srgb_to_luma, validate_image
from .brightness import BrightnessMetrics, compute_brightness_metrics
from .contrast import ContrastMetrics, compute_contrast_metrics
from .noise import NoiseMetrics, compute_noise_metrics
from .sharpness import SharpnessMetrics, compute_sharpness_metrics


class ImageMetrics(BaseModel):
    """同一张图像的亮度、对比度、噪声与清晰度指标

    指标与输入图像的分辨率相关；原图指标和当前指标都应在相同尺寸的预览图上
    计算，二者才能直接比较。
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    brightness: BrightnessMetrics
    contrast: ContrastMetrics
    noise: NoiseMetrics
    sharpness: SharpnessMetrics


def compute_image_metrics(image: np.ndarray) -> ImageMetrics:
    """将标准 RGB float32 图像转换为共享加权灰度并聚合四类指标"""
    # 校验标准图像，生成各指标共享的编码域加权灰度
    validate_image(image)
    luma = srgb_to_luma(image, validate=False)

    # 复用已校验输入生成的灰度图，单项指标保持只读
    return ImageMetrics(
        brightness=compute_brightness_metrics(luma, validate=False),
        contrast=compute_contrast_metrics(luma, validate=False),
        noise=compute_noise_metrics(luma, validate=False),
        sharpness=compute_sharpness_metrics(luma, validate=False),
    )
