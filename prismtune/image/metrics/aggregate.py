"""四类确定性指标的聚合结果"""

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..core import validate_image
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
    """对标准 RGB float32 图像依次计算四类指标"""
    validate_image(image)
    return ImageMetrics(
        brightness=compute_brightness_metrics(image),
        contrast=compute_contrast_metrics(image),
        noise=compute_noise_metrics(image),
        sharpness=compute_sharpness_metrics(image),
    )
