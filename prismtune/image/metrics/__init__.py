"""确定性图像指标计算

聚合入口接收标准 RGB 图像，四类单项指标接收形状 (H, W)、范围 [0, 1] 的 float32 编码域加权灰度图，返回冻结的结果模型。
单项指标默认校验输入，可信聚合路径可关闭重复校验。
"""

from .aggregate import ImageMetrics, compute_image_metrics
from .brightness import BrightnessMetrics, compute_brightness_metrics
from .contrast import ContrastMetrics, compute_contrast_metrics
from .noise import NoiseMetrics, compute_noise_metrics
from .sharpness import SharpnessMetrics, compute_sharpness_metrics

__all__ = [
    "BrightnessMetrics",
    "ContrastMetrics",
    "ImageMetrics",
    "NoiseMetrics",
    "SharpnessMetrics",
    "compute_brightness_metrics",
    "compute_contrast_metrics",
    "compute_image_metrics",
    "compute_noise_metrics",
    "compute_sharpness_metrics",
]
