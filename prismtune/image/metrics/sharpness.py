"""基于 sRGB 加权灰度的梯度与 Laplacian 清晰度指标"""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

from ..core import validate_luma_image


class SharpnessMetrics(BaseModel):
    """sRGB 加权灰度的两项全局清晰度描述指标"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    luma_gradient_magnitude_mean: float = Field(
        ge=0.0,
        description="sRGB 加权灰度的平均梯度幅值，Sobel X/Y 响应均除以 8",
    )
    luma_laplacian_variance: float = Field(
        ge=0.0,
        description="sRGB 加权灰度的四邻域 Laplacian 响应总体方差",
    )


def _spatial_responses(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算灰度图的 Sobel X/Y 响应和四邻域 Laplacian 响应"""
    # 计算列、行方向的 Sobel 响应，系数除以 8 进行归一化
    gx = ndimage.sobel(luma, axis=1, mode="mirror") / np.float32(8.0)
    gy = ndimage.sobel(luma, axis=0, mode="mirror") / np.float32(8.0)

    # 计算四邻域 Laplacian 响应
    laplacian = ndimage.laplace(luma, mode="mirror")
    return gx, gy, laplacian


def compute_sharpness_metrics(
    luma: np.ndarray, *, validate: bool = True
) -> SharpnessMetrics:
    """计算 sRGB 加权灰度的平均梯度幅值和 Laplacian 方差

    输入为形状 (H, W)、范围 [0, 1] 的 float32 sRGB 编码域加权灰度图。
    指标受图像尺度和噪声影响，适合比较同图、同尺寸下的处理结果。
    validate 默认校验灰度图，关闭时由调用方保证输入有效。
    """
    # 校验加权灰度图并计算空间响应
    if validate:
        validate_luma_image(luma)
    gx, gy, laplacian = _spatial_responses(luma)

    # 计算每个像素的梯度幅值
    gradient_magnitude = np.hypot(gx, gy)

    # 汇总平均梯度幅值和 Laplacian 方差，使用 float64 累计
    return SharpnessMetrics(
        luma_gradient_magnitude_mean=float(
            np.mean(gradient_magnitude, dtype=np.float64)
        ),
        luma_laplacian_variance=float(np.var(laplacian, dtype=np.float64, ddof=0)),
    )
