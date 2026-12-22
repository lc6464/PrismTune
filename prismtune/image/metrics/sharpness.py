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


def laplacian_variance(luma: np.ndarray) -> float:
    """计算已校验灰度图的四邻域 Laplacian 总体方差，供清晰度统计与锐化增益检查共用"""
    laplacian = ndimage.laplace(luma, mode="mirror")
    return float(np.var(laplacian, dtype=np.float64))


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

    # 复用横向响应存放梯度幅值，计算完均值后再分配 Laplacian 响应
    gx = ndimage.sobel(luma, axis=1, mode="mirror")
    gy = ndimage.sobel(luma, axis=0, mode="mirror")
    gx /= np.float32(8.0)
    gy /= np.float32(8.0)
    np.hypot(gx, gy, out=gx)
    gradient_mean = float(np.mean(gx, dtype=np.float64))
    del gx, gy

    return SharpnessMetrics(
        luma_gradient_magnitude_mean=gradient_mean,
        luma_laplacian_variance=laplacian_variance(luma),
    )
