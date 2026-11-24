"""基于 sRGB 加权灰度的梯度与 Laplacian 清晰度指标"""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..core import srgb_to_luma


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
    # 镜像填充使响应保持原图尺寸，长度为 1 的轴重复唯一像素
    padded = np.pad(luma, ((1, 1), (1, 1)), mode="reflect")

    # 获取 3x3 邻域切片
    top_left = padded[:-2, :-2]
    top = padded[:-2, 1:-1]
    top_right = padded[:-2, 2:]
    left = padded[1:-1, :-2]
    center = padded[1:-1, 1:-1]
    right = padded[1:-1, 2:]
    bottom_left = padded[2:, :-2]
    bottom = padded[2:, 1:-1]
    bottom_right = padded[2:, 2:]

    # 计算列、行方向的 Sobel 响应，系数除以 8 进行归一化
    gx = (
        -top_left
        + top_right
        - np.float32(2.0) * left
        + np.float32(2.0) * right
        - bottom_left
        + bottom_right
    ) / np.float32(8.0)
    gy = (
        -top_left
        - np.float32(2.0) * top
        - top_right
        + bottom_left
        + np.float32(2.0) * bottom
        + bottom_right
    ) / np.float32(8.0)

    # 计算四邻域 Laplacian 响应
    laplacian = top + left - np.float32(4.0) * center + right + bottom
    return gx, gy, laplacian


def compute_sharpness_metrics(image: np.ndarray) -> SharpnessMetrics:
    """计算 sRGB 加权灰度的平均梯度幅值和 Laplacian 方差

    输入为 sRGB 编码图像，先转换为加权灰度，再统计空间响应。
    指标受图像尺度和噪声影响，适合比较同图、同尺寸下的处理结果。
    """
    # 将 sRGB 编码图像转换为加权灰度图，并计算空间响应
    luma = srgb_to_luma(image)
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
