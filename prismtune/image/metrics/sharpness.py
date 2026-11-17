""" 基于公共亮度图的确定性清晰度指标。
    该指标通过计算图像的梯度和拉普拉斯响应来评估图像的清晰度。
    """

from dataclasses import dataclass

import numpy as np

# 将 RGB 三个通道转换为一张亮度图。
from ..core import rgb_to_luminance


# frozen = True 表示对象创建之后，不能直接修改它的字段。
@dataclass(frozen=True)
class SharpnessMetrics:
    """清晰度的两项原始测量结果，不包含经验评分或建议。"""

    mean_gradient_magnitude: float
    laplacian_variance: float

# 接受一张二维的亮度图
# 返回三个二维数组，分别是 Sobel X 响应、Sobel Y 响应和四邻域 Laplacian 响应。
# gx：水平方向的梯度响应。（导数方向）
# gy：垂直方向的梯度响应。
# laplacian：拉普拉斯响应。
def _spatial_responses(luminance: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回固定 3x3 Sobel X/Y 和四邻域 Laplacian 响应。"""
    # reflect 对长度为 1 的轴重复唯一值，因此合法的小图仍会产生与输入
    # 同尺寸的响应，并且常量图的响应为零。
    # 使用镜像填充而不是零填充，避免边缘产生不自然的梯度。
    padded = np.pad(luminance, ((1, 1), (1, 1)), mode="reflect")

    # 一次性取出整张图片所有像素对应位置的邻居。
    # 使用NumPy 向量化的思想
    top_left = padded[:-2, :-2]
    top = padded[:-2, 1:-1]
    top_right = padded[:-2, 2:]
    left = padded[1:-1, :-2]
    center = padded[1:-1, 1:-1]
    right = padded[1:-1, 2:]
    bottom_left = padded[2:, :-2]
    bottom = padded[2:, 1:-1]
    bottom_right = padded[2:, 2:]

    # 计算 Sobel X、Sobel Y 和四邻域 Laplacian 响应。
    # gx Sobel x 响应
    # gy Sobel y 响应
    # laplacian 四邻域 Laplacian 响应
    # Sobel 算子是一个离散微分算子，用于计算图像的梯度。它通过卷积操作来检测图像中的边缘。Sobel 算子通常有两个方向：水平（Sobel X）和垂直（Sobel Y）。它们分别用于检测图像中水平和垂直方向的边缘
    # gx = (-1 * top_left) + (0 * top) + (1 * top_right) + (-2 * left) + (0 * center) + (2 * right) + (-1 * bottom_left) + (0 * bottom) + (1 * bottom_right)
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
    laplacian = top + left - np.float32(4.0) * center + right + bottom
    return gx, gy, laplacian

# 输入一张 RGB 图像，返回两个清晰度指标：平均梯度幅值和拉普拉斯方差。
def compute_sharpness_metrics(image: np.ndarray) -> SharpnessMetrics:
    """计算平均 Sobel 梯度幅值和四邻域 Laplacian 总体方差。

    输入校验由公共 ``rgb_to_luminance`` 统一执行。空间响应保留正负值，
    不裁剪、不取绝对值；统计阶段使用 float64 以减少累计舍入误差。
    """
    # luminance 是将 RGB 图像转换为亮度图，得到一个二维数组
    luminance = rgb_to_luminance(image)
    # 获取三个空间响应
    gx, gy, laplacian = _spatial_responses(luminance)
    # 计算gradient_magnitude，使用 np.hypot 计算每个像素点的梯度幅值，即 sqrt(gx^2 + gy^2)
    # 保持逐像素响应为 float32，避免为 gx、gy 和 laplacian 分别创建
    # 全尺寸 float64 副本；只在归约阶段使用 float64 累计。
    gradient_magnitude = np.hypot(gx, gy)

    return SharpnessMetrics(
        # 计算平均梯度幅值和拉普拉斯方差
        mean_gradient_magnitude=float(
            np.mean(gradient_magnitude, dtype=np.float64)
        ),
        # 计算拉普拉斯方差，使用 np.var 计算方差，ddof=0 表示使用总体方差
        laplacian_variance=float(
            np.var(laplacian, dtype=np.float64, ddof=0)
        ),
    )
