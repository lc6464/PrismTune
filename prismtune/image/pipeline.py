"""固定顺序的 Image Render Pipeline V1。
   管道的实现
"""

import numpy as np

# 图像处理算法
from .algorithms import bilateral_filter, bilateral_filter_numba, unsharp_mask

# 图像输入校验
from .core import validate_image

# 定义渲染参数
from .render_params import RenderParams


def render_image(source: np.ndarray, params: RenderParams) -> np.ndarray:
    """从不可变源图执行 Bilateral -> Unsharp 固定渲染流程。

    所有阶段关闭时仍返回独立副本。每次调用都从 ``source`` 重新开始，
    不缓存或复用先前渲染结果。
    输入原始图片和参数，返回渲染后的图片。
    """
    # 校验输入，检查一些图像参数
    validate_image(source)
    if not isinstance(params, RenderParams):
        raise TypeError("params 必须是 RenderParams")

    # 复制图像，不直接在原图修改
    result = source.copy()

    # 根据参数决定是否执行 Bilateral 降噪
    if params.denoise.enabled:
        # 根据参数选择使用 Numba 加速的双边滤波器或纯 NumPy 实现
        denoise = (
            bilateral_filter_numba
            if params.denoise.use_numba
            else bilateral_filter
        )
        # 执行降噪
        result = denoise(
            result,
            radius=params.denoise.radius,
            sigma_space=params.denoise.sigma_space,
            sigma_color=params.denoise.sigma_color,
        )

    # 根据参数决定是否执行 Unsharp Mask 锐化
    if params.sharpen.enabled:
        result = unsharp_mask(
            result,
            sigma=params.sharpen.sigma,
            amount=params.sharpen.amount,
        )

    # 校验输出图像，确保其仍然是有效的 RGB float32 图像
    validate_image(result)
    return result
