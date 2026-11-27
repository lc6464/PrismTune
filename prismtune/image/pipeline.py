"""固定顺序的 Image Render Pipeline V1。
   管道的实现
"""

import numpy as np

# 图像处理算法
from .algorithms import adjust_exposure, adjust_gamma, bilateral_filter, unsharp_mask

# 图像校验（输入和输出共用）
from .core import validate_image, validate_rgb_array

# 定义渲染参数
from .render_params import RenderParams

# 渲染语义版本：算法、处理顺序或裁剪规则改变输出时递增，使预览缓存键随之变化
PIPELINE_VERSION = 1


def render_image(source: np.ndarray, params: RenderParams) -> np.ndarray:
    """输入不可变源图和渲染参数，按固定顺序返回新的渲染结果。

    执行顺序为 Bilateral、曝光、Gamma、Unsharp Mask，参数无法改变顺序。
    每次调用都从 ``source`` 重新开始，不缓存或复用先前结果；所有阶段关闭时
    也返回独立副本。
    """
    validate_image(source)
    if not isinstance(params, RenderParams):
        raise TypeError("params 必须是 RenderParams")

    # 各阶段可能返回新数组，但这里先复制一次，保证任何情况下都不改动 source
    result = source.copy()

    if params.denoise.enabled:
        result = bilateral_filter(
            result,
            radius=params.denoise.radius,
            sigma_space=params.denoise.sigma_space,
            sigma_color=params.denoise.sigma_color,
        )

    if params.exposure != 0.0:
        result = adjust_exposure(result, exposure=params.exposure)

    if params.gamma != 1.0:
        result = adjust_gamma(result, gamma=params.gamma)

    # 根据参数决定是否执行 Unsharp Mask 锐化
    if params.sharpen.enabled:
        result = unsharp_mask(
            result,
            sigma=params.sharpen.sigma,
            amount=params.sharpen.amount,
        )

    # 中间结果允许超出 [0, 1]；先检查有限性和布局，再统一裁剪
    validate_rgb_array(result)
    np.clip(result, 0.0, 1.0, out=result)
    validate_image(result)
    return result
