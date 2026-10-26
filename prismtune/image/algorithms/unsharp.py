""" 基础全局  Unsharp Mask 锐化。
    unsharp mask 的核心逻辑：
        B = G_sigma(I)
        D = I-B
        O = I+amount D
    先把图片模糊，再用“原图 - 模糊图”找出细节，最后把这些细节加回原图。
"""

import math

import numpy as np

# 使用约束好的参数
from ..core.validation import validate_image
from .gaussian import gaussian_blur

# image: np.ndarray, RGB float32 图像，值位于 [0, 1]
# sigma: float, Gaussian 模糊的标准差，必须大于 0
# amount: float, 细节增强的强度，必须大于等于 0
def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.0,
    amount: float = 0.5,
) -> np.ndarray:
    """使用 Gaussian 低频图像提取细节并增强，最后裁剪至 [0, 1]。"""
    # 校验输入图像和参数
    validate_image(image)
    """ 判断 sigma 和 amount 是否为有限正数或非负数，避免无效输入 """
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError("sigma 必须是有限正数")
    if not math.isfinite(sigma) or sigma <= 0:
        # 使用 math.isfinite 来检查 sigma 是否为有限值，避免 NaN 或 Inf 的情况(无效处理)
        raise ValueError("sigma 必须大于 0 且为有限值")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise TypeError("amount 必须是有限非负数")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("amount 必须大于或等于 0 且为有限值")
    if amount == 0:
        return image.copy()

    """
    1. 使用 Gaussian 模糊图像，提取低频信息
    2. 计算细节图像 D = I - B
    3. 将细节图像按比例增强并加回原图 O = I + amount * D
    4. 将结果裁剪至 [0, 1] 范围内 (clip,astype)
    """
    blurred = gaussian_blur(image, sigma)
    detail = image - blurred
    output = image + amount * detail
    return np.clip(output, 0.0, 1.0).astype(np.float32, copy=False)
