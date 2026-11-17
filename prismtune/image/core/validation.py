""" 核心数据的约定: Image Core 的 RGB float32 图像格式 和 数值输入校验。"""

import numpy as np


def validate_image(image: np.ndarray) -> None:
    """校验图像是否为有限且位于 [0, 1] 的 RGB float32 数组。

    图像尺寸必须为 (H, W, 3)，且高和宽均非零。此函数只校验，不转换或复制输入。
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image 必须是 numpy.ndarray")
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image 的形状必须为 (H, W, 3)，通道顺序为 RGB")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image 的高度和宽度必须大于 0")
    if image.dtype != np.float32:
        raise ValueError("image 的 dtype 必须为 numpy.float32")
    if not np.isfinite(image).all():
        raise ValueError("image 不能包含 NaN 或 Inf")
    if np.any(image < 0.0) or np.any(image > 1.0):
        raise ValueError("image 的值必须位于 [0.0, 1.0] 范围内")
