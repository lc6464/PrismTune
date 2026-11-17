"""RGB 图像到统一亮度图的转换。"""

import numpy as np

from .validation import validate_image

# 原来每个单元格保存三个颜色数字，现在每个单元格只保存一个亮度数字。
# Rec.709 / sRGB 的常用 RGB 亮度权重。这里计算的是基于 RGB 通道的
# weighted luminance approximation：输入遵循 PrismTune Image Core 的
# [0, 1] RGB 约定，但暂时不进行完整的 sRGB linearization / gamma decoding。
# 如果后续需要更严格的物理亮度，再在此处统一升级，而不是由各指标
# 分别定义不同的 RGB 权重或转换流程。（看完成程度的需要性）
# Y=0.2126R+0.7152G+0.0722B
_LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def rgb_to_luminance(image: np.ndarray) -> np.ndarray:
    """将 Image Core RGB 图像转换为独立的 float32 亮度图。"""
    validate_image(image)

    # np.matmul 在这里按最后一个 RGB 轴加权，结果形状为 (H, W)。
    # float32 输入和权重确保公共亮度图继续使用 Image Core 的数值精度。
    return np.matmul(image, _LUMINANCE_WEIGHTS)
