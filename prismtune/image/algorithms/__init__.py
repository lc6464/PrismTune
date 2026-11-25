"""全局图像调节算法

图像处理函数接受有限的 RGB float32 中间数组，保留可能超出 [0, 1] 的计算结果。
完整管线接入时，应在全部调节结束后使用 validate_rgb_array 检查有限性，
再统一裁剪到 [0, 1]，将同一份最终图像交给指标计算及预览、导出编码。
所有调节关闭时也应执行该输出收尾；指标和保存入口继续使用严格图像校验。
"""

from .bilateral import bilateral_filter
from .gaussian import gaussian_blur, gaussian_kernel_1d
from .tone import adjust_exposure, adjust_gamma
from .unsharp import unsharp_mask

__all__ = [
    "adjust_exposure",
    "adjust_gamma",
    "bilateral_filter",
    "gaussian_blur",
    "gaussian_kernel_1d",
    "unsharp_mask",
]
