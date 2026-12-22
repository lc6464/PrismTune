"""建议搜索与组合安全检查共用的通道越界统计"""

import numpy as np
from numba import jit


@jit(nogil=True, cache=True)
def measure_clipping_ratios(
    source: np.ndarray, candidate: np.ndarray, include_white_endpoint: bool = False
) -> tuple[float, float]:
    """按像素统计相对于源图新增的高光和暗部越界比例

    调用方提供同尺寸的有限 RGB 数组，候选图保留裁剪前的通道值。
    组合安全检查排除原有端点，色调评分通过 include_white_endpoint 计入从 1 继续增亮的通道。
    """
    height, width = source.shape[:2]
    highlights = shadows = 0
    for y in range(height):
        for x in range(width):
            # 多个通道同向越界只计一次，同一像素可同时出现高光和暗部越界
            high = low = False
            for channel in range(3):
                value = candidate[y, x, channel]
                original = source[y, x, channel]
                if value > 1 and (
                    original < 1 or (include_white_endpoint and original == 1)
                ):
                    high = True
                if value < 0 and original > 0:
                    low = True
            highlights += high
            shadows += low

    size = height * width
    return highlights / size, shadows / size
