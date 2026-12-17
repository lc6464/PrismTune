"""确定性建议模块共用的私有参数量化辅助函数"""


def quantize_in_bounds(
    value: float, step: float, bounds: tuple[float, float]
) -> float:
    """将连续建议值映射到位于配置上下限内部的整数步进档位

    沿用整数档位与实际两位小数边界核对，确保返回值既满足步进要求又严格不越界。
    """
    minimum = round(bounds[0] / step)
    maximum = round(bounds[1] / step)
    if round(minimum * step, 2) < bounds[0]:
        minimum += 1
    if round(maximum * step, 2) > bounds[1]:
        maximum -= 1
    tick = max(minimum, min(maximum, round(value / step)))
    return round(tick * step, 2)
