"""确定性建议的参数步长与档位换算"""

# 曝光以 EV 为单位，其余步长采用对应调节参数的数值单位
EXPOSURE_STEP = 0.05
GAMMA_STEP = 0.01
CONTRAST_STEP = 0.05
DENOISING_STEP = 0.05
SHARPENING_STEP = 0.05


def parameter_value(tick: int, step: float) -> float:
    """将整数档位换算为最多保留两位小数的建议值"""
    return round(tick * step, 2)


def parameter_tick(value: float, step: float, bounds: tuple[float, float]) -> int:
    """将连续值映射到建议范围内的最近整数档位

    调用方使用模块中的正步长，建议配置负责校验上下限并确保范围包含中性档位。
    """
    # 先取最近档位，再用实际参数值向范围内修正，避免浮点除法误差排除合法端点
    minimum = round(bounds[0] / step)
    maximum = round(bounds[1] / step)
    if parameter_value(minimum, step) < bounds[0]:
        minimum += 1
    if parameter_value(maximum, step) > bounds[1]:
        maximum -= 1
    return max(minimum, min(maximum, round(value / step)))


def quantize_in_bounds(value: float, step: float, bounds: tuple[float, float]) -> float:
    """将连续建议值量化为配置范围内的最近合法参数值"""
    return parameter_value(parameter_tick(value, step, bounds), step)
