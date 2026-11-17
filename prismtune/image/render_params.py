"""Image Render Pipeline 的不可变执行参数。
负责定义参数、设置默认值、检查参数是否合法。"""

from dataclasses import dataclass, field
import math


# 校验参数
def _validate_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} 必须是 bool")

# 校验参数
def _validate_radius(radius: object) -> None:
    if isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数")
    if radius < 0:
        raise ValueError("radius 不能小于 0")

# 校验参数
def _validate_positive_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是有限正数")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须大于 0 且为有限值")

#校验参数
def _validate_non_negative_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是有限非负数")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须大于或等于 0 且为有限值")


@dataclass(frozen=True)
class DenoiseParams:
    """Bilateral 降噪参数；默认关闭并使用 NumPy 实现。"""

    enabled: bool = False
    radius: int = 2
    sigma_space: float = 2.0
    sigma_color: float = 0.1
    use_numba: bool = False

    def __post_init__(self) -> None:
        _validate_bool("enabled", self.enabled)
        _validate_radius(self.radius)
        _validate_positive_number("sigma_space", self.sigma_space)
        _validate_positive_number("sigma_color", self.sigma_color)
        _validate_bool("use_numba", self.use_numba)


@dataclass(frozen=True)
class SharpenParams:
    """Unsharp Mask 锐化参数；默认关闭。"""

    enabled: bool = False
    sigma: float = 1.0
    amount: float = 0.5

    # 自动调用
    def __post_init__(self) -> None:
        _validate_bool("enabled", self.enabled)
        _validate_positive_number("sigma", self.sigma)
        _validate_non_negative_number("amount", self.amount)


@dataclass(frozen=True)
class RenderParams:
    """一次图像渲染所需的执行层参数，不承担项目状态持久化。"""

    denoise: DenoiseParams = field(default_factory=DenoiseParams)
    sharpen: SharpenParams = field(default_factory=SharpenParams)

    def __post_init__(self) -> None:
        if not isinstance(self.denoise, DenoiseParams):
            raise TypeError("denoise 必须是 DenoiseParams")
        if not isinstance(self.sharpen, SharpenParams):
            raise TypeError("sharpen 必须是 SharpenParams")
