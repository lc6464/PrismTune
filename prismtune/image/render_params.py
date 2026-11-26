"""Image Render Pipeline 的不可变执行参数。
负责定义参数、设置默认值、检查参数是否合法。"""

import math
from dataclasses import dataclass, field

from ..parameter_limits import (
    EXPOSURE_MAX,
    EXPOSURE_MIN,
    GAMMA_MAX,
    GAMMA_MIN,
    RENDER_GAUSSIAN_SIGMA_MAX,
    RENDER_RADIUS_MAX,
    RENDER_SIGMA_COLOR_MAX,
    RENDER_SIGMA_SPACE_MAX,
    RENDER_UNSHARP_AMOUNT_MAX,
)


def _validate_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} 必须是 bool")


def _validate_radius(radius: object) -> None:
    if isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数")
    if radius < 0:
        raise ValueError("radius 不能小于 0")
    if radius > RENDER_RADIUS_MAX:
        raise ValueError(f"radius 不能大于 {RENDER_RADIUS_MAX}")


def _validate_positive_number(name: str, value: object) -> None:
    # bool 是 int 的子类，需要显式排除，否则 True 会被当作 1 通过校验
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是数字")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须大于 0 且为有限值")


def _validate_bounded_positive_number(
    name: str, value: object, maximum: float
) -> None:
    _validate_positive_number(name, value)
    if value > maximum:
        raise ValueError(f"{name} 不能大于 {maximum}")


def _validate_bounded_non_negative_number(
    name: str, value: object, maximum: float
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是数字")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须大于或等于 0 且为有限值")
    if value > maximum:
        raise ValueError(f"{name} 不能大于 {maximum}")


def _validate_closed_range(
    name: str, value: object, minimum: float, maximum: float
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是数字")
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} 必须位于 [{minimum:g}, {maximum:g}]")


@dataclass(frozen=True)
class DenoiseParams:
    """Bilateral 降噪参数；默认关闭。"""

    enabled: bool = False
    radius: int = 2
    sigma_space: float = 2.0
    sigma_color: float = 0.1

    def __post_init__(self) -> None:
        _validate_bool("enabled", self.enabled)
        _validate_radius(self.radius)
        _validate_bounded_positive_number(
            "sigma_space", self.sigma_space, RENDER_SIGMA_SPACE_MAX
        )
        _validate_bounded_positive_number(
            "sigma_color", self.sigma_color, RENDER_SIGMA_COLOR_MAX
        )


@dataclass(frozen=True)
class SharpenParams:
    """Unsharp Mask 锐化参数；默认关闭。"""

    enabled: bool = False
    sigma: float = 1.0
    amount: float = 0.5

    def __post_init__(self) -> None:
        _validate_bool("enabled", self.enabled)
        _validate_bounded_positive_number(
            "sigma", self.sigma, RENDER_GAUSSIAN_SIGMA_MAX
        )
        _validate_bounded_non_negative_number(
            "amount", self.amount, RENDER_UNSHARP_AMOUNT_MAX
        )


@dataclass(frozen=True)
class RenderParams:
    """一次图像渲染所需的执行层参数，不承担项目状态持久化。"""

    denoise: DenoiseParams = field(default_factory=DenoiseParams)
    sharpen: SharpenParams = field(default_factory=SharpenParams)
    # 追加在既有字段之后，保留 RenderParams(denoise, sharpen) 的位置参数兼容性。
    exposure: float = 0.0
    gamma: float = 1.0

    def __post_init__(self) -> None:
        _validate_closed_range("exposure", self.exposure, EXPOSURE_MIN, EXPOSURE_MAX)
        _validate_closed_range("gamma", self.gamma, GAMMA_MIN, GAMMA_MAX)
        if not isinstance(self.denoise, DenoiseParams):
            raise TypeError("denoise 必须是 DenoiseParams")
        if not isinstance(self.sharpen, SharpenParams):
            raise TypeError("sharpen 必须是 SharpenParams")
