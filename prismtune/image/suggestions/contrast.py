"""基于确定性对比度与亮度分布指标的全局对比度建议"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...models.parameters import ImageParameters
from ..metrics.brightness import BrightnessMetrics
from ..metrics.contrast import ContrastMetrics
from ._quantize import quantize_in_bounds

_CONTRAST_STEP = 0.05
_CONTRAST_SCALE = 0.5
_HISTOGRAM_BINS = 256


class ContrastSuggestionConfig(BaseModel):
    """对比度建议的目标分布、死区、裁剪上限与搜索范围配置"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    target_luma_std: float = Field(
        default=0.22,
        gt=0.0,
        le=0.5,
        description="目标加权灰度标准差",
    )
    target_percentile_span: float = Field(
        default=0.72,
        gt=0.0,
        le=1.0,
        description="目标 P95-P5 灰度跨度",
    )
    deadband: float = Field(
        default=0.04,
        ge=0.0,
        description="原始建议绝对值不超过该死区时保持中性值 0.0",
    )
    contrast_bounds: tuple[float, float] = Field(
        default=(-0.5, 0.7),
        description="对比度建议的保守上下限，必须包含中性值 0.0",
    )
    minimum_luma_percentile_span: float = Field(
        default=1.0 / 255.0,
        ge=0.0,
        le=1.0,
        description="允许自动调整的最小 P95-P5 灰度跨度，低于或等于此值时保留 0.0",
    )
    max_additional_clipping_ratio: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="允许由正向对比度增强引入的新增暗部与高光裁剪总占比上限",
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> "ContrastSuggestionConfig":
        """校验对比度建议范围是否合法且包含中性值 0"""
        for value in self.contrast_bounds:
            ImageParameters(contrast=value)
        if not self.contrast_bounds[0] <= 0.0 <= self.contrast_bounds[1]:
            raise ValueError("contrast_bounds 必须按升序包含 0")
        return self


class ContrastSuggestion(BaseModel):
    """对比度阶段的建议参数与输入统计摘要"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    contrast: float = Field(description="建议对比度参数，按 0.05 量化")
    luma_std: float = Field(ge=0.0, description="输入灰度标准差")
    luma_percentile_span: float = Field(
        ge=0.0, le=1.0, description="输入 P95-P5 灰度跨度"
    )

    @model_validator(mode="after")
    def validate_parameters(self) -> "ContrastSuggestion":
        """按项目参数约束校验对比度建议"""
        ImageParameters(contrast=self.contrast)
        return self


def _estimate_additional_clipping_ratio(
    histogram: tuple[int, ...], contrast: float
) -> float:
    """利用 256 桶灰度直方图估算正向对比度造成的新增纯黑与纯白像素占比"""
    if contrast <= 0.0:
        return 0.0
    total = sum(histogram)
    if total <= 0:
        return 0.0

    factor = 1.0 + _CONTRAST_SCALE * contrast
    # 0.5 + factor * (x - 0.5) 落至 <= 0 或 >= 1 的临界灰度
    dark_cut = 0.5 * (1.0 - 1.0 / factor)
    bright_cut = 0.5 * (1.0 + 1.0 / factor)

    # 排除原本就处于端点桶 0 和 255 的像素，只统计内部桶新增越界比例
    clipped = 0
    for index in range(1, _HISTOGRAM_BINS - 1):
        center = (index + 0.5) / _HISTOGRAM_BINS
        if center <= dark_cut or center >= bright_cut:
            clipped += histogram[index]
    return clipped / total


def suggest_contrast(
    contrast_metrics: ContrastMetrics,
    brightness_metrics: BrightnessMetrics,
    config: ContrastSuggestionConfig | None = None,
) -> ContrastSuggestion:
    """结合全局对比度与亮度分布指标生成量化的对比度建议

    综合灰度标准差与 P95-P5 跨度相对目标值的比例，映射为以 0.5 为支点的线性对比度参数。
    纯色、近乎无跨度或死区内图像保持中性值 0.0；正向增强对比度前结合亮度分位数与
    256 桶灰度直方图检查暗部和高光余量，避免将极暗、极亮或高对比场景推入大面积裁剪。
    """
    if not isinstance(contrast_metrics, ContrastMetrics):
        raise TypeError("contrast_metrics 必须是 ContrastMetrics")
    contrast_metrics = ContrastMetrics.model_validate(contrast_metrics.model_dump())

    if not isinstance(brightness_metrics, BrightnessMetrics):
        raise TypeError("brightness_metrics 必须是 BrightnessMetrics")
    brightness_metrics = BrightnessMetrics.model_validate(
        brightness_metrics.model_dump()
    )

    if config is None:
        config = ContrastSuggestionConfig()
    else:
        if not isinstance(config, ContrastSuggestionConfig):
            raise TypeError("config 必须是 ContrastSuggestionConfig 或 None")
        config = ContrastSuggestionConfig.model_validate(config.model_dump())

    std = contrast_metrics.luma_std
    span = contrast_metrics.luma_percentile_span
    if span <= config.minimum_luma_percentile_span or std <= 0.0:
        return ContrastSuggestion(
            contrast=0.0, luma_std=std, luma_percentile_span=span
        )

    # 将目标缩放倍率反推为 adjust_contrast 的参数：factor = 1 + 0.5 * contrast
    target_scale = 0.5 * (
        (config.target_luma_std / std) + (config.target_percentile_span / span)
    )
    raw = 2.0 * (target_scale - 1.0)
    if abs(raw) <= config.deadband:
        return ContrastSuggestion(
            contrast=0.0, luma_std=std, luma_percentile_span=span
        )

    quantized = quantize_in_bounds(raw, _CONTRAST_STEP, config.contrast_bounds)

    # 正向增强围绕 0.5 展开：整体偏暗（P95<=0.5）或偏亮（P5>=0.5）时禁止正向拉伸，
    # 其余情形沿 0.05 步进回调，直到直方图估算的新增裁剪占比不超过上限
    if quantized > 0.0:
        if brightness_metrics.luma_p95 <= 0.5 or brightness_metrics.luma_p5 >= 0.5:
            quantized = 0.0
        else:
            step_count = round(quantized / _CONTRAST_STEP)
            while step_count > 0:
                candidate = round(step_count * _CONTRAST_STEP, 2)
                added = _estimate_additional_clipping_ratio(
                    brightness_metrics.luma_histogram, candidate
                )
                if added <= config.max_additional_clipping_ratio:
                    quantized = candidate
                    break
                step_count -= 1
            else:
                quantized = 0.0

    return ContrastSuggestion(
        contrast=quantized, luma_std=std, luma_percentile_span=span
    )
