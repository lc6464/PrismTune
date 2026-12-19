"""基于确定性对比度与亮度分布指标的全局对比度建议"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...models.parameters import ImageParameters
from ..metrics.brightness import BrightnessMetrics
from ..metrics.contrast import ContrastMetrics
from ._quantize import quantize_in_bounds

# 自动对比度建议的步长
_CONTRAST_STEP = 0.05
# 对比度参数每增加一个单位，通道缩放倍率的增量
_CONTRAST_SCALE = 0.5
# 灰度直方图的等宽区间数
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
    shadow_threshold = 0.5 * (1.0 - 1.0 / factor)
    highlight_threshold = 0.5 * (1.0 + 1.0 / factor)

    # 跳过两个端点区间，用其余区间的中心值代表区间内的像素
    clipped = 0
    for index in range(1, _HISTOGRAM_BINS - 1):
        center = (index + 0.5) / _HISTOGRAM_BINS
        if center <= shadow_threshold or center >= highlight_threshold:
            clipped += histogram[index]
    return clipped / total


def suggest_contrast(
    contrast_metrics: ContrastMetrics,
    brightness_metrics: BrightnessMetrics,
    config: ContrastSuggestionConfig | None = None,
) -> ContrastSuggestion:
    """结合全局对比度与亮度分布指标生成量化的对比度建议

    综合灰度标准差与 P95-P5 跨度相对目标值的比例，映射为以 0.5 为支点的线性对比度参数。
    灰度跨度过小或建议落在死区内时，保持中性值 0.0。
    增强对比度前用 P5 和 P95 判断灰度分布相对中灰的位置，再用 256 桶灰度直方图估算新增裁剪比例。
    """
    # 校验同一幅图像的对比度、亮度指标和建议配置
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

    # 灰度分布过于集中时保持中性值，避免放大微小变化
    std = contrast_metrics.luma_std
    span = contrast_metrics.luma_percentile_span
    if span <= config.minimum_luma_percentile_span or std <= 0.0:
        return ContrastSuggestion(contrast=0.0, luma_std=std, luma_percentile_span=span)

    # 分别按灰度标准差和分位数跨度估算所需倍率，取平均值作为目标倍率
    # 根据 adjust_contrast 的映射 factor = 1 + 0.5 * contrast 反推对比度
    target_scale = 0.5 * (
        (config.target_luma_std / std) + (config.target_percentile_span / span)
    )
    raw_contrast = 2.0 * (target_scale - 1.0)
    if abs(raw_contrast) <= config.deadband:
        return ContrastSuggestion(contrast=0.0, luma_std=std, luma_percentile_span=span)

    contrast = quantize_in_bounds(raw_contrast, _CONTRAST_STEP, config.contrast_bounds)

    # P95 <= 0.5 或 P5 >= 0.5 时保持中性值，避免正向拉伸使画面进一步偏暗或偏亮
    # 其余正向建议按 0.05 逐档降低，直至预计新增裁剪占比符合上限
    if contrast > 0.0:
        if brightness_metrics.luma_p95 <= 0.5 or brightness_metrics.luma_p5 >= 0.5:
            contrast = 0.0
        else:
            step_count = round(contrast / _CONTRAST_STEP)
            while step_count > 0:
                candidate = round(step_count * _CONTRAST_STEP, 2)
                clipping_ratio = _estimate_additional_clipping_ratio(
                    brightness_metrics.luma_histogram, candidate
                )
                if clipping_ratio <= config.max_additional_clipping_ratio:
                    contrast = candidate
                    break
                step_count -= 1
            else:
                contrast = 0.0

    return ContrastSuggestion(
        contrast=contrast, luma_std=std, luma_percentile_span=span
    )
