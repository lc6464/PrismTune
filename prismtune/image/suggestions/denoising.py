"""基于确定性噪声指标的降噪强度建议"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...models.parameters import ImageParameters
from ..metrics.noise import NoiseMetrics
from ._quantize import DENOISING_STEP, quantize_in_bounds


class DenoisingSuggestionConfig(BaseModel):
    """降噪建议的噪声阈值与最大建议强度配置"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    low_noise_threshold: float = Field(
        default=0.004,
        ge=0.0,
        description="低于或等于该灰度噪声标准差时不建议降噪",
    )
    high_noise_threshold: float = Field(
        default=0.030,
        gt=0.0,
        description="达到或高于该灰度噪声标准差时取最大建议降噪强度",
    )
    max_denoising: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="自动降噪建议的保守上限，不超过项目参数范围",
    )

    @model_validator(mode="after")
    def validate_thresholds(self) -> "DenoisingSuggestionConfig":
        """校验阈值递增关系与项目降噪参数范围"""
        ImageParameters(denoising=self.max_denoising)
        if self.high_noise_threshold <= self.low_noise_threshold:
            raise ValueError("high_noise_threshold 必须大于 low_noise_threshold")
        return self


class DenoisingSuggestion(BaseModel):
    """降噪阶段的建议强度与噪声估计值"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    denoising: float = Field(
        ge=0.0,
        le=1.0,
        description="建议降噪强度，按 0.05 量化；不可靠估计或低噪图返回 0.0",
    )
    estimated_luma_noise_std: float | None = Field(
        ge=0.0,
        description="输入噪声指标中的有效估计值，不可靠时为 None",
    )

    @property
    def is_available(self) -> bool:
        """降噪建议是否可用，可靠估计下的零强度表示建议关闭降噪"""
        return self.estimated_luma_noise_std is not None

    @model_validator(mode="after")
    def validate_parameters(self) -> "DenoisingSuggestion":
        """按项目参数约束校验降噪建议"""
        ImageParameters(denoising=self.denoising)
        return self


def suggest_denoising(
    noise: NoiseMetrics,
    config: DenoisingSuggestionConfig | None = None,
    *,
    validate: bool = True,
) -> DenoisingSuggestion:
    """根据确定性噪声指标生成量化的降噪强度建议

    is_reliable 为 False 或估计值为 None 时跳过降噪，后续分析使用中性强度 0.0，以免误降噪损失细节。
    可靠估计值低于或等于低噪阈值时建议关闭降噪，保留实际估计值，包括有效的 0.0。
    validate 默认校验指标和配置，关闭时由调用方保证输入有效。
    """
    # 校验噪声指标和建议配置
    if validate:
        if not isinstance(noise, NoiseMetrics):
            raise TypeError("noise 必须是 NoiseMetrics")
        noise = NoiseMetrics.model_validate(noise.model_dump())

    if config is None:
        config = DenoisingSuggestionConfig()
    elif validate:
        if not isinstance(config, DenoisingSuggestionConfig):
            raise TypeError("config 必须是 DenoisingSuggestionConfig 或 None")
        config = DenoisingSuggestionConfig.model_validate(config.model_dump())

    # 用空估计值区分估计不可用与可信的低噪声
    if not noise.is_reliable or noise.estimated_luma_noise_std is None:
        return DenoisingSuggestion(
            denoising=0.0,
            estimated_luma_noise_std=None,
        )

    # 低噪声图像建议关闭降噪，保留实际估计值
    noise_std = noise.estimated_luma_noise_std
    if noise_std <= config.low_noise_threshold:
        return DenoisingSuggestion(
            denoising=0.0,
            estimated_luma_noise_std=noise_std,
        )

    # 在低噪和高噪阈值之间线性增加强度，达到高噪阈值时取建议上限
    strength_ratio = min(
        1.0,
        (noise_std - config.low_noise_threshold)
        / (config.high_noise_threshold - config.low_noise_threshold),
    )
    denoising = quantize_in_bounds(
        strength_ratio * config.max_denoising,
        DENOISING_STEP,
        (0.0, config.max_denoising),
    )
    return DenoisingSuggestion(
        denoising=denoising,
        estimated_luma_noise_std=noise_std,
    )
