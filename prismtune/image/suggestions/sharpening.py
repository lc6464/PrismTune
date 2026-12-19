"""根据清晰度和噪声估计生成全局锐化建议"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...models.parameters import ImageParameters
from ..metrics.noise import NoiseMetrics
from ..metrics.sharpness import SharpnessMetrics
from ._quantize import SHARPENING_STEP, quantize_in_bounds

# 判定图像近乎平坦时允许的最大平均梯度幅值和 Laplacian 方差
_FLAT_MAX_MEAN_GRADIENT = 1e-4
_FLAT_MAX_LAPLACIAN_VARIANCE = 1e-6


class SharpeningSuggestionConfig(BaseModel):
    """锐化建议的梯度阈值、强度上限与噪声抑制配置"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    low_gradient_threshold: float = Field(
        default=0.012,
        ge=0.0,
        description="低于或等于该平均梯度幅值时梯度柔和度达到上限",
    )
    high_gradient_threshold: float = Field(
        default=0.045,
        gt=0.0,
        description="达到或高于该平均梯度幅值时梯度维度认为已足够清晰",
    )
    low_laplacian_variance_threshold: float = Field(
        default=0.0015,
        ge=0.0,
        description="低于或等于该 Laplacian 方差时细节柔和度达到上限",
    )
    high_laplacian_variance_threshold: float = Field(
        default=0.012,
        gt=0.0,
        description="达到或高于该 Laplacian 方差时高频细节维度认为已足够清晰",
    )
    max_sharpening: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="自动锐化建议的保守上限",
    )
    noise_suppression_threshold: float = Field(
        default=0.015,
        gt=0.0,
        description="可靠噪声达到或高于此值时完全抑制自动锐化，避免放大噪点",
    )
    max_sharpening_when_unreliable_noise: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="噪声估计不可靠时的保守锐化上限",
    )

    @model_validator(mode="after")
    def validate_thresholds(self) -> "SharpeningSuggestionConfig":
        """校验梯度与 Laplacian 阈值顺序及锐化上限的项目参数约束"""
        ImageParameters(sharpening=self.max_sharpening)
        ImageParameters(sharpening=self.max_sharpening_when_unreliable_noise)
        if self.high_gradient_threshold <= self.low_gradient_threshold:
            raise ValueError("high_gradient_threshold 必须大于 low_gradient_threshold")
        if (
            self.high_laplacian_variance_threshold
            <= self.low_laplacian_variance_threshold
        ):
            raise ValueError(
                "high_laplacian_variance_threshold 必须大于 low_laplacian_variance_threshold"
            )
        return self


class SharpeningSuggestion(BaseModel):
    """锐化阶段的建议参数与噪声抑制系数"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    sharpening: float = Field(ge=0.0, le=1.0, description="建议锐化强度，按 0.05 量化")
    luma_gradient_magnitude_mean: float = Field(ge=0.0, description="输入平均梯度幅值")
    luma_laplacian_variance: float = Field(ge=0.0, description="输入 Laplacian 方差")
    noise_damping_factor: float = Field(
        ge=0.0,
        le=1.0,
        description="噪声耦合抑制系数，1.0 表示无抑制，0.0 表示高噪下完全抑制",
    )

    @model_validator(mode="after")
    def validate_parameters(self) -> "SharpeningSuggestion":
        """按项目参数约束校验锐化建议"""
        ImageParameters(sharpening=self.sharpening)
        return self


def suggest_sharpening(
    sharpness: SharpnessMetrics,
    noise: NoiseMetrics | None = None,
    config: SharpeningSuggestionConfig | None = None,
    *,
    validate: bool = True,
) -> SharpeningSuggestion:
    """结合梯度均值、Laplacian 方差与可选噪声指标生成量化的全局锐化建议

    结合平均梯度幅值与 Laplacian 方差判断画面柔和程度，减少单阶跃边缘模糊时的误判。
    提供可靠的噪声估计时，随噪声标准差增大按比例减弱锐化，避免放大噪声。
    估计不可靠时限制锐化上限，省略噪声指标时仅依据清晰度计算强度。
    validate 默认校验指标和配置，关闭时由调用方保证输入有效。
    """
    # 校验清晰度指标、可选的噪声指标和锐化建议配置
    if validate:
        if not isinstance(sharpness, SharpnessMetrics):
            raise TypeError("sharpness 必须是 SharpnessMetrics")
        sharpness = SharpnessMetrics.model_validate(sharpness.model_dump())

        if noise is not None:
            if not isinstance(noise, NoiseMetrics):
                raise TypeError("noise 必须是 NoiseMetrics 或 None")
            noise = NoiseMetrics.model_validate(noise.model_dump())

    if config is None:
        config = SharpeningSuggestionConfig()
    elif validate:
        if not isinstance(config, SharpeningSuggestionConfig):
            raise TypeError("config 必须是 SharpeningSuggestionConfig 或 None")
        config = SharpeningSuggestionConfig.model_validate(config.model_dump())

    mean_gradient = sharpness.luma_gradient_magnitude_mean
    laplacian_variance = sharpness.luma_laplacian_variance

    # 近乎平坦的图像缺少可增强的边缘，保持锐化关闭
    if (
        mean_gradient <= _FLAT_MAX_MEAN_GRADIENT
        and laplacian_variance <= _FLAT_MAX_LAPLACIAN_VARIANCE
    ):
        return SharpeningSuggestion(
            sharpening=0.0,
            luma_gradient_magnitude_mean=mean_gradient,
            luma_laplacian_variance=laplacian_variance,
            noise_damping_factor=1.0,
        )

    # 两项指标均达到清晰阈值时保持原有细节
    if (
        mean_gradient >= config.high_gradient_threshold
        and laplacian_variance >= config.high_laplacian_variance_threshold
    ):
        return SharpeningSuggestion(
            sharpening=0.0,
            luma_gradient_magnitude_mean=mean_gradient,
            luma_laplacian_variance=laplacian_variance,
            noise_damping_factor=1.0,
        )

    # 将两项指标分别映射到 [0, 1]，数值越大表示画面越柔和
    # 两项等权决定基础锐化强度
    gradient_softness = min(
        1.0,
        max(
            0.0,
            (config.high_gradient_threshold - mean_gradient)
            / (config.high_gradient_threshold - config.low_gradient_threshold),
        ),
    )
    laplacian_softness = min(
        1.0,
        max(
            0.0,
            (config.high_laplacian_variance_threshold - laplacian_variance)
            / (
                config.high_laplacian_variance_threshold
                - config.low_laplacian_variance_threshold
            ),
        ),
    )
    softness = 0.5 * (gradient_softness + laplacian_softness)
    strength = softness * config.max_sharpening

    # 估计可靠时随噪声增强逐步减弱锐化，估计不可用时限制锐化上限
    damping = 1.0
    strength_limit = config.max_sharpening
    if noise is not None:
        if noise.is_reliable and noise.estimated_luma_noise_std is not None:
            damping = max(
                0.0,
                1.0
                - (noise.estimated_luma_noise_std / config.noise_suppression_threshold),
            )
            strength *= damping
        else:
            strength_limit = min(
                strength_limit, config.max_sharpening_when_unreliable_noise
            )

    sharpening = quantize_in_bounds(strength, SHARPENING_STEP, (0.0, strength_limit))
    return SharpeningSuggestion(
        sharpening=sharpening,
        luma_gradient_magnitude_mean=mean_gradient,
        luma_laplacian_variance=laplacian_variance,
        noise_damping_factor=damping,
    )
