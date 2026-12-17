"""基于清晰度与噪声耦合约束的全局锐化建议"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...models.parameters import ImageParameters
from ..metrics.noise import NoiseMetrics
from ..metrics.sharpness import SharpnessMetrics
from ._quantize import quantize_in_bounds

_SHARPENING_STEP = 0.05
# 纯色或几乎无结构的平坦图像不存在可锐化边缘，低于该双阈值时跳过自动锐化
_MIN_FLAT_GRADIENT_THRESHOLD = 1e-4
_MIN_FLAT_LAPLACIAN_THRESHOLD = 1e-6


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
            raise ValueError(
                "high_gradient_threshold 必须大于 low_gradient_threshold"
            )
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

    sharpening: float = Field(
        ge=0.0, le=1.0, description="建议锐化强度，按 0.05 量化"
    )
    luma_gradient_magnitude_mean: float = Field(
        ge=0.0, description="输入平均梯度幅值"
    )
    luma_laplacian_variance: float = Field(
        ge=0.0, description="输入 Laplacian 方差"
    )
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
) -> SharpeningSuggestion:
    """结合梯度均值、Laplacian 方差与可选噪声指标生成量化的全局锐化建议

    同时参考平均梯度幅值与 Laplacian 方差判断画面柔和程度，避免单阶跃模糊场景下
    仅凭平均梯度误判清晰度。传入可靠的高噪声指标时按比例抑制锐化，避免放大噪声；
    噪声估计不可靠时将锐化限制在更保守的上限内。
    """
    if not isinstance(sharpness, SharpnessMetrics):
        raise TypeError("sharpness 必须是 SharpnessMetrics")
    sharpness = SharpnessMetrics.model_validate(sharpness.model_dump())

    if noise is not None:
        if not isinstance(noise, NoiseMetrics):
            raise TypeError("noise 必须是 NoiseMetrics 或 None")
        noise = NoiseMetrics.model_validate(noise.model_dump())

    if config is None:
        config = SharpeningSuggestionConfig()
    else:
        if not isinstance(config, SharpeningSuggestionConfig):
            raise TypeError("config 必须是 SharpeningSuggestionConfig 或 None")
        config = SharpeningSuggestionConfig.model_validate(config.model_dump())

    grad = sharpness.luma_gradient_magnitude_mean
    lap_var = sharpness.luma_laplacian_variance
    # 纯色或近似无结构的平坦图像不存在有效边缘，不建议无意义锐化
    if (
        grad <= _MIN_FLAT_GRADIENT_THRESHOLD
        and lap_var <= _MIN_FLAT_LAPLACIAN_THRESHOLD
    ):
        return SharpeningSuggestion(
            sharpening=0.0,
            luma_gradient_magnitude_mean=grad,
            luma_laplacian_variance=lap_var,
            noise_damping_factor=1.0,
        )

    if (
        grad >= config.high_gradient_threshold
        and lap_var >= config.high_laplacian_variance_threshold
    ):
        return SharpeningSuggestion(
            sharpening=0.0,
            luma_gradient_magnitude_mean=grad,
            luma_laplacian_variance=lap_var,
            noise_damping_factor=1.0,
        )

    grad_softness = min(
        1.0,
        max(
            0.0,
            (config.high_gradient_threshold - grad)
            / (config.high_gradient_threshold - config.low_gradient_threshold),
        ),
    )
    lap_softness = min(
        1.0,
        max(
            0.0,
            (config.high_laplacian_variance_threshold - lap_var)
            / (
                config.high_laplacian_variance_threshold
                - config.low_laplacian_variance_threshold
            ),
        ),
    )
    softness = 0.5 * (grad_softness + lap_softness)
    base_amount = softness * config.max_sharpening

    # 按噪声可靠性与强度对锐化幅度施加耦合约束
    damping = 1.0
    ceiling = config.max_sharpening
    if noise is not None:
        if noise.is_reliable and noise.estimated_luma_noise_std is not None:
            damping = max(
                0.0,
                1.0
                - (noise.estimated_luma_noise_std / config.noise_suppression_threshold),
            )
            base_amount *= damping
        else:
            ceiling = min(ceiling, config.max_sharpening_when_unreliable_noise)

    quantized = quantize_in_bounds(base_amount, _SHARPENING_STEP, (0.0, ceiling))
    return SharpeningSuggestion(
        sharpening=quantized,
        luma_gradient_magnitude_mean=grad,
        luma_laplacian_variance=lap_var,
        noise_damping_factor=damping,
    )
