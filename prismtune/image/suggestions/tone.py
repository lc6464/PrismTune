"""基于加权灰度统计和受限搜索的曝光与 Gamma 建议"""

import math

import numpy as np
from colour.models import eotf_sRGB
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...models.parameters import ImageParameters
from ..algorithms.tone import adjust_exposure, adjust_gamma
from ..core.luminance import srgb_to_luma, srgb_to_luminance
from ..core.validation import validate_rgb_array
from ._clipping import measure_clipping_ratios
from ._quantize import EXPOSURE_STEP, GAMMA_STEP, parameter_tick, parameter_value

# 调整代价以 3 EV 和 log2(Gamma)=2 为参考尺度，搜索范围只决定候选边界
_EXPOSURE_SCALE = 3.0
_GAMMA_LOG2_SCALE = 2.0


class ToneSuggestionConfig(BaseModel):
    """曝光与 Gamma 搜索的参数范围、目标灰度和评价权重"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    target_luma_median: float = Field(
        default=0.45, gt=0.0, lt=1.0, description="候选图像加权灰度的目标中位数"
    )
    exposure_bounds: tuple[float, float] = Field(
        default=(-3.0, 3.0), description="曝光搜索的最小值与最大值，包含中性值 0"
    )
    gamma_bounds: tuple[float, float] = Field(
        default=(0.25, 4.0), description="Gamma 搜索的最小值与最大值，包含中性值 1"
    )
    clipping_weight: float = Field(
        default=4.0, ge=0.0, description="新增高光通道越界所涉及的像素比例的惩罚权重"
    )
    contrast_weight: float = Field(
        default=0.25, ge=0.0, description="相对输入灰度跨度收缩的惩罚权重"
    )
    adjustment_weight: float = Field(
        default=0.02, ge=0.0, description="曝光与 Gamma 偏离中性值的惩罚权重"
    )
    minimum_luma_percentile_span: float = Field(
        default=1.0 / 255.0,
        ge=0.0,
        le=1.0,
        description="允许自动调整的最小 P95-P5 灰度跨度，低于或等于此值时保留中性参数",
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> "ToneSuggestionConfig":
        """校验搜索范围的项目约束、边界顺序和中性值包含关系"""
        for exposure in self.exposure_bounds:
            ImageParameters(exposure=exposure)
        for gamma in self.gamma_bounds:
            ImageParameters(gamma=gamma)
        if not self.exposure_bounds[0] <= 0.0 <= self.exposure_bounds[1]:
            raise ValueError("exposure_bounds 必须按升序包含 0")
        if not self.gamma_bounds[0] <= 1.0 <= self.gamma_bounds[1]:
            raise ValueError("gamma_bounds 必须按升序包含 1")
        return self


class ToneSuggestion(BaseModel):
    """曝光与 Gamma 阶段的建议参数及候选代价"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    exposure: float = Field(description="建议曝光补偿，单位为 EV，搜索按 0.05 EV 量化")
    gamma: float = Field(
        gt=0.0, description="建议 Gamma，变换指数为 1/gamma，搜索按 0.01 量化"
    )
    score: float = Field(ge=0.0, description="建议候选的代价，同一输入和配置下越小越优")
    neutral_score: float = Field(ge=0.0, description="中性候选的代价，用于比较调整收益")

    @model_validator(mode="after")
    def validate_parameters(self) -> "ToneSuggestion":
        """按项目参数约束校验曝光与 Gamma 建议"""
        ImageParameters(exposure=self.exposure, gamma=self.gamma)
        return self


def _score_candidate(
    image: np.ndarray,
    candidate: np.ndarray,
    exposure: float,
    gamma: float,
    source_span: float,
    config: ToneSuggestionConfig,
) -> float:
    """计算候选的明暗偏差、高光越界、灰度跨度收缩与调整代价

    candidate 是本轮独占的可写缓冲区，统计越界后原地裁剪以计算成片指标。
    """
    # 在裁剪前检查有限性，统计输入中对应通道未越界的新增高光越界像素
    validate_rgb_array(candidate)
    light_ratio, _ = measure_clipping_ratios(image, candidate, include_white_endpoint=True)

    # 评分用的灰度图只读取一次，允许 NumPy 原地重排样本
    np.clip(candidate, 0.0, 1.0, out=candidate)
    luma = srgb_to_luma(candidate, validate=False)
    p5, median, p95 = np.percentile(luma, (5, 50, 95), overwrite_input=True)
    brightness_error = (float(median) - config.target_luma_median) ** 2
    candidate_span = float(p95) - float(p5)
    contrast_loss = (max(0.0, source_span - candidate_span) / source_span) ** 2

    # 按固定参考尺度归一化调整幅度，接近中性值的候选代价更低
    adjustment = (exposure / _EXPOSURE_SCALE) ** 2 + (
        math.log2(gamma) / _GAMMA_LOG2_SCALE
    ) ** 2

    return (
        brightness_error
        + config.clipping_weight * light_ratio
        + config.contrast_weight * contrast_loss
        + config.adjustment_weight * adjustment
    )


def suggest_exposure_gamma(
    image: np.ndarray,
    config: ToneSuggestionConfig | None = None,
    *,
    validate: bool = True,
) -> ToneSuggestion:
    """通过统计初值和局部搜索生成量化的曝光与 Gamma 建议

    输入为有限的 (H, W, 3) float32 sRGB 编码分析数组，允许上游处理产生的越界值。
    调用方从不可变原图准备固定尺寸分析副本，建议最长边为 512 像素。
    当前管线使用降噪阶段输出的分析图，后续接入白平衡建议时也应在色调搜索前完成。
    从线性亮度中位数和高光分位数推导曝光初值，再按曝光后的灰度中位数估计 Gamma。
    候选在实际评价前量化为 0.05 EV 和 0.01 Gamma，以整数档位去重。
    搜索保留中性候选，复用正式变换，返回本阶段的两个参数和评价代价。
    validate 默认校验配置和分析图像，关闭时由调用方保证输入有效。
    """
    # 独立调用时复核搜索配置和图像，候选评分仍逐次检查变换结果的有限性
    if config is None:
        config = ToneSuggestionConfig()
    elif validate:
        if not isinstance(config, ToneSuggestionConfig):
            raise TypeError("config 必须是 ToneSuggestionConfig 或 None")
        config = ToneSuggestionConfig.model_validate(config.model_dump())
    if validate:
        validate_rgb_array(image)

    # 以裁剪后的输入建立评分基准，缺少明暗跨度时保留中性参数
    source = np.clip(image, 0.0, 1.0)
    source_luma = srgb_to_luma(source, validate=False)
    p5, median, p95 = np.percentile(source_luma, (5, 50, 95), overwrite_input=True)
    neutral_score = (float(median) - config.target_luma_median) ** 2
    best = ToneSuggestion(
        exposure=0.0, gamma=1.0, score=neutral_score, neutral_score=neutral_score
    )
    source_span = float(p95) - float(p5)
    if source_span <= config.minimum_luma_percentile_span:
        return best

    # 在线性亮度域估计曝光，同时以 RGB 最大通道的 P99 估计高光余量
    median_luminance = float(np.median(srgb_to_luminance(source, validate=False)))
    target_luminance = float(eotf_sRGB(config.target_luma_median))
    exposure_initial = (
        math.log2(target_luminance / median_luminance)
        if median_luminance > 0.0
        else 0.0
    )
    highlight = float(eotf_sRGB(np.percentile(np.max(image, axis=-1), 99)))
    highlight_exposure = -math.log2(highlight) if highlight > 0.0 else 0.0
    exposure_initial = float(np.clip(exposure_initial, *config.exposure_bounds))

    # 补充中性、曝光初值的中点和保护高光的初值，覆盖曝光/Gamma 的不同分配
    exposure_ticks = {
        parameter_tick(value, EXPOSURE_STEP, config.exposure_bounds)
        for value in (
            0.0,
            exposure_initial,
            exposure_initial / 2.0,
            min(exposure_initial, highlight_exposure),
        )
    }
    evaluated = {(0, 100)}

    # 同一曝光档位的 Gamma 候选共享底图，原图基准统计完成后复用其裁剪副本存放候选
    exposed = np.empty_like(image)
    candidate = source

    def evaluate_exposure(
        exposure_tick: int, gamma_ticks: set[int] | None = None
    ) -> None:
        """复用曝光结果，评价量化的 Gamma 候选并保留更优组合"""
        nonlocal best
        # 曝光底图保留越界高光，计算灰度中位数时只裁剪候选缓冲区
        exposure = parameter_value(exposure_tick, EXPOSURE_STEP)
        adjust_exposure(image, exposure, output_buffer=exposed, validate=False)

        # 按曝光后的中位数补充 Gamma 初值和相邻候选，中性 Gamma 始终参与初搜
        if gamma_ticks is None:
            np.clip(exposed, 0.0, 1.0, out=candidate)
            luma = srgb_to_luma(candidate, validate=False)
            median = float(np.percentile(luma, 50, overwrite_input=True))
            initial_gamma = (
                math.log(median) / math.log(config.target_luma_median)
                if 0.0 < median < 1.0
                else 1.0
            )
            gamma_ticks = {
                parameter_tick(value, GAMMA_STEP, config.gamma_bounds)
                for value in (
                    1.0,
                    initial_gamma - 0.05,
                    initial_gamma,
                    initial_gamma + 0.05,
                )
            }

        for gamma_tick in sorted(gamma_ticks):
            key = (exposure_tick, gamma_tick)
            if key in evaluated:
                continue
            evaluated.add(key)
            gamma = parameter_value(gamma_tick, GAMMA_STEP)
            adjust_gamma(exposed, gamma, output_buffer=candidate, validate=False)
            score = _score_candidate(
                image, candidate, exposure, gamma, source_span, config
            )
            # 相同代价保留先前结果，中性候选优先且搜索顺序固定
            if score < best.score:
                best = ToneSuggestion(
                    exposure=exposure,
                    gamma=gamma,
                    score=score,
                    neutral_score=neutral_score,
                )

    # 先评价统计量生成的候选，整数档位排序固定同分候选的选择顺序
    for exposure_tick in sorted(exposure_ticks):
        evaluate_exposure(exposure_tick)

    # 先覆盖统计初值的偏差，再按最终参数步进细化
    for exposure_step, gamma_step in ((0.25, 0.10), (EXPOSURE_STEP, GAMMA_STEP)):
        refined_exposures = {
            parameter_tick(
                best.exposure + offset * exposure_step,
                EXPOSURE_STEP,
                config.exposure_bounds,
            )
            for offset in (-1, 0, 1)
        }
        refined_gammas = {
            parameter_tick(
                best.gamma + offset * gamma_step, GAMMA_STEP, config.gamma_bounds
            )
            for offset in (-1, 0, 1)
        }
        for exposure_tick in sorted(refined_exposures):
            evaluate_exposure(exposure_tick, refined_gammas)

    return best
