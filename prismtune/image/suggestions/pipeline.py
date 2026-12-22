"""图像侧确定性建议组合与组合结果安全性校验"""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

from ...models.parameters import ImageParameters
from ..core import srgb_to_luma, validate_image, validate_rgb_array
from ..metrics import (
    ImageMetrics,
    compute_brightness_metrics,
    compute_contrast_metrics,
    compute_noise_metrics,
    compute_sharpness_metrics,
)
from ..pipeline import apply_adjustments_in_place
from ..preview import prepare_preview_source
from ._quantize import CONTRAST_STEP, EXPOSURE_STEP, GAMMA_STEP, SHARPENING_STEP
from .contrast import ContrastSuggestion, ContrastSuggestionConfig, suggest_contrast
from .denoising import DenoisingSuggestion, DenoisingSuggestionConfig, suggest_denoising
from .sharpening import (
    SharpeningSuggestion,
    SharpeningSuggestionConfig,
    suggest_sharpening,
)
from .tone import ToneSuggestion, ToneSuggestionConfig, suggest_exposure_gamma

# Laplacian 方差增益检查的稳定项，避免低纹理图像分母过小引发误回退
_LAPLACIAN_GAIN_FLOOR = 1e-4


class SuggestionPipelineConfig(BaseModel):
    """确定性建议管线的分析尺寸、各阶段配置与组合安全阈值"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    analysis_max_size: int = Field(
        default=512,
        ge=64,
        le=1280,
        description="候选搜索与初检使用的分析副本最长边像素数",
    )
    denoising: DenoisingSuggestionConfig = Field(
        default_factory=DenoisingSuggestionConfig,
        description="降噪建议配置",
    )
    tone: ToneSuggestionConfig = Field(
        default_factory=ToneSuggestionConfig,
        description="曝光与 Gamma 建议配置",
    )
    contrast: ContrastSuggestionConfig = Field(
        default_factory=ContrastSuggestionConfig,
        description="对比度建议配置",
    )
    sharpening: SharpeningSuggestionConfig = Field(
        default_factory=SharpeningSuggestionConfig,
        description="锐化建议配置",
    )
    # 任一 RGB 通道新增越界即计入对应裁剪像素
    max_added_highlight_clipping_ratio: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="组合结果允许的任一 RGB 通道新增高光裁剪像素占比上限",
    )
    max_added_shadow_clipping_ratio: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="组合结果允许的任一 RGB 通道新增暗部裁剪像素占比上限",
    )
    max_sharpening_laplacian_gain: float = Field(
        default=4.0,
        ge=1.0,
        description="锐化相对锐化前允许的最大 (post_laplacian_variance + 1e-4) / (base_laplacian_variance + 1e-4) 倍率上限",
    )


class SuggestionPipelineResult(BaseModel):
    """确定性建议管线的最终参数、分阶段诊断与安全回退记录

    单项与全部应用均从 parameters 读取最终建议值。
    initial_ 开头的字段记录组合校验前的各阶段建议，安全回退可能改变最终参数。
    initial_denoising.is_available 为 False 时跳过降噪，保留用户当前的降噪强度。
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    parameters: ImageParameters = Field(
        description="通过组合安全性校验后的最终建议参数"
    )
    initial_denoising: DenoisingSuggestion = Field(description="降噪阶段的初始建议诊断")
    initial_tone: ToneSuggestion = Field(description="曝光与 Gamma 阶段的初始建议诊断")
    initial_contrast: ContrastSuggestion = Field(description="对比度阶段的初始建议诊断")
    initial_sharpening: SharpeningSuggestion = Field(
        description="锐化阶段的初始建议诊断"
    )
    safety_adjustments: tuple[str, ...] = Field(
        default=(),
        description="组合安全性校验触发的确定性回退说明，未触发时为空元组",
    )


def _measure_clipping_ratios(
    source: np.ndarray, unclipped: np.ndarray
) -> tuple[float, float]:
    """统计排除源图已有端点后，任一 RGB 通道新增高光与暗部裁剪的像素占比"""
    # 分别排除源图中已达到对应端点的通道，只统计调节后高于 1 或低于 0 的通道
    # 任一通道新增越界即计入该像素，高光与暗部分别计数
    new_high = (unclipped > 1.0) & (source < 1.0)
    new_low = (unclipped < 0.0) & (source > 0.0)
    added_highlight = float(np.mean(np.any(new_high, axis=-1)))
    added_shadow = float(np.mean(np.any(new_low, axis=-1)))
    return added_highlight, added_shadow


def _within_clipping_limits(
    ratios: tuple[float, float], config: SuggestionPipelineConfig
) -> bool:
    """检查新增高光与暗部裁剪占比是否均在配置安全上限内"""
    added_highlight, added_shadow = ratios
    return (
        added_highlight <= config.max_added_highlight_clipping_ratio
        and added_shadow <= config.max_added_shadow_clipping_ratio
    )


def _laplacian_variance_from_clipped_rgb(clipped_rgb: np.ndarray) -> float:
    """仅计算四邻域 Laplacian 总体方差，避免为锐化增益检查额外分配 Sobel 梯度缓冲"""
    luma = srgb_to_luma(clipped_rgb, validate=False)
    laplacian = ndimage.laplace(luma, mode="mirror")
    del luma
    return float(np.var(laplacian, dtype=np.float64, ddof=0))


def _step_toward_neutral_tone(
    exposure: float, gamma: float, *, coarse: bool = False
) -> tuple[float, float]:
    """将曝光与 Gamma 按量化步进向中性值（0.0, 1.0）收缩

    常规步进：曝光每次收缩 0.05 EV，Gamma 每次收缩当前偏离量的 25%（至少 0.05）。
    粗步进用于预览尺寸下的复核，每次收缩约 50% 偏离量，限制最终复核渲染次数。
    """
    if exposure == 0.0:
        next_exposure = 0.0
    elif coarse:
        step = max(
            EXPOSURE_STEP,
            round(abs(exposure) * 0.5 / EXPOSURE_STEP) * EXPOSURE_STEP,
        )
        next_exposure = (
            0.0
            if abs(exposure) <= step
            else round(exposure - math.copysign(step, exposure), 2)
        )
    elif abs(exposure) >= EXPOSURE_STEP:
        next_exposure = round(exposure - math.copysign(EXPOSURE_STEP, exposure), 2)
    else:
        next_exposure = 0.0

    gamma_delta = gamma - 1.0
    if abs(gamma_delta) < GAMMA_STEP:
        next_gamma = 1.0
    else:
        ratio = 0.5 if coarse else 0.25
        step = max(0.05, round(abs(gamma_delta) * ratio / GAMMA_STEP) * GAMMA_STEP)
        if abs(gamma_delta) <= step:
            next_gamma = 1.0
        else:
            next_gamma = round(gamma - math.copysign(step, gamma_delta), 2)
    return next_exposure, next_gamma


def _step_down_strength(
    value: float, step_size: float, *, coarse: bool = False
) -> float:
    """将正向对比度或锐化强度向中性值 0 回调

    step_size 为对应参数的单档步长，常规回退每次降低一档。
    粗步进每次降低约一半强度，至少回退两档，剩余不足两档时直接归零。
    """
    if value <= 0.0:
        return 0.0
    if not coarse:
        return max(0.0, round(value - step_size, 2))
    step = max(
        step_size * 2,
        round(value * 0.5 / step_size) * step_size,
    )
    return max(0.0, round(value - step, 2))


def _denoise_source(source: np.ndarray, strength: float) -> np.ndarray:
    """为当前尺度生成可复用的降噪底图，关闭降噪时直接引用源图"""
    if strength == 0.0:
        return source
    return apply_adjustments_in_place(
        source.copy(), ImageParameters(denoising=strength)
    )


def _guard_adjustments(
    source: np.ndarray,
    denoised: np.ndarray,
    parameters: ImageParameters,
    config: SuggestionPipelineConfig,
    *,
    after_tone: np.ndarray | None = None,
    preview: bool = False,
) -> tuple[ImageParameters, list[str]]:
    """按锐化、正向对比度、色调的顺序回退超限的组合建议

    分析尺度复用色调处理结果，逐档回退锐化与对比度。
    预览尺度从降噪底图重新渲染，采用粗步进减少复核次数。
    接入白平衡和饱和度建议时，应将两项调节纳入候选渲染和新增裁剪检查，并确定超限时的回退顺序。
    """
    exposure = parameters.exposure
    gamma = parameters.gamma
    contrast = parameters.contrast
    sharpening = parameters.sharpening
    work_buffer = np.empty_like(source)

    def render(base: np.ndarray, adjustments: ImageParameters) -> np.ndarray:
        """从指定底图渲染未裁剪的候选图，下一次调用会覆盖本次结果"""
        np.copyto(work_buffer, base)
        apply_adjustments_in_place(work_buffer, adjustments)
        validate_rgb_array(work_buffer)
        return work_buffer

    # 分析尺度缓存锐化前的未裁剪图像，预览尺度仅保留一份工作缓冲区
    before_sharpening = None
    if after_tone is not None and sharpening > 0.0:
        before_sharpening = after_tone
        if contrast != 0.0:
            before_sharpening = apply_adjustments_in_place(
                after_tone.copy(), ImageParameters(contrast=contrast)
            )

    def render_candidate(strength: float) -> np.ndarray:
        """按当前色调与对比度选取可复用的底图，应用剩余调节"""
        # 仅当前序调节参数保持不变时，才能复用对应的中间图像
        # 接入白平衡和饱和度建议时，需同步调整缓存生成位置与复用条件
        if exposure == parameters.exposure and gamma == parameters.gamma:
            if before_sharpening is not None and contrast == parameters.contrast:
                return render(before_sharpening, ImageParameters(sharpening=strength))
            if after_tone is not None:
                return render(
                    after_tone, ImageParameters(contrast=contrast, sharpening=strength)
                )
        return render(
            denoised,
            ImageParameters(
                exposure=exposure,
                gamma=gamma,
                contrast=contrast,
                sharpening=strength,
            ),
        )

    reduced_for_gain = False
    reduced_for_clipping = False
    if sharpening > 0.0:
        # 锐化增益以相同色调和对比度下的未锐化图像为基准
        # 回退锐化期间其他参数保持不变，每个尺度只需计算一次基准
        baseline = render_candidate(0.0)
        np.clip(baseline, 0.0, 1.0, out=baseline)
        baseline_variance = _laplacian_variance_from_clipped_rgb(baseline)

        while sharpening > 0.0:
            # 先统计未裁剪的越界像素，再复用工作缓冲区计算成片的锐化增益
            candidate = render_candidate(sharpening)
            ratios = _measure_clipping_ratios(source, candidate)
            np.clip(candidate, 0.0, 1.0, out=candidate)
            variance = _laplacian_variance_from_clipped_rgb(candidate)
            gain = (variance + _LAPLACIAN_GAIN_FLOOR) / (
                baseline_variance + _LAPLACIAN_GAIN_FLOOR
            )

            # 降低锐化后增益可能反弹，每个候选都要同时满足两项上限
            clipping_ok = _within_clipping_limits(ratios, config)
            gain_ok = gain <= config.max_sharpening_laplacian_gain
            if clipping_ok and gain_ok:
                break
            if not gain_ok:
                reduced_for_gain = True
            if not clipping_ok:
                reduced_for_clipping = True
            sharpening = _step_down_strength(
                sharpening, SHARPENING_STEP, coarse=preview
            )

    # 锐化关闭时先回退正向对比度，再收缩曝光与 Gamma，保留压缩动态范围的负对比度
    if sharpening == 0.0:
        while True:
            candidate = render_candidate(0.0)
            ratios = _measure_clipping_ratios(source, candidate)
            if _within_clipping_limits(ratios, config):
                break
            if contrast > 0.0:
                contrast = _step_down_strength(contrast, CONTRAST_STEP, coarse=preview)
            elif exposure != 0.0 or gamma != 1.0:
                exposure, gamma = _step_toward_neutral_tone(
                    exposure, gamma, coarse=preview
                )
            else:
                break

    # 每个原因按固定顺序记录一次，区分分析阶段和预览复核触发的回退
    prefix = "preview_" if preview else ""
    reasons = []
    if reduced_for_gain:
        reasons.append(prefix + "sharpening_edge_gain_reduced")
    if reduced_for_clipping:
        reasons.append(prefix + "sharpening_clipping_reduced")
    if contrast != parameters.contrast:
        reasons.append(prefix + "contrast_clipping_reduced")
    if exposure != parameters.exposure or gamma != parameters.gamma:
        reasons.append(prefix + "tone_clipping_reduced")

    guarded = ImageParameters(
        exposure=exposure,
        gamma=gamma,
        contrast=contrast,
        denoising=parameters.denoising,
        sharpening=sharpening,
    )
    return guarded, reasons


def suggest_parameters(
    preview_source: np.ndarray,
    *,
    original_metrics: ImageMetrics | None = None,
    config: SuggestionPipelineConfig | None = None,
    validate_input: bool = True,
) -> SuggestionPipelineResult:
    """基于不可变预览源图按固定顺序生成确定性增强参数建议

    依次生成降噪、曝光与 Gamma、对比度和锐化建议，再对组合结果进行安全性校验。
    preview_source 始终只读，相同的输入和配置可重复生成相同的建议。
    original_metrics 应来自同一份预览源图，优先复用其中受图像尺度影响的噪声与清晰度指标。
    validate_input 控制预览源图的校验，调用方提供的配置和指标始终在入口校验。
    候选搜索与初检使用分析副本，最长边由 analysis_max_size 限制，默认为 512 像素。
    缩图可能掩盖细小高光或高频纹理，因此缩图后还需在原预览尺寸下复核新增裁剪比例和锐化增益。
    """
    # 先复核配置与原图指标，确保通过 model_copy 更新的字段也满足约束
    if config is None:
        config = SuggestionPipelineConfig()
    else:
        if not isinstance(config, SuggestionPipelineConfig):
            raise TypeError("config 必须是 SuggestionPipelineConfig 或 None")
        config = SuggestionPipelineConfig.model_validate(config.model_dump())

    if original_metrics is not None:
        if not isinstance(original_metrics, ImageMetrics):
            raise TypeError("original_metrics 必须是 ImageMetrics 或 None")
        original_metrics = ImageMetrics.model_validate(original_metrics.model_dump())

    if validate_input:
        validate_image(preview_source)

    # 噪声与清晰度受图像尺度影响，优先复用原始预览指标
    if original_metrics is not None:
        base_noise = original_metrics.noise
        base_sharpness = original_metrics.sharpness
    else:
        preview_luma = srgb_to_luma(preview_source, validate=False)
        base_noise = compute_noise_metrics(preview_luma, validate=False)
        base_sharpness = compute_sharpness_metrics(preview_luma, validate=False)
        del preview_luma

    # 构造固定尺寸分析副本用于色调搜索、对比度评估与分析尺度安全回退
    analysis_source = prepare_preview_source(
        preview_source,
        max_width=config.analysis_max_size,
        max_height=config.analysis_max_size,
        validate_input=False,
    )

    # 各阶段复用入口已校验的配置和指标，管线内部生成的输入可跳过重复校验
    denoising = suggest_denoising(base_noise, config.denoising, validate=False)

    # 在分析副本上只执行一次降噪，供后续色调搜索与分析尺度安全回退共用
    # 接入白平衡建议后，分析与预览尺度应使用同一组通道增益
    # 曝光与 Gamma 搜索应基于完成白平衡和降噪的分析图
    denoised = _denoise_source(analysis_source, denoising.denoising)
    tone = suggest_exposure_gamma(denoised, config.tone, validate=False)

    # 在分析副本上应用前序建议，使对比度评价反映曝光与 Gamma 调节后的亮度分布
    after_tone = apply_adjustments_in_place(
        denoised.copy(),
        ImageParameters(exposure=tone.exposure, gamma=tone.gamma),
    )
    # 亮度和对比度指标使用裁剪后的副本，保留原始越界值供组合校验
    tone_clipped = np.clip(after_tone, 0.0, 1.0)
    luma_after_tone = srgb_to_luma(tone_clipped, validate=False)
    del tone_clipped
    brightness_after_tone = compute_brightness_metrics(luma_after_tone, validate=False)
    contrast_after_tone = compute_contrast_metrics(luma_after_tone, validate=False)
    del luma_after_tone
    contrast = suggest_contrast(
        contrast_after_tone, brightness_after_tone, config.contrast, validate=False
    )

    # 以原始预览的清晰度与噪声估计锐化强度，避免缩图改变细节尺度
    sharpening = suggest_sharpening(
        base_sharpness, base_noise, config.sharpening, validate=False
    )

    # 组合各阶段的初始建议，再按新增裁剪和锐化增益回退参数
    candidate = ImageParameters(
        exposure=tone.exposure,
        gamma=tone.gamma,
        contrast=contrast.contrast,
        denoising=denoising.denoising,
        sharpening=sharpening.sharpening,
    )
    candidate, adjustments = _guard_adjustments(
        analysis_source, denoised, candidate, config, after_tone=after_tone
    )
    del analysis_source, denoised, after_tone

    # 缩图可能掩盖细小高光与纹理，仍有调节生效时在原预览尺寸复核
    if (
        max(preview_source.shape[:2]) > config.analysis_max_size
        and candidate != ImageParameters()
    ):
        denoised_preview = _denoise_source(preview_source, candidate.denoising)
        candidate, preview_adjustments = _guard_adjustments(
            preview_source, denoised_preview, candidate, config, preview=True
        )
        adjustments.extend(preview_adjustments)

    return SuggestionPipelineResult(
        parameters=candidate,
        initial_denoising=denoising,
        initial_tone=tone,
        initial_contrast=contrast,
        initial_sharpening=sharpening,
        safety_adjustments=tuple(adjustments),
    )
