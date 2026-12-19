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


def _guard_at_analysis_scale(
    analysis_source: np.ndarray,
    denoised: np.ndarray,
    after_tone: np.ndarray,
    parameters: ImageParameters,
    config: SuggestionPipelineConfig,
) -> tuple[ImageParameters, list[str]]:
    """在分析尺度复用前序处理结果，检查锐化增益与新增裁剪"""
    adjustments: list[str] = []
    work_buffer = np.empty_like(analysis_source)

    exposure = parameters.exposure
    gamma = parameters.gamma
    contrast = parameters.contrast
    denoising = parameters.denoising
    sharpening = parameters.sharpening

    # 缓存对比度后的未裁剪中间图，避免回退锐化时重复执行降噪、曝光、Gamma 与对比度
    after_contrast = after_tone.copy()
    if contrast != 0.0:
        after_contrast = apply_adjustments_in_place(
            after_contrast, ImageParameters(contrast=contrast)
        )

    def evaluate_from_base(
        base: np.ndarray, sharpening_value: float
    ) -> tuple[float, float]:
        np.copyto(work_buffer, base)
        result = apply_adjustments_in_place(
            work_buffer, ImageParameters(sharpening=sharpening_value)
        )
        validate_rgb_array(result)
        return _measure_clipping_ratios(analysis_source, result)

    # 对同一锐化候选同时检查新增裁剪与 Laplacian 增益，避免降低锐化缓解裁剪后反而触发增益超限
    ratios: tuple[float, float] | None = None
    if sharpening > 0.0:
        np.copyto(work_buffer, after_contrast)
        np.clip(work_buffer, 0.0, 1.0, out=work_buffer)
        base_laplacian_variance = _laplacian_variance_from_clipped_rgb(work_buffer)

        reduced_edge = False
        reduced_clipping = False
        while sharpening > 0.0:
            np.copyto(work_buffer, after_contrast)
            post_sharpening = apply_adjustments_in_place(
                work_buffer, ImageParameters(sharpening=sharpening)
            )
            validate_rgb_array(post_sharpening)
            ratios = _measure_clipping_ratios(analysis_source, post_sharpening)
            np.clip(post_sharpening, 0.0, 1.0, out=post_sharpening)
            post_laplacian_variance = _laplacian_variance_from_clipped_rgb(
                post_sharpening
            )
            gain = (post_laplacian_variance + _LAPLACIAN_GAIN_FLOOR) / (
                base_laplacian_variance + _LAPLACIAN_GAIN_FLOOR
            )
            clipping_ok = _within_clipping_limits(ratios, config)
            gain_ok = gain <= config.max_sharpening_laplacian_gain
            if clipping_ok and gain_ok:
                break
            if not gain_ok:
                reduced_edge = True
            if not clipping_ok:
                reduced_clipping = True
            sharpening = _step_down_strength(sharpening, SHARPENING_STEP)
            ratios = None
        if reduced_edge:
            adjustments.append("sharpening_edge_gain_reduced")
        if reduced_clipping:
            adjustments.append("sharpening_clipping_reduced")

    if ratios is None:
        ratios = evaluate_from_base(after_contrast, sharpening)

    # 锐化退至 0 后若仍存在新增裁剪，再依次回调正向对比度与色调
    if not _within_clipping_limits(ratios, config) and contrast > 0.0:
        while contrast > 0.0 and not _within_clipping_limits(ratios, config):
            contrast = _step_down_strength(contrast, CONTRAST_STEP)
            np.copyto(after_contrast, after_tone)
            if contrast != 0.0:
                after_contrast = apply_adjustments_in_place(
                    after_contrast, ImageParameters(contrast=contrast)
                )
            ratios = evaluate_from_base(after_contrast, sharpening)
        adjustments.append("contrast_clipping_reduced")

    if not _within_clipping_limits(ratios, config) and (
        exposure != 0.0 or gamma != 1.0
    ):
        while (exposure != 0.0 or gamma != 1.0) and not _within_clipping_limits(
            ratios, config
        ):
            exposure, gamma = _step_toward_neutral_tone(exposure, gamma)
            np.copyto(work_buffer, denoised)
            result = apply_adjustments_in_place(
                work_buffer,
                ImageParameters(
                    exposure=exposure,
                    gamma=gamma,
                    contrast=contrast,
                    sharpening=sharpening,
                ),
            )
            validate_rgb_array(result)
            ratios = _measure_clipping_ratios(analysis_source, result)
        adjustments.append("tone_clipping_reduced")

    candidate = ImageParameters(
        exposure=exposure,
        gamma=gamma,
        contrast=contrast,
        denoising=denoising,
        sharpening=sharpening,
    )
    return candidate, adjustments


def _guard_at_preview_scale(
    preview_source: np.ndarray,
    parameters: ImageParameters,
    config: SuggestionPipelineConfig,
) -> tuple[ImageParameters, list[str]]:
    """在原始预览分辨率做最终锐化增益与裁剪复核，捕获分析缩图漏检的细小异常

    启用降噪时只生成一份降噪底图，关闭时直接读取预览源图。
    各次复核共用一份工作图，超限时采用较大的回退步长，减少预览尺寸下的渲染次数。
    """
    adjustments: list[str] = []
    if parameters == ImageParameters():
        return parameters, adjustments

    exposure = parameters.exposure
    gamma = parameters.gamma
    contrast = parameters.contrast
    denoising = parameters.denoising
    sharpening = parameters.sharpening

    # 降噪不参与回退，在预览尺度最多执行一次
    if denoising > 0.0:
        denoised_preview = apply_adjustments_in_place(
            preview_source.copy(), ImageParameters(denoising=denoising)
        )
    else:
        denoised_preview = preview_source

    work_buffer = np.empty_like(preview_source)

    def evaluate_preview(
        exposure_value: float,
        gamma_value: float,
        contrast_value: float,
        sharpening_value: float,
    ) -> tuple[float, float]:
        np.copyto(work_buffer, denoised_preview)
        result = apply_adjustments_in_place(
            work_buffer,
            ImageParameters(
                exposure=exposure_value,
                gamma=gamma_value,
                contrast=contrast_value,
                sharpening=sharpening_value,
            ),
        )
        validate_rgb_array(result)
        return _measure_clipping_ratios(preview_source, result)

    # 对同一锐化候选在预览尺度同时复核新增裁剪与 Laplacian 增益，避免降锐化后增益反弹超限
    ratios: tuple[float, float] | None = None
    if sharpening > 0.0:
        np.copyto(work_buffer, denoised_preview)
        pre_sharpening = apply_adjustments_in_place(
            work_buffer,
            ImageParameters(exposure=exposure, gamma=gamma, contrast=contrast),
        )
        validate_rgb_array(pre_sharpening)
        np.clip(pre_sharpening, 0.0, 1.0, out=pre_sharpening)
        base_laplacian_variance = _laplacian_variance_from_clipped_rgb(pre_sharpening)

        reduced_edge = False
        reduced_clipping = False
        while sharpening > 0.0:
            np.copyto(work_buffer, denoised_preview)
            post_sharpening = apply_adjustments_in_place(
                work_buffer,
                ImageParameters(
                    exposure=exposure,
                    gamma=gamma,
                    contrast=contrast,
                    sharpening=sharpening,
                ),
            )
            validate_rgb_array(post_sharpening)
            ratios = _measure_clipping_ratios(preview_source, post_sharpening)
            np.clip(post_sharpening, 0.0, 1.0, out=post_sharpening)
            post_laplacian_variance = _laplacian_variance_from_clipped_rgb(
                post_sharpening
            )
            gain = (post_laplacian_variance + _LAPLACIAN_GAIN_FLOOR) / (
                base_laplacian_variance + _LAPLACIAN_GAIN_FLOOR
            )
            clipping_ok = _within_clipping_limits(ratios, config)
            gain_ok = gain <= config.max_sharpening_laplacian_gain
            if clipping_ok and gain_ok:
                break
            if not gain_ok:
                reduced_edge = True
            if not clipping_ok:
                reduced_clipping = True
            sharpening = _step_down_strength(sharpening, SHARPENING_STEP, coarse=True)
            ratios = None
        if reduced_edge:
            adjustments.append("preview_sharpening_edge_gain_reduced")
        if reduced_clipping:
            adjustments.append("preview_sharpening_clipping_reduced")

    if ratios is None:
        ratios = evaluate_preview(exposure, gamma, contrast, sharpening)

    if not _within_clipping_limits(ratios, config) and contrast > 0.0:
        while contrast > 0.0 and not _within_clipping_limits(ratios, config):
            contrast = _step_down_strength(contrast, CONTRAST_STEP, coarse=True)
            ratios = evaluate_preview(exposure, gamma, contrast, sharpening)
        adjustments.append("preview_contrast_clipping_reduced")

    if not _within_clipping_limits(ratios, config) and (
        exposure != 0.0 or gamma != 1.0
    ):
        while (exposure != 0.0 or gamma != 1.0) and not _within_clipping_limits(
            ratios, config
        ):
            exposure, gamma = _step_toward_neutral_tone(exposure, gamma, coarse=True)
            ratios = evaluate_preview(exposure, gamma, contrast, sharpening)
        adjustments.append("preview_tone_clipping_reduced")

    candidate = ImageParameters(
        exposure=exposure,
        gamma=gamma,
        contrast=contrast,
        denoising=denoising,
        sharpening=sharpening,
    )
    return candidate, adjustments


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
    if denoising.denoising > 0.0:
        denoised = apply_adjustments_in_place(
            analysis_source.copy(), ImageParameters(denoising=denoising.denoising)
        )
    else:
        denoised = analysis_source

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
    candidate, adjustments = _guard_at_analysis_scale(
        analysis_source, denoised, after_tone, candidate, config
    )
    del analysis_source, denoised, after_tone

    # 预览尺寸大于分析副本时，在原始预览尺度执行最终锐化增益与裁剪复核
    if max(preview_source.shape[:2]) > config.analysis_max_size:
        candidate, preview_adjustments = _guard_at_preview_scale(
            preview_source, candidate, config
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
