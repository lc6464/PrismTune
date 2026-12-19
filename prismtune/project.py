"""单图项目的参数编辑、原始文件与预览资源"""

import asyncio
import json
from collections import OrderedDict
from hashlib import sha256
from threading import Event
from typing import NamedTuple
from uuid import UUID, uuid4

import numpy as np

from .editor import ParameterEditor, RevisionConflictError
from .image.io import _ExportEncodingSpec, decode_image, encode_image
from .image.metrics import compute_image_metrics
from .image.pipeline import render_image
from .image.preview import prepare_preview_from_bytes
from .image.suggestions.pipeline import suggest_parameters
from .models.parameters import ImageParameters, SuggestedParameters
from .models.project import (
    PreviewSnapshot,
    ProjectSnapshot,
    SourceImageInfo,
    SuggestionStatus,
)
from .models.snapshot import ParameterSnapshot

# 中性参数始终对应独立保留的原图预览
_NEUTRAL_PARAMETERS = ImageParameters()
# 插入新预览前，历史预览的 WebP 数据最多保留 50 MiB
_PREVIEW_CACHE_BYTE_LIMIT = 50 * 1024 * 1024


class _PreviewResult(NamedTuple):
    """同一次渲染生成的预览快照与 WebP 图像数据"""

    snapshot: PreviewSnapshot
    data: bytes


class ExportOptionsError(ValueError):
    """输出格式或编码选项不符合导出要求"""


class ExportResult(NamedTuple):
    """原始分辨率导出的文件字节与输出元数据"""

    data: bytes
    media_type: str
    filename: str
    format: str
    bit_depth: int
    revision: int
    width: int
    height: int


def _render_export_bytes(
    source_bytes: bytes,
    parameters: ImageParameters,
    spec: _ExportEncodingSpec,
    filename: str,
    revision: int,
) -> ExportResult:
    """在工作线程中从不可变原始字节重新解码、按固定管线渲染并编码导出文件"""
    # 导出任务独占解码后的全分辨率数组，原地执行渲染并尽早释放浮点缓冲
    source, _ = decode_image(source_bytes)
    rendered = render_image(
        source, parameters, validate_input=False, in_place=True
    )
    del source
    height, width, _ = rendered.shape
    data = spec._encode(rendered, validate_input=False)
    del rendered
    return ExportResult(
        data=data,
        media_type=spec.media_type,
        filename=filename,
        format=spec.output_format,
        bit_depth=spec.bit_depth,
        revision=revision,
        width=width,
        height=height,
    )


class ImageProject:
    """单图项目，管理原始文件、参数编辑与预览缓存"""

    def __init__(
        self, data: bytes, *, parameter_snapshot: ParameterSnapshot | None = None
    ) -> None:
        """从原始图像文件和可选的参数快照创建项目

        初始化时同步生成只读预览源图和原图预览，恢复非中性参数时另行渲染当前结果。
        """
        # 解码前先恢复编辑状态，每次打开都分配独立的运行时项目标识
        self.editor = (
            ParameterEditor.from_snapshot(parameter_snapshot)
            if parameter_snapshot is not None
            else ParameterEditor()
        )
        self._project_id = uuid4()
        self.suggestion_status: SuggestionStatus = "idle"

        # 从原始文件逐通道缩图，省去全分辨率三通道浮点数组
        # 保留只读预览源图，后续调节均从同一份像素数据开始
        preview, (width, height), bit_depth = prepare_preview_from_bytes(data)
        preview.flags.writeable = False
        self._source_preview = preview

        # 保留原始文件供导出时重新解码，使用文件摘要核对原图身份
        self._source_bytes = data
        self._source_image = SourceImageInfo(
            sha256=sha256(data).hexdigest(),
            width=width,
            height=height,
            bit_depth=bit_depth,
        )

        # 原图对比、参数重置与建议计算共用同一份原图预览和指标
        original = self._render_preview(_NEUTRAL_PARAMETERS)
        if original is None:
            raise RuntimeError("初始化项目时未生成原图预览")
        self._original_preview = original

        # 项目内的预览源图和编码设置固定，按参数即可复用历史预览
        self._preview_cache: OrderedDict[ImageParameters, _PreviewResult] = (
            OrderedDict()
        )
        parameters = self.editor.snapshot.current_parameters
        if parameters != _NEUTRAL_PARAMETERS:
            initial = self._render_preview(parameters)
            if initial is None:
                raise RuntimeError("恢复项目时未生成当前参数预览")
            self._preview_cache[parameters] = initial
        self._failed_preview_revision: int | None = None

    @property
    def project_id(self) -> UUID:
        """本次打开项目的运行时标识"""
        return self._project_id

    @property
    def source_bytes(self) -> bytes:
        """导出全分辨率图像时使用的原始文件内容"""
        return self._source_bytes

    @property
    def source_preview(self) -> np.ndarray:
        """交互渲染共用的只读预览源图"""
        return self._source_preview

    def compute_suggestions(self) -> SuggestedParameters:
        """基于只读预览源图和同尺度原图指标计算调节建议"""
        result = suggest_parameters(
            self.source_preview,
            original_metrics=self._original_preview.snapshot.metrics,
            validate_input=False,
        )

        # 取组合安全回退后的最终值，仅用初始降噪诊断判断该项是否可用
        values = result.parameters.model_dump()
        if not result.initial_denoising.is_available:
            values["denoising"] = None
        return SuggestedParameters.model_validate(values)

    def _render_preview(
        self, parameters: ImageParameters, cancel: Event | None = None
    ) -> _PreviewResult | None:
        """渲染预览并计算指标，收到取消信号时在阶段之间提前返回 None"""
        # 任务在线程池中等待期间也可能发生编辑或换图
        if cancel is not None and cancel.is_set():
            return None

        # 中性参数直接统计和编码只读源图，省去渲染管线的工作副本
        rendered = self.source_preview
        if parameters != _NEUTRAL_PARAMETERS:
            rendered = render_image(rendered, parameters, validate_input=False)
        if cancel is not None and cancel.is_set():
            return None

        # 预览源图和渲染结果均已满足标准图像约束
        # 在量化和有损编码前统计指标，排除编码误差对分析结果的影响
        metrics = compute_image_metrics(rendered, validate_input=False)
        if cancel is not None and cancel.is_set():
            return None

        # 按固定字段顺序生成参数摘要，使相同参数对应同一预览地址
        # 正负零在参数比较时相等，序列化前统一为正零
        values = {
            name: 0.0 if value == 0.0 else value
            for name, value in parameters.model_dump().items()
        }
        key = sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

        # 缓存 WebP 和对应指标，减少多份浮点图像的内存占用
        return _PreviewResult(
            PreviewSnapshot(preview_key=key, metrics=metrics),
            encode_image(rendered, "WEBP", validate_input=False),
        )

    def _get_cached_preview(self) -> _PreviewResult | None:
        """取得原图或当前调节结果，将命中的历史预览移至缓存末尾"""
        parameters = self.editor.snapshot.current_parameters
        if parameters == _NEUTRAL_PARAMETERS:
            return self._original_preview

        result = self._preview_cache.get(parameters)
        if result is not None:
            self._preview_cache.move_to_end(parameters)
        return result

    @property
    def preview_ready(self) -> bool:
        """当前参数对应的预览是否已缓存"""
        return self._get_cached_preview() is not None

    @property
    def preview_failed(self) -> bool:
        """当前版本的预览生成是否失败"""
        return self._failed_preview_revision == self.editor.snapshot.revision

    async def ensure_preview(
        self, cancel: Event | None = None
    ) -> PreviewSnapshot | None:
        """获取当前参数对应的预览快照

        缓存命中时直接返回预览快照，未命中时在线程池中渲染。
        任务取消或参数版本变化时丢弃结果并返回 None。
        """
        # 撤销、重做和历史跳转都可以直接复用目标参数对应的预览
        cached = self._get_cached_preview()
        if cached is not None:
            return cached.snapshot

        # 从同一份快照取得渲染参数和用于核对结果的版本号
        state = self.editor.snapshot
        parameters = state.current_parameters
        # 重试时清除失败状态，过期任务的异常只属于发起渲染的版本
        self._failed_preview_revision = None
        try:
            result = await asyncio.to_thread(self._render_preview, parameters, cancel)
        except Exception:
            if cancel is None or not cancel.is_set():
                self._failed_preview_revision = state.revision
            raise

        # WebP 编码期间仍可能换图或编辑，回到事件循环后再决定是否写入缓存
        if (
            result is None
            or (cancel is not None and cancel.is_set())
            or self.editor.snapshot.revision != state.revision
        ):
            return None

        # 同一版本的并发渲染可能已有结果写入，直接复用
        cached = self._get_cached_preview()
        if cached is not None:
            return cached.snapshot

        # 为新结果腾出一个历史槽位，并将已有 WebP 总量降至预算以内
        # 最新结果始终完整保留，超出预算的部分在下次插入前回收
        cache = self._preview_cache
        limit = state.history.limit
        size = sum(len(entry.data) for entry in cache.values())
        while len(cache) >= limit or size > _PREVIEW_CACHE_BYTE_LIMIT:
            _, oldest = cache.popitem(last=False)
            size -= len(oldest.data)
        cache[parameters] = result
        return result.snapshot

    @property
    def snapshot(self) -> ProjectSnapshot:
        """当前项目的只读快照，读取时将命中的预览标记为最近使用"""
        preview = self._get_cached_preview()
        return ProjectSnapshot(
            project_id=self._project_id,
            source_image=self._source_image,
            original_metrics=self._original_preview.snapshot.metrics,
            parameters=self.editor.snapshot,
            suggestion_status=self.suggestion_status,
            preview=preview.snapshot if preview is not None else None,
            preview_failed=self.preview_failed,
        )

    def get_preview_bytes(self, project_id: UUID, preview_key: str) -> bytes | None:
        """按项目标识读取原图或当前结果的 WebP 预览

        original 指向固定的原图预览，参数摘要仅匹配当前编辑结果。
        """
        # 不同项目可能使用相同的调节参数，先排除切换项目前发出的请求
        if project_id != self._project_id:
            return None
        if preview_key == "original":
            return self._original_preview.data

        # 参数修改后，浏览器仍可能请求上一次状态快照中的预览地址
        preview = self._get_cached_preview()
        if preview is None or preview.snapshot.preview_key != preview_key:
            return None
        return preview.data

    async def export_image(
        self,
        project_id: UUID,
        expected_revision: int,
        *,
        format: str = "PNG",
        quality: int | None = None,
        lossless: bool | None = None,
        png_bit_depth: int | None = None,
    ) -> ExportResult | None:
        """按客户端已确认的项目标识与版本从不可变原始文件导出全分辨率图像

        在同一事件循环执行段内完成项目标识、版本与编码参数校验，冻结原始字节与当前参数快照，
        随后在工作线程中执行解码、渲染与编码。项目标识不匹配时返回 None，版本过期时抛出
        RevisionConflictError；已开始导出的任务按开始时的快照完成，不受后续编辑影响。
        """
        if project_id != self._project_id:
            return None
        if isinstance(expected_revision, bool) or not isinstance(
            expected_revision, int
        ):
            raise TypeError("expected_revision 必须是整数")
        if expected_revision < 0:
            raise ValueError("expected_revision 不能为负数")

        state = self.editor.snapshot
        if state.revision != expected_revision:
            raise RevisionConflictError(expected_revision, state.revision)

        # 只将解析选项时的错误归为请求错误，后续渲染中的异常属于内部故障。
        try:
            spec = _ExportEncodingSpec(
                format,
                quality=quality,
                lossless=lossless,
                png_bit_depth=png_bit_depth,
            )
        except ValueError as error:
            raise ExportOptionsError(str(error)) from error

        source_bytes = self._source_bytes
        parameters = state.current_parameters
        revision = state.revision
        filename = f"prismtune-{project_id.hex[:8]}-r{revision}.{spec.extension}"

        return await asyncio.to_thread(
            _render_export_bytes,
            source_bytes,
            parameters,
            spec,
            filename,
            revision,
        )
