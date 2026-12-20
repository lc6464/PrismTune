"""单图项目的参数编辑、原始文件与预览资源"""

import asyncio
import json
from collections import OrderedDict
from hashlib import sha256
from threading import Event
from typing import NamedTuple
from uuid import UUID, uuid4

import numpy as np

from .editor import ParameterEditor
from .image.io import encode_image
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

# 单个项目的预览缓存容量，包含当前预览
_PREVIEW_CACHE_LIMIT = 10


class _PreviewResult(NamedTuple):
    """同一次渲染生成的预览快照与 WebP 图像数据"""

    snapshot: PreviewSnapshot
    data: bytes


class ImageProject:
    """单图项目，管理原始文件、参数编辑与预览缓存"""

    def __init__(
        self, data: bytes, *, parameter_snapshot: ParameterSnapshot | None = None
    ) -> None:
        """从原始图像文件和可选的参数快照创建项目

        初始化时同步解码原图、生成只读预览源图，并按当前参数渲染初始预览。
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

        # 仅渲染当前历史位置，中性参数下可直接复用首帧指标
        parameters = self.editor.snapshot.current_parameters
        initial = self._render_preview(parameters)

        assert initial is not None  # 首帧随项目同步创建，始终完成渲染

        # 原图对比在刷新、重连和历史预览淘汰后仍需可用
        # 中性首帧直接共享 WebP 字节，恢复非中性项目时从只读源图编码
        if parameters == ImageParameters():
            self._original_metrics = initial.snapshot.metrics
            self._original_preview_bytes = initial.data
        else:
            # 非中性首帧已包含调节效果，原图指标从同一尺度的只读源图计算
            self._original_metrics = compute_image_metrics(
                self.source_preview, validate_input=False
            )
            self._original_preview_bytes = encode_image(
                self.source_preview, "WEBP", validate_input=False
            )

        # 项目内的预览源图和编码设置固定，按参数即可复用历史预览
        self._preview_cache: OrderedDict[ImageParameters, _PreviewResult] = (
            OrderedDict()
        )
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
            original_metrics=self._original_metrics,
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

        # 每次从生成后保持只读的标准预览源图重新渲染
        rendered = render_image(self.source_preview, parameters, validate_input=False)
        if cancel is not None and cancel.is_set():
            return None

        # 渲染出口已检查有限性并裁剪，指标计算和编码共用该结果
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
        """查找当前参数对应的预览，命中时将其移至缓存末尾"""
        parameters = self.editor.snapshot.current_parameters
        result = self._preview_cache.get(parameters)
        if result is not None:
            self._preview_cache.move_to_end(parameters)
        return result

    @property
    def preview_ready(self) -> bool:
        """当前参数对应的预览是否已缓存"""
        return self.editor.snapshot.current_parameters in self._preview_cache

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

        # 将最新使用的预览移至末尾，超出容量时淘汰首项
        self._preview_cache[parameters] = result
        self._preview_cache.move_to_end(parameters)
        if len(self._preview_cache) > _PREVIEW_CACHE_LIMIT:
            self._preview_cache.popitem(last=False)
        return result.snapshot

    @property
    def snapshot(self) -> ProjectSnapshot:
        """当前项目的只读快照，读取时将命中的预览标记为最近使用"""
        preview = self._get_cached_preview()
        return ProjectSnapshot(
            project_id=self._project_id,
            source_image=self._source_image,
            original_metrics=self._original_metrics,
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
            return self._original_preview_bytes

        # 参数修改后，浏览器仍可能请求上一次状态快照中的预览地址
        preview = self._get_cached_preview()
        if preview is None or preview.snapshot.preview_key != preview_key:
            return None
        return preview.data
