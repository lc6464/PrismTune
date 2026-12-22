"""单图项目的参数编辑、原始文件与预览资源"""

import asyncio
import json
from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import sha256
from threading import Event
from typing import NamedTuple, Self
from uuid import UUID, uuid4

import numpy as np

from .editor import ParameterEditor
from .image.io import encode_image
from .image.metrics import compute_image_metrics
from .image.pipeline import render_image
from .image.preview import prepare_preview_from_bytes
from .image.suggestions.pipeline import suggest_parameters
from .models.parameters import ImageParameters, SuggestedParameters
from .models.persistence import ProjectFile, ProjectSummary, SuggestionMetadata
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
# 标识生成建议的算法组合，既有项目沿用生成时记录的版本
_SUGGESTION_VERSION = "1"


class PreviewResult(NamedTuple):
    """同一次渲染生成的预览快照、WebP 数据及其强 ETag"""

    snapshot: PreviewSnapshot
    data: bytes
    etag: str


class ImageProject:
    """单图项目，管理原始文件、参数编辑与预览缓存"""

    def __init__(
        self, data: bytes, *, parameter_snapshot: ParameterSnapshot | None = None
    ) -> None:
        """从原始图像文件和可选的参数快照创建项目

        初始化时同步生成只读预览源图和原图预览，恢复非中性参数时另行渲染当前结果。
        """
        # 解码前先恢复编辑状态，每次打开都分配独立的运行时项目标识
        self.editor = ParameterEditor(snapshot=parameter_snapshot)
        self._project_id = uuid4()
        self.suggestion_status: SuggestionStatus = "idle"
        self._suggestion_metadata: SuggestionMetadata | None = None
        # 上传预览可独立于磁盘项目存在，首次创建或重新打开后才绑定
        self.disk_project: ProjectSummary | None = None

        # 从原始文件逐通道缩图，省去全分辨率三通道浮点数组
        # 保留只读预览源图，后续调节均从同一份像素数据开始
        preview, (width, height), bit_depth, self._source_format = (
            prepare_preview_from_bytes(data)
        )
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
        self._preview_cache: OrderedDict[ImageParameters, PreviewResult] = OrderedDict()
        parameters = self.editor.snapshot.current_parameters
        if parameters != _NEUTRAL_PARAMETERS:
            initial = self._render_preview(parameters)
            if initial is None:
                raise RuntimeError("恢复项目时未生成当前参数预览")
            self._preview_cache[parameters] = initial
        self._failed_preview_revision: int | None = None

    @classmethod
    def from_file(cls, project_file: ProjectFile, data: bytes) -> Self:
        """从磁盘项目恢复编辑状态和建议来源，重新生成首帧与原图指标"""
        project = cls(data, parameter_snapshot=project_file.parameters)
        if (
            project._source_format != project_file.source_format
            or project._source_image != project_file.source_image
        ):
            raise ValueError("原图信息与项目文件不一致")
        project.disk_project = project_file.summary
        project._suggestion_metadata = project_file.suggestion_metadata
        return project

    def create_file(self, name: str) -> ProjectFile:
        """为新项目分配磁盘标识并生成首次写入的文件快照"""
        if self.disk_project is not None:
            raise ValueError("当前项目已绑定磁盘项目")
        return ProjectFile.from_project_snapshot(
            self.snapshot,
            project_id=uuid4(),
            name=name,
            suggestion_metadata=self._suggestion_metadata,
        )

    def capture_file(self) -> ProjectFile:
        """在同一次编辑提交中捕获磁盘身份、参数和对应的建议生成信息"""
        disk = self.disk_project
        if disk is None:
            raise ValueError("当前项目尚未绑定磁盘项目")
        return ProjectFile.from_project_snapshot(
            self.snapshot,
            project_id=disk.project_id,
            name=disk.name,
            created_at=disk.created_at,
            suggestion_metadata=self._suggestion_metadata,
        )

    def set_suggestions(self, suggestions: SuggestedParameters) -> None:
        """接收当前原图的建议结果并记录生成时间与算法版本"""
        self._suggestion_metadata = SuggestionMetadata(
            source_sha256=self._source_image.sha256,
            algorithm_version=_SUGGESTION_VERSION,
            generated_at=datetime.now(timezone.utc),
        )
        self.editor.set_suggestions(suggestions)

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
        # 手动调节项可以多于算法提供的建议项
        values = result.parameters.model_dump(
            include=set(SuggestedParameters.model_fields)
        )
        if not result.initial_denoising.is_available:
            values["denoising"] = None
        return SuggestedParameters.model_validate(values)

    def _render_preview(
        self, parameters: ImageParameters, cancel: Event | None = None
    ) -> PreviewResult | None:
        """渲染预览并计算指标，收到取消信号时在阶段之间提前返回 None"""
        # 任务在线程池中等待期间也可能发生编辑或换图
        if cancel is not None and cancel.is_set():
            return None

        # 中性参数直接统计和编码只读源图，省去渲染管线的工作副本
        if parameters == _NEUTRAL_PARAMETERS:
            rendered = self.source_preview
            key = "original"
        else:
            rendered = render_image(
                self.source_preview, parameters, validate_input=False
            )
            # 按固定字段顺序生成参数摘要，使相同参数对应同一预览地址
            # 正负零在参数比较时相等，序列化前统一为正零
            values = {
                name: 0.0 if value == 0.0 else value
                for name, value in parameters.model_dump().items()
            }
            key = sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
        if cancel is not None and cancel.is_set():
            return None

        # 预览源图和渲染结果均已满足标准图像约束
        # 在量化和有损编码前统计指标，排除编码误差对分析结果的影响
        metrics = compute_image_metrics(rendered, validate_input=False)
        if cancel is not None and cancel.is_set():
            return None

        # 资源地址由参数决定，强 ETag 则对应实际返回的 WebP 字节
        data = encode_image(rendered, "WEBP", validate_input=False)
        return PreviewResult(
            PreviewSnapshot(preview_key=key, metrics=metrics),
            data,
            f'"{sha256(data).hexdigest()}"',
        )

    def _get_cached_preview(self) -> PreviewResult | None:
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
            source_format=self._source_format,
            source_image=self._source_image,
            original_metrics=self._original_preview.snapshot.metrics,
            parameters=self.editor.snapshot,
            suggestion_status=self.suggestion_status,
            preview=preview.snapshot if preview is not None else None,
            preview_failed=self.preview_failed,
        )

    def get_preview(self, project_id: UUID, preview_key: str) -> PreviewResult | None:
        """按项目标识读取原图或当前结果的 WebP 预览

        original 指向固定的原图预览，参数摘要仅匹配当前编辑结果。
        """
        # 不同项目可能使用相同的调节参数，先排除切换项目前发出的请求
        if project_id != self._project_id:
            return None
        if preview_key == "original":
            return self._original_preview

        # 参数修改后，浏览器仍可能请求上一次状态快照中的预览地址
        preview = self._get_cached_preview()
        if preview is None or preview.snapshot.preview_key != preview_key:
            return None
        return preview
