"""单图项目的参数编辑、原始文件与预览资源"""

import asyncio
import json
from collections import OrderedDict
from hashlib import sha256
from typing import NamedTuple
from uuid import UUID, uuid4

import numpy as np

from .editor import ParameterEditor
from .image.io import decode_image, encode_image
from .image.metrics import compute_image_metrics
from .image.pipeline import render_image
from .image.preview import prepare_preview_source
from .models.parameters import ImageParameters
from .models.project import PreviewSnapshot, ProjectSnapshot, SourceImageInfo

# 单个项目的预览缓存容量，包含当前预览
_PREVIEW_CACHE_LIMIT = 10


class _PreviewResult(NamedTuple):
    """同一次渲染生成的预览快照与 WebP 图像数据"""

    snapshot: PreviewSnapshot
    data: bytes


class ImageProject:
    """单图项目，管理原始文件、参数编辑与预览缓存"""

    def __init__(self, data: bytes) -> None:
        """从图像文件的完整字节数据创建项目

        初始化时同步解码原图、生成只读预览源图，并按中性参数渲染初始预览。
        """
        # 记录方向校正后的原图尺寸
        # 生成只读预览源图后即可释放全分辨率数组
        source, bit_depth = decode_image(data)
        height, width = source.shape[:2]
        # 解码结果已是标准图像，缩放前可省去一次全分辨率扫描
        self._source_preview = prepare_preview_source(source, validate_input=False)
        self._source_preview.flags.writeable = False
        del source

        # 保留原始文件供导出时重新解码，使用文件摘要核对原图身份
        self._source_bytes = data
        self._source_image = SourceImageInfo(
            sha256=sha256(data).hexdigest(),
            width=width,
            height=height,
            bit_depth=bit_depth,
        )

        # 每次打开文件都分配新的项目标识，独立记录本次编辑历史
        self._project_id = uuid4()
        self.editor = ParameterEditor()

        # 中性参数下的预览指标可直接用作原图指标
        # 单独保留原图指标，便于初始预览被淘汰后继续比较调节效果
        parameters = self.editor.snapshot.current_parameters
        initial = self._render_preview(parameters)
        self._original_metrics = initial.snapshot.metrics

        # 项目内的预览源图和编码设置固定，按参数即可复用历史预览
        self._preview_cache: OrderedDict[ImageParameters, _PreviewResult] = (
            OrderedDict()
        )
        self._preview_cache[parameters] = initial

    @property
    def source_bytes(self) -> bytes:
        """导出全分辨率图像时使用的原始文件内容"""
        return self._source_bytes

    @property
    def source_preview(self) -> np.ndarray:
        """交互渲染共用的只读预览源图"""
        return self._source_preview

    def _render_preview(self, parameters: ImageParameters) -> _PreviewResult:
        """按指定参数渲染预览，返回图像指标、预览标识和 WebP 数据"""
        # 每次从生成后保持只读的标准预览源图重新渲染
        rendered = render_image(self.source_preview, parameters, validate_input=False)

        # 渲染出口已检查有限性并裁剪，指标计算和编码共用该结果
        # 在量化和有损编码前统计指标，排除编码误差对分析结果的影响
        metrics = compute_image_metrics(rendered, validate_input=False)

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

    async def ensure_preview(self) -> PreviewSnapshot | None:
        """获取当前参数对应的预览快照

        缓存命中时直接返回预览快照，未命中时在线程池中渲染。
        渲染完成后若参数版本仍然一致，则缓存结果并返回快照，否则丢弃结果并返回 None。
        """
        # 撤销、重做和历史跳转都可以直接复用目标参数对应的预览
        cached = self._get_cached_preview()
        if cached is not None:
            return cached.snapshot

        # 从同一份快照取得渲染参数和用于核对结果的版本号
        state = self.editor.snapshot
        parameters = state.current_parameters
        result = await asyncio.to_thread(self._render_preview, parameters)

        # 回到事件循环后核对版本，避免过期任务挤出当前预览
        if self.editor.snapshot.revision != state.revision:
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
            preview=preview.snapshot if preview is not None else None,
        )

    def get_preview_bytes(self, project_id: UUID, preview_key: str) -> bytes | None:
        """按项目标识和参数摘要读取当前 WebP 预览

        若项目标识或参数摘要不匹配，或当前预览尚未就绪，则返回 None。
        """
        # 不同项目可能使用相同的调节参数，先排除切换项目前发出的请求
        if project_id != self._project_id:
            return None

        # 参数修改后，浏览器仍可能请求上一次状态快照中的预览地址
        preview = self._get_cached_preview()
        if preview is None or preview.snapshot.preview_key != preview_key:
            return None
        return preview.data
