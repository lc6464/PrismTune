"""预览渲染的同步计算与异步协调

同步函数只做图像计算，不访问会话；RenderService 负责缓存、去重、并发限制与
线程调度，同样不导入 ProjectSession。渲染结果能否成为当前预览，由会话按
revision 判断。
"""

import asyncio
import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Coroutine
from dataclasses import asdict, dataclass
from io import BytesIO
from types import MappingProxyType
from typing import Any

import numpy as np
from PIL import Image

from .image.io import WEBP_METHOD, decode_image, encode_image
from .image.metrics import ImageMetrics, compute_image_metrics
from .image.pipeline import PIPELINE_VERSION, render_image
from .image.preview import prepare_preview_source
from .image.render_params import RenderParams
from .models.parameters import ImageParameters
from .parameter_mapping import to_render_params

PREVIEW_MAX_WIDTH = 1024
PREVIEW_MAX_HEIGHT = 1024
PREVIEW_CACHE_CAPACITY = 10
# 预览编码配置的唯一来源：实际编码与缓存键都读取这里；只读，防止运行时被误改
PREVIEW_ENCODING = MappingProxyType(
    {
        "format": "WEBP",
        "quality": 80,
        "lossless": False,
        "method": WEBP_METHOD,
    }
)


class InvalidImageError(ValueError):
    """上传数据无法解码为受支持的图片；__cause__ 为 decode_image 抛出的原始 ValueError

    只包装解码与图像校验阶段。预览缩放和指标计算中的异常不属于用户输入问题，
    保持原样向上传播。继承 ValueError，原有按 ValueError 处理的调用方不受影响。
    """


@dataclass(frozen=True, eq=False)
class SourceImages:
    """已接受图片的运行时资源；preview_source 为只读的未增强预览基础图"""

    source_hash: str
    preview_source: np.ndarray
    original_width: int
    original_height: int
    original_format: str
    original_metrics: ImageMetrics


@dataclass(frozen=True)
class PreviewResult:
    """可跨 revision 复用的预览结果，不携带 revision 或耗时信息"""

    render_key: str
    webp: bytes
    metrics: ImageMetrics


def compute_render_key(source: SourceImages, params: RenderParams) -> str:
    """由源图内容、预览尺寸、渲染语义与编码配置计算缓存键，不含 revision"""
    height, width = source.preview_source.shape[:2]
    payload = {
        "source_hash": source.source_hash,
        "preview_size": [width, height],
        "pipeline_version": PIPELINE_VERSION,
        "render_params": asdict(params),
        "encoding": dict(PREVIEW_ENCODING),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_source(
    data: bytes,
    *,
    max_width: int = PREVIEW_MAX_WIDTH,
    max_height: int = PREVIEW_MAX_HEIGHT,
) -> SourceImages:
    """解码原图并生成只读预览基础图与原图指标，不保留全分辨率数组

    Raises:
        InvalidImageError: decode_image 拒绝了数据（损坏、格式或尺寸不受支持等）。
        TypeError: data 不是 bytes，属于调用方的程序错误，不作为图片无效处理。
    """
    try:
        original = decode_image(data)
    except ValueError as error:
        raise InvalidImageError("图像数据无效") from error
    original_height, original_width = original.shape[:2]
    preview_source = prepare_preview_source(
        original, max_width=max_width, max_height=max_height
    )
    # prepare_preview_source 总是返回独立数组，释放原图后不存在可写别名
    del original
    preview_source.flags.writeable = False

    # decode_image 已校验数据，这里只读取文件头中的格式名
    with Image.open(BytesIO(data)) as header:
        original_format = header.format

    return SourceImages(
        source_hash=hashlib.sha256(data).hexdigest(),
        preview_source=preview_source,
        original_width=original_width,
        original_height=original_height,
        original_format=original_format,
        original_metrics=compute_image_metrics(preview_source),
    )


def render_preview_sync(source: SourceImages, params: RenderParams) -> PreviewResult:
    """从预览基础图渲染一次，并计算编码前结果的指标与 WebP 字节"""
    rendered = render_image(source.preview_source, params)
    metrics = compute_image_metrics(rendered)
    webp = encode_image(
        rendered,
        format=PREVIEW_ENCODING["format"],
        quality=PREVIEW_ENCODING["quality"],
        lossless=PREVIEW_ENCODING["lossless"],
    )
    return PreviewResult(
        render_key=compute_render_key(source, params),
        webp=webp,
        metrics=metrics,
    )


async def _run_in_thread[T](function: Callable[..., T], *args: Any) -> T:
    """在线程中执行同步计算；即使本协程被取消，也等线程真正结束才返回

    线程中的 NumPy / Numba 计算无法中断。若在线程运行时就让调用方的
    ``async with semaphore`` 退出，执行槽会被提前释放，下一次计算与仍在
    运行的线程同时占用内存。
    """
    thread = asyncio.ensure_future(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(thread)
    except asyncio.CancelledError:
        while not thread.done():
            try:
                await asyncio.wait({thread})
            except asyncio.CancelledError:
                continue
        raise


class RenderService:
    """预览渲染与图片加载的异步协调器

    所有状态只在事件循环线程中读写，因此不需要锁。计算任务由服务持有，
    调用方通过 shield 包装的 Future 等待，取消等待不会取消共享计算。
    """

    def __init__(
        self,
        *,
        capacity: int = PREVIEW_CACHE_CAPACITY,
        max_width: int = PREVIEW_MAX_WIDTH,
        max_height: int = PREVIEW_MAX_HEIGHT,
        render: Callable[[SourceImages, RenderParams], PreviewResult] = (
            render_preview_sync
        ),
        load: Callable[..., SourceImages] = load_source,
    ) -> None:
        for name, value in (
            ("capacity", capacity),
            ("max_width", max_width),
            ("max_height", max_height),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} 必须是正整数")
            if value < 1:
                raise ValueError(f"{name} 必须大于 0")
        self._capacity = capacity
        self._max_width = max_width
        self._max_height = max_height
        self._render = render
        self._load = load
        self._cache: OrderedDict[str, PreviewResult] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[PreviewResult | None]] = {}
        self._latest_key: str | None = None
        self._latest_load = 0
        self._preview_slot = asyncio.Semaphore(1)
        self._load_slot = asyncio.Semaphore(1)
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    def submit(
        self, source: SourceImages, parameters: ImageParameters
    ) -> asyncio.Future[PreviewResult | None]:
        """同步登记一次预览请求，返回可等待的结果

        结果为 None 表示请求在开始计算前已被更新的请求取代。登记过程中没有
        await，调用方在会话提交之后立即调用即可保证登记顺序与提交顺序一致。
        """
        self._ensure_open()
        if not isinstance(source, SourceImages):
            raise TypeError("source 必须是 SourceImages")
        params = to_render_params(parameters)
        key = compute_render_key(source, params)
        # 必须先更新 latest_key 再查缓存：即使本次命中缓存，排队中的旧请求也应放弃
        self._latest_key = key

        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            future = asyncio.get_running_loop().create_future()
            future.set_result(cached)
            return future

        task = self._inflight.get(key)
        if task is None:
            task = self._spawn(self._render_preview(key, source, params))
            self._inflight[key] = task
            task.add_done_callback(lambda done: self._release_inflight(key, done))
        return asyncio.shield(task)

    async def load(self, data: bytes) -> SourceImages | None:
        """加载一张上传图片；被更新的加载请求取代时返回 None

        这里的“最新加载”只用于跳过注定不会被采用的解码；图片是否被接受，
        仍由会话的上传凭证决定。
        """
        self._ensure_open()
        self._latest_load += 1
        task = self._spawn(self._load_source(self._latest_load, data))
        return await asyncio.shield(task)

    async def aclose(self) -> None:
        """停止接受请求，排队任务直接结束，等待运行中的计算真正完成"""
        self._closed = True
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    @property
    def cache_keys(self) -> tuple[str, ...]:
        """按最近使用顺序排列的缓存键，最旧的在前"""
        return tuple(self._cache)

    async def _render_preview(
        self, key: str, source: SourceImages, params: RenderParams
    ) -> PreviewResult | None:
        async with self._preview_slot:
            if self._closed or key != self._latest_key:
                return None
            result = await _run_in_thread(self._render, source, params)
        if result.render_key != key:
            raise RuntimeError("渲染结果的缓存键与请求不一致")
        self._store(result)
        return result

    async def _load_source(self, sequence: int, data: bytes) -> SourceImages | None:
        async with self._load_slot:
            if self._closed or sequence != self._latest_load:
                return None
            return await _run_in_thread(
                lambda: self._load(
                    data, max_width=self._max_width, max_height=self._max_height
                )
            )

    def _store(self, result: PreviewResult) -> None:
        # 旧 revision 或旧图片的结果同样写入：键按内容寻址，不会被错误命中
        self._cache[result.render_key] = result
        self._cache.move_to_end(result.render_key)
        while len(self._cache) > self._capacity:
            self._cache.popitem(last=False)

    def _spawn[T](self, coroutine: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        task = asyncio.get_running_loop().create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._forget_task)
        return task

    def _forget_task(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        # 异常已通过 shield 交给等待方；这里读取一次，避免无人等待时的警告
        if not task.cancelled():
            task.exception()

    def _release_inflight(self, key: str, task: asyncio.Task[Any]) -> None:
        if self._inflight.get(key) is task:
            del self._inflight[key]

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RenderService 已关闭")
