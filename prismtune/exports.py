"""原始分辨率导出的任务调度与附件缓存"""

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from threading import Event
from typing import NamedTuple
from uuid import UUID, uuid4

from .connection import ClientConnection
from .image.io import (
    EncoderInitializationError,
    ImageDecodeError,
    ImageEncoder,
    decode_image,
)
from .image.pipeline import render_image
from .models.parameters import ImageParameters
from .models.socket import SocketEvent
from .project import ImageProject

# 附件按最近使用顺序淘汰，单个超大附件至少保留到下一次写入或空闲过期
_CACHE_LIMIT = 3
_CACHE_BYTE_LIMIT = 128 * 1024 * 1024
_CACHE_IDLE_SECONDS = 300


class ExportError(Exception):
    """导出调度失败时返回给请求方的业务错误"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _ExportKey(NamedTuple):
    """项目内可复用的渲染参数与编码选项"""

    project_id: UUID
    parameters: ImageParameters
    encoding: tuple[str, int, int | None, bool]


class ExportResult(NamedTuple):
    """已编码的附件及其缓存过期定时器"""

    key: _ExportKey
    data: bytes
    encoder: ImageEncoder
    expiry: asyncio.TimerHandle


class ExportJob:
    """一次全分辨率渲染所需的输入快照与等待连接"""

    def __init__(self, project: ImageProject, encoder: ImageEncoder) -> None:
        self.id = uuid4()
        self.source = project.source_bytes
        self.encoder = encoder
        self.key = _ExportKey(
            project.project_id,
            project.editor.snapshot.current_parameters,
            encoder.encoding_key,
        )
        self.waiters: set[ClientConnection] = set()
        # 已断线的请求仍然需要结果，其他等待者取消时也要继续计算
        self.detached = False
        self.cancel = Event()

    def render(self) -> bytes | None:
        """在工作线程按受理时的参数导出图像，各阶段之间响应取消信号"""
        if self.cancel.is_set():
            return None
        image, _ = decode_image(self.source)
        if self.cancel.is_set():
            return None

        # 导出独占解码数组，原地处理 48 MP 的 float32 RGB 图像可省去约 549 MiB 副本
        image = render_image(
            image, self.key.parameters, validate_input=False, in_place=True
        )
        if self.cancel.is_set():
            return None
        # 管线已校验最终图像，量化前跳过重复的整图扫描
        return self.encoder.encode(image, validate_input=False)


class ExportManager:
    """在事件循环内管理一个运行任务、一个等待任务和近期导出结果"""

    def __init__(
        self, notify: Callable[[ClientConnection, SocketEvent], Awaitable[None]]
    ) -> None:
        self._notify = notify
        self._running: ExportJob | None = None
        self._queued: ExportJob | None = None
        self._worker: asyncio.Task[None] | None = None
        self._notifications: set[asyncio.Task[None]] = set()
        self._cache: OrderedDict[UUID, ExportResult] = OrderedDict()

    @property
    def busy(self) -> bool:
        """是否仍有导出占用全分辨率处理名额"""
        return self._running is not None

    def start(self, connection: ClientConnection, job: ExportJob) -> dict:
        """复用已有结果或任务，返回本次请求的导出标识和当前状态"""
        # 相同参数在不同历史版本中可共用附件，下载时再按请求版本命名
        for export_id, result in self._cache.items():
            if result.key == job.key:
                self._touch(export_id)
                return {"export_id": str(export_id), "status": "completed"}

        for task in (self._running, self._queued):
            if task is not None and connection in task.waiters and task.key != job.key:
                raise ExportError("EXPORT_PENDING", "请先取消当前导出再发起新请求")

        # 正在停止的任务仍占用计算名额，相同请求可进入等待位重新执行
        if self._running is None:
            self._running = job
            self._worker = asyncio.create_task(self._run())
        elif self._running.key == job.key and not self._running.cancel.is_set():
            job = self._running
        elif self._queued is None:
            self._queued = job
        elif self._queued.key == job.key:
            job = self._queued
        else:
            raise ExportError("EXPORT_QUEUE_FULL", "导出队列已满，请稍后重试")

        job.waiters.add(connection)
        status = "running" if job is self._running else "queued"
        return {"export_id": str(job.id), "status": status}

    def cancel(self, connection: ClientConnection, export_id: UUID) -> None:
        """取消本连接的等待，最后一个请求主动取消时停止任务"""
        for job in (self._running, self._queued):
            if job is None or job.id != export_id or connection not in job.waiters:
                continue
            job.waiters.remove(connection)
            if not job.waiters and not job.detached:
                if job is self._queued:
                    self._queued = None
                else:
                    job.cancel.set()
            return
        raise ExportError("EXPORT_NOT_PENDING", "当前连接没有等待此导出任务")

    def disconnect(self, connection: ClientConnection) -> None:
        """解除物理连接引用，保留已受理的导出供重连后复用"""
        for job in (self._running, self._queued):
            if job is not None and connection in job.waiters:
                job.waiters.remove(connection)
                job.detached = True

    def _publish(self, job: ExportJob, status: str, **details: str) -> None:
        """只向仍在等待本次导出的连接发送状态变化"""
        event = SocketEvent(
            event="export.updated",
            payload={"export_id": str(job.id), "status": status, **details},
        )
        # 各连接的发送锁维持消息顺序，慢连接不占用下一次导出的计算名额
        for client in job.waiters:
            task = asyncio.create_task(self._notify(client, event))
            self._notifications.add(task)
            task.add_done_callback(self._notifications.discard)

    async def _run(self) -> None:
        """串行执行导出，工作线程退出后再交接计算名额"""
        while (job := self._running) is not None:
            try:
                data = await asyncio.to_thread(job.render)
            except EncoderInitializationError as error:
                failure = ("ENCODER_INITIALIZATION_FAILED", str(error))
            except ImageDecodeError:
                failure = ("DECODE_FAILED", "原图重新解码失败，无法完成导出")
            except Exception:
                logging.getLogger(__name__).exception("图像导出失败")
                failure = ("EXPORT_FAILED", "图像导出失败，请稍后重试")
            else:
                # 编码期间收到的取消在发布前生效
                if data is not None and not job.cancel.is_set():
                    self._store(job, data)
                del data
                failure = None

            # 发布前同步推进队列，后续请求只能加入尚未完成的任务
            self._running, self._queued = self._queued, None
            if failure:
                self._publish(job, "failed", code=failure[0], message=failure[1])
            elif not job.cancel.is_set():
                self._publish(job, "completed")
            if self._running is not None:
                self._publish(self._running, "running")
        self._worker = None

    def _store(self, job: ExportJob, data: bytes) -> None:
        """按附件字节数和数量淘汰旧结果，保留最新完成的附件"""
        total = len(data) + sum(len(item.data) for item in self._cache.values())
        while self._cache and (
            len(self._cache) >= _CACHE_LIMIT or total > _CACHE_BYTE_LIMIT
        ):
            _, oldest = self._cache.popitem(last=False)
            oldest.expiry.cancel()
            total -= len(oldest.data)
        expiry = self._expire_after_idle(job.id)
        self._cache[job.id] = ExportResult(job.key, data, job.encoder, expiry)

    def _expire_after_idle(self, export_id: UUID) -> asyncio.TimerHandle:
        """到期时释放空闲附件，即使没有新请求也能回收内存"""
        return asyncio.get_running_loop().call_later(
            _CACHE_IDLE_SECONDS, self._cache.pop, export_id, None
        )

    def _touch(self, export_id: UUID) -> ExportResult:
        """将命中的附件移到最近使用端并重新计时"""
        result = self._cache.pop(export_id)
        result.expiry.cancel()
        result = result._replace(expiry=self._expire_after_idle(export_id))
        self._cache[export_id] = result
        return result

    def get_result(self, project_id: UUID, export_id: UUID) -> ExportResult | None:
        """获取指定项目的下载附件"""
        result = self._cache.get(export_id)
        if result is None or result.key.project_id != project_id:
            return None
        return self._touch(export_id)

    def clear(self) -> None:
        """切换项目时释放旧附件，已开始的响应继续持有各自的数据"""
        for result in self._cache.values():
            result.expiry.cancel()
        self._cache.clear()
