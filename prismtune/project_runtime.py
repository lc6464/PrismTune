"""应用级的活动项目运行时：共享会话、渲染服务与上传编排

HTTP 与 WebSocket 共用同一个 ProjectRuntime。它把 RenderService 的计算结果交给
ProjectSession 判断是否安装，并持有上传与预览完成任务，使客户端断开连接时状态
处理仍能完成。这里不实现图像算法，也不依赖 FastAPI。
"""

import asyncio
import logging
import os
import secrets
import shutil
import uuid
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models.snapshot import ParameterSnapshot
from .render_service import PreviewResult, RenderService
from .session import ProjectSession

logger = logging.getLogger(__name__)

# 原图扩展名取自解码识别出的格式，不使用客户端文件名或 Content-Type
SOURCE_EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
PREVIEW_FAILURE_MESSAGE = "预览生成失败"


class UploadSupersededError(Exception):
    """上传被更新的上传取代，本次图片最终没有成为活动项目"""


class RuntimeClosedError(RuntimeError):
    """运行时已关闭，不再接受新的上传"""


class UploadStorageError(Exception):
    """原图写入数据目录失败，图片未被接受"""


@dataclass(frozen=True)
class UploadOutcome:
    """一次被接受的上传及其提交后的会话快照"""

    snapshot: ParameterSnapshot
    project_id: str


def _write_original(project_dir: Path, data: bytes, extension: str) -> Path:
    """在全新的项目目录中写入原图，先写临时文件再原子改名，返回最终路径

    目录由调用方用新的 projectId 生成，exist_ok=False 保证不会写入其他上传的目录；
    写入失败时只删除本次创建的目录，目录已存在的错误直接抛出、不做清理。
    """
    project_dir.mkdir(parents=True, exist_ok=False)
    try:
        source_dir = project_dir / "source"
        source_dir.mkdir()
        final_path = source_dir / f"original.{extension}"
        temporary_path = source_dir / f".original.{extension}.tmp"
        with open(temporary_path, "xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, final_path)
    except BaseException:
        _remove_project_dir(project_dir)
        raise
    return final_path


def _remove_project_dir(project_dir: Path) -> None:
    shutil.rmtree(project_dir, ignore_errors=True)


class ProjectRuntime:
    """单一活动项目的共享运行时

    所有方法都在事件循环线程中调用。上传与预览完成任务由本对象持有强引用，
    aclose() 先等待它们结束，再关闭 RenderService。
    """

    def __init__(
        self,
        *,
        data_dir: Path,
        session: ProjectSession | None = None,
        render_service: RenderService | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.session = session if session is not None else ProjectSession()
        self.render_service = (
            render_service if render_service is not None else RenderService()
        )
        # 每个应用实例随机生成，预览 token 带上它，服务重启后旧 URL 不会与新预览重复
        self.instance_id = secrets.token_hex(8)
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    @property
    def has_image(self) -> bool:
        """是否已有被接受的活动图片；没有图片时对外视为无活动项目"""
        return self.session.source_images is not None

    def preview_token(self) -> str | None:
        """当前已安装预览的版本 token，尚无预览时为 None"""
        state = self.session.preview_state
        if state.result is None:
            return None
        return f"{self.instance_id}.{state.preview_version}"

    def current_preview(self, token: str | None) -> PreviewResult | None:
        """token 与当前预览一致时返回结果，否则返回 None，绝不在旧 token 下返回新图"""
        current = self.preview_token()
        if token is None or current is None or token != current:
            return None
        return self.session.preview_state.result

    async def upload(self, data: bytes) -> UploadOutcome:
        """加载、落盘并接受一张图片，等待其初始预览处理结束

        实际处理由本对象持有的任务完成，调用方只是等待它：客户端断开不会打断写盘、
        接受或预览安装，候选目录的清理也总在写入线程结束之后执行。

        返回后调用方应在下一次 await 之前比较 outcome.project_id 与当前项目：在等待
        初始预览期间，本次上传可能已被后续上传取代。

        Raises:
            RuntimeClosedError: 运行时已关闭。
            InvalidImageError: 图像数据无效（由 load_source 在解码边界抛出），
                __cause__ 为 decode_image 的原始错误。
            UploadSupersededError: 接受之前已被更新的上传取代。
            UploadStorageError: 原图写入失败，__cause__ 为底层 OSError。
        """
        self._ensure_open()
        task = self._spawn(self._process_upload(data))
        return await asyncio.shield(task)

    def request_preview(self, snapshot: ParameterSnapshot) -> asyncio.Task[None]:
        """登记 snapshot 对应的预览渲染，并由运行时持有安装或失败记录任务

        必须在会话提交之后、下一次 await 之前调用，保证登记顺序与提交顺序一致。
        """
        source = self.session.source_images
        if source is None:
            raise RuntimeError("尚无活动图片")
        future = self.render_service.submit(source, snapshot.current_parameters)
        return self._spawn(self._complete_preview(snapshot.revision, future))

    async def aclose(self) -> None:
        """停止接受上传，等待上传与预览完成任务结束，再关闭渲染服务；可重复调用"""
        self._closed = True
        while self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.render_service.aclose()

    async def _process_upload(self, data: bytes) -> UploadOutcome:
        ticket = self.session.begin_upload()
        source = await self.render_service.load(data)
        if source is None:
            raise UploadSupersededError("上传已被更新的上传取代")

        project_id = uuid.uuid4().hex
        project_dir = self.data_dir / "projects" / project_id
        extension = SOURCE_EXTENSIONS[source.original_format]
        try:
            final_path = await asyncio.to_thread(
                _write_original, project_dir, data, extension
            )
        except OSError as error:
            raise UploadStorageError("原图保存失败") from error

        # 文件已就位后才提交会话；凭证过期时删除本次候选目录，旧图状态不受影响
        snapshot = self.session.accept_source(
            ticket,
            source,
            project_id=project_id,
            source_path=final_path.relative_to(self.data_dir).as_posix(),
        )
        if snapshot is None:
            await asyncio.to_thread(_remove_project_dir, project_dir)
            raise UploadSupersededError("上传已被更新的上传取代")

        # accept_source 与 request_preview 之间没有 await
        await self.request_preview(snapshot)
        return UploadOutcome(snapshot=snapshot, project_id=project_id)

    async def _complete_preview(
        self, revision: int, future: asyncio.Future[PreviewResult | None]
    ) -> None:
        # 由会话按 revision 判断：旧请求的结果或失败都不会改变当前预览状态
        try:
            result = await future
        except Exception:
            logger.exception("预览渲染失败（revision %s）", revision)
            self.session.mark_preview_failed(revision, PREVIEW_FAILURE_MESSAGE)
            return
        if result is not None:
            self.session.install_preview(revision, result)

    def _spawn[T](self, coroutine: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        task = asyncio.get_running_loop().create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._forget_task)
        return task

    def _forget_task(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        # 上传异常已通过 shield 交给等待方；读取一次，避免无人等待时的警告
        if not task.cancelled():
            task.exception()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeClosedError("服务正在关闭")
