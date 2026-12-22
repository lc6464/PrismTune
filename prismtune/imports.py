"""单次图像导入的上传申请、命名等待与首次创建"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from hashlib import sha256
from typing import Literal, NamedTuple, Self
from uuid import UUID, uuid4

from .connection import ClientConnection
from .models.persistence import ProjectSummary
from .models.socket import SocketEvent
from .project import ImageProject
from .project_storage import ProjectDurabilityError, ProjectStorage

# 从批准申请到接收 HTTP 上传的最长等待时间，单位为秒
_UPLOAD_START_TIMEOUT = 15

# 上传接收完成并提示命名后，另给用户两分钟确认项目名称
_NAME_TIMEOUT = 120

_logger = logging.getLogger(__name__)


class ImportNameConflictError(Exception):
    """磁盘发布阶段发现项目名称已被占用，可保留上传并重新命名"""


class SourceMismatchError(ValueError):
    """目标项目的磁盘原图与本次上传的原图字节不一致"""


class ProjectBindError(Exception):
    """项目目录已发布但目录同步未确认且无法重新核验"""

    def __init__(
        self, warning: dict[str, str], *, disk_project_id: UUID | None = None
    ) -> None:
        super().__init__(warning["message"])
        self.warning = warning
        self.disk_project_id = disk_project_id


class ImportChoice(NamedTuple):
    """用户对已上传原图作出的新建、恢复或覆盖选择"""

    action: Literal["create", "restore", "overwrite"]
    name: str | None = None
    disk_project_id: UUID | None = None


class ImageImport:
    """单次图片导入的上传申请、命名等待与解码缓存"""

    def __init__(self, connection: ClientConnection, size: int) -> None:
        self.id = uuid4()
        self.connection: ClientConnection | None = connection
        self.size = size
        self.task: asyncio.Task[None] | None = None
        self.source_sha256: str | None = None
        self.matches: tuple[ProjectSummary, ...] = ()
        # 上传开始时撤销过期定时器，文件接收完成后由后台任务接管
        self._expiry: asyncio.TimerHandle | None = None
        self._confirmation: asyncio.Future[ImportChoice | None] | None = None
        self._round = 0
        self._decoded: ImageProject | None = None

    def start_expiry(self, on_expire: Callable[[Self], object]) -> None:
        """启动上传开始倒计时，超时未上传时释放导入名额"""
        self._expiry = asyncio.get_running_loop().call_later(
            _UPLOAD_START_TIMEOUT, on_expire, self
        )

    def cancel_expiry(self) -> None:
        """撤销尚未触发的上传开始超时"""
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None

    def begin_upload(self) -> bool:
        """一次性消费上传申请，防止同一标识被重复使用"""
        if self._expiry is None:
            return False
        self.cancel_expiry()
        return True

    def awaiting_round(self) -> int | None:
        """返回当前正在等待用户选择的轮次编号，非等待阶段返回 None"""
        if self._confirmation is None or self._confirmation.done():
            return None
        return self._round

    def can_confirm(self, connection: ClientConnection, expected_round: int) -> bool:
        """核对异步查重后仍为同一连接和同一轮命名等待"""
        return (
            self.connection is connection and self.awaiting_round() == expected_round
        )

    def choose(self, choice: ImportChoice) -> None:
        """向正在等待的导入任务提交已核验的用户选择"""
        if self._confirmation is None or self._confirmation.done():
            raise RuntimeError("当前没有等待确认的导入")
        self._confirmation.set_result(choice)

    def confirm(self, name: str) -> None:
        """向正在等待的导入任务提交已核验的新建项目名称"""
        self.choose(ImportChoice("create", name=name))

    def cancel(self) -> bool:
        """取消当前命名等待，已进入创建阶段时返回 False"""
        if self._confirmation is not None and not self._confirmation.done():
            self._confirmation.set_result(None)
            return True
        return False

    def disconnect(self) -> bool:
        """解除申请方连接引用，返回是否应在等待上传阶段立即释放名额"""
        self.connection = None
        if self._expiry is not None:
            self.cancel_expiry()
            return True
        # 已受理的创建独立完成，尚在等待命名时不再持有上传字节
        self.cancel()
        return False

    async def wait_for_name(
        self,
        notify: Callable[[ClientConnection, SocketEvent], Awaitable[None]],
        prompt: dict,
        can_continue: Callable[[ClientConnection], bool],
    ) -> ImportChoice | None:
        """每轮选择独立等待，关闭或申请方断线后不再重新提示"""
        connection = self.connection
        if connection is None or not can_continue(connection):
            return None
        # 先建立等待再通知，允许客户端收到事件后立即确认
        choice = asyncio.get_running_loop().create_future()
        self._round += 1
        self._confirmation = choice
        await notify(connection, SocketEvent(event="import.updated", payload=prompt))
        if not can_continue(connection) and not choice.done():
            choice.set_result(None)

        # 超时只结束等待，不能取消已经受理确认的导入任务
        done, _ = await asyncio.wait({choice}, timeout=_NAME_TIMEOUT)
        if not done:
            choice.cancel()
            raise TimeoutError
        return choice.result()

    async def create_project(
        self, storage: ProjectStorage, data: bytes, name: str
    ) -> tuple[ImageProject, dict[str, str] | None]:
        """解码原图并发布到项目库，重名重试时复用已解码项目"""
        if self._decoded is None:
            self._decoded = await asyncio.to_thread(ImageProject, data)
        project = self._decoded
        initial = project.create_file(name)
        try:
            project.disk_project = await asyncio.to_thread(
                storage.create_project, initial, project.source_bytes
            )
        except FileExistsError:
            library = await asyncio.to_thread(storage.list_projects)
            if not library.has_name(name):
                raise
            raise ImportNameConflictError("项目名称已存在，请重新输入") from None
        except ProjectDurabilityError:
            # 项目库根目录同步失败时项目已经发布，不能重复创建
            warning = {
                "code": "CREATE_DURABILITY_UNCONFIRMED",
                "message": "项目已发布，但无法确认项目库目录同步成功",
            }
            try:
                # 加载入口已按文件摘要核验原图，无需在事件循环再次遍历原始字节
                saved, _ = await asyncio.to_thread(
                    storage.load_project, initial.project_id
                )
                if saved != initial:
                    raise ValueError("已发布项目与创建内容不一致")
            except Exception as verify_error:
                raise ProjectBindError(warning) from verify_error
            project.disk_project = saved.summary
            return project, warning
        return project, None

    async def overwrite_project(
        self, storage: ProjectStorage, disk_project_id: UUID
    ) -> tuple[ImageProject, dict[str, str] | None]:
        """核验目标同源原图后保留磁盘身份与原图，以中性状态覆盖项目文件"""
        if self.source_sha256 is None:
            raise RuntimeError("尚未计算上传原图摘要")
        saved, source_data = await asyncio.to_thread(
            storage.load_project, disk_project_id
        )
        if saved.source_image.sha256 != self.source_sha256:
            raise SourceMismatchError("目标项目与本次上传的原图不一致")

        # 基于磁盘保留的原图重建独立运行时项目，不修改原活动项目状态
        project = await asyncio.to_thread(ImageProject, source_data)
        project.disk_project = saved.summary
        replacement = project.capture_file()
        try:
            await asyncio.to_thread(storage.save_project, replacement)
        except ProjectDurabilityError:
            warning = {
                "code": "OVERWRITE_DURABILITY_UNCONFIRMED",
                "message": "项目已覆盖发布，但无法确认项目目录同步成功",
            }
            try:
                reloaded, _ = await asyncio.to_thread(
                    storage.load_project, disk_project_id
                )
                if reloaded != replacement:
                    raise ValueError("覆盖后的磁盘项目与预期内容不一致")
            except Exception as verify_error:
                raise ProjectBindError(
                    warning, disk_project_id=disk_project_id
                ) from verify_error
            project.disk_project = reloaded.summary
            return project, warning
        project.disk_project = replacement.summary
        return project, None


class ImportManager:
    """管理应用内唯一的导入申请名额、上传资格与清理生命周期"""

    def __init__(
        self,
        storage: ProjectStorage,
        notify: Callable[[ClientConnection, SocketEvent], Awaitable[None]],
    ) -> None:
        self._storage = storage
        self._notify = notify
        self._active: ImageImport | None = None

    @property
    def active(self) -> ImageImport | None:
        """当前占用的导入申请"""
        return self._active

    @property
    def busy(self) -> bool:
        """是否仍有导入申请或后台创建占用名额"""
        return self._active is not None

    def is_active(self, pending: ImageImport) -> bool:
        """核对指定申请仍为当前唯一有效导入"""
        return self._active is pending

    def reserve(self, connection: ClientConnection, size: int) -> ImageImport:
        """占用唯一导入名额并启动上传超时计时"""
        pending = ImageImport(connection, size)
        self._active = pending
        pending.start_expiry(self.release)
        return pending

    def begin_upload(self, import_id: UUID) -> ImageImport | None:
        """校验并消费一次性上传标识，失败时返回 None"""
        pending = self._active
        if pending is None or pending.id != import_id or not pending.begin_upload():
            return None
        return pending

    def release(self, pending: ImageImport) -> bool:
        """释放指定申请占用的导入名额，返回是否确实释放了当前名额"""
        pending.cancel_expiry()
        if self._active is pending:
            self._active = None
            return True
        return False

    def disconnect(self, connection: ClientConnection) -> None:
        """申请方断线时释放未开始上传的申请或结束命名等待"""
        pending = self._active
        if (
            pending is not None
            and pending.connection is connection
            and pending.disconnect()
        ):
            self.release(pending)

    async def close(self) -> None:
        """关闭期间取消命名等待，并等待已受理的导入任务退出"""
        pending = self._active
        if pending is None:
            return
        pending.cancel()
        if pending.task is not None:
            try:
                await asyncio.shield(pending.task)
            except Exception:
                _logger.exception("关闭时等待导入任务失败")
        else:
            self.release(pending)

    async def prepare_source(
        self, pending: ImageImport, data: bytes
    ) -> tuple[ProjectSummary, ...]:
        """在工作线程计算一次原图摘要并查询同源项目列表"""
        pending.source_sha256 = await asyncio.to_thread(lambda: sha256(data).hexdigest())
        return await self.refresh_matches(pending)

    async def refresh_matches(self, pending: ImageImport) -> tuple[ProjectSummary, ...]:
        """复用已计算的摘要重新查询同源项目列表，避免重试期间展示过期结果"""
        if pending.source_sha256 is None:
            return ()
        library = await asyncio.to_thread(self._storage.list_projects)
        matches = library.matching_source(pending.source_sha256)
        pending.matches = matches
        return matches

    async def wait_for_name(
        self,
        pending: ImageImport,
        prompt: dict,
        can_continue: Callable[[ClientConnection], bool],
    ) -> ImportChoice | None:
        """发送命名或同源选择事件并等待申请方提交决定"""
        return await pending.wait_for_name(self._notify, prompt, can_continue)

    async def create_project(
        self, pending: ImageImport, data: bytes, name: str
    ) -> tuple[ImageProject, dict[str, str] | None]:
        """在当前项目库中执行一次解码、发布与持久性核验"""
        return await pending.create_project(self._storage, data, name)

    async def overwrite_project(
        self, pending: ImageImport, disk_project_id: UUID
    ) -> tuple[ImageProject, dict[str, str] | None]:
        """在当前项目库中校验同源原图并覆盖指定项目的编辑状态"""
        return await pending.overwrite_project(self._storage, disk_project_id)
