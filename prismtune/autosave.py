"""单个活动项目的防抖保存与最终刷新"""

import asyncio
import logging
from collections.abc import Callable
from typing import Literal, NamedTuple
from uuid import UUID

from .models.persistence import ProjectFile
from .project import ImageProject
from .project_storage import ProjectDurabilityError, ProjectStorage

_DEBOUNCE_SECONDS = 0.75
_logger = logging.getLogger(__name__)


class SaveFailure(NamedTuple):
    """一次写入失败对应的磁盘项目和用户提示"""

    disk_project_id: UUID
    code: str
    message: str


class ProjectAutosave:
    """在同一事件循环内登记快照，串行保存当前项目

    调用方切换项目前须暂停旧项目提交并完成刷新。状态回调在事件循环内同步执行，
    每次实际写入失败都携带本次错误，其他状态变化传入 None。
    """

    def __init__(
        self,
        storage: ProjectStorage,
        on_state_changed: Callable[[SaveFailure | None], None],
    ) -> None:
        self._storage = storage
        self._on_state_changed = on_state_changed
        self._project_id: UUID | None = None
        self._pending: ProjectFile | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._saving: asyncio.Task[Exception | None] | None = None
        self._error: SaveFailure | None = None
        self._unscheduled = False
        self._snapshot_error: SaveFailure | None = None
        self._closed = False

        # 建议更新可能不改变编辑版本，刷新只等待调用时已经登记的修改
        self._scheduled = 0
        self._saved = 0

    @property
    def disk_project_id(self) -> UUID | None:
        """最近一次登记的磁盘项目标识"""
        return self._project_id

    @property
    def status(self) -> Literal["saved", "pending", "saving", "failed"]:
        """当前写入进度，重试期间仍可查询上次错误"""
        if self._saving is not None:
            return "saving"
        if self._timer is not None:
            return "pending"
        if self._error is not None:
            return "failed"
        return "saved"

    @property
    def unresolved_error(self) -> SaveFailure | None:
        """尚未通过最新快照成功写入解决的错误"""
        return self._error

    def _notify(self, failure: SaveFailure | None = None) -> None:
        """隔离通知异常，保留实际写入结果"""
        try:
            self._on_state_changed(failure)
        except Exception:
            _logger.exception("通知项目保存状态失败")

    def schedule(self, file: ProjectFile) -> None:
        """登记完整快照，连续提交只保留最后一份"""
        if self._closed:
            raise RuntimeError("自动保存已关闭")
        if not isinstance(file, ProjectFile):
            raise TypeError("保存快照必须是 ProjectFile 实例")
        if file.project_id != self._project_id and (
            self._pending is not None or self._saving is not None
        ):
            raise RuntimeError("请先完成原项目的保存")

        # 在途写入结束时直接接续最新快照，无需再启动定时器
        was_idle = self._saving is None and self._timer is None
        was_unscheduled = self._unscheduled
        if self._saving is None:
            loop = asyncio.get_running_loop()
            if self._timer is not None:
                self._timer.cancel()
            self._timer = loop.call_later(_DEBOUNCE_SECONDS, self._start_write)
        if (
            self._snapshot_error is not None
            and self._snapshot_error.disk_project_id != file.project_id
        ):
            self._snapshot_error = None
        self._project_id = file.project_id
        self._scheduled += 1
        self._pending = file
        # 登记成功只表示最新修改已交给写入队列，登记错误留待对应快照落盘后再清除
        self._unscheduled = False
        if was_idle or was_unscheduled:
            self._notify()

    def _start_write(self, *, notify: bool = True) -> asyncio.Task[Exception | None]:
        """让定时保存和主动刷新共用同一个写入任务"""
        if self._saving is not None:
            return self._saving
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._pending is None:
            raise RuntimeError("待保存的项目快照不存在")
        file, self._pending = self._pending, None
        self._saving = asyncio.create_task(self._write(file, self._scheduled))
        if notify:
            self._notify()
        return self._saving

    async def _write(self, file: ProjectFile, target: int) -> Exception | None:
        """写入一次并向所有等待者返回同一结果，后台触发时也记录异常"""
        try:
            await asyncio.to_thread(self._storage.save_project, file)
        except Exception as error:
            # 未发布与已发布但目录同步失败需要不同的用户提示
            if isinstance(error, ProjectDurabilityError):
                failure = SaveFailure(
                    file.project_id,
                    "SAVE_DURABILITY_UNCONFIRMED",
                    "项目文件已更新，但无法确认目录同步成功",
                )
            else:
                failure = SaveFailure(
                    file.project_id, "SAVE_FAILED", "项目保存失败，请稍后重试"
                )
            if self._pending is None:
                self._pending = file
            self._saving = None
            self._error = failure
            _logger.exception("保存项目 %s 失败", file.project_id)
            self._notify(failure)
            return error

        self._saved = target
        self._saving = None
        if self._pending is not None:
            # 接续写入期间仍在保存，未解决的错误也保持不变
            self._start_write(notify=False)
        else:
            self._error = None
            # 仅当覆盖最新修改的完整快照落盘后才清除登记错误
            if not self._unscheduled:
                self._snapshot_error = None
            self._notify()
        return None

    async def _wait_until_saved(self, target: int) -> None:
        """等待达到目标序号或更新的快照写入完成，失败时保留最新快照供下次重试"""
        while self._saved < target:
            task = self._start_write()
            # 取消某个等待者不能中断共享任务，工作线程仍可能在发布文件
            error = await asyncio.shield(task)
            if error is not None:
                raise error

    async def flush(self) -> None:
        """等待本次登记或更新的快照写入，失败时保留最新快照供下次重试"""
        await self._wait_until_saved(self._scheduled)

    def start_flush(self) -> asyncio.Task[None]:
        """同步固定本次刷新的目标快照并立即启动写入，供异步保存请求等待"""
        target = self._scheduled
        if self._saved < target:
            self._start_write()
        return asyncio.create_task(self._wait_until_saved(target))

    async def close(self) -> None:
        """停止登记，等待在途写入并对剩余快照执行最终刷新

        在途写入失败时，对保留的最新快照再尝试一次，即使期间没有新编辑。
        最终刷新失败时向调用方传播异常。
        """
        self._closed = True
        if self._saving is not None:
            await asyncio.shield(self._saving)
        await self.flush()

    def _has_unscheduled_for(self, project: ImageProject | None) -> bool:
        """判断指定活动项目是否存在尚未登记成功的修改"""
        if project is None or project.disk_project is None:
            return False
        return (
            self._unscheduled
            and self._snapshot_error is not None
            and self._snapshot_error.disk_project_id == project.disk_project.project_id
        )

    def clear_registration_error(self) -> None:
        """切换到新活动项目时清除旧项目的登记错误，避免跨项目继承"""
        self._unscheduled = False
        self._snapshot_error = None

    def schedule_project(self, project: ImageProject) -> bool:
        """为已绑定磁盘的活动项目捕获并登记快照

        未绑定磁盘的项目无需自动保存，直接返回 True；仅在捕获或登记失败时返回 False。
        手动保存入口须先确认项目已绑定磁盘。
        """
        disk = project.disk_project
        if disk is None:
            return True
        try:
            self.schedule(project.capture_file())
        except Exception:
            _logger.exception("登记项目 %s 自动保存失败", disk.project_id)
            self._unscheduled = True
            self._snapshot_error = SaveFailure(
                disk.project_id,
                "SAVE_SNAPSHOT_FAILED",
                "无法记录最新编辑状态，请重新保存",
            )
            self._notify(self._snapshot_error)
            return False
        return True

    def state_for(self, project: ImageProject | None) -> dict | None:
        """合并指定活动项目的登记错误与实际写入状态"""
        if project is None or project.disk_project is None:
            return None
        disk_id = project.disk_project.project_id
        snapshot_error = (
            self._snapshot_error
            if self._snapshot_error is not None
            and self._snapshot_error.disk_project_id == disk_id
            else None
        )
        if self._unscheduled and snapshot_error is not None:
            status = "failed"
            error: SaveFailure | None = snapshot_error
        elif self._project_id == disk_id:
            status = self.status
            error = self._error or snapshot_error
        else:
            status = "saved"
            error = None
        return {
            "status": status,
            "unresolved_error": (
                {"code": error.code, "message": error.message} if error else None
            ),
        }

    async def flush_project(self, project: ImageProject | None) -> bool:
        """补登记失败修改并排空写入，干净项目不重新捕获快照"""
        if (
            project is not None
            and self._has_unscheduled_for(project)
            and not self.schedule_project(project)
        ):
            return False
        try:
            await self.flush()
        except Exception:
            # 仅把已记录并通知的写入错误转换为切换失败
            if self._error is None:
                raise
            return False
        return True

    async def close_project(self, project: ImageProject | None) -> None:
        """补登记未记录的最新修改，即使失败也继续刷新已登记快照"""
        try:
            if project is not None and self._has_unscheduled_for(project):
                self.schedule_project(project)
        finally:
            await self.close()
