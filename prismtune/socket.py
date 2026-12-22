"""WebSocket 连接、活动项目编辑与状态同步"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from functools import partial
from pathlib import Path
from threading import Event
from uuid import UUID, uuid4

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import TypeAdapter, ValidationError

from .agent import TURN_TIMEOUT, AgentError, AgentService
from .agent_tools import AgentTools
from .autosave import ProjectAutosave, SaveFailure
from .connection import ClientConnection, can_start_agent, can_write_project
from .editor import ParameterEditor, RevisionConflictError
from .exports import ExportError, ExportJob, ExportManager
from .image.io import (
    IMAGE_FORMATS,
    MAX_INPUT_BYTES,
    OUTPUT_FORMATS,
    EncoderUnavailableError,
    ImageDecodeError,
    ImageEncoder,
)
from .imports import (
    ImageImport,
    ImportChoice,
    ImportManager,
    ImportNameConflictError,
    ProjectBindError,
    SourceMismatchError,
)
from .models.agent import AGENT_HISTORY_BYTES, AGENT_HISTORY_LIMIT, AgentStart
from .models.parameters import ImageParameters
from .models.persistence import validate_project_name
from .models.project import ProjectSnapshot
from .models.requests import (
    ExportRequest,
    HistoryRestore,
    ParameterUpdate,
    RevisionRequest,
)
from .models.snapshot import ParameterSnapshot
from .models.socket import SocketEvent, SocketRequest
from .project import ImageProject, PreviewResult
from .project_storage import (
    ProjectDurabilityError,
    ProjectNameChangedError,
    ProjectStorage,
)

type SocketHandler = Callable[[ClientConnection, SocketRequest], Awaitable[None]]

# 向单个客户端发送后台事件的最长等待时间，单位为秒
_NOTIFY_TIMEOUT = 5

# 将消息载荷中的标识解析为 UUID
_UUID_ADAPTER = TypeAdapter(UUID)


class AgentTurn:
    """一轮对话的发起连接、活动项目和编辑版本"""

    def __init__(self, connection: ClientConnection, project: ImageProject) -> None:
        self.id = uuid4()
        self.connection = connection
        self.project = project
        # 初始版本用于首次读图和提交，只有本轮成功提交才推进此版本
        self.revision = project.editor.snapshot.revision
        self.task: asyncio.Task[None] | None = None


class SocketServer:
    """应用内的 WebSocket 连接集合与单一活动项目入口

    连接建立、项目切换、参数编辑、建议或预览状态变化时主动发送完整快照。
    """

    def __init__(
        self,
        *,
        storage: ProjectStorage | None = None,
    ) -> None:
        # 参数定义与可用编码器在服务启动时确定，所有连接共用
        self._parameter_definitions = ImageParameters.definitions()
        self._export_formats = {
            name: {
                "display_name": info.display_name,
                "media_type": info.media_type,
                "extension": info.extension,
                "bit_depths": list(info.bit_depths),
                "default_quality": info.default_quality,
                "accepts_lossless_option": info.accepts_lossless_option,
            }
            for name, info in IMAGE_FORMATS.items()
            if name in OUTPUT_FORMATS
        }

        # 从批准上传到首帧发布结束，导入与全分辨率导出互斥
        self.storage = (
            storage if storage is not None else ProjectStorage(Path("data/projects"))
        )
        self.imports = ImportManager(self.storage, self._notify)
        self.exports = ExportManager(self._notify)
        self.connections: set[ClientConnection] = set()
        self.active_project: ImageProject | None = None
        self.autosave = ProjectAutosave(self.storage, self._save_changed)
        self._notifications: set[asyncio.Task[None]] = set()
        self._closing = False
        self._switching_project: ImageProject | None = None
        self._opening_task: asyncio.Task[None] | None = None
        self._deleting_projects: set[UUID] = set()
        self._rename_lock = asyncio.Lock()
        self._suggestion_task: asyncio.Task[None] | None = None
        # 活动回合的对象身份同时作为参数编辑权的凭据
        self._agent_turn: AgentTurn | None = None

        # 每次渲染独享一个取消信号，下一轮直接读取活动项目的最新参数
        self._preview_task: asyncio.Task[None] | None = None
        self._preview_cancel: Event | None = None

        # 广播期间发生的状态变化合并为下一份完整快照
        self._broadcast_task: asyncio.Task[None] | None = None
        self._state_changed = False

        self.handlers: dict[str, SocketHandler] = {
            "import.prepare": self.handle_import_prepare,
            "import.confirm": self.handle_import_confirm,
            "import.restore": self.handle_import_restore,
            "import.overwrite": self.handle_import_overwrite,
            "import.cancel": self.handle_import_cancel,
            "export.start": partial(
                self.handle_project_operation, ExportRequest, self.start_export
            ),
            "export.cancel": self.handle_export_cancel,
            "project.get_state": self.handle_project_get_state,
            "project.list": self.handle_project_list,
            "project.open": self.handle_project_open,
            "project.rename": self.handle_project_rename,
            "project.delete": self.handle_project_delete,
            "project.save": self.handle_project_save,
            "agent.start": self.handle_agent_start,
            "agent.cancel": self.handle_agent_cancel,
            "parameters.set": self._edit_handler(
                ParameterUpdate, ParameterEditor.commit
            ),
            "history.undo": self._edit_handler(RevisionRequest, ParameterEditor.undo),
            "history.redo": self._edit_handler(RevisionRequest, ParameterEditor.redo),
            "history.restore": self._edit_handler(
                HistoryRestore, ParameterEditor.restore
            ),
            "preview.retry": partial(
                self.handle_project_operation, RevisionRequest, self.retry_preview
            ),
            "suggestions.recalculate": partial(
                self.handle_project_operation,
                RevisionRequest,
                self.recalculate_suggestions,
            ),
        }

    async def handle_import_prepare(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """申请唯一导入名额，异步查询容量后再同步核对资格并占用"""
        size = (request.payload or {}).get("size")
        if not self._can_import(connection):
            await connection.send_failure(request.id, "FORBIDDEN", "当前无法导入图像")
            return
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "文件大小必须为正整数"
            )
            return
        if size > MAX_INPUT_BYTES:
            await connection.send_failure(
                request.id, "FILE_TOO_LARGE", "图像文件超过大小限制"
            )
            return

        try:
            library = await asyncio.to_thread(self.storage.list_projects)
        except OSError:
            await connection.send_failure(
                request.id, "LIBRARY_UNAVAILABLE", "无法读取项目库"
            )
            return

        if not self._can_import(connection):
            await connection.send_failure(request.id, "FORBIDDEN", "当前无法导入图像")
        elif self._import_busy:
            await connection.send_failure(
                request.id, "IMPORT_IN_PROGRESS", "正在导入图像或打开项目，请稍后重试"
            )
        elif self._deleting_projects or self._rename_lock.locked():
            await connection.send_failure(
                request.id, "PROJECT_BUSY", "正在重命名或删除项目，请稍后重试"
            )
        elif self.exports.busy:
            await connection.send_failure(
                request.id, "EXPORT_IN_PROGRESS", "正在导出图像，请稍后重试"
            )
        elif library.full:
            await connection.send_failure(
                request.id, "LIBRARY_FULL", "项目数量已达上限"
            )
        else:
            pending = self.imports.reserve(connection, size)
            await connection.send_response(request.id, {"import_id": str(pending.id)})

    @property
    def _import_busy(self) -> bool:
        """图片导入或项目打开正在占用处理名额"""
        return self.imports.busy or self._opening_task is not None

    def _can_import(self, connection: ClientConnection) -> bool:
        """关闭期间不再受理新的申请或确认"""
        return (
            not self._closing
            and connection in self.connections
            and can_write_project(connection.websocket)
        )

    async def _resolve_awaiting_import(
        self, connection: ClientConnection, request: SocketRequest
    ) -> tuple[ImageImport, int] | None:
        """核对命名阶段的申请归属与等待状态，失败时直接发送业务错误"""
        fields = request.payload or {}
        pending = self.imports.active
        if not self._can_import(connection) or (
            pending is not None and pending.connection is not connection
        ):
            await connection.send_failure(request.id, "FORBIDDEN", "无权处理本次导入")
            return None
        if (
            pending is None
            or fields.get("import_id") != str(pending.id)
            or (round_id := pending.awaiting_round()) is None
        ):
            await connection.send_failure(
                request.id, "IMPORT_EXPIRED", "当前没有等待确认的导入"
            )
            return None
        return pending, round_id

    async def handle_import_cancel(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """原连接取消当前命名等待"""
        resolved = await self._resolve_awaiting_import(connection, request)
        if resolved is None:
            return
        pending, _ = resolved
        pending.cancel()
        await connection.send_response(request.id, {"import_id": str(pending.id)})

    async def handle_import_confirm(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """原连接确认项目名称，重名时保留上传和本次等待"""
        resolved = await self._resolve_awaiting_import(connection, request)
        if resolved is None:
            return
        pending, round_id = resolved
        fields = request.payload or {}
        try:
            name = validate_project_name(fields.get("name"))
        except (TypeError, ValueError) as error:
            await connection.send_failure(request.id, "INVALID_PARAMS", str(error))
            return
        try:
            library = await asyncio.to_thread(self.storage.list_projects)
        except OSError:
            await connection.send_failure(
                request.id, "LIBRARY_UNAVAILABLE", "无法读取项目库"
            )
            return

        # 查询期间可能已超时、断线或进入另一轮命名
        if (
            not self._can_import(connection)
            or not self.imports.is_active(pending)
            or not pending.can_confirm(connection, round_id)
        ):
            await connection.send_failure(
                request.id, "IMPORT_EXPIRED", "导入申请已失效"
            )
            return
        if library.full:
            await connection.send_failure(
                request.id, "LIBRARY_FULL", "项目数量已达上限"
            )
            return
        if library.has_name(name):
            await connection.send_failure(request.id, "NAME_CONFLICT", "项目名称已存在")
            return

        # 受理与暂停旧项目提交之间不能让出事件循环
        self._begin_project_switch()
        pending.confirm(name)
        await connection.send_response(request.id, {"import_id": str(pending.id)})

    async def handle_import_restore(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """原连接在重复导入时恢复已有的同源项目，复用当前导入名额"""
        resolved = await self._resolve_awaiting_import(connection, request)
        if resolved is None:
            return
        pending, round_id = resolved
        disk_project_id = self._parse_disk_project_id(
            (request.payload or {}).get("disk_project_id")
        )
        if disk_project_id is None:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "磁盘项目标识无效"
            )
            return

        try:
            library = await asyncio.to_thread(self.storage.list_projects)
        except OSError:
            await connection.send_failure(
                request.id, "LIBRARY_UNAVAILABLE", "无法读取项目库"
            )
            return

        if (
            not self._can_import(connection)
            or not self.imports.is_active(pending)
            or not pending.can_confirm(connection, round_id)
        ):
            await connection.send_failure(
                request.id, "IMPORT_EXPIRED", "导入申请已失效"
            )
            return

        target = next(
            (item for item in library.projects if item.project_id == disk_project_id),
            None,
        )
        if target is None:
            if disk_project_id in library.unavailable:
                await connection.send_failure(
                    request.id, "PROJECT_UNAVAILABLE", "目标项目不可用，无法恢复"
                )
            else:
                await connection.send_failure(
                    request.id, "PROJECT_NOT_FOUND", "目标项目不存在"
                )
            return
        if target.source_image.sha256 != pending.source_sha256:
            await connection.send_failure(
                request.id, "SOURCE_MISMATCH", "目标项目与本次上传的原图不一致"
            )
            return

        # 恢复当前已打开项目时保留内存状态与编辑，不触发切换锁定
        active = self.active_project
        is_current = (
            active is not None
            and active.disk_project is not None
            and active.disk_project.project_id == disk_project_id
        )
        if not is_current:
            self._begin_project_switch()
        pending.choose(ImportChoice("restore", disk_project_id=disk_project_id))
        await connection.send_response(request.id, {"import_id": str(pending.id)})

    async def handle_import_overwrite(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """原连接在二次确认后覆盖已有同源项目，复用当前导入名额"""
        resolved = await self._resolve_awaiting_import(connection, request)
        if resolved is None:
            return
        pending, round_id = resolved
        disk_project_id = self._parse_disk_project_id(
            (request.payload or {}).get("disk_project_id")
        )
        if disk_project_id is None:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "磁盘项目标识无效"
            )
            return

        try:
            library = await asyncio.to_thread(self.storage.list_projects)
        except OSError:
            await connection.send_failure(
                request.id, "LIBRARY_UNAVAILABLE", "无法读取项目库"
            )
            return

        if (
            not self._can_import(connection)
            or not self.imports.is_active(pending)
            or not pending.can_confirm(connection, round_id)
        ):
            await connection.send_failure(
                request.id, "IMPORT_EXPIRED", "导入申请已失效"
            )
            return

        target = next(
            (item for item in library.projects if item.project_id == disk_project_id),
            None,
        )
        if target is None:
            if disk_project_id in library.unavailable:
                await connection.send_failure(
                    request.id, "PROJECT_UNAVAILABLE", "目标项目不可用，无法覆盖"
                )
            else:
                await connection.send_failure(
                    request.id, "PROJECT_NOT_FOUND", "目标项目不存在"
                )
            return
        if target.source_image.sha256 != pending.source_sha256:
            await connection.send_failure(
                request.id, "SOURCE_MISMATCH", "目标项目与本次上传的原图不一致"
            )
            return

        # 确认前若目标项目被重命名或不在本轮同源列表中，拒绝静默覆盖
        shown = next(
            (item for item in pending.matches if item.project_id == disk_project_id),
            None,
        )
        if shown is None or shown.name != target.name:
            await connection.send_failure(
                request.id, "PROJECT_CHANGED", "目标项目信息已变化，请重新导入确认"
            )
            return

        # 无论目标是否为当前活动项目，都须先锁定旧项目并排空在途自动保存
        self._begin_project_switch()
        pending.choose(ImportChoice("overwrite", disk_project_id=disk_project_id))
        await connection.send_response(request.id, {"import_id": str(pending.id)})

    def _parse_disk_project_id(self, value: object) -> UUID | None:
        """解析请求载荷中的磁盘项目 UUID 字符串"""
        if not isinstance(value, str):
            return None
        try:
            return _UUID_ADAPTER.validate_python(value)
        except ValidationError:
            return None

    def _active_disk_project_id(self) -> str | None:
        """返回当前活动项目绑定的磁盘 UUID 文本"""
        active = self.active_project
        if active is None or active.disk_project is None:
            return None
        return str(active.disk_project.project_id)

    async def _load_project_from_disk(
        self,
        disk_project_id: UUID,
        *,
        expected_sha256: str | None = None,
    ) -> tuple[ImageProject | None, tuple[str, str] | None]:
        """从磁盘读取、校验原图摘要并恢复为运行时项目，供打开与同源恢复共用"""
        try:
            saved, data = await asyncio.to_thread(
                self.storage.load_project, disk_project_id
            )
            if (
                expected_sha256 is not None
                and saved.source_image.sha256 != expected_sha256
            ):
                return None, ("SOURCE_MISMATCH", "目标项目与本次上传的原图不一致")
            project = await asyncio.to_thread(ImageProject.from_file, saved, data)
        except FileNotFoundError:
            directory = self.storage.root / str(disk_project_id)
            exists = await asyncio.to_thread(directory.exists, follow_symlinks=False)
            if not exists:
                return None, ("PROJECT_NOT_FOUND", "目标项目不存在")
            return None, ("PROJECT_UNAVAILABLE", "项目文件或原图不可用，无法打开")
        except (ValueError, OSError):
            return None, ("PROJECT_UNAVAILABLE", "项目文件或原图不可用，无法打开")
        return project, None

    def _broadcast_library_updated(self) -> None:
        """向有写权限的连接发送轻量项目库变更通知，不包含具体项目详情"""
        event = SocketEvent(event="project.library_updated", payload={})
        for client in self.connections:
            if can_write_project(client.websocket):
                task = asyncio.create_task(
                    self._send_background_event(client, event, "项目库变更")
                )
                self._notifications.add(task)
                task.add_done_callback(self._notifications.discard)

    def _begin_project_switch(self) -> None:
        """在受理切换时同步锁定退出中的运行时项目"""
        self._switching_project = self.active_project

    def _can_commit_switch(self) -> bool:
        """核对异步准备结束后当前活动项目未发生变化"""
        return self.active_project is self._switching_project

    def _finish_project_switch(self) -> None:
        """解除旧项目的提交保护，切换失败时恢复被丢弃的建议计算"""
        previous = self._switching_project
        self._switching_project = None
        if (
            previous is not None
            and previous is self.active_project
            and previous.suggestion_status == "computing"
            and self._suggestion_task is None
            and not self._closing
        ):
            previous.suggestion_status = "idle"
            self.schedule_suggestions()

    async def handle_project_open(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """核对权限与名额后，在后台加载并切换到已有磁盘项目"""
        if not self._can_import(connection):
            await connection.send_failure(request.id, "FORBIDDEN", "当前无法打开项目")
            return
        disk_project_id = self._parse_disk_project_id(
            (request.payload or {}).get("disk_project_id")
        )
        if disk_project_id is None:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "磁盘项目标识无效"
            )
            return

        if self._import_busy:
            await connection.send_failure(
                request.id, "IMPORT_IN_PROGRESS", "正在导入图像或打开项目，请稍后重试"
            )
            return
        if self._deleting_projects or self._rename_lock.locked():
            await connection.send_failure(
                request.id, "PROJECT_BUSY", "正在重命名或删除项目，请稍后重试"
            )
            return
        if self.exports.busy:
            await connection.send_failure(
                request.id, "EXPORT_IN_PROGRESS", "正在导出图像，请稍后重试"
            )
            return

        active = self.active_project
        if (
            active is not None
            and active.disk_project is not None
            and active.disk_project.project_id == disk_project_id
        ):
            await connection.send_response(
                request.id,
                {"status": "already_open", "project_id": str(active.project_id)},
            )
            return

        # 受理与锁定旧项目、占用打开名额之间不能让出事件循环
        open_id = uuid4()
        self._begin_project_switch()
        self._opening_task = asyncio.create_task(
            self._open_project(connection, open_id, disk_project_id)
        )
        await connection.send_response(
            request.id, {"open_id": str(open_id), "status": "accepted"}
        )

    async def _open_project(
        self, connection: ClientConnection, open_id: UUID, disk_project_id: UUID
    ) -> None:
        """排空旧项目后读取并恢复指定磁盘项目，终态仅通知原请求连接"""
        current_task = asyncio.current_task()
        payload: dict[str, object] = {"open_id": str(open_id)}
        try:
            if not await self.autosave.flush_project(self.active_project):
                payload.update(
                    status="failed",
                    code="PROJECT_FLUSH_FAILED",
                    message="当前项目未能保存，已取消切换",
                )
            else:
                project, failure = await self._load_project_from_disk(disk_project_id)
                if failure is not None or project is None:
                    code, message = failure or (
                        "PROJECT_OPEN_FAILED",
                        "打开项目失败，请稍后重试",
                    )
                    payload.update(status="failed", code=code, message=message)
                else:
                    if (
                        self._opening_task is not current_task
                        or not self._can_commit_switch()
                    ):
                        raise RuntimeError("项目切换资格已失效")
                    await self.activate_project(project)
                    payload.update(
                        status="completed", project_id=str(project.project_id)
                    )
        except Exception:
            logging.getLogger(__name__).exception("打开项目 %s 失败", disk_project_id)
            payload.update(
                status="failed",
                code="PROJECT_OPEN_FAILED",
                message="打开项目失败，请稍后重试",
            )
        finally:
            if self._opening_task is current_task:
                self._opening_task = None
                self._finish_project_switch()

        if connection in self.connections:
            await self._notify(
                connection, SocketEvent(event="project.open_updated", payload=payload)
            )

    async def handle_project_rename(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """校验名称和并发资格后重命名项目，活动项目改名不中断编辑与历史"""
        if not self._can_import(connection):
            await connection.send_failure(request.id, "FORBIDDEN", "当前无法重命名项目")
            return
        fields = request.payload or {}
        disk_project_id = self._parse_disk_project_id(fields.get("disk_project_id"))
        if disk_project_id is None:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "磁盘项目标识无效"
            )
            return
        try:
            name = validate_project_name(fields.get("name"))
        except (TypeError, ValueError) as error:
            await connection.send_failure(request.id, "INVALID_PARAMS", str(error))
            return

        if self._import_busy:
            await connection.send_failure(
                request.id, "IMPORT_IN_PROGRESS", "正在导入图像或打开项目，请稍后重试"
            )
            return
        if disk_project_id in self._deleting_projects:
            await connection.send_failure(
                request.id, "PROJECT_BUSY", "目标项目正在删除，无法重命名"
            )
            return

        async with self._rename_lock:
            if not self._can_import(connection):
                await connection.send_failure(
                    request.id, "FORBIDDEN", "当前无法重命名项目"
                )
                return
            if self._import_busy:
                await connection.send_failure(
                    request.id,
                    "IMPORT_IN_PROGRESS",
                    "正在导入图像或打开项目，请稍后重试",
                )
                return
            if disk_project_id in self._deleting_projects:
                await connection.send_failure(
                    request.id, "PROJECT_BUSY", "目标项目正在删除，无法重命名"
                )
                return

            warning: dict[str, str] | None = None
            try:
                updated = await asyncio.to_thread(
                    self.storage.rename_project, disk_project_id, name
                )
            except FileExistsError:
                await connection.send_failure(
                    request.id, "NAME_CONFLICT", "项目名称已存在"
                )
                return
            except FileNotFoundError:
                directory = self.storage.root / str(disk_project_id)
                exists = await asyncio.to_thread(
                    directory.exists, follow_symlinks=False
                )
                if not exists:
                    await connection.send_failure(
                        request.id, "PROJECT_NOT_FOUND", "目标项目不存在"
                    )
                else:
                    await connection.send_failure(
                        request.id,
                        "PROJECT_UNAVAILABLE",
                        "目标项目文件不可用，无法重命名",
                    )
                return
            except ProjectDurabilityError:
                # 项目文件已原子替换但目录同步未确认，重新读取项目库核对实际名称
                try:
                    library = await asyncio.to_thread(self.storage.list_projects)
                except OSError:
                    library = None
                actual = (
                    next(
                        (
                            item
                            for item in library.projects
                            if item.project_id == disk_project_id
                        ),
                        None,
                    )
                    if library is not None
                    else None
                )
                if actual is None or actual.name != name:
                    await connection.send_failure(
                        request.id,
                        "RENAME_FAILED",
                        "项目重命名结果无法核实，请刷新项目列表确认",
                    )
                    return
                updated = actual
                warning = {
                    "code": "RENAME_DURABILITY_UNCONFIRMED",
                    "message": "项目名称已更新，但无法确认项目目录同步成功",
                }
            except (ValueError, OSError):
                logging.getLogger(__name__).exception(
                    "重命名项目 %s 失败", disk_project_id
                )
                await connection.send_failure(
                    request.id, "RENAME_FAILED", "项目重命名失败，请稍后重试"
                )
                return

            # 活动项目改名只更新磁盘摘要，不重建运行时身份、历史或建议
            active = self.active_project
            if (
                active is not None
                and active.disk_project is not None
                and active.disk_project.project_id == disk_project_id
            ):
                active.disk_project = updated

            self._broadcast_library_updated()
            response: dict[str, object] = {"project": updated.model_dump(mode="json")}
            if warning is not None:
                response["warning"] = warning
            await connection.send_response(request.id, response)

    async def handle_project_delete(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """安全删除非活动磁盘项目，拒绝删除当前活动项目或正在操作的项目"""
        if not self._can_import(connection):
            await connection.send_failure(request.id, "FORBIDDEN", "当前无法删除项目")
            return
        fields = request.payload or {}
        disk_project_id = self._parse_disk_project_id(fields.get("disk_project_id"))
        if disk_project_id is None:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "磁盘项目标识无效"
            )
            return
        try:
            expected_name = validate_project_name(fields.get("expected_name"))
        except (TypeError, ValueError) as error:
            await connection.send_failure(request.id, "INVALID_PARAMS", str(error))
            return

        active = self.active_project
        if (
            active is not None
            and active.disk_project is not None
            and active.disk_project.project_id == disk_project_id
        ):
            await connection.send_failure(
                request.id,
                "PROJECT_ACTIVE",
                "当前打开的项目不能删除，请先切换到其他项目",
            )
            return
        if self._import_busy:
            await connection.send_failure(
                request.id, "IMPORT_IN_PROGRESS", "正在导入图像或打开项目，请稍后重试"
            )
            return
        if (
            disk_project_id in self._deleting_projects
            or self._rename_lock.locked()
            or (
                self.autosave.disk_project_id == disk_project_id
                and self.autosave.status in ("pending", "saving")
            )
        ):
            await connection.send_failure(
                request.id, "PROJECT_BUSY", "项目正在处理中，请稍后重试"
            )
            return

        # 在让出事件循环前同步登记删除中的磁盘标识，阻断并发打开、导入和重命名
        self._deleting_projects.add(disk_project_id)
        try:
            warning: dict[str, str] | None = None
            try:
                await asyncio.to_thread(
                    self.storage.delete_project,
                    disk_project_id,
                    expected_name=expected_name,
                )
            except ProjectNameChangedError as error:
                await connection.send_failure(request.id, "PROJECT_CHANGED", str(error))
                return
            except FileNotFoundError:
                directory = self.storage.root / str(disk_project_id)
                exists = await asyncio.to_thread(
                    directory.exists, follow_symlinks=False
                )
                if not exists:
                    await connection.send_failure(
                        request.id, "PROJECT_NOT_FOUND", "目标项目不存在"
                    )
                else:
                    await connection.send_failure(
                        request.id,
                        "PROJECT_UNAVAILABLE",
                        "目标项目文件不可用，无法安全删除",
                    )
                return
            except ProjectDurabilityError:
                directory = self.storage.root / str(disk_project_id)
                exists = await asyncio.to_thread(
                    directory.exists, follow_symlinks=False
                )
                self._broadcast_library_updated()
                if exists:
                    await connection.send_failure(
                        request.id,
                        "DELETE_FAILED",
                        "项目删除结果无法核实，请刷新项目列表确认",
                    )
                    return
                warning = {
                    "code": "DELETE_DURABILITY_UNCONFIRMED",
                    "message": "项目已从项目库删除，但无法确认项目库目录同步成功",
                }
            except ValueError as error:
                await connection.send_failure(request.id, "DELETE_FAILED", str(error))
                return
            except OSError:
                logging.getLogger(__name__).exception(
                    "删除项目 %s 失败", disk_project_id
                )
                await connection.send_failure(
                    request.id, "DELETE_FAILED", "删除项目失败，请稍后重试"
                )
                return

            if warning is None:
                self._broadcast_library_updated()
            response: dict[str, object] = {"disk_project_id": str(disk_project_id)}
            if warning is not None:
                response["warning"] = warning
            await connection.send_response(request.id, response)
        finally:
            self._deleting_projects.discard(disk_project_id)

    async def handle_project_save(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """重新捕获活动项目快照并立即刷新，等待本次或更新快照落盘后回复"""
        payload = request.payload or {}
        try:
            project_id = _UUID_ADAPTER.validate_python(payload.get("project_id"))
            fields = {
                key: payload[key]
                for key in RevisionRequest.model_fields
                if key in payload
            }
            command = RevisionRequest.model_validate(fields)
            project = self._get_writable_project(connection, project_id)
            self._check_submission(project)
            state = project.editor.get_snapshot_at_revision(command.expected_revision)
        except ValidationError:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "请求参数不符合要求"
            )
            return
        except PermissionError as error:
            await connection.send_failure(request.id, "FORBIDDEN", str(error))
            return
        except LookupError as error:
            await connection.send_failure(request.id, "PROJECT_CHANGED", str(error))
            return
        except RevisionConflictError as error:
            await connection.send_failure(
                request.id,
                "REVISION_CONFLICT",
                str(error),
                {"revision": error.current_revision},
            )
            return

        if project.disk_project is None:
            await connection.send_failure(
                request.id, "PROJECT_NOT_BOUND", "当前项目尚未保存到项目库"
            )
            return

        # 捕获或登记失败时明确拒绝，不能用较早快照的刷新成功替代本次保存
        if not self.autosave.schedule_project(project):
            await connection.send_failure(
                request.id,
                "SAVE_SNAPSHOT_FAILED",
                "无法记录最新编辑状态，请重新保存",
            )
            return

        # 同步固定目标快照并立即写入，同时释放接收循环以允许等待期间继续编辑
        waiter = self.autosave.start_flush()
        task = asyncio.create_task(
            self._finish_project_save(connection, request.id, state.revision, waiter)
        )
        self._notifications.add(task)
        task.add_done_callback(self._notifications.discard)

    async def _finish_project_save(
        self,
        connection: ClientConnection,
        request_id: str,
        revision: int,
        waiter: asyncio.Task[None],
    ) -> None:
        """等待手动保存目标快照写入磁盘，并向原请求连接发送真实结果"""
        failure: tuple[str, str] | None = None
        try:
            await waiter
        except ProjectDurabilityError:
            failure = (
                "SAVE_DURABILITY_UNCONFIRMED",
                "项目文件已更新，但无法确认目录同步成功",
            )
        except Exception as error:
            # 磁盘 PermissionError 等 I/O 异常属于保存失败，不得映射为客户端无权限
            if not isinstance(error, (OSError, ValueError)):
                logging.getLogger(__name__).exception("等待手动保存结果时发生意外错误")
            failure = ("SAVE_FAILED", "项目保存失败，请稍后重试")

        if connection not in self.connections:
            return
        try:
            async with asyncio.timeout(_NOTIFY_TIMEOUT):
                if failure is not None:
                    await connection.send_failure(request_id, failure[0], failure[1])
                else:
                    await connection.send_response(request_id, {"revision": revision})
        except TimeoutError:
            self.connections.discard(connection)
            with suppress(WebSocketDisconnect, OSError, RuntimeError):
                await connection.websocket.close(code=1013)
        except (WebSocketDisconnect, OSError, RuntimeError):
            self.connections.discard(connection)

    async def process_import(self, pending: ImageImport, data: bytes) -> None:
        """查重后等待原连接选择新建、恢复或覆盖，确认后完成切换与激活"""
        payload: dict[str, object] = {"import_id": str(pending.id)}
        try:
            # 文件上传期间申请方可能已经断线，此时无需计算摘要或查询项目库
            if pending.connection is None or not self._can_import(pending.connection):
                return
            matches = await self.imports.prepare_source(pending, data)
            prompt: dict[str, object] = {
                **payload,
                "status": "awaiting_name",
                "matching_count": len(matches),
                "matches": [item.model_dump(mode="json") for item in matches],
                "active_project_id": self._active_disk_project_id(),
            }
            while True:
                try:
                    choice = await self.imports.wait_for_name(
                        pending, prompt, self._can_import
                    )
                except TimeoutError:
                    payload.update(
                        status="failed", code="IMPORT_EXPIRED", message="项目命名已超时"
                    )
                    break
                if choice is None:
                    payload.update(status="cancelled")
                    break

                if choice.action == "restore":
                    target_id = choice.disk_project_id
                    if target_id is None:
                        raise RuntimeError("恢复目标项目标识缺失")
                    active = self.active_project
                    if (
                        active is not None
                        and active.disk_project is not None
                        and active.disk_project.project_id == target_id
                    ):
                        payload.update(
                            status="completed",
                            project_id=str(active.project_id),
                            already_open=True,
                        )
                        break
                    if not await self.autosave.flush_project(self.active_project):
                        payload.update(
                            status="failed",
                            code="PROJECT_FLUSH_FAILED",
                            message="当前项目未能保存，已取消切换",
                        )
                        break
                    project, failure = await self._load_project_from_disk(
                        target_id, expected_sha256=pending.source_sha256
                    )
                    if failure is not None or project is None:
                        code, message = failure or (
                            "PROJECT_OPEN_FAILED",
                            "恢复项目失败，请稍后重试",
                        )
                        payload.update(status="failed", code=code, message=message)
                        break
                    if (
                        not self.imports.is_active(pending)
                        or not self._can_commit_switch()
                    ):
                        raise RuntimeError("项目切换资格已失效")
                    await self.activate_project(project)
                    payload.update(
                        status="completed", project_id=str(project.project_id)
                    )
                    break

                if choice.action == "overwrite":
                    target_id = choice.disk_project_id
                    if target_id is None:
                        raise RuntimeError("覆盖目标项目标识缺失")
                    if not await self.autosave.flush_project(self.active_project):
                        payload.update(
                            status="failed",
                            code="PROJECT_FLUSH_FAILED",
                            message="当前项目未能保存，已取消覆盖",
                        )
                        break
                    try:
                        project, warning = await self.imports.overwrite_project(
                            pending, target_id
                        )
                    except SourceMismatchError as error:
                        payload.update(
                            status="failed", code="SOURCE_MISMATCH", message=str(error)
                        )
                        break
                    except FileNotFoundError:
                        directory = self.storage.root / str(target_id)
                        exists = await asyncio.to_thread(
                            directory.exists, follow_symlinks=False
                        )
                        if not exists:
                            payload.update(
                                status="failed",
                                code="PROJECT_NOT_FOUND",
                                message="目标项目不存在",
                            )
                        else:
                            payload.update(
                                status="failed",
                                code="PROJECT_UNAVAILABLE",
                                message="项目文件或原图不可用，无法覆盖",
                            )
                        break
                    except (ValueError, OSError):
                        payload.update(
                            status="failed",
                            code="PROJECT_OVERWRITE_FAILED",
                            message="覆盖项目失败，请稍后重试",
                        )
                        break

                    if (
                        not self.imports.is_active(pending)
                        or not self._can_commit_switch()
                    ):
                        raise RuntimeError("项目切换资格已失效")
                    await self.activate_project(project)
                    self._broadcast_library_updated()
                    if warning is not None:
                        payload["warning"] = warning
                    payload.update(
                        status="completed", project_id=str(project.project_id)
                    )
                    break

                if not await self.autosave.flush_project(self.active_project):
                    payload.update(
                        status="failed",
                        code="PROJECT_FLUSH_FAILED",
                        message="当前项目未能保存，已取消切换",
                    )
                    break
                name = choice.name
                if name is None:
                    raise RuntimeError("新建项目名称缺失")
                try:
                    project, warning = await self.imports.create_project(
                        pending, data, name
                    )
                except ImportNameConflictError as error:
                    self._finish_project_switch()
                    matches = await self.imports.refresh_matches(pending)
                    prompt.update(
                        matching_count=len(matches),
                        matches=[item.model_dump(mode="json") for item in matches],
                        active_project_id=self._active_disk_project_id(),
                        code="NAME_CONFLICT",
                        message=str(error),
                    )
                    continue

                if not self.imports.is_active(pending) or not self._can_commit_switch():
                    raise RuntimeError("项目切换资格已失效")
                await self.activate_project(project)
                self._broadcast_library_updated()
                if warning is not None:
                    payload["warning"] = warning
                payload.update(status="completed", project_id=str(project.project_id))
                break
        except ImageDecodeError as error:
            payload.update(status="failed", code="DECODE_FAILED", message=str(error))
        except ProjectBindError as error:
            logging.getLogger(__name__).exception("核实已发布项目失败")
            # 覆盖当前活动项目已发布到磁盘但核验失败时，立即解绑旧会话防止后续写回旧历史
            active = self.active_project
            if (
                error.disk_project_id is not None
                and active is not None
                and active.disk_project is not None
                and active.disk_project.project_id == error.disk_project_id
            ):
                active.disk_project = None
                self.autosave.clear_registration_error()
                self._schedule_broadcast()
            self._broadcast_library_updated()
            payload.update(
                status="failed",
                code="PROJECT_BIND_FAILED",
                message="项目已发布但无法核实，请检查项目库，勿重复操作",
                warning=error.warning,
            )
        except Exception:
            logging.getLogger(__name__).exception("导入图像失败")
            payload.update(
                status="failed",
                code="IMPORT_FAILED",
                message="图像导入失败，请稍后重试",
            )
        finally:
            if self.imports.release(pending):
                self._finish_project_switch()

        if pending.connection is not None:
            await self._notify(
                pending.connection, SocketEvent(event="import.updated", payload=payload)
            )

    async def activate_project(self, project: ImageProject) -> None:
        """切换到已生成首帧的项目并向客户端发布状态"""
        if self.exports.busy:
            raise RuntimeError("导出期间无法切换项目")
        self.stop_agent()
        self.exports.clear()
        if self._preview_cancel is not None:
            self._preview_cancel.set()
        # 换图后旧任务的结果会被丢弃，解除原项目的等待状态
        previous = self.active_project
        if previous is not None and previous.suggestion_status == "computing":
            previous.suggestion_status = "idle"
        self.active_project = project
        self.autosave.clear_registration_error()
        if project.editor.snapshot.suggested_parameters is None:
            self.schedule_suggestions()
        await asyncio.shield(self._schedule_broadcast())

    def start_export(
        self, connection: ClientConnection, project_id: UUID, request: ExportRequest
    ) -> dict:
        """在事件循环中核对项目和版本，按当前参数受理导出"""
        project = self._get_writable_project(connection, project_id)
        project.editor.get_snapshot_at_revision(request.expected_revision)
        if self._import_busy:
            raise ExportError(
                "IMPORT_IN_PROGRESS", "正在导入图像或打开项目，请稍后重试"
            )
        encoder = ImageEncoder(
            request.format,
            quality=request.quality,
            lossless=request.lossless,
            bit_depth=request.bit_depth,
        )
        return self.exports.start(connection, ExportJob(project, encoder))

    async def handle_export_cancel(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """撤销当前连接对指定导出的请求"""
        try:
            export_id = _UUID_ADAPTER.validate_python(
                (request.payload or {}).get("export_id")
            )
            self.exports.cancel(connection, export_id)
        except ValidationError:
            await connection.send_failure(request.id, "INVALID_PARAMS", "导出标识无效")
        except ExportError as error:
            await connection.send_failure(request.id, error.code, str(error))
        else:
            await connection.send_response(
                request.id, {"export_id": str(export_id), "status": "cancelled"}
            )

    def recalculate_suggestions(
        self, connection: ClientConnection, project_id: UUID, request: RevisionRequest
    ) -> ParameterSnapshot:
        """请求重算原图建议，计算期间保留上次成功的建议"""
        project = self._get_writable_project(connection, project_id)
        self._check_submission(project)
        state = project.editor.get_snapshot_at_revision(request.expected_revision)
        if self.schedule_suggestions():
            self._schedule_broadcast()
        return state

    def schedule_suggestions(self) -> bool:
        """调度原图建议计算，返回活动项目是否新进入计算状态"""
        project = self.active_project
        if self._closing or project is None or project.suggestion_status == "computing":
            return False
        project.suggestion_status = "computing"
        if self._suggestion_task is None:
            self._suggestion_task = asyncio.create_task(self._compute_suggestions())
        return True

    async def _compute_suggestions(self) -> None:
        """串行计算原图建议，换图后只处理最新活动项目"""
        try:
            while (project := self.active_project) is not None:
                # 恢复的项目可能已有完整建议
                if project.suggestion_status != "computing":
                    return
                try:
                    suggestions = await asyncio.to_thread(project.compute_suggestions)
                except Exception:
                    if project is not self.active_project:
                        continue
                    if self._closing or project is self._switching_project:
                        return
                    logging.getLogger(__name__).exception("计算图像调节建议失败")
                    project.suggestion_status = "failed"
                else:
                    # 原图建议与编辑版本无关，计算期间的参数修改仍然有效
                    if project is not self.active_project:
                        continue
                    if self._closing or project is self._switching_project:
                        return
                    project.suggestion_status = "idle"
                    project.set_suggestions(suggestions)
                    self.autosave.schedule_project(project)
                self._schedule_broadcast()
                return
        finally:
            self._suggestion_task = None

    def _get_writable_project(
        self, connection: ClientConnection, project_id: UUID
    ) -> ImageProject:
        """校验连接权限和项目标识，返回当前可写项目"""
        # 请求发出后可能已断线或换图，重新打开同一文件也会分配新的项目标识
        if connection not in self.connections or not can_write_project(
            connection.websocket
        ):
            raise PermissionError("当前客户端无权编辑项目")
        project = self.active_project
        if project is None or project.project_id != project_id:
            raise LookupError("项目已关闭或切换")
        return project

    def _check_submission(self, project: ImageProject) -> None:
        """切换保护只约束正在退出的项目，预览读取不受影响"""
        if self._closing or project is self._switching_project:
            raise PermissionError("项目正在切换或关闭，暂时无法提交修改")

    def apply_edit[T: RevisionRequest](
        self,
        operation: Callable[[ParameterEditor, T], ParameterSnapshot],
        connection: ClientConnection,
        project_id: UUID,
        request: T,
        *,
        agent_turn: AgentTurn | None = None,
    ) -> ParameterSnapshot:
        """在活动项目上同步执行参数或历史操作，返回提交后的快照

        调用方在事件循环中传入编辑器的未绑定方法和对应请求。
        有效变更触发自动保存、项目状态广播和预览调度。
        """
        project = self._get_writable_project(connection, project_id)
        self._check_submission(project)
        # 只有当前对话可以在占用编辑权期间提交，迟到的已取消任务也会被拦截
        if self._agent_turn is not agent_turn:
            raise AgentError("Agent 正在编辑，请等待本轮结束或先停止对话")

        # 在同一事件循环内完成版本校验与提交，编辑器在状态不变时返回原快照
        editor = project.editor
        previous = editor.snapshot
        current = operation(editor, request)
        if current is previous:
            return current

        self.autosave.schedule_project(project)
        # 缓存命中时快照已包含预览，未命中时先发布参数与历史
        self._schedule_broadcast()
        if self._preview_cancel is not None:
            self._preview_cancel.set()
        self.schedule_preview()
        return current

    async def handle_agent_start(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """受理视觉对话并占用活动项目的参数编辑权"""
        try:
            if self._closing or not can_start_agent(connection.websocket):
                raise PermissionError("当前站点无权调用 Agent")
            command = AgentStart.model_validate(request.payload or {})
            project = self._get_writable_project(connection, command.project_id)
        except ValidationError as error:
            field = error.errors(include_input=False)[0]["loc"][:1]
            message = (
                "对话历史无效或超出大小上限，请从末轮开始删除"
                if field == ("history",)
                else "请检查修图要求和模型设置"
            )
            await connection.send_failure(request.id, "INVALID_PARAMS", message)
            return
        except PermissionError as error:
            await connection.send_failure(request.id, "FORBIDDEN", str(error))
            return
        except LookupError as error:
            await connection.send_failure(request.id, "PROJECT_CHANGED", str(error))
            return
        if self._agent_turn is not None or self._import_busy:
            await connection.send_failure(
                request.id, "AGENT_BUSY", "正在对话、导入图片或打开项目，请稍后重试"
            )
            return

        # 先占用编辑权再发送回合标识，客户端收到响应后才能关联进度和归档消息
        turn = AgentTurn(connection, project)
        self._agent_turn = turn
        self._schedule_broadcast()
        await connection.send_response(request.id, {"turn_id": str(turn.id)})
        if self._agent_turn is turn:
            turn.task = asyncio.create_task(self._run_agent(turn, command))

    async def handle_agent_cancel(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """停止当前连接发起的指定对话"""
        turn = self._agent_turn
        if (
            turn is not None
            and turn.connection is connection
            and (request.payload or {}).get("turn_id") == str(turn.id)
        ):
            self.stop_agent()
        # 已自然结束的对话也可以安全停止
        await connection.send_response(request.id)

    def stop_agent(self) -> asyncio.Task[None] | None:
        """收回活动对话的编辑权并取消后台等待"""
        turn = self._agent_turn
        if turn is None:
            return None
        # 同步解除旧回合的提交资格，再让后台任务清理模型请求
        self._agent_turn = None
        if turn.task is not None:
            turn.task.cancel()
        self._schedule_broadcast()
        return turn.task

    async def _run_agent(self, turn: AgentTurn, command: AgentStart) -> None:
        """运行视觉对话并向发起方报告终态

        整轮共用一个截止时间，结束时关闭本轮模型连接并释放编辑权。
        """

        async def report(status: str, **fields) -> None:
            """向回合发起方推送进度、归档消息或终态"""
            if status not in {"completed", "failed"} and self._agent_turn is not turn:
                raise asyncio.CancelledError
            await self._notify(
                turn.connection,
                SocketEvent(
                    event="agent.updated",
                    payload={"turn_id": str(turn.id), "status": status, **fields},
                ),
            )
            if turn.connection not in self.connections:
                raise asyncio.CancelledError

        try:
            async with asyncio.timeout(TURN_TIMEOUT):
                tools = AgentTools(
                    partial(self._read_agent_frame, turn),
                    partial(self._apply_agent_parameters, turn),
                )
                image = await tools.read_image("current")
                # 回放前保留历史中实际出现的字段，续聊沿用已有的消息前缀
                history = [
                    [
                        message.model_dump(mode="json", exclude_unset=True)
                        for message in round_
                    ]
                    for round_ in command.history
                ]
                agent = AgentService.from_provider(command.provider)
                try:
                    answer = await agent.run(
                        command.prompt,
                        image,
                        history,
                        tools.execute,
                        report,
                    )
                finally:
                    await agent.close()
                result = {"status": "completed", "answer": answer}
        except (AgentError, LookupError, PermissionError) as error:
            result = {"status": "failed", "message": str(error)}
        except TimeoutError:
            result = {"status": "failed", "message": "本轮对话超时，请重试"}
        except asyncio.CancelledError:
            raise
        except Exception:
            # 模型连接由浏览器配置，异常正文可能包含服务地址或上游数据
            logging.getLogger(__name__).error("视觉对话失败")
            result = {"status": "failed", "message": "视觉对话失败，请稍后重试"}
        finally:
            # 旧回合清理时只释放自己的编辑权，新的回合可以已经开始
            if self._agent_turn is turn:
                self._agent_turn = None
                self._schedule_broadcast()
        if turn.connection in self.connections:
            await report(**result)

    def _apply_agent_parameters(self, turn: AgentTurn, fields: dict) -> dict:
        """通过活动对话的编辑权提交参数并返回实际改动"""
        before = turn.project.editor.snapshot.current_parameters.model_dump()
        command = ParameterUpdate(expected_revision=turn.revision, parameters=fields)
        state = self.apply_edit(
            partial(ParameterEditor.commit, by_agent=True),
            turn.connection,
            turn.project.project_id,
            command,
            agent_turn=turn,
        )
        # 后续工具沿用本次提交确认的版本，继续读取结果或补调
        turn.revision = state.revision
        changes = {
            key: {"from": before[key], "to": value}
            for key, value in state.current_parameters.model_dump().items()
            if value != before[key]
        }
        return {"revision": state.revision, "changes": changes}

    async def _read_agent_frame(
        self, turn: AgentTurn, source: str
    ) -> tuple[ProjectSnapshot, PreviewResult]:
        """读取同一版本的预览图和指标，当前帧未就绪时等待现有渲染"""
        project = self._get_writable_project(turn.connection, turn.project.project_id)
        if (
            source == "current"
            and self._preview_task is not None
            and not project.preview_ready
        ):
            # 停止对话只取消等待，已提交参数的预览继续生成
            await asyncio.shield(self._preview_task)
        # 渲染等待期间可能已换图或停止对话，取帧前重新核对身份和版本
        if self._agent_turn is not turn:
            raise AgentError("本轮对话已停止")
        self._get_writable_project(turn.connection, project.project_id)
        snapshot = project.snapshot
        if snapshot.parameters.revision != turn.revision:
            raise AgentError("项目参数已更新，请重新发起对话")
        key = (
            "original"
            if source == "original"
            else (
                snapshot.preview.preview_key if snapshot.preview is not None else None
            )
        )
        preview = (
            project.get_preview(project.project_id, key) if key is not None else None
        )
        if preview is None:
            raise AgentError("当前预览尚未就绪，请等待预览完成或重试渲染")
        return snapshot, preview

    def _save_changed(self, failure: SaveFailure | None) -> None:
        """合并普通状态广播，在切换前固定本次失败的运行时身份"""
        project = self.active_project
        if project is None or project.disk_project is None:
            return
        disk_id = project.disk_project.project_id
        if failure is None:
            if self.autosave.disk_project_id != disk_id:
                return
        elif failure.disk_project_id != disk_id:
            return

        self._schedule_broadcast()
        if failure is None:
            return
        event = SocketEvent(
            event="project.save_failed",
            payload={
                "project_id": str(project.project_id),
                "disk_project_id": str(disk_id),
                "code": failure.code,
                "message": failure.message,
            },
        )
        for client in self.connections:
            if can_write_project(client.websocket):
                task = asyncio.create_task(
                    self._send_background_event(client, event, "项目保存失败")
                )
                self._notifications.add(task)
                task.add_done_callback(self._notifications.discard)

    async def _send_background_event(
        self, client: ClientConnection, event: SocketEvent, label: str
    ) -> None:
        """隔离后台通知异常，避免影响主业务与磁盘写入结果"""
        try:
            await self._notify(client, event)
        except Exception:
            logging.getLogger(__name__).exception("发送%s通知时出错", label)

    async def close(self) -> None:
        """停用编辑和 Agent，等待已受理的切换并刷新最终快照"""
        self._closing = True
        task = self.stop_agent()
        if task is not None:
            with suppress(asyncio.CancelledError):
                await task
        await self.imports.close()
        if self._opening_task is not None:
            try:
                await asyncio.shield(self._opening_task)
            except Exception:
                logging.getLogger(__name__).exception("关闭时等待项目打开任务失败")
        # 即使最新修改仍无法捕获，也要尽可能写入此前已登记的快照
        try:
            await self.autosave.close_project(self.active_project)
        finally:
            if self._notifications:
                await asyncio.gather(*self._notifications)

    def schedule_preview(self) -> None:
        """为当前缺失的预览启动渲染，也可在渲染失败后重新调度"""
        project = self.active_project
        if (
            self._preview_task is None
            and project is not None
            and not project.preview_ready
        ):
            self._preview_task = asyncio.create_task(self._render_previews())

    def retry_preview(
        self, connection: ClientConnection, project_id: UUID, request: RevisionRequest
    ) -> ParameterSnapshot:
        """重新调度当前预览，返回请求对应的参数快照"""
        project = self._get_writable_project(connection, project_id)
        state = project.editor.get_snapshot_at_revision(request.expected_revision)
        self.schedule_preview()
        return state

    async def _render_previews(self) -> None:
        """依次渲染最新参数，跳过等待期间被后续编辑取代的版本"""
        try:
            while (project := self.active_project) is not None:
                # 渲染期间可能已换图或撤销到缓存中的参数
                if project.preview_ready:
                    return

                # 等待工作线程退出当前阶段后再开始下一轮，限制交互渲染的并行数量
                cancel = Event()
                self._preview_cancel = cancel
                revision = project.editor.snapshot.revision
                try:
                    preview = await project.ensure_preview(cancel)
                except Exception:
                    # 旧任务失败时继续处理新需求，当前任务失败时等待显式重试或编辑
                    if cancel.is_set():
                        continue
                    logging.getLogger(__name__).exception("生成项目预览失败")
                    self._schedule_broadcast()
                    return

                if (
                    preview is not None
                    and project is self.active_project
                    and project.editor.snapshot.revision == revision
                ):
                    self._schedule_broadcast()
                    return
        except asyncio.CancelledError:
            # 事件循环关闭时，工作线程仍可在下一阶段前结束
            if self._preview_cancel is not None:
                self._preview_cancel.set()
            raise
        finally:
            self._preview_cancel = None
            self._preview_task = None

    def _schedule_broadcast(self) -> asyncio.Task[None]:
        """登记状态变化，复用正在发送项目快照的任务"""
        self._state_changed = True
        if self._broadcast_task is None:
            self._broadcast_task = asyncio.create_task(self._broadcast_changes())
        return self._broadcast_task

    async def _broadcast_changes(self) -> None:
        """按顺序广播完整快照，发送期间有更新时再读取最新状态"""
        try:
            while self._state_changed:
                self._state_changed = False
                await self.broadcast_project_state()
        finally:
            self._broadcast_task = None

    def _build_project_state_payload(self, *, writable: bool) -> dict:
        """构造项目状态响应与事件共用的 JSON 载荷"""
        # JSON 模式将历史中的 UUID 等类型转换为可直接发送的值
        return {
            "agent_busy": self._agent_turn is not None,
            "disk_project_id": self._active_disk_project_id() if writable else None,
            "save": self.autosave.state_for(self.active_project) if writable else None,
            "project": (
                self.active_project.snapshot.model_dump(mode="json")
                if self.active_project is not None
                else None
            ),
        }

    async def broadcast_project_state(self) -> None:
        """向当前已连接的客户端并发推送同一份项目快照"""
        # 两类连接共用项目历史和编辑权状态，磁盘身份与保存状态仅对可写连接可见
        payload = self._build_project_state_payload(writable=True)
        event = SocketEvent(event="project.state", payload=payload)
        public = event.model_copy(
            update={"payload": {**payload, "disk_project_id": None, "save": None}}
        )
        await asyncio.gather(
            *(
                self._notify(
                    client, event if can_write_project(client.websocket) else public
                )
                for client in self.connections
            )
        )

    async def _notify(self, connection: ClientConnection, event: SocketEvent) -> None:
        """向单个客户端发送后台事件，超时后断开连接以便重新同步"""
        try:
            async with asyncio.timeout(_NOTIFY_TIMEOUT):
                await connection.send(event)
        except TimeoutError:
            # 通知客户端重新连接并获取最新快照，避免连接仍在线却漏掉后续更新
            self.connections.discard(connection)
            with suppress(WebSocketDisconnect, OSError, RuntimeError):
                await connection.websocket.close(code=1013)
        except (WebSocketDisconnect, OSError, RuntimeError):
            self.connections.discard(connection)

    def _edit_handler[T: RevisionRequest](
        self,
        model: type[T],
        operation: Callable[[ParameterEditor, T], ParameterSnapshot],
    ) -> SocketHandler:
        """根据请求模型和编辑器方法构造参数编辑处理器"""
        edit = partial(self.apply_edit, operation)
        return partial(self.handle_project_operation, model, edit)

    async def handle_project_operation[T: RevisionRequest](
        self,
        model: type[T],
        operation: Callable[[ClientConnection, UUID, T], ParameterSnapshot | dict],
        connection: ClientConnection,
        request: SocketRequest,
    ) -> None:
        """解析带版本的项目操作并发送处理结果"""
        payload = request.payload or {}
        try:
            # 仅提取方法声明的字段，参数补丁中的名称与取值由编辑器统一校验
            project_id = _UUID_ADAPTER.validate_python(payload.get("project_id"))
            fields = {key: payload[key] for key in model.model_fields if key in payload}
            command = model.model_validate(fields)
            result = operation(connection, project_id, command)
        except ValidationError:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "请求参数不符合要求"
            )
        except PermissionError as error:
            await connection.send_failure(request.id, "FORBIDDEN", str(error))
        except LookupError as error:
            await connection.send_failure(request.id, "PROJECT_CHANGED", str(error))
        except RevisionConflictError as error:
            await connection.send_failure(
                request.id,
                "REVISION_CONFLICT",
                str(error),
                {"revision": error.current_revision},
            )
        except AgentError as error:
            await connection.send_failure(request.id, "AGENT_BUSY", str(error))
        except ExportError as error:
            await connection.send_failure(request.id, error.code, str(error))
        except EncoderUnavailableError as error:
            await connection.send_failure(request.id, "ENCODER_UNAVAILABLE", str(error))
        except ValueError as error:
            await connection.send_failure(request.id, "INVALID_PARAMS", str(error))
        else:
            # 预览可能仍在渲染，完整状态通过 project.state 同步
            if isinstance(result, ParameterSnapshot):
                result = {"revision": result.revision}
            await connection.send_response(request.id, result)

    async def handle_project_list(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """向获准访问本地项目库的客户端返回项目列表"""
        if connection not in self.connections or not can_write_project(
            connection.websocket
        ):
            await connection.send_failure(
                request.id, "FORBIDDEN", "当前仅支持本机访问项目库"
            )
            return
        try:
            library = await asyncio.to_thread(self.storage.list_projects)
        except OSError:
            logging.getLogger(__name__).exception("读取项目库失败")
            await connection.send_failure(
                request.id, "LIBRARY_UNAVAILABLE", "无法读取项目库"
            )
            return

        # 扫描期间可能切换项目，响应时再读取当前绑定的磁盘标识
        active = self.active_project
        disk = active.disk_project if active is not None else None
        payload = library.model_dump(mode="json")
        payload["active_project_id"] = str(disk.project_id) if disk else None
        await connection.send_response(request.id, payload)

    async def handle_project_get_state(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """处理项目状态读取请求并发送完整快照响应"""
        payload = self._build_project_state_payload(
            writable=can_write_project(connection.websocket)
        )
        await connection.send_response(request.id, payload)

    async def handle_connection(self, websocket: WebSocket) -> None:
        """单条物理连接的请求处理入口

        接受连接并登记后发送完整快照，逐条校验和响应请求，结束时解除连接引用。
        """

        # 接受 WebSocket 连接，创建客户端连接对象，注册到当前活动连接集合
        await websocket.accept()
        connection = ClientConnection(websocket)
        self.connections.add(connection)

        try:
            # 首连与重连先同步控件定义和当前项目，后续广播只发送项目状态
            await connection.send_event(
                "session.initialized",
                {
                    "parameter_definitions": self._parameter_definitions,
                    "export_formats": self._export_formats,
                    "agent_available": can_start_agent(websocket),
                    "agent_history_limit": AGENT_HISTORY_LIMIT,
                    "agent_history_bytes": AGENT_HISTORY_BYTES,
                    **self._build_project_state_payload(
                        writable=can_write_project(websocket)
                    ),
                },
            )

            while True:
                # 保留 ASGI 消息类型，便于分别处理断开、文本请求和二进制帧
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                if message.get("text") is None:
                    await connection.send_error(
                        None, "INVALID_REQUEST", "请求不是有效的 JSON"
                    )
                    continue

                # 先解析 JSON，再校验请求结构，结构错误时仍可提取原请求 ID
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    await connection.send_error(
                        None, "INVALID_REQUEST", "请求不是有效的 JSON"
                    )
                    continue

                try:
                    request = SocketRequest.model_validate(data)
                except ValidationError:
                    # 只有字符串 ID 才能用于关联请求，其余情况以空 ID 返回错误
                    request_id = data.get("id") if isinstance(data, dict) else None
                    await connection.send_error(
                        request_id if isinstance(request_id, str) else None,
                        "INVALID_REQUEST",
                        "请求结构不符合要求",
                    )
                    continue

                # 按方法表调用绑定方法，由对应方法处理参数与业务响应
                handler = self.handlers.get(request.method)
                if handler is None:
                    await connection.send_error(
                        request.id, "METHOD_NOT_FOUND", "请求的方法不存在"
                    )
                else:
                    await handler(connection, request)
        except WebSocketDisconnect:
            # 收发期间检测到的断开与显式 disconnect 消息共用 finally 清理
            pass
        finally:
            self.connections.discard(connection)
            if (
                self._agent_turn is not None
                and self._agent_turn.connection is connection
            ):
                self.stop_agent()
            self.exports.disconnect(connection)
            self.imports.disconnect(connection)
