"""WebSocket 连接、活动项目编辑与状态同步"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from functools import partial
from pathlib import Path
from threading import Event
from uuid import UUID

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import TypeAdapter, ValidationError

from .autosave import ProjectAutosave, SaveFailure
from .connection import ClientConnection, can_write_project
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
    ImportManager,
    ImportNameConflictError,
    ProjectBindError,
)
from .models.parameters import ImageParameters
from .models.persistence import validate_project_name
from .models.requests import (
    ExportRequest,
    HistoryRestore,
    ParameterUpdate,
    RevisionRequest,
)
from .models.snapshot import ParameterSnapshot
from .models.socket import SocketEvent, SocketRequest
from .project import ImageProject
from .project_storage import ProjectStorage

type SocketHandler = Callable[[ClientConnection, SocketRequest], Awaitable[None]]

# 向单个客户端发送后台事件的最长等待时间，单位为秒
_NOTIFY_TIMEOUT = 5

# 将消息载荷中的标识解析为 UUID
_UUID_ADAPTER = TypeAdapter(UUID)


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
        self._suggestion_task: asyncio.Task[None] | None = None

        # 每次渲染独享一个取消信号，下一轮直接读取活动项目的最新参数
        self._preview_task: asyncio.Task[None] | None = None
        self._preview_cancel: Event | None = None

        # 广播期间发生的状态变化合并为下一份完整快照
        self._broadcast_task: asyncio.Task[None] | None = None
        self._state_changed = False

        self.handlers: dict[str, SocketHandler] = {
            "import.prepare": self.handle_import_prepare,
            "import.confirm": self.handle_import_confirm,
            "import.cancel": self.handle_import_cancel,
            "export.start": partial(
                self.handle_project_operation, ExportRequest, self.start_export
            ),
            "export.cancel": self.handle_export_cancel,
            "project.get_state": self.handle_project_get_state,
            "project.list": self.handle_project_list,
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
        elif self.imports.busy:
            await connection.send_failure(
                request.id, "IMPORT_IN_PROGRESS", "正在导入图像，请稍后重试"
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
            await connection.send_failure(
                request.id, "NAME_CONFLICT", "项目名称已存在"
            )
            return

        # 受理与暂停旧项目提交之间不能让出事件循环
        self._begin_project_switch()
        pending.confirm(name)
        await connection.send_response(request.id, {"import_id": str(pending.id)})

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

    async def process_import(self, pending: ImageImport, data: bytes) -> None:
        """查重后等待原连接命名，确认创建后完成切换保护、发布与激活"""
        payload: dict[str, object] = {"import_id": str(pending.id)}
        try:
            # 文件上传期间申请方可能已经断线，此时无需计算摘要或查询项目库
            if pending.connection is None or not self._can_import(pending.connection):
                return
            prompt: dict[str, object] = {
                **payload,
                "status": "awaiting_name",
                "matching_count": await self.imports.count_matching_source(data),
            }
            while True:
                try:
                    name = await self.imports.wait_for_name(
                        pending, prompt, self._can_import
                    )
                except TimeoutError:
                    payload.update(
                        status="failed", code="IMPORT_EXPIRED", message="项目命名已超时"
                    )
                    break
                if name is None:
                    payload.update(status="cancelled")
                    break

                if not await self.autosave.flush_project(self.active_project):
                    payload.update(
                        status="failed",
                        code="PROJECT_FLUSH_FAILED",
                        message="当前项目未能保存，已取消切换",
                    )
                    break
                try:
                    project, warning = await self.imports.create_project(
                        pending, data, name
                    )
                except ImportNameConflictError as error:
                    self._finish_project_switch()
                    prompt.update(code="NAME_CONFLICT", message=str(error))
                    continue

                if not self.imports.is_active(pending) or not self._can_commit_switch():
                    raise RuntimeError("项目切换资格已失效")
                await self.activate_project(project)
                if warning is not None:
                    payload["warning"] = warning
                payload.update(status="completed", project_id=str(project.project_id))
                break
        except ImageDecodeError as error:
            payload.update(status="failed", code="DECODE_FAILED", message=str(error))
        except ProjectBindError as error:
            logging.getLogger(__name__).exception("核实已发布项目失败")
            payload.update(
                status="failed",
                code="PROJECT_BIND_FAILED",
                message="项目已发布但无法核实，请检查项目库，勿重复创建",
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
        if self.imports.busy:
            raise ExportError("IMPORT_IN_PROGRESS", "正在导入图像，请稍后重试")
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
    ) -> ParameterSnapshot:
        """在活动项目上同步执行参数或历史操作，返回提交后的快照

        调用方在事件循环中传入编辑器的未绑定方法和对应请求。
        有效变更触发自动保存、项目状态广播和预览调度。
        """
        project = self._get_writable_project(connection, project_id)
        self._check_submission(project)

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
                task = asyncio.create_task(self._send_save_failure(client, event))
                self._notifications.add(task)
                task.add_done_callback(self._notifications.discard)

    async def _send_save_failure(
        self, client: ClientConnection, event: SocketEvent
    ) -> None:
        """通知失败不改变磁盘写入结果"""
        try:
            await self._notify(client, event)
        except Exception:
            logging.getLogger(__name__).exception("发送项目保存失败通知时出错")

    async def close(self) -> None:
        """停止提交，补登记最新修改并等待最终写入"""
        self._closing = True
        await self.imports.close()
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
            "save": self.autosave.state_for(self.active_project) if writable else None,
            "project": (
                self.active_project.snapshot.model_dump(mode="json")
                if self.active_project is not None
                else None
            ),
        }

    async def broadcast_project_state(self) -> None:
        """向当前已连接的客户端并发推送同一份项目快照"""
        # 两类连接共用同一份项目历史，只有获准写入的连接接收保存状态
        payload = self._build_project_state_payload(writable=True)
        event = SocketEvent(event="project.state", payload=payload)
        public = event.model_copy(update={"payload": {**payload, "save": None}})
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
            self.exports.disconnect(connection)
            self.imports.disconnect(connection)
