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
from .models.parameters import ImageParameters
from .models.persistence import ProjectFile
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
type AutosaveScheduler = Callable[[ProjectFile], None]

# 向单个客户端发送后台事件的最长等待时间，单位为秒
_NOTIFY_TIMEOUT = 5

# 从批准申请到接收 HTTP 上传的最长等待时间，单位为秒
_UPLOAD_START_TIMEOUT = 15

# 将消息载荷中的标识解析为 UUID
_UUID_ADAPTER = TypeAdapter(UUID)


class ImageImport:
    """单次图像导入的申请信息与处理进度"""

    def __init__(self, connection: ClientConnection, size: int) -> None:
        self.id = uuid4()
        self.connection: ClientConnection | None = connection
        self.size = size
        # 上传开始时撤销过期定时器，文件接收完成后由后台任务接管
        self.expiry: asyncio.TimerHandle | None = None
        self.task: asyncio.Task[None] | None = None


class SocketServer:
    """应用内的 WebSocket 连接集合与单一活动项目入口

    连接建立、项目切换、参数编辑、建议或预览状态变化时主动发送完整快照。
    """

    def __init__(
        self,
        *,
        storage: ProjectStorage | None = None,
        schedule_autosave: AutosaveScheduler | None = None,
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
        self.active_import: ImageImport | None = None
        self.exports = ExportManager(self._notify)
        self.connections: set[ClientConnection] = set()
        self.active_project: ImageProject | None = None
        self.storage = (
            storage if storage is not None else ProjectStorage(Path("data/projects"))
        )
        self._schedule_autosave = schedule_autosave
        self._suggestion_task: asyncio.Task[None] | None = None

        # 每次渲染独享一个取消信号，下一轮直接读取活动项目的最新参数
        self._preview_task: asyncio.Task[None] | None = None
        self._preview_cancel: Event | None = None

        # 广播期间发生的状态变化合并为下一份完整快照
        self._broadcast_task: asyncio.Task[None] | None = None
        self._state_changed = False

        self.handlers: dict[str, SocketHandler] = {
            "import.prepare": self.handle_import_prepare,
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
        """在客户端发送原图前检查权限、文件大小与计算名额"""
        size = (request.payload or {}).get("size")
        if connection not in self.connections or not can_write_project(
            connection.websocket
        ):
            await connection.send_failure(
                request.id, "FORBIDDEN", "当前仅支持本机导入图像"
            )
        elif isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            await connection.send_failure(
                request.id, "INVALID_PARAMS", "文件大小必须为正整数"
            )
        elif size > MAX_INPUT_BYTES:
            await connection.send_failure(
                request.id, "FILE_TOO_LARGE", "图像文件超过大小限制"
            )
        elif self.active_import is not None:
            await connection.send_failure(
                request.id, "IMPORT_IN_PROGRESS", "正在导入图像，请稍后重试"
            )
        elif self.exports.busy:
            await connection.send_failure(
                request.id, "EXPORT_IN_PROGRESS", "正在导出图像，请稍后重试"
            )
        else:
            # 在发送响应前占用名额，避免并发申请同时通过
            pending = ImageImport(connection, size)
            self.active_import = pending
            pending.expiry = asyncio.get_running_loop().call_later(
                _UPLOAD_START_TIMEOUT, self.release_import, pending
            )
            await connection.send_response(request.id, {"import_id": str(pending.id)})

    def release_import(self, pending: ImageImport) -> None:
        """释放指定申请占用的导入名额"""
        if pending.expiry is not None:
            pending.expiry.cancel()
        if self.active_import is pending:
            self.active_import = None

    async def process_import(self, pending: ImageImport, data: bytes) -> None:
        """从已接收的原图创建项目，首帧就绪后发布项目并通知申请方"""
        payload = {"import_id": str(pending.id)}
        try:
            project = await asyncio.to_thread(ImageProject, data)
            await self.activate_project(project)
        except ImageDecodeError as error:
            payload.update(status="failed", code="DECODE_FAILED", message=str(error))
        except Exception:
            logging.getLogger(__name__).exception("导入图像失败")
            payload.update(
                status="failed",
                code="IMPORT_FAILED",
                message="图像导入失败，请稍后重试",
            )
        else:
            payload.update(status="completed", project_id=str(project.project_id))
        finally:
            self.release_import(pending)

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
        if project.editor.snapshot.suggested_parameters is None:
            self.schedule_suggestions()
        await asyncio.shield(self._schedule_broadcast())

    def start_export(
        self, connection: ClientConnection, project_id: UUID, request: ExportRequest
    ) -> dict:
        """在事件循环中核对项目和版本，按当前参数受理导出"""
        project = self._get_writable_project(connection, project_id)
        project.editor.get_snapshot_at_revision(request.expected_revision)
        if self.active_import is not None:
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
        state = project.editor.get_snapshot_at_revision(request.expected_revision)
        if self.schedule_suggestions():
            self._schedule_broadcast()
        return state

    def schedule_suggestions(self) -> bool:
        """调度原图建议计算，返回活动项目是否新进入计算状态"""
        project = self.active_project
        if project is None or project.suggestion_status == "computing":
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
                    logging.getLogger(__name__).exception("计算图像调节建议失败")
                    project.suggestion_status = "failed"
                else:
                    # 原图建议与编辑版本无关，计算期间的参数修改仍然有效
                    if project is not self.active_project:
                        continue
                    project.suggestion_status = "idle"
                    project.set_suggestions(suggestions)
                    self._notify_autosave(project)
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

        # 在同一事件循环内完成版本校验与提交，编辑器在状态不变时返回原快照
        editor = project.editor
        previous = editor.snapshot
        current = operation(editor, request)
        if current is previous:
            return current

        self._notify_autosave(project)
        # 缓存命中时快照已包含预览，未命中时先发布参数与历史
        self._schedule_broadcast()
        if self._preview_cancel is not None:
            self._preview_cancel.set()
        self.schedule_preview()
        return current

    def _notify_autosave(self, project: ImageProject) -> None:
        """登记已绑定项目的文件快照，由持久化层防抖写入"""
        if self._schedule_autosave is None or project.disk_project is None:
            return
        try:
            # 同一编辑版本可能先后收到不同建议，登记时一并固定建议元数据
            self._schedule_autosave(project.capture_file())
        except Exception:
            # 快照已生效，登记失败时仍需向客户端同步状态
            logging.getLogger(__name__).exception("登记项目自动保存任务失败")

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

    def _build_project_state_payload(self) -> dict:
        """构造项目状态响应与事件共用的 JSON 载荷"""
        # JSON 模式将历史中的 UUID 等类型转换为可直接发送的值
        return {
            "project": (
                self.active_project.snapshot.model_dump(mode="json")
                if self.active_project is not None
                else None
            )
        }

    async def broadcast_project_state(self) -> None:
        """向当前已连接的客户端并发推送同一份项目快照"""
        event = SocketEvent(
            event="project.state", payload=self._build_project_state_payload()
        )

        # 各连接独立发送，单个客户端断开或超时不影响其他客户端接收新项目
        await asyncio.gather(
            *(self._notify(client, event) for client in self.connections)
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
        await connection.send_response(request.id, self._build_project_state_payload())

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
                    **self._build_project_state_payload(),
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
            pending = self.active_import
            if pending is not None and pending.connection is connection:
                # 上传前断线即释放申请，已开始的传输与计算独立完成
                pending.connection = None
                if pending.expiry is not None:
                    self.release_import(pending)
