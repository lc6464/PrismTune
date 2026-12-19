"""WebSocket 连接、活动项目编辑与状态同步"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from uuid import UUID

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .connection import ClientConnection, can_write_project
from .editor import ParameterEditor
from .models.requests import RevisionRequest
from .models.snapshot import ParameterSnapshot
from .models.socket import SocketEvent, SocketRequest
from .project import ImageProject

type SocketHandler = Callable[[ClientConnection, SocketRequest], Awaitable[None]]
type AutosaveScheduler = Callable[[ImageProject, ParameterSnapshot], None]

# 单个客户端发送项目快照的最长等待时间，单位为秒
_BROADCAST_TIMEOUT = 5


class SocketServer:
    """应用内的 WebSocket 连接集合与单一活动项目入口

    连接建立和项目切换时主动发送完整快照，客户端也可按需读取当前状态。
    """

    def __init__(
        self,
        *,
        schedule_autosave: AutosaveScheduler | None = None,
    ) -> None:
        self.connections: set[ClientConnection] = set()
        self.active_project: ImageProject | None = None
        self._schedule_autosave = schedule_autosave
        self.handlers: dict[str, SocketHandler] = {
            "project.get_state": self.handle_project_get_state,
        }

    def apply_edit[T: RevisionRequest](
        self,
        connection: ClientConnection,
        project_id: UUID,
        operation: Callable[[ParameterEditor, T], ParameterSnapshot],
        request: T,
    ) -> ParameterSnapshot:
        """在活动项目上同步执行参数或历史操作，返回提交后的快照

        调用方传入编辑器的未绑定方法和对应请求。有效变更通过同步回调调度项目自动保存。
        """
        # 请求发出后可能已断线或换图，重新打开同一文件也会分配新的项目标识
        if connection not in self.connections or not can_write_project(
            connection.websocket
        ):
            raise PermissionError("当前客户端无权编辑项目")
        project = self.active_project
        if project is None or project.project_id != project_id:
            raise LookupError("项目已关闭或切换")

        # 在同一事件循环内完成版本校验与提交，编辑器在状态不变时返回原快照
        editor = project.editor
        previous = editor.snapshot
        current = operation(editor, request)
        if current is previous:
            return current

        # 保存任务绑定提交时的项目和快照，磁盘写入由持久化层防抖执行
        if self._schedule_autosave is not None:
            try:
                self._schedule_autosave(project, current)
            except Exception:
                # 参数已提交，登记失败时仍需向调用方返回实际状态
                logging.getLogger(__name__).exception("登记项目自动保存任务失败")
        return current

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
        async def notify(connection: ClientConnection) -> None:
            try:
                async with asyncio.timeout(_BROADCAST_TIMEOUT):
                    await connection.send(event)
            except TimeoutError:
                # 通知客户端重新连接并获取最新快照，避免连接仍在线却漏掉后续更新
                self.connections.discard(connection)
                with suppress(WebSocketDisconnect, OSError, RuntimeError):
                    await connection.websocket.close(code=1013)
            except (WebSocketDisconnect, OSError, RuntimeError):
                self.connections.discard(connection)

        await asyncio.gather(*(notify(connection) for connection in self.connections))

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
            # 首次连接与重连均以完整快照初始化客户端状态
            await connection.send_event(
                "project.state", self._build_project_state_payload()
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
