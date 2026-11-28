"""WebSocket 连接与项目快照读取"""

import json
from collections.abc import Awaitable, Callable

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .connection import ClientConnection
from .models.socket import SocketRequest
from .project_runtime import ProjectRuntime

type SocketHandler = Callable[[ClientConnection, SocketRequest], Awaitable[None]]


class SocketServer:
    """应用内的 WebSocket 连接集合与单一活动项目入口

    连接建立时发送当前项目快照，随后按请求标识返回读取结果或错误。
    """

    def __init__(self, runtime: ProjectRuntime) -> None:
        self.connections: set[ClientConnection] = set()
        # 与 HTTP 共用的运行时；会话始终存在，接受图片之前对外仍视为无活动项目
        self.runtime = runtime
        self.handlers: dict[str, SocketHandler] = {
            "project.get_state": self.handle_project_get_state,
        }

    def snapshot(self) -> dict:
        """适合 JSON 传输的项目状态，project 为空表示尚无活动项目"""
        # JSON 模式将历史中的 UUID 等类型转换为可直接发送的值
        return {
            "project": (
                self.runtime.session.snapshot.model_dump(mode="json")
                if self.runtime.has_image
                else None
            )
        }

    async def handle_project_get_state(
        self, connection: ClientConnection, request: SocketRequest
    ) -> None:
        """处理项目状态读取请求并发送完整快照响应"""
        await connection.send_response(request.id, self.snapshot())

    async def handle(self, websocket: WebSocket) -> None:
        """单条物理连接的请求处理入口

        接受连接并登记后发送完整快照，逐条校验和响应请求，结束时解除连接引用。
        """

        # 接受 WebSocket 连接，创建客户端连接对象，注册到当前活动连接集合
        await websocket.accept()
        connection = ClientConnection(websocket)
        self.connections.add(connection)

        try:
            # 首次连接与重连均以完整快照初始化客户端状态
            await connection.send_event("project.state", self.snapshot())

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
