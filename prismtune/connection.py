"""客户端写入权限与 WebSocket 消息发送"""

import asyncio
from urllib.parse import urlsplit

from fastapi import WebSocket
from pydantic import JsonValue
from starlette.requests import HTTPConnection

from .models.socket import SocketError, SocketEvent, SocketFailure, SocketResponse


def can_write_project(connection: HTTPConnection) -> bool:
    """检查 HTTP 或 WebSocket 客户端的项目写入权限"""
    # 控制权接入前仅允许本机导入和编辑
    client = connection.client
    return client is not None and client.host in {"127.0.0.1", "::1"}


def can_start_agent(websocket: WebSocket) -> bool:
    """校验模型调用的本机权限与浏览器来源"""
    if not can_write_project(websocket):
        return False
    origin = websocket.headers.get("origin")
    if origin is None:
        # 本机非浏览器客户端可以省略 Origin
        return True
    try:
        address = urlsplit(origin)
    except ValueError:
        return False
    return (
        address.scheme in {"http", "https"}
        and address.netloc.lower() == websocket.headers.get("host", "").lower()
    )


class ClientConnection:
    """单个客户端的物理连接，负责响应与主动事件的编码和发送"""

    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        # 后台预览广播和请求响应可能同时写入同一条连接
        self._send_lock = asyncio.Lock()

    async def send(
        self, message: SocketResponse | SocketFailure | SocketError | SocketEvent
    ) -> None:
        """编码并发送已构造的响应或事件消息"""
        async with self._send_lock:
            await self.websocket.send_json(message.model_dump(mode="json"))

    async def send_event(
        self, event: str, payload: dict[str, JsonValue] | None = None
    ) -> None:
        """发送指定名称的主动事件及数据载荷"""
        message = SocketEvent(event=event, payload=payload)
        await self.send(message)

    async def send_response(
        self, request_id: str, payload: dict[str, JsonValue] | None = None
    ) -> None:
        """发送与原请求关联的成功响应"""
        response = SocketResponse(request_id=request_id, payload=payload)
        await self.send(response)

    async def send_failure(
        self,
        request_id: str,
        code: str,
        message: str,
        payload: dict[str, JsonValue] | None = None,
    ) -> None:
        """发送已识别请求的业务失败结果及附加数据"""
        response = SocketFailure(
            request_id=request_id, code=code, message=message, payload=payload
        )
        await self.send(response)

    async def send_error(
        self,
        request_id: str | None,
        code: str,
        message: str,
        payload: dict[str, JsonValue] | None = None,
    ) -> None:
        """发送请求解析或分派阶段的协议错误"""
        response = SocketError(
            request_id=request_id,
            code=code,
            message=message,
            payload=payload,
        )
        await self.send(response)
