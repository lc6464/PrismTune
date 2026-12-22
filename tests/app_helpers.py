"""HTTP 与 WebSocket 应用测试共用的 ASGI 驱动及连接辅助"""

import asyncio
import unittest
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import imagecodecs
import numpy as np

from prismtune import app as app_module
from prismtune.connection import ClientConnection
from prismtune.models.socket import SocketRequest
from prismtune.project import ImageProject


async def asgi_request(
    asgi_app,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    client: tuple[str, int] = ("127.0.0.1", 50000),
    before_receive: Callable[[], Awaitable[None]] | None = None,
    on_body: Callable[[], Awaitable[None]] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """直接调用 ASGI 应用，避免引入额外 HTTP 测试依赖"""
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "asgi": {
            "version": "3.0",
            "spec_version": "2.4",
        },
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": client,
        "server": ("127.0.0.1", 6127),
    }
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            if before_receive is not None:
                await before_receive()
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 500
    response_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            response_headers.update(
                {
                    key.decode("latin-1").lower(): value.decode("latin-1")
                    for key, value in message.get("headers", [])
                }
            )
        elif message["type"] == "http.response.body":
            if on_body is not None:
                await on_body()
            chunks.append(message.get("body", b""))

    await asgi_app(scope, receive, send)
    return status_code, response_headers, b"".join(chunks)


def make_png16_bytes(width: int = 1600, height: int = 120) -> tuple[bytes, np.ndarray]:
    """生成超过预览上限的 16 位 RGB PNG 测试字节与原始像素数组"""
    x = np.linspace(0, 65535, width, dtype=np.float32)
    y = np.linspace(0, 65535, height, dtype=np.float32)
    r = np.rint(np.broadcast_to(x[None, :], (height, width))).astype(np.uint16)
    g = np.rint(np.broadcast_to(y[:, None], (height, width))).astype(np.uint16)
    b = ((r.astype(np.uint32) + g.astype(np.uint32)) // 2).astype(np.uint16)
    pixels = np.stack([r, g, b], axis=-1)
    return bytes(imagecodecs.png_encode(pixels, level=6)), pixels


class AppTestCase(unittest.IsolatedAsyncioTestCase):
    """共享临时项目库、模拟 WebSocket 连接和 HTTP 上传驱动的测试基类"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.png16_bytes, cls.png16_pixels = make_png16_bytes()

    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory())) / "projects"

    async def _create_app_with_project(self):
        app = app_module.create_app(project_root=self.root)
        await app.state.socket_server.activate_project(ImageProject(self.png16_bytes))
        if suggestions := app.state.socket_server._suggestion_task:
            await suggestions
        if broadcast := app.state.socket_server._broadcast_task:
            await broadcast
        project = app.state.socket_server.active_project
        assert project is not None
        return app, project

    def _connect(self, app, host="127.0.0.1"):
        """按请求标识收集响应，保留业务事件的发送顺序"""
        events = asyncio.Queue()
        responses: dict[str, dict] = {}
        waiters: dict[str, asyncio.Future[dict]] = {}

        def receive(message):
            if message["type"] == "event":
                events.put_nowait(message)
            else:
                self.assertEqual(message["type"], "response")
                request_id = message["request_id"]
                waiter = waiters.pop(request_id, None)
                if waiter is not None and not waiter.done():
                    waiter.set_result(message)
                else:
                    responses[request_id] = message

        socket = Mock()
        socket.client.host = host
        socket.headers = {}
        socket.send_json = AsyncMock(side_effect=receive)
        connection = ClientConnection(socket)
        app.state.socket_server.connections.add(connection)
        return connection, events, (responses, waiters)

    async def _request(self, app, client, method="export.start", **fields):
        server = app.state.socket_server
        connection, _, (responses, waiters) = client
        if method == "export.start":
            fields = {
                "project_id": str(server.active_project.project_id),
                "expected_revision": 0,
                "format": "PNG",
                **fields,
            }
        request = SocketRequest(
            type="request", id=str(uuid4()), method=method, payload=fields
        )
        waiter = asyncio.get_running_loop().create_future()
        waiters[request.id] = waiter
        try:
            await server.handlers[method](connection, request)
            if request.id in responses:
                return responses.pop(request.id)
            return await asyncio.wait_for(waiter, 5)
        finally:
            waiters.pop(request.id, None)

    async def _upload(self, app, path, data, **headers):
        status, _, _ = await asgi_request(
            app,
            "POST",
            path,
            body=data,
            headers={"content-type": "application/octet-stream", **headers},
        )
        return status
