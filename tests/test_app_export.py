"""异步图像导出、附件下载与导入互斥测试"""

import asyncio
import threading
import unittest
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID, uuid4

import imagecodecs
import numpy as np

from prismtune import app as app_module
from prismtune import exports
from prismtune.connection import ClientConnection
from prismtune.image.io import EncoderInitializationError
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.models.socket import SocketRequest


async def _asgi_request(
    asgi_app,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    client: tuple[str, int] = ("127.0.0.1", 50000),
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


def _make_png16_bytes(width: int = 1600, height: int = 120) -> tuple[bytes, np.ndarray]:
    """生成超过预览上限的 16 位 RGB PNG 测试字节与原始像素数组"""
    x = np.linspace(0, 65535, width, dtype=np.float32)
    y = np.linspace(0, 65535, height, dtype=np.float32)
    r = np.rint(np.broadcast_to(x[None, :], (height, width))).astype(np.uint16)
    g = np.rint(np.broadcast_to(y[:, None], (height, width))).astype(np.uint16)
    b = ((r.astype(np.uint32) + g.astype(np.uint32)) // 2).astype(np.uint16)
    pixels = np.stack([r, g, b], axis=-1)
    return bytes(imagecodecs.png_encode(pixels, level=6)), pixels


class ExportHttpTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.png16_bytes, cls.png16_pixels = _make_png16_bytes()

    async def _create_app_with_project(self):
        app = app_module.create_app()
        status, _, _ = await _asgi_request(
            app,
            "POST",
            "/api/images",
            body=self.png16_bytes,
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(status, 204)
        if suggestions := app.state.socket_server._suggestion_task:
            await suggestions
        if broadcast := app.state.socket_server._broadcast_task:
            await broadcast
        project = app.state.socket_server.active_project
        assert project is not None
        return app, project

    def _connect(self, app, host="127.0.0.1"):
        """将该连接收到的响应和事件按发送顺序交给测试读取"""
        messages = asyncio.Queue()

        socket = Mock()
        socket.client.host = host
        socket.send_json = AsyncMock(side_effect=messages.put)
        connection = ClientConnection(socket)
        app.state.socket_server.connections.add(connection)
        return connection, messages

    async def _request(self, app, client, method="export.start", **fields):
        server = app.state.socket_server
        connection, messages = client
        if method == "export.start":
            fields = {
                "project_id": str(server.active_project.project_id),
                "expected_revision": 0,
                "format": "PNG",
                **fields,
            }
        request = SocketRequest(type="request", id="1", method=method, payload=fields)
        await server.handlers[method](connection, request)
        return messages.get_nowait()

    async def test_png16_export_headers_and_pixels(self) -> None:
        app, project = await self._create_app_with_project()
        project_id = project.project_id
        client = self._connect(app)
        response = await self._request(app, client, bit_depth=16)
        self.assertEqual(response["payload"]["status"], "running")
        export_id = response["payload"]["export_id"]
        event = await asyncio.wait_for(client[1].get(), 5)
        self.assertEqual(event["event"], "export.updated")
        self.assertEqual(
            event["payload"], {"export_id": export_id, "status": "completed"}
        )

        path = f"/api/projects/{project_id}/exports/{export_id}"
        self.assertEqual(
            (await _asgi_request(app, "GET", path, client=("192.0.2.1", 1)))[0], 403
        )

        # 模拟附件分块发送中切换项目，旧下载仍应完整
        async def switch():
            if app.state.socket_server.active_project is project:
                await app.state.socket_server.activate_project(
                    app_module.ImageProject(self.png16_bytes)
                )

        with patch.object(app_module, "_EXPORT_CHUNK_BYTES", 1024):
            status, headers, content = await _asgi_request(
                app, "GET", path, on_body=switch
            )
        self.assertEqual((await _asgi_request(app, "GET", path))[0], 404)
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "image/png")
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertIn("attachment;", headers["content-disposition"])
        self.assertIn(
            f"prismtune-{project_id.hex[:8]}.png", headers["content-disposition"]
        )
        self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(content[24], 16)
        self.assertEqual(content[25], 2)
        np.testing.assert_array_equal(
            imagecodecs.png_decode(content), self.png16_pixels
        )

    async def test_export_validation_and_worker_failure(self) -> None:
        app, project = await self._create_app_with_project()
        remote = self._connect(app, "192.0.2.1")
        self.assertEqual((await self._request(app, remote))["code"], "FORBIDDEN")
        client = self._connect(app)
        for fields, code in [
            ({"project_id": str(uuid4())}, "PROJECT_CHANGED"),
            ({"expected_revision": 1}, "REVISION_CONFLICT"),
            ({"expected_revision": True}, "INVALID_PARAMS"),
            ({"quality": 90}, "INVALID_PARAMS"),
            ({"format": "JPEG", "quality": float("inf")}, "INVALID_PARAMS"),
            ({"format": "JPEG", "bit_depth": 16}, "INVALID_PARAMS"),
            ({"format": "unknown"}, "INVALID_PARAMS"),
        ]:
            self.assertEqual((await self._request(app, client, **fields))["code"], code)
        with patch.object(
            exports.ExportJob,
            "render",
            side_effect=EncoderInitializationError("编码失败"),
        ):
            await self._request(app, client)
            failure = (await asyncio.wait_for(client[1].get(), 5))["payload"]
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["code"], "ENCODER_INITIALIZATION_FAILED")
        self.assertFalse(app.state.socket_server.exports.busy)

    async def test_share_queue_disconnect_and_reuse_after_undo(self) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        a, b, c, d = (self._connect(app) for _ in range(4))
        # 在工作线程启动前受理所有请求，固定运行与排队的先后顺序
        first = (await self._request(app, a, format="jpg"))["payload"]
        shared = (await self._request(app, b, format="JPEG", bit_depth=8))["payload"]
        self.assertEqual(first, shared)
        queued = (await self._request(app, c))["payload"]
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(
            (await self._request(app, d, bit_depth=16))["code"], "EXPORT_QUEUE_FULL"
        )
        self.assertEqual((await self._request(app, a))["code"], "EXPORT_PENDING")
        server.exports.disconnect(a[0])
        server.exports.disconnect(c[0])
        cancelled = await self._request(
            app, b, "export.cancel", export_id=first["export_id"]
        )
        self.assertEqual(cancelled["payload"]["status"], "cancelled")
        self.assertEqual((await self._request(app, d))["payload"], queued)
        project.editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2})
        )
        for status in ("running", "completed"):
            event = await asyncio.wait_for(d[1].get(), 5)
            self.assertEqual(event["payload"]["status"], status)
        self.assertTrue(all(client[1].empty() for client in (a, b, c)))
        project.editor.undo(RevisionRequest(expected_revision=1))
        hit = await self._request(app, d, expected_revision=2, format="JPEG")
        self.assertEqual(hit["payload"], {**first, "status": "completed"})

    async def test_slow_notification_does_not_block_next_export(self) -> None:
        app, project = await self._create_app_with_project()
        first, second = self._connect(app), self._connect(app)
        release = asyncio.Event()

        async def send(message):
            await release.wait()
            await first[1].put(message)

        await self._request(app, first)
        first[0].websocket.send_json.side_effect = send
        await self._request(app, second, bit_depth=16)
        try:
            for status in ("running", "completed"):
                event = await asyncio.wait_for(second[1].get(), 5)
                self.assertEqual(event["payload"]["status"], status)
        finally:
            release.set()
        event = await asyncio.wait_for(first[1].get(), 5)
        self.assertEqual(event["payload"]["status"], "completed")

    async def test_result_eviction_and_idle_expiry(self) -> None:
        app, project = await self._create_app_with_project()
        manager = app.state.socket_server.exports
        client = self._connect(app)

        async def export(quality):
            await self._request(app, client, format="JPEG", quality=quality)
            event = await asyncio.wait_for(client[1].get(), 5)
            return UUID(event["payload"]["export_id"])

        with patch.object(exports.ExportJob, "render", return_value=b"abc"):
            first, second, third = await export(1), await export(2), await export(3)
            self.assertIsNotNone(manager.get_result(project.project_id, first))
            await export(4)
            self.assertIsNone(manager.get_result(project.project_id, second))
            self.assertIsNotNone(manager.get_result(project.project_id, third))
            # 最新单项即使超限也应能取得，空闲到期后主动释放
            with patch.object(exports, "_CACHE_BYTE_LIMIT", 2):
                latest = await export(5)
                self.assertIsNone(manager.get_result(project.project_id, first))
                with patch.object(exports, "_CACHE_IDLE_SECONDS", 0):
                    self.assertIsNotNone(manager.get_result(project.project_id, latest))
                await asyncio.sleep(0.01)
                self.assertIsNone(manager.get_result(project.project_id, latest))

    async def test_cancel_holds_slot_until_worker_finishes(self) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        a, b = self._connect(app), self._connect(app)
        started, release = threading.Event(), threading.Event()

        def render():
            started.set()
            release.wait(5)
            return b"late"

        with patch.object(exports.ExportJob, "render", side_effect=render):
            first = (await self._request(app, a))["payload"]
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            second = (await self._request(app, b, bit_depth=16))["payload"]
            try:
                for client, item in [(b, second), (a, first)]:
                    await self._request(
                        app, client, "export.cancel", export_id=item["export_id"]
                    )
                status, _, _ = await _asgi_request(
                    app,
                    "POST",
                    "/api/images",
                    body=self.png16_bytes,
                    headers={"content-type": "application/octet-stream"},
                )
                self.assertEqual(status, 409)
            finally:
                release.set()
                await server.exports._worker
        self.assertFalse(server.exports.busy)
        self.assertTrue(a[1].empty() and b[1].empty())
        self.assertFalse(server.exports._cache)

    async def test_import_cancellation_holds_slot_until_worker_finishes(self) -> None:
        app = app_module.create_app()
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        original_project_cls = app_module.ImageProject
        original_create_task = app_module.asyncio.create_task
        worker_tasks: list[asyncio.Task[object]] = []

        def capture_task(coro):
            task = original_create_task(coro)
            worker_tasks.append(task)
            return task

        def blocked_project(data: bytes):
            loop.call_soon_threadsafe(entered.set)
            self.assertTrue(release.wait(timeout=5.0))
            return original_project_cls(data)

        with (
            patch.object(app_module, "ImageProject", side_effect=blocked_project),
            patch.object(app_module.asyncio, "create_task", side_effect=capture_task),
        ):
            first = original_create_task(
                _asgi_request(
                    app,
                    "POST",
                    "/api/images",
                    body=self.png16_bytes,
                    headers={"content-type": "application/octet-stream"},
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=5.0)

            # 取消外部导入请求后，后台线程尚未结束前名额仍被占用
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first

            still_busy, _, _ = await _asgi_request(
                app,
                "POST",
                "/api/images",
                body=self.png16_bytes,
                headers={"content-type": "application/octet-stream"},
            )
            self.assertEqual(still_busy, 409)

            release.set()
            await asyncio.wait_for(worker_tasks[-1], timeout=5.0)
            await asyncio.sleep(0)

        # 后台线程结束并释放名额后，新导入请求恢复正常
        retry_status, _, _ = await _asgi_request(
            app,
            "POST",
            "/api/images",
            body=self.png16_bytes,
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(retry_status, 204)

    async def test_import_holds_slot_until_broadcast_finishes(self) -> None:
        app = app_module.create_app()
        socket_server = app.state.socket_server
        broadcast_started = asyncio.Event()
        release_broadcast = asyncio.Event()
        original_broadcast = socket_server.broadcast_project_state

        async def blocked_broadcast() -> None:
            broadcast_started.set()
            await asyncio.wait_for(release_broadcast.wait(), timeout=5.0)
            await original_broadcast()

        with patch.object(
            socket_server, "broadcast_project_state", side_effect=blocked_broadcast
        ):
            first = asyncio.create_task(
                _asgi_request(
                    app,
                    "POST",
                    "/api/images",
                    body=self.png16_bytes,
                    headers={"content-type": "application/octet-stream"},
                )
            )
            try:
                await asyncio.wait_for(broadcast_started.wait(), timeout=5.0)
                first_project = socket_server.active_project
                assert first_project is not None

                # 第一次导入仍在广播期间，第二次导入必须被 409 拒绝且不切换活动项目
                second_status, _, _ = await _asgi_request(
                    app,
                    "POST",
                    "/api/images",
                    body=self.png16_bytes,
                    headers={"content-type": "application/octet-stream"},
                )
                self.assertEqual(second_status, 409)
                self.assertIs(socket_server.active_project, first_project)
            finally:
                release_broadcast.set()
            first_status, _, _ = await asyncio.wait_for(first, timeout=5.0)
            self.assertEqual(first_status, 204)

        # 广播完成后名额释放，后续导入正常返回 204
        third_status, _, _ = await _asgi_request(
            app,
            "POST",
            "/api/images",
            body=self.png16_bytes,
            headers={"content-type": "application/octet-stream"},
        )
        self.assertEqual(third_status, 204)


if __name__ == "__main__":
    unittest.main()
