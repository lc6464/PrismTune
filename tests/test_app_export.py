"""原始分辨率导出 HTTP 接口、并发互斥、取消恢复与异常映射测试"""

import asyncio
import json
import threading
import unittest
from collections.abc import Awaitable, Callable
from unittest.mock import patch
from uuid import uuid4

import imagecodecs
import numpy as np
from PIL import Image

from prismtune import app as app_module
from prismtune import project as project_module
from prismtune.image import io as image_io
from prismtune.models.requests import ParameterUpdate


async def _asgi_request(
    asgi_app,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    client: tuple[str, int] = ("127.0.0.1", 50000),
    on_body: Callable[[], Awaitable[None]] | None = None,
    disconnect: asyncio.Event | None = None,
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
            "spec_version": "2.3" if disconnect is not None else "2.4",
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
        if disconnect is not None:
            await disconnect.wait()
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
        project = app.state.socket_server.active_project
        assert project is not None
        return app, project

    async def test_capabilities_and_png16_export_headers_and_pixels(self) -> None:
        app, project = await self._create_app_with_project()

        status, _, body = await _asgi_request(app, "GET", "/api/export/capabilities")
        self.assertEqual(status, 200)
        caps = json.loads(body)
        formats = caps["formats"]
        self.assertEqual(set(formats), image_io.OUTPUT_FORMATS)
        for name, options in formats.items():
            info = image_io.IMAGE_FORMATS[name]
            self.assertEqual(
                options,
                {
                    "display_name": info.display_name,
                    "media_type": info.media_type,
                    "extension": info.extension,
                    "bit_depths": list(info.bit_depths),
                    "default_quality": info.default_quality,
                    "accepts_lossless_option": info.accepts_lossless_option,
                },
            )

        project_id = project.project_id
        payload = json.dumps({"revision": 0, "format": "PNG", "bit_depth": 16}).encode()
        status, headers, content = await _asgi_request(
            app,
            "POST",
            f"/api/projects/{project_id}/export",
            body=payload,
            headers={"content-type": "application/json"},
        )

        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "image/png")
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertIn("attachment;", headers["content-disposition"])
        self.assertIn(
            f"prismtune-{project_id.hex[:8]}-r0.png", headers["content-disposition"]
        )
        self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(content[24], 16)
        self.assertEqual(content[25], 2)
        np.testing.assert_array_equal(
            imagecodecs.png_decode(content), self.png16_pixels
        )

    async def test_jpeg_default_and_explicit_bit_depth(self) -> None:
        app, project = await self._create_app_with_project()
        for options in ({}, {"bit_depth": None, "lossless": None}, {"bit_depth": 8}):
            with self.subTest(options=options):
                status, headers, _ = await _asgi_request(
                    app,
                    "POST",
                    f"/api/projects/{project.project_id}/export",
                    body=json.dumps(
                        {"revision": 0, "format": "JPEG", **options}
                    ).encode(),
                    headers={"content-type": "application/json"},
                )
                self.assertEqual(status, 200)
                self.assertEqual(headers["content-type"], "image/jpeg")

    async def test_permission_project_revision_validation_and_error_mapping(
        self,
    ) -> None:
        app, project = await self._create_app_with_project()
        project_id = project.project_id
        json_headers = {"content-type": "application/json"}

        # 远程客户端返回 403
        status, _, _ = await _asgi_request(
            app,
            "POST",
            f"/api/projects/{project_id}/export",
            body=json.dumps({"revision": 0, "format": "PNG"}).encode(),
            headers=json_headers,
            client=("192.168.1.20", 50000),
        )
        self.assertEqual(status, 403)

        # 不存在的项目返回 404
        status, _, _ = await _asgi_request(
            app,
            "POST",
            f"/api/projects/{uuid4()}/export",
            body=json.dumps({"revision": 0, "format": "PNG"}).encode(),
            headers=json_headers,
        )
        self.assertEqual(status, 404)

        # 额外字段或字段类型错误由 FastAPI/Pydantic 返回 422，业务选项冲突返回中文 detail 的 422
        for bad_payload, expected_chinese in (
            ({"revision": 0, "format": "PNG", "output_path": "/tmp/evil.png"}, None),
            ({"revision": True, "format": "PNG"}, None),
            ({"revision": 0, "format": "PNG", "png_bit_depth": 8}, None),
            ({"revision": 0, "format": "JPEG", "bit_depth": 16}, "JPEG 仅支持 8 位"),
            ({"revision": 0, "format": "PNG", "quality": 90}, "PNG 不接受 quality"),
            ({"revision": 0, "format": "PNG", "bit_depth": 12}, "仅支持 8 或 16"),
            ({"revision": 0, "format": "GIF"}, "不支持的输出格式"),
        ):
            with self.subTest(payload=bad_payload):
                status, _, body = await _asgi_request(
                    app,
                    "POST",
                    f"/api/projects/{project_id}/export",
                    body=json.dumps(bad_payload).encode(),
                    headers=json_headers,
                )
                self.assertEqual(status, 422)
                parsed = json.loads(body)
                self.assertIn("detail", parsed)
                if expected_chinese is not None:
                    self.assertIsInstance(parsed["detail"], str)
                    self.assertIn(expected_chinese, parsed["detail"])
                else:
                    self.assertIsInstance(parsed["detail"], list)
                    self.assertGreater(len(parsed["detail"]), 0)

        # 版本过期返回 409
        project.editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"exposure": 0.5})
        )
        status, _, body = await _asgi_request(
            app,
            "POST",
            f"/api/projects/{project_id}/export",
            body=json.dumps({"revision": 0, "format": "PNG"}).encode(),
            headers=json_headers,
        )
        self.assertEqual(status, 409)
        self.assertIn("版本", json.loads(body)["detail"])

        # HEVC 不可用时返回 503
        with patch.object(
            image_io, "OUTPUT_FORMATS", image_io.OUTPUT_FORMATS - {"HEIF"}
        ):
            status, _, body = await _asgi_request(
                app,
                "POST",
                f"/api/projects/{project_id}/export",
                body=json.dumps({"revision": 1, "format": "HEIC"}).encode(),
                headers=json_headers,
            )
            self.assertEqual(status, 503)
            self.assertIn("HEVC", json.loads(body)["detail"])

        # 内部编码失败返回 500 且不泄露内部路径或堆栈
        with patch.object(
            project_module.ImageEncoder,
            "encode",
            side_effect=RuntimeError("/secret/internal/path crash"),
        ):
            status, _, body = await _asgi_request(
                app,
                "POST",
                f"/api/projects/{project_id}/export",
                body=json.dumps({"revision": 1, "format": "PNG"}).encode(),
                headers=json_headers,
            )
            self.assertEqual(status, 500)
            detail = json.loads(body)["detail"]
            self.assertNotIn("/secret", detail)
            self.assertNotIn("Traceback", detail)

        # 编码器可用时，整帧和分块初始化均失败才返回 422
        with (
            patch.object(
                image_io, "OUTPUT_FORMATS", image_io.OUTPUT_FORMATS | {"HEIF"}
            ),
            patch.object(
                Image.Image,
                "save",
                side_effect=RuntimeError("x265 encoder could not be opened"),
            ),
        ):
            status, _, body = await _asgi_request(
                app,
                "POST",
                f"/api/projects/{project_id}/export",
                body=b'{"revision":1,"format":"HEIC"}',
                headers=json_headers,
            )
            self.assertEqual(status, 422)
            height, width = self.png16_pixels.shape[:2]
            detail = json.loads(body)["detail"]
            self.assertIn("初始化失败", detail)
            self.assertIn(f"{width}x{height}", detail)

        # 异常后名额正确释放，后续重试可成功导出
        status, _, _ = await _asgi_request(
            app,
            "POST",
            f"/api/projects/{project_id}/export",
            body=json.dumps({"revision": 1, "format": "JPEG", "quality": 90}).encode(),
            headers=json_headers,
        )
        self.assertEqual(status, 200)

    async def test_overflowing_json_numbers_return_serializable_field_errors(
        self,
    ) -> None:
        app, project = await self._create_app_with_project()
        path = f"/api/projects/{project.project_id}/export"
        headers = {"content-type": "application/json"}
        # 保留 JSON 数字原文，避免在构造请求时先将它转换为 Infinity。
        for field, value in (
            ("quality", "1e400"),
            ("bit_depth", "-1e400"),
            ("revision", "1e400"),
            ("extra", "[1e400]"),
        ):
            with self.subTest(field=field):
                payload = {"revision": 0, "format": "JPEG", field: "number"}
                body = json.dumps(payload).replace('"number"', value).encode()
                status, _, data = await _asgi_request(
                    app, "POST", path, body=body, headers=headers
                )
                self.assertEqual(status, 422)
                error = json.loads(data)["detail"][0]
                self.assertEqual(error["loc"], ["body", field])
                self.assertNotIn("input", error)

        status, _, data = await _asgi_request(
            app, "POST", path, body=b'{"revision":true,"format":"PNG"}', headers=headers
        )
        self.assertEqual(status, 422)
        self.assertIs(json.loads(data)["detail"][0]["input"], True)

    async def test_invalid_format_strings_return_safe_errors_and_allow_retry(
        self,
    ) -> None:
        app, project = await self._create_app_with_project()
        path = f"/api/projects/{project.project_id}/export"
        snapshot = project.snapshot
        for value in ("\ud800", "\udfff", "BMP", "", "未知格式"):
            with self.subTest(format=ascii(value)):
                try:
                    status, _, data = await _asgi_request(
                        app,
                        "POST",
                        path,
                        body=json.dumps({"revision": 0, "format": value}).encode(),
                        headers={"content-type": "application/json"},
                    )
                except UnicodeEncodeError:
                    self.fail("错误响应无法编码为 UTF-8")
                self.assertEqual(status, 422)
                detail = json.loads(data.decode("utf-8"))["detail"]
                self.assertIsInstance(detail, str)
                self.assertIn("不支持的输出格式", detail)
                self.assertEqual(project.snapshot, snapshot)
                status, _, _ = await _asgi_request(
                    app,
                    "POST",
                    path,
                    body=b'{"revision":0,"format":"PNG"}',
                    headers={"content-type": "application/json"},
                )
                self.assertEqual(status, 200)

    async def test_abnormal_error_inputs_and_field_names_are_serializable(self) -> None:
        app, project = await self._create_app_with_project()
        for extra in (
            {"extra": {"bad": [float("inf")]}},
            {"\ud800": 1},
            {"extra": "\udfff"},
            {"quality": "\ud800"},
        ):
            with self.subTest(extra=ascii(extra)):
                status, _, data = await _asgi_request(
                    app,
                    "POST",
                    f"/api/projects/{project.project_id}/export",
                    body=json.dumps({"revision": 0, "format": "PNG", **extra}).encode(),
                    headers={"content-type": "application/json"},
                )
                self.assertEqual(status, 422)
                self.assertIsInstance(json.loads(data.decode("utf-8"))["detail"], list)

    async def test_streamed_png_preserves_bytes_and_holds_slot(self) -> None:
        app, project = await self._create_app_with_project()
        path = f"/api/projects/{project.project_id}/export"
        sent = 0

        async def count_messages() -> None:
            nonlocal sent
            sent += 1
            if sent == 2:
                status, _, _ = await _asgi_request(
                    app,
                    "POST",
                    path,
                    body=b'{"revision":0,"format":"JPEG"}',
                    headers={"content-type": "application/json"},
                )
                self.assertEqual(status, 409)

        # 缩小分块尺寸，用现有样本覆盖多个数据块和最后一个不足整块的尾部。
        with patch.object(app_module, "_EXPORT_CHUNK_BYTES", 1024):
            status, headers, data = await _asgi_request(
                app,
                "POST",
                path,
                body=b'{"revision":0,"format":"PNG","bit_depth":16}',
                headers={"content-type": "application/json"},
                on_body=count_messages,
            )

        self.assertEqual(status, 200)
        self.assertEqual(int(headers["content-length"]), len(data))
        self.assertGreater(sent, 2)
        np.testing.assert_array_equal(imagecodecs.png_decode(data), self.png16_pixels)

    async def test_asgi_23_disconnect_during_stream_releases_slot(self) -> None:
        app, project = await self._create_app_with_project()
        path = f"/api/projects/{project.project_id}/export"
        options = {
            "body": b'{"revision":0,"format":"PNG","bit_depth":16}',
            "headers": {"content-type": "application/json"},
        }
        disconnect = asyncio.Event()
        cancelled = asyncio.Event()
        sent = 0

        async def block_second_chunk() -> None:
            nonlocal sent
            sent += 1
            if sent == 2:
                status, _, _ = await _asgi_request(app, "POST", path, **options)
                self.assertEqual(status, 409)
                # 模拟慢客户端在收到第一块后断开，发送协程应被断线监听协程取消。
                disconnect.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

        with patch.object(app_module, "_EXPORT_CHUNK_BYTES", 1024):
            status, headers, data = await asyncio.wait_for(
                _asgi_request(
                    app,
                    "POST",
                    path,
                    **options,
                    on_body=block_second_chunk,
                    disconnect=disconnect,
                ),
                timeout=5.0,
            )

        self.assertEqual(status, 200)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(len(data), 1024)
        self.assertGreater(int(headers["content-length"]), len(data))
        status, _, data = await _asgi_request(app, "POST", path, **options)
        self.assertEqual(status, 200)
        np.testing.assert_array_equal(imagecodecs.png_decode(data), self.png16_pixels)

    async def test_slot_is_held_until_response_send_exits(self) -> None:
        app, project = await self._create_app_with_project()
        path = f"/api/projects/{project.project_id}/export"
        options = {
            "body": b'{"revision":0,"format":"PNG"}',
            "headers": {"content-type": "application/json"},
        }

        # 在 ASGI 实际发送响应体时发起下一次请求，避免用休眠猜测发送时机。
        async def check_busy() -> None:
            status, _, _ = await _asgi_request(app, "POST", path, **options)
            self.assertEqual(status, 409)
            status, _, _ = await _asgi_request(
                app,
                "POST",
                "/api/images",
                body=self.png16_bytes,
                headers={"content-type": "application/octet-stream"},
            )
            self.assertEqual(status, 409)

        async def fail_send() -> None:
            await check_busy()
            raise OSError("模拟发送失败")

        async def cancel_send() -> None:
            await check_busy()
            raise asyncio.CancelledError

        with self.assertRaisesRegex(OSError, "模拟发送失败"):
            await _asgi_request(app, "POST", path, on_body=fail_send, **options)
        with self.assertRaises(asyncio.CancelledError):
            await _asgi_request(app, "POST", path, on_body=cancel_send, **options)
        status, _, _ = await _asgi_request(
            app, "POST", path, on_body=check_busy, **options
        )
        self.assertEqual(status, 200)
        status, _, _ = await _asgi_request(app, "POST", path, **options)
        self.assertEqual(status, 200)
        self.assertIs(app.state.socket_server.active_project, project)

    async def test_cancelled_export_consumes_late_worker_error(self) -> None:
        app, project = await self._create_app_with_project()
        path = f"/api/projects/{project.project_id}/export"
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        logged = asyncio.Event()
        release = threading.Event()

        def fail_render(*args, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            self.assertTrue(release.wait(timeout=5.0))
            raise RuntimeError("模拟后台异常 /private/example.png")

        async def export():
            return await _asgi_request(
                app,
                "POST",
                path,
                body=b'{"revision":0,"format":"PNG"}',
                headers={"content-type": "application/json"},
            )

        with (
            patch.object(project_module, "_render_export_bytes", new=fail_render),
            patch.object(
                app_module._logger, "warning", side_effect=lambda *_: logged.set()
            ) as warning,
        ):
            first = asyncio.create_task(export())
            try:
                await asyncio.wait_for(entered.wait(), timeout=5.0)
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                self.assertEqual((await export())[0], 409)
            finally:
                release.set()
            await asyncio.wait_for(logged.wait(), timeout=5.0)
            warning.assert_called_once()
            self.assertIn("RuntimeError", str(warning.call_args))
            self.assertNotIn("/private", str(warning.call_args))

        self.assertEqual((await export())[0], 200)

    async def test_concurrency_guard_event_loop_responsiveness_and_cancel_recovery(
        self,
    ) -> None:
        app, project = await self._create_app_with_project()
        project_id = project.project_id
        json_headers = {"content-type": "application/json"}

        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        original_render = project_module._render_export_bytes
        original_create_task = app_module.asyncio.create_task
        worker_tasks: list[asyncio.Task[object]] = []

        def capture_task(coro):
            task = original_create_task(coro)
            worker_tasks.append(task)
            return task

        def blocked_render(*args, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            self.assertTrue(release.wait(timeout=5.0))
            return original_render(*args, **kwargs)

        with (
            patch.object(
                project_module, "_render_export_bytes", side_effect=blocked_render
            ),
            patch.object(app_module.asyncio, "create_task", side_effect=capture_task),
        ):
            first = original_create_task(
                _asgi_request(
                    app,
                    "POST",
                    f"/api/projects/{project_id}/export",
                    body=json.dumps({"revision": 0, "format": "PNG"}).encode(),
                    headers=json_headers,
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=5.0)

            # 工作线程阻塞期间，事件循环仍可正常响应健康检查
            hello_status, _, hello_body = await _asgi_request(app, "GET", "/api/hello")
            self.assertEqual(hello_status, 200)
            self.assertEqual(json.loads(hello_body), {"success": True})

            # 并发导出与并发导入均被 409 快速拒绝
            busy_export, _, _ = await _asgi_request(
                app,
                "POST",
                f"/api/projects/{project_id}/export",
                body=json.dumps({"revision": 0, "format": "JPEG"}).encode(),
                headers=json_headers,
            )
            self.assertEqual(busy_export, 409)

            busy_import, _, _ = await _asgi_request(
                app,
                "POST",
                "/api/images",
                body=self.png16_bytes,
                headers={"content-type": "application/octet-stream"},
            )
            self.assertEqual(busy_import, 409)

            # 取消第一个外部请求，但工作线程尚未退出前名额不得提前释放
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first

            still_busy, _, _ = await _asgi_request(
                app,
                "POST",
                f"/api/projects/{project_id}/export",
                body=json.dumps({"revision": 0, "format": "PNG"}).encode(),
                headers=json_headers,
            )
            self.assertEqual(still_busy, 409)

            # 放行工作线程并等待实际后台任务与释放回调完成，随后重试恢复正常
            release.set()
            await asyncio.wait_for(worker_tasks[-1], timeout=5.0)
            await asyncio.sleep(0)

        retry_status, _, _ = await _asgi_request(
            app,
            "POST",
            f"/api/projects/{project_id}/export",
            body=json.dumps({"revision": 0, "format": "PNG"}).encode(),
            headers=json_headers,
        )
        self.assertEqual(retry_status, 200)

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
