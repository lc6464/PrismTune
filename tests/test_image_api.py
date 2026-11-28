"""HTTP 图片上传、项目状态与预览获取的集成测试。

使用 httpx.AsyncClient + ASGITransport 在同一事件循环中调用应用，并显式进入
lifespan。并发时序用 threading.Event 控制假加载/渲染函数，不依赖 sleep。
"""

import asyncio
import hashlib
import json
import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
from PIL import Image, ImageCms
from pydantic import BaseModel, Field

from prismtune.app import create_app
from prismtune.image.io import decode_image
from prismtune.image_api import (
    IMAGE_TOO_LARGE_MESSAGE,
    UNDECODABLE_IMAGE_MESSAGE,
    _invalid_image_message,
)
from prismtune.models.requests import ParameterUpdate
from prismtune.project_runtime import PREVIEW_FAILURE_MESSAGE
from prismtune.render_service import InvalidImageError, RenderService, load_source
from tests.image.test_io import _png_header_only
from tests.test_render_service import TIMEOUT, ControlledRender, _wait_thread_event


def _encoded(format: str, width: int = 24, height: int = 16, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format=format)
        return buffer.getvalue()


PNG = _encoded("PNG")
CONTENT_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


class GatedLoad:
    """真实的 load_source，但按数据内容逐个放行，用于构造上传乱序"""

    def __init__(self) -> None:
        self.gates: dict[bytes, threading.Event] = {}
        self.started: dict[bytes, threading.Event] = {}

    def gate(self, data: bytes) -> threading.Event:
        self.started[data] = threading.Event()
        self.gates[data] = threading.Event()
        return self.gates[data]

    def __call__(self, data: bytes, *, max_width: int, max_height: int):
        if data in self.gates:
            self.started[data].set()
            if not self.gates[data].wait(TIMEOUT):
                raise TimeoutError("测试未放行加载")
        return load_source(data, max_width=max_width, max_height=max_height)


class ApiTestCase(unittest.IsolatedAsyncioTestCase):
    def make_render_service(self) -> RenderService:
        return RenderService(max_width=32, max_height=32)

    async def asyncSetUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._temp.name)
        self.render_service = self.make_render_service()
        self.app = create_app(
            data_dir=self.data_dir, render_service=self.render_service
        )
        self.runtime = self.app.state.runtime
        self._lifespan = self.app.router.lifespan_context(self.app)
        await self._lifespan.__aenter__()
        self._lifespan_open = True
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        await self.close_app()
        self._temp.cleanup()

    async def close_app(self) -> None:
        if self._lifespan_open:
            self._lifespan_open = False
            await asyncio.wait_for(self._lifespan.__aexit__(None, None, None), TIMEOUT)

    async def upload(self, data: bytes, content_type: str = "image/png"):
        return await asyncio.wait_for(
            self.client.post(
                "/api/images", content=data, headers={"Content-Type": content_type}
            ),
            TIMEOUT,
        )

    async def current(self) -> dict:
        response = await self.client.get("/api/projects/current")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return response.json()["project"]

    def project_dirs(self) -> list[str]:
        root = self.data_dir / "projects"
        return sorted(path.name for path in root.iterdir()) if root.exists() else []

    async def wait_until(self, condition) -> None:
        """让出事件循环直到条件成立；条件是确定的状态，不是时间猜测"""

        async def poll() -> None:
            while not condition():
                await asyncio.sleep(0)

        await asyncio.wait_for(poll(), TIMEOUT)


class UploadTests(ApiTestCase):
    async def test_each_supported_format_is_accepted_and_stored(self) -> None:
        revision = self.runtime.session.snapshot.revision
        for format in ("PNG", "JPEG", "WEBP"):
            with self.subTest(format=format):
                data = _encoded(format, 30, 20, seed=len(format))
                response = await self.upload(data, CONTENT_TYPES[format])

                self.assertEqual(response.status_code, 201)
                project = response.json()["project"]
                self.assertEqual(
                    project["image"], {"width": 30, "height": 20, "format": format}
                )
                self.assertEqual(project["revision"], revision + 1)
                revision = project["revision"]
                self.assertEqual(project["preview"]["status"], "ready")
                extension = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[format]
                stored = (
                    self.data_dir
                    / "projects"
                    / project["project_id"]
                    / "source"
                    / f"original.{extension}"
                )
                self.assertEqual(stored.read_bytes(), data)
                self.assertNotIn(str(self.data_dir), json.dumps(project))
                self.assertEqual(
                    self.runtime.session.source_path,
                    f"projects/{project['project_id']}/source/original.{extension}",
                )

    async def test_accepting_image_resets_parameters_and_history(self) -> None:
        await self.upload(PNG)
        session = self.runtime.session
        session.commit(
            ParameterUpdate(
                expected_revision=session.snapshot.revision,
                parameters={"exposure": 1.0},
            )
        )

        await self.upload(_encoded("PNG", seed=9))

        snapshot = session.snapshot
        self.assertEqual(snapshot.current_parameters.exposure, 0.0)
        self.assertEqual(snapshot.history.entries, ())

    async def test_actual_format_wins_over_declared_content_type(self) -> None:
        response = await self.upload(PNG, "image/jpeg")

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["project"]["image"]["format"], "PNG")
        self.assertTrue(self.runtime.session.source_path.endswith("original.png"))

    async def test_octet_stream_is_accepted_and_non_image_type_rejected(self) -> None:
        self.assertEqual(
            (await self.upload(PNG, "application/octet-stream")).status_code, 201
        )

        response = await self.upload(PNG, "text/plain")
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.json()["code"], "UNSUPPORTED_MEDIA_TYPE")

    async def test_invalid_uploads_are_rejected_and_keep_previous_project(self) -> None:
        await self.upload(PNG)
        before = await self.current()
        dirs = self.project_dirs()
        bmp = BytesIO()
        Image.new("RGB", (4, 4)).save(bmp, format="BMP")
        cases = {
            "empty": (b"", "EMPTY_UPLOAD"),
            "corrupt": (b"not an image at all", "INVALID_IMAGE"),
            "truncated": (PNG[:40], "INVALID_IMAGE"),
            "bmp": (bmp.getvalue(), "INVALID_IMAGE"),
        }
        for name, (data, code) in cases.items():
            with self.subTest(name=name):
                response = await self.upload(data)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["code"], code)
                self.assertEqual(response.headers["cache-control"], "no-store")

        self.assertEqual(await self.current(), before)
        self.assertEqual(self.project_dirs(), dirs)

    async def test_oversized_dimensions_are_rejected(self) -> None:
        with patch("prismtune.image.io.MAX_DECODE_PIXELS", 100):
            response = await self.upload(PNG)

        self.assertEqual(response.status_code, 400)
        self.assertIn("像素数", response.json()["message"])
        self.assertIsNone(await self.current())

    async def test_declared_oversize_body_is_rejected(self) -> None:
        with patch("prismtune.image.io.MAX_INPUT_BYTES", 16):
            response = await self.upload(PNG)

        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["code"], "UPLOAD_TOO_LARGE")

    async def test_streamed_oversize_body_stops_reading_early(self) -> None:
        produced = 0

        async def body():
            nonlocal produced
            for _ in range(50):
                produced += 1
                yield b"x" * 8

        with patch("prismtune.image.io.MAX_INPUT_BYTES", 20):
            response = await self.client.post(
                "/api/images", content=body(), headers={"Content-Type": "image/png"}
            )

        self.assertEqual(response.status_code, 413)
        self.assertLess(produced, 50)

    async def test_storage_failure_keeps_state_and_removes_candidate(self) -> None:
        await self.upload(PNG)
        before = await self.current()
        dirs = self.project_dirs()

        with (
            patch("prismtune.project_runtime.os.replace", side_effect=OSError("disk")),
            self.assertLogs("prismtune.image_api", "ERROR") as logs,
        ):
            response = await self.upload(_encoded("PNG", seed=4))

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["code"], "STORAGE_FAILED")
        self.assertNotIn("disk", response.text)
        # 服务端日志保留完整异常链：UploadStorageError <- OSError("disk")
        logged = logs.records[0].exc_info[1]
        self.assertIsInstance(logged.__cause__, OSError)
        self.assertEqual(str(logged.__cause__), "disk")
        self.assertEqual(await self.current(), before)
        self.assertEqual(self.project_dirs(), dirs)

    async def test_upload_after_shutdown_is_rejected(self) -> None:
        await self.close_app()

        response = await self.upload(PNG)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "SHUTTING_DOWN")

    async def test_unexpected_errors_are_not_mapped_to_client_errors(self) -> None:
        # 非解码阶段的程序错误应作为 500 暴露，而不是伪装成图片无效或服务关闭
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, raise_app_exceptions=False),
            base_url="http://test",
        )
        self.addAsyncCleanup(client.aclose)
        for error in (RuntimeError("bug"), ValueError("bug"), TypeError("bug")):
            with (
                self.subTest(error=type(error).__name__),
                patch.object(self.runtime.session, "accept_source", side_effect=error),
            ):
                response = await client.post(
                    "/api/images", content=PNG, headers={"Content-Type": "image/png"}
                )
                self.assertEqual(response.status_code, 500)
                self.assertNotIn("bug", response.text)
        self.assertIsNone(await self.current())


def _with_icc(profile: bytes, mode: str = "RGB") -> bytes:
    with BytesIO() as buffer:
        Image.new(mode, (2, 2)).save(buffer, format="PNG", icc_profile=profile)
        return buffer.getvalue()


def _image_bytes(image: Image.Image, format: str, **options) -> bytes:
    with BytesIO() as buffer:
        image.save(buffer, format=format, **options)
        return buffer.getvalue()


class InvalidImageMessageTests(ApiTestCase):
    """库异常只返回固定提示；项目自身的校验保留具体中文说明"""

    async def assert_invalid(self, data: bytes) -> str:
        response = await self.upload(data)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_IMAGE")
        return response.json()["message"]

    async def test_library_decode_failures_use_fixed_message(self) -> None:
        jpeg = _image_bytes(Image.new("RGB", (16, 16)), "JPEG")
        cases = {
            "garbage": b"garbage bytes",
            "truncated png": PNG[:40],
            "truncated jpeg": jpeg[:200],
            "invalid icc": _with_icc(b"not-an-icc-profile"),
        }
        for name, data in cases.items():
            with self.subTest(name=name):
                message = await self.assert_invalid(data)
                self.assertEqual(message, UNDECODABLE_IMAGE_MESSAGE)
                self.assertNotIn("BytesIO", message)
                self.assertNotIn("0x", message)

    async def test_pillow_decompression_bomb_uses_fixed_size_message(self) -> None:
        data = _png_header_only(16_384, 16_384)

        message = await self.assert_invalid(data)

        self.assertEqual(message, IMAGE_TOO_LARGE_MESSAGE)
        self.assertNotIn("Pillow", message)

    async def test_project_validation_messages_are_preserved(self) -> None:
        lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        frame = Image.new("RGB", (2, 2))
        cases = {
            "bmp": _image_bytes(Image.new("RGB", (4, 4)), "BMP"),
            "multiframe gif": _image_bytes(
                frame,
                "GIF",
                save_all=True,
                append_images=[Image.new("RGB", (2, 2), "red")],
            ),
            "cmyk jpeg": _image_bytes(Image.new("CMYK", (4, 4)), "JPEG"),
            "16-bit png": _image_bytes(
                Image.fromarray(np.zeros((2, 2), dtype=np.uint16)), "PNG"
            ),
            "axis limit": _png_header_only(16_385, 1),
            "pixel limit": _png_header_only(16_000, 3_001),
            "lab icc": _with_icc(lab),
            "icc mode mismatch": _with_icc(srgb, mode="L"),
        }
        for name, data in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as expected:
                    decode_image(data)
                self.assertIsNone(expected.exception.__cause__)

                message = await self.assert_invalid(data)

                self.assertEqual(message, str(expected.exception))
                self.assertNotEqual(message, UNDECODABLE_IMAGE_MESSAGE)

    def test_message_mapping_rules(self) -> None:
        plain = ValueError("图像像素数 1 超过限制 0")
        self.assertEqual(_invalid_image_message(plain), str(plain))

        for cause, expected in (
            (OSError("<_io.BytesIO object at 0x1>"), UNDECODABLE_IMAGE_MESSAGE),
            (Image.DecompressionBombError("too big"), IMAGE_TOO_LARGE_MESSAGE),
            (Image.DecompressionBombWarning("too big"), IMAGE_TOO_LARGE_MESSAGE),
        ):
            with self.subTest(cause=type(cause).__name__):
                try:
                    raise ValueError(f"wrapped: {cause}") from cause
                except ValueError as error:
                    self.assertEqual(_invalid_image_message(error), expected)



class ClientDisconnectTests(ApiTestCase):
    async def test_disconnect_while_reading_body_is_not_an_app_error(self) -> None:
        messages = [
            {"type": "http.request", "body": PNG[:32], "more_body": True},
            {"type": "http.disconnect"},
        ]
        sent: list[dict] = []

        async def receive() -> dict:
            return messages.pop(0) if messages else {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            sent.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/images",
            "raw_path": b"/api/images",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"image/png")],
            "client": ("127.0.0.1", 1),
            "server": ("test", 80),
        }

        await asyncio.wait_for(self.app(scope, receive, send), TIMEOUT)

        start = next(m for m in sent if m["type"] == "http.response.start")
        self.assertEqual(start["status"], 400)
        self.assertIsNone(await self.current())
        self.assertEqual(self.project_dirs(), [])
        self.assertEqual(self.runtime.session.snapshot.revision, 0)



class _BoundedMetric(BaseModel):
    value: float = Field(le=1.0)


def _validation_error() -> Exception:
    try:
        _BoundedMetric(value=2.0)
    except ValueError as error:
        return error
    raise AssertionError("预期抛出 ValidationError")


class LoadBoundaryTests(ApiTestCase):
    """只有解码阶段的失败才是 400；预览缩放与指标计算的异常属于服务端错误"""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.raw_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, raise_app_exceptions=False),
            base_url="http://test",
        )
        self.addAsyncCleanup(self.raw_client.aclose)

    async def test_preview_and_metrics_failures_are_server_errors(self) -> None:
        await self.upload(PNG)
        before = await self.current()
        dirs = self.project_dirs()
        cases = (
            ("prepare_preview_source", ValueError("internal preview detail")),
            ("compute_image_metrics", ValueError("internal metrics detail")),
            ("compute_image_metrics", _validation_error()),
        )
        for target, error in cases:
            with (
                self.subTest(target=target, error=type(error).__name__),
                patch(f"prismtune.render_service.{target}", side_effect=error),
            ):
                response = await self.raw_client.post(
                    "/api/images",
                    content=_encoded("PNG", seed=31),
                    headers={"Content-Type": "image/png"},
                )
                self.assertEqual(response.status_code, 500)
                self.assertNotIn("INVALID_IMAGE", response.text)
                self.assertNotIn("internal", response.text)
                self.assertNotIn("validation error", response.text)

        self.assertEqual(await self.current(), before)
        self.assertEqual(self.project_dirs(), dirs)

    async def test_decode_validation_still_returns_400_with_message(self) -> None:
        bmp = BytesIO()
        Image.new("RGB", (4, 4)).save(bmp, format="BMP")

        response = await self.upload(bmp.getvalue())

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_IMAGE")
        self.assertEqual(response.json()["message"], "不支持的图像格式: BMP")

    async def test_invalid_image_without_cause_uses_fixed_message(self) -> None:
        with patch.object(
            self.runtime, "upload", side_effect=InvalidImageError("无异常链")
        ):
            response = await self.upload(PNG)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["message"], UNDECODABLE_IMAGE_MESSAGE)


class UploadOrderingTests(ApiTestCase):
    def make_render_service(self) -> RenderService:
        self.loader = GatedLoad()
        return RenderService(load=self.loader, max_width=32, max_height=32)

    async def test_stale_upload_is_rejected_and_cleaned_even_if_it_finishes_first(
        self,
    ) -> None:
        first, second = _encoded("PNG", seed=1), _encoded("PNG", seed=2)
        release_first = self.loader.gate(first)
        first_request = asyncio.ensure_future(self.upload(first))
        await _wait_thread_event(self.loader.started[first])
        second_request = asyncio.ensure_future(self.upload(second))
        # 第二次上传领到凭证后，第一次上传的凭证才算过期
        await self.wait_until(lambda: self.runtime.session._latest_upload == 2)
        release_first.set()

        first_response, second_response = await asyncio.wait_for(
            asyncio.gather(first_request, second_request), TIMEOUT
        )

        self.assertEqual(first_response.status_code, 409)
        self.assertEqual(first_response.json()["code"], "UPLOAD_SUPERSEDED")
        self.assertEqual(second_response.status_code, 201)
        project = second_response.json()["project"]
        self.assertEqual(
            self.runtime.session.source_images.source_hash,
            hashlib.sha256(second).hexdigest(),
        )
        self.assertEqual(self.project_dirs(), [project["project_id"]])


class PreviewTests(ApiTestCase):
    async def test_ready_preview_returns_cacheable_webp(self) -> None:
        project = (await self.upload(_encoded("PNG", 48, 32))).json()["project"]
        url = project["preview"]["url"]

        response = await self.client.get("/" + url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/webp")
        self.assertEqual(
            response.headers["cache-control"], "private, max-age=31536000, immutable"
        )
        self.assertEqual(
            response.content, self.runtime.session.preview_state.result.webp
        )
        with Image.open(BytesIO(response.content)) as image:
            self.assertEqual((image.format, image.size), ("WEBP", (32, 21)))

    async def test_no_image_has_null_project_and_no_preview(self) -> None:
        self.assertIsNone(await self.current())
        for query in ("", "?v=anything"):
            with self.subTest(query=query):
                response = await self.client.get(
                    "/api/projects/current/preview" + query
                )
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.headers["cache-control"], "no-store")

    async def test_missing_or_wrong_token_never_returns_current_image(self) -> None:
        project = (await self.upload(PNG)).json()["project"]
        token = project["preview"]["token"]
        for query in ("", f"?v={token}x", "?v=0.1", f"?v={token.split('.')[1]}"):
            with self.subTest(query=query):
                response = await self.client.get(
                    "/api/projects/current/preview" + query
                )
                self.assertEqual(response.status_code, 404)
                self.assertEqual(response.headers["cache-control"], "no-store")

    async def test_image_switch_keeps_version_monotonic_and_retires_old_url(
        self,
    ) -> None:
        first = (await self.upload(PNG)).json()["project"]["preview"]
        second = (await self.upload(_encoded("PNG", seed=7))).json()["project"][
            "preview"
        ]

        instance, first_version = first["token"].split(".")
        self.assertEqual(second["token"], f"{instance}.{int(first_version) + 1}")
        self.assertEqual((await self.client.get("/" + first["url"])).status_code, 404)
        self.assertEqual((await self.client.get("/" + second["url"])).status_code, 200)

    async def test_tokens_differ_between_app_instances(self) -> None:
        other = create_app(data_dir=self.data_dir / "other")

        self.assertNotEqual(other.state.runtime.instance_id, self.runtime.instance_id)


class ControlledRenderCase(ApiTestCase):
    def make_render_service(self) -> RenderService:
        self.render = ControlledRender(blocked=True)
        return RenderService(render=self.render, max_width=32, max_height=32)

    async def asyncTearDown(self) -> None:
        self.render.release.set()
        await super().asyncTearDown()


class PendingAndFailureTests(ControlledRenderCase):
    async def test_pending_preview_is_reported_until_render_finishes(self) -> None:
        request = asyncio.ensure_future(self.upload(PNG))
        await _wait_thread_event(self.render.started)

        project = await self.current()
        self.assertEqual(
            project["preview"],
            {"status": "pending", "token": None, "url": None, "error": None},
        )
        self.render.release.set()

        response = await asyncio.wait_for(request, TIMEOUT)
        self.assertEqual(response.json()["project"]["preview"]["status"], "ready")

    async def test_old_preview_url_stops_working_once_new_image_is_accepted(
        self,
    ) -> None:
        self.render.release.set()
        old_url = (await self.upload(PNG)).json()["project"]["preview"]["url"]
        self.render.release.clear()
        self.render.started.clear()

        request = asyncio.ensure_future(self.upload(_encoded("PNG", seed=3)))
        await _wait_thread_event(self.render.started)

        self.assertEqual((await self.client.get("/" + old_url)).status_code, 404)
        self.render.release.set()
        await asyncio.wait_for(request, TIMEOUT)

    async def test_initial_preview_failure_is_reported_and_logged(self) -> None:
        def failing(source, params):
            raise ValueError("internal detail /secret/path")

        self.render_service._render = failing
        with self.assertLogs("prismtune.project_runtime", "ERROR"):
            response = await self.upload(PNG)

        self.assertEqual(response.status_code, 201)
        preview = response.json()["project"]["preview"]
        self.assertEqual(preview["status"], "failed")
        self.assertEqual(preview["error"], PREVIEW_FAILURE_MESSAGE)
        self.assertIsNone(preview["token"])
        self.assertNotIn("/secret/path", response.text)
        self.assertEqual((await self.current())["preview"]["status"], "failed")

    async def test_old_revision_failure_cannot_override_newer_preview(self) -> None:
        self.render.release.set()
        await self.upload(PNG)
        session = self.runtime.session
        self.render.release.clear()
        self.render.started.clear()

        old = session.commit(
            ParameterUpdate(
                expected_revision=session.snapshot.revision,
                parameters={"exposure": 0.5},
            )
        )
        old_task = self.runtime.request_preview(old)
        await _wait_thread_event(self.render.started)
        self.render.fail_keys.add(self.render.calls[-1])
        new = session.commit(
            ParameterUpdate(
                expected_revision=session.snapshot.revision,
                parameters={"exposure": 1.0},
            )
        )
        new_task = self.runtime.request_preview(new)
        self.render.release.set()

        await asyncio.wait_for(asyncio.gather(old_task, new_task), TIMEOUT)

        state = session.preview_state
        self.assertIsNone(state.failed_revision)
        self.assertEqual(state.rendered_revision, new.revision)
        self.assertEqual((await self.current())["preview"]["status"], "ready")



class SupersededAfterAcceptTests(ControlledRenderCase):
    async def test_upload_replaced_while_awaiting_preview_returns_409(self) -> None:
        first, second = _encoded("PNG", seed=11), _encoded("PNG", 30, 20, seed=12)
        session = self.runtime.session

        first_request = asyncio.ensure_future(self.upload(first))
        await _wait_thread_event(self.render.started)
        first_project = session.project_id
        self.assertIsNotNone(first_project)

        second_request = asyncio.ensure_future(self.upload(second))
        await self.wait_until(lambda: session.project_id != first_project)
        second_project = session.project_id
        self.render.release.set()

        first_response, second_response = await asyncio.wait_for(
            asyncio.gather(first_request, second_request), TIMEOUT
        )

        self.assertEqual(first_response.status_code, 409)
        self.assertEqual(first_response.json()["code"], "UPLOAD_SUPERSEDED")
        self.assertNotIn("project", first_response.json())
        self.assertNotIn(second_project, first_response.text)

        self.assertEqual(second_response.status_code, 201)
        project = second_response.json()["project"]
        self.assertEqual(project["project_id"], second_project)
        self.assertEqual(project["image"], {"width": 30, "height": 20, "format": "PNG"})
        self.assertEqual(project["preview"]["status"], "ready")
        self.assertEqual(await self.current(), project)
        self.assertEqual(
            session.source_images.source_hash, hashlib.sha256(second).hexdigest()
        )
        # 被取代的项目已被接受过，其目录按现有约定保留，留给持久化阶段清理
        expected_dirs = sorted([first_project, second_project])
        self.assertEqual(self.project_dirs(), expected_dirs)



class AcceptedUploadNotSupersededByPendingTests(ApiTestCase):
    """新上传开始不等于新项目已被接受：响应归属按 project_id 判断，不按最新凭证"""

    def make_render_service(self) -> RenderService:
        self.render = ControlledRender(blocked=True)
        self.loader = GatedLoad()
        return RenderService(
            render=self.render, load=self.loader, max_width=32, max_height=32
        )

    async def asyncTearDown(self) -> None:
        self.render.release.set()
        for gate in self.loader.gates.values():
            gate.set()
        await super().asyncTearDown()

    async def test_first_upload_succeeds_while_second_is_still_decoding(self) -> None:
        first, second = _encoded("PNG", seed=41), _encoded("PNG", 30, 20, seed=42)
        release_second = self.loader.gate(second)
        session = self.runtime.session

        first_request = asyncio.ensure_future(self.upload(first))
        await _wait_thread_event(self.render.started)
        first_project = session.project_id
        self.assertIsNotNone(first_project)

        second_request = asyncio.ensure_future(self.upload(second))
        await _wait_thread_event(self.loader.started[second])
        # B 已领取更新的凭证并在解码，但尚未被接受
        self.assertGreater(session._latest_upload, session._accepted_upload)
        self.assertEqual(session.project_id, first_project)
        self.render.release.set()

        first_response = await asyncio.wait_for(first_request, TIMEOUT)

        self.assertEqual(first_response.status_code, 201)
        self.assertEqual(first_response.json()["project"]["project_id"], first_project)
        self.assertEqual(first_response.json()["project"]["preview"]["status"], "ready")

        release_second.set()
        second_response = await asyncio.wait_for(second_request, TIMEOUT)

        self.assertEqual(second_response.status_code, 201)
        second_project = second_response.json()["project"]["project_id"]
        self.assertNotEqual(second_project, first_project)
        self.assertEqual(session.project_id, second_project)
        self.assertEqual(
            second_response.json()["project"]["image"],
            {"width": 30, "height": 20, "format": "PNG"},
        )


class LifecycleTests(ControlledRenderCase):
    async def test_http_and_websocket_share_one_runtime(self) -> None:
        socket_server = self.app.state.socket_server

        self.assertIs(socket_server.runtime, self.runtime)
        self.assertEqual(socket_server.snapshot(), {"project": None})
        self.render.release.set()
        await self.upload(PNG)
        self.assertEqual(
            socket_server.snapshot()["project"]["revision"],
            self.runtime.session.snapshot.revision,
        )

    async def test_client_cancellation_does_not_stop_installation(self) -> None:
        request = asyncio.ensure_future(self.upload(PNG))
        await _wait_thread_event(self.render.started)
        request.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await request
        self.render.release.set()

        while self.runtime._tasks:
            await asyncio.wait_for(asyncio.gather(*self.runtime._tasks), TIMEOUT)

        self.assertEqual((await self.current())["preview"]["status"], "ready")
        self.assertEqual(len(self.project_dirs()), 1)

    async def test_shutdown_waits_for_running_render_and_installs_result(self) -> None:
        request = asyncio.ensure_future(self.upload(PNG))
        await _wait_thread_event(self.render.started)
        closing = asyncio.ensure_future(self.close_app())
        await asyncio.sleep(0)
        self.assertFalse(closing.done())

        self.render.release.set()
        await asyncio.wait_for(closing, TIMEOUT)

        response = await asyncio.wait_for(request, TIMEOUT)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["project"]["preview"]["status"], "ready")
        self.assertEqual(self.runtime._tasks, set())

    async def test_runtime_close_is_idempotent(self) -> None:
        await self.close_app()
        await asyncio.wait_for(self.runtime.aclose(), TIMEOUT)

        with self.assertRaises(RuntimeError):
            await self.runtime.upload(PNG)


if __name__ == "__main__":
    unittest.main()
