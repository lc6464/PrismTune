"""活动项目编辑权限、自动保存与交互预览调度测试"""

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from fastapi import WebSocket
from PIL import Image

from prismtune import project as project_module
from prismtune.connection import ClientConnection
from prismtune.editor import ParameterEditor, RevisionConflictError
from prismtune.image.io import IMAGE_FORMATS, OUTPUT_FORMATS
from prismtune.models.parameters import ImageParameters, SuggestedParameters
from prismtune.models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from prismtune.models.socket import SocketRequest
from prismtune.project import ImageProject
from prismtune.project_storage import ProjectStorage
from prismtune.socket import SocketServer


class SuggestionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        with BytesIO() as data:
            Image.new("RGB", (32, 32)).save(data, "PNG")
            self.project = ImageProject(data.getvalue())
        self.project.disk_project = self.project.create_file("测试").summary
        root = Path(self.enterContext(TemporaryDirectory()))
        self.server = SocketServer(storage=ProjectStorage(root))
        self.save = self.enterContext(patch.object(self.server.autosave, "schedule"))
        self.server.broadcast_project_state = AsyncMock()
        self.values = SuggestedParameters(
            exposure=0.0, gamma=1.4, contrast=0.0, denoising=0.0, sharpening=0.0
        )

    @asynccontextmanager
    async def pause_computation(self):
        entered, release = Event(), Event()

        def compute():
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return self.values

        with patch.object(
            self.project, "compute_suggestions", side_effect=compute
        ) as mock:
            await self.server.activate_project(self.project)
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                yield mock
            finally:
                release.set()
                await self.server._suggestion_task
                if task := self.server._broadcast_task:
                    await task

    async def test_result_preserves_edits_and_cached_preview(self) -> None:
        async with self.pause_computation() as compute:
            self.assertEqual(self.project.snapshot.suggestion_status, "computing")
            self.server.schedule_suggestions()
            self.project.editor.commit(
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2})
            )
            preview = await self.project.ensure_preview()
            edited = self.project.editor.snapshot
        compute.assert_called_once()
        current = self.project.editor.snapshot
        self.assertEqual(current.revision, 1)
        self.assertIs(current.history, edited.history)
        self.assertEqual(current.current_parameters.gamma, 1.2)
        self.assertEqual(current.suggested_parameters, self.values)
        self.assertIs(self.project.snapshot.preview, preview)
        self.save.assert_called_once()
        saved = self.save.call_args.args[0]
        self.assertEqual(saved.parameters, current)
        self.assertEqual(
            saved.suggestion_metadata.source_sha256, saved.source_image.sha256
        )
        self.assertEqual(self.server.broadcast_project_state.await_count, 2)

    async def test_reopen_discards_old_result_and_reuses_restored_suggestions(
        self,
    ) -> None:
        replacement = ImageProject(self.project.source_bytes)
        replacement.disk_project = replacement.create_file("新项目").summary
        with patch.object(replacement, "compute_suggestions", return_value=self.values):
            async with self.pause_computation():
                await self.server.activate_project(replacement)
        self.assertIsNone(self.project.editor.snapshot.suggested_parameters)
        self.assertEqual(self.project.suggestion_status, "idle")
        self.save.assert_called_once()
        saved = self.save.call_args.args[0]
        self.assertEqual(saved.project_id, replacement.disk_project.project_id)
        restored = ImageProject.from_file(saved, replacement.source_bytes)
        await self.server.activate_project(restored)
        self.assertIsNone(self.server._suggestion_task)
        self.assertEqual(restored.editor.snapshot.suggested_parameters, self.values)
        self.assertEqual(
            restored.capture_file().suggestion_metadata, saved.suggestion_metadata
        )

    async def test_failure_allows_retry(self) -> None:
        with (
            patch.object(self.project, "compute_suggestions", side_effect=RuntimeError),
            self.assertLogs("prismtune.socket", level="ERROR"),
        ):
            await self.server.activate_project(self.project)
            if task := self.server._suggestion_task:
                await task
        self.assertEqual(self.project.snapshot.suggestion_status, "failed")
        self.save.assert_not_called()
        self.server.schedule_suggestions()
        await self.server._suggestion_task
        self.assertEqual(self.project.snapshot.suggestion_status, "idle")
        self.assertIsNotNone(self.project.editor.snapshot.suggested_parameters)


class ProjectEditTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        with BytesIO() as data:
            Image.new("RGB", (32, 32)).save(data, "PNG")
            self.project = ImageProject(data.getvalue())
        self.project.disk_project = self.project.create_file("编辑").summary
        root = Path(self.enterContext(TemporaryDirectory()))
        self.server = SocketServer(storage=ProjectStorage(root))
        self.schedule_autosave = self.enterContext(
            patch.object(self.server.autosave, "schedule")
        )
        self.connection = ClientConnection(
            WebSocket(
                {"type": "websocket", "client": ("127.0.0.1", 12345), "headers": []},
                Mock(),
                Mock(),
            )
        )
        self.connection.websocket.send_json = AsyncMock()
        self.update = ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2})

    async def asyncSetUp(self) -> None:
        # 编辑与预览测试使用已有建议，避免后台计算干扰广播及保存次数
        self.project.set_suggestions(
            SuggestedParameters(
                exposure=0.0, gamma=1.0, contrast=0.0, denoising=0.0, sharpening=0.0
            )
        )
        await self.server.activate_project(self.project)
        self.server.connections.add(self.connection)

    async def wait_for_updates(self) -> None:
        async with asyncio.timeout(5):
            if task := self.server._preview_task:
                await task
            if task := self.server._broadcast_task:
                await task

    async def test_each_effective_edit_schedules_autosave_with_its_snapshot(
        self,
    ) -> None:
        apply = self.server.apply_edit
        target = self.connection, self.project.project_id
        changed = apply(ParameterEditor.commit, *target, self.update)
        undone = apply(
            ParameterEditor.undo, *target, RevisionRequest(expected_revision=1)
        )
        redone = apply(
            ParameterEditor.redo, *target, RevisionRequest(expected_revision=2)
        )
        restored = apply(
            ParameterEditor.restore,
            *target,
            HistoryRestore(expected_revision=3, target_id=changed.history.baseline.id),
        )

        self.assertEqual(self.schedule_autosave.call_count, 4)
        for call, state in zip(
            self.schedule_autosave.call_args_list,
            (changed, undone, redone, restored),
            strict=True,
        ):
            saved = call.args[0]
            self.assertEqual(saved.project_id, self.project.disk_project.project_id)
            self.assertEqual(saved.parameters, state)
        await self.wait_for_updates()

    def test_unchanged_and_failed_edits_skip_autosave(self) -> None:
        apply = self.server.apply_edit
        target = self.connection, self.project.project_id
        initial = self.project.editor.snapshot
        self.assertIs(
            apply(ParameterEditor.undo, *target, RevisionRequest(expected_revision=0)),
            initial,
        )
        with self.assertRaises(RevisionConflictError):
            apply(ParameterEditor.redo, *target, RevisionRequest(expected_revision=1))
        with self.assertRaises(ValueError):
            apply(
                ParameterEditor.commit,
                *target,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 0}),
            )
        self.schedule_autosave.assert_not_called()
        self.assertIs(self.project.editor.snapshot, initial)

    def test_stale_project_remote_and_disconnected_clients_cannot_edit(self) -> None:
        apply = self.server.apply_edit
        with self.assertRaises(LookupError):
            apply(ParameterEditor.commit, self.connection, uuid4(), self.update)
        self.connection.websocket.scope["client"] = ("192.168.1.2", 12345)
        with self.assertRaises(PermissionError):
            apply(
                ParameterEditor.commit,
                self.connection,
                self.project.project_id,
                self.update,
            )
        self.connection.websocket.scope["client"] = ("::1", 12345)
        self.server.connections.remove(self.connection)
        with self.assertRaises(PermissionError):
            apply(
                ParameterEditor.commit,
                self.connection,
                self.project.project_id,
                self.update,
            )
        self.schedule_autosave.assert_not_called()
        self.assertEqual(self.project.editor.snapshot.revision, 0)

    async def test_autosave_scheduling_error_preserves_committed_state(self) -> None:
        self.schedule_autosave.side_effect = RuntimeError
        with self.assertLogs("prismtune.autosave", level="ERROR"):
            result = self.server.apply_edit(
                ParameterEditor.commit,
                self.connection,
                self.project.project_id,
                self.update,
            )
        self.assertIs(result, self.project.editor.snapshot)
        self.assertEqual(result.revision, 1)
        await self.wait_for_updates()
        self.assertTrue(self.project.preview_ready)

    def edit_gamma(self, gamma: float) -> None:
        self.server.apply_edit(
            ParameterEditor.commit,
            self.connection,
            self.project.project_id,
            ParameterUpdate(
                expected_revision=self.project.editor.snapshot.revision,
                parameters={"gamma": gamma},
            ),
        )

    async def request(self, method: str, revision: int, **fields) -> dict:
        """按实际方法表分派请求并读取关联的响应"""
        request = SocketRequest(
            type="request",
            id="edit",
            method=method,
            payload={
                "project_id": str(self.project.project_id),
                "expected_revision": revision,
                **fields,
            },
        )
        await self.server.handlers[method](self.connection, request)
        response = self.connection.websocket.send_json.call_args.args[0]
        self.assertEqual(response["type"], "response")
        self.assertEqual(response["request_id"], request.id)
        return response

    async def test_disconnect_releases_unused_upload(self) -> None:
        request = SocketRequest(
            type="request", id="1", method="import.prepare", payload={"size": 42}
        )
        receive = AsyncMock(
            side_effect=[
                {"type": "websocket.connect"},
                {"type": "websocket.receive", "text": request.model_dump_json()},
                {"type": "websocket.disconnect"},
            ]
        )
        send = AsyncMock()
        await self.server.handle_connection(
            WebSocket(self.connection.websocket.scope, receive, send)
        )
        response = json.loads(send.call_args.args[0]["text"])
        self.assertIn("import_id", response["payload"])
        self.assertIsNone(self.server.imports.active)

    async def test_edit_and_history_requests_over_websocket(self) -> None:
        baseline = str(self.project.editor.snapshot.history.baseline.id)
        operations = [
            ("parameters.set", {"parameters": {"gamma": 1.2, "exposure": 1}}),
            ("history.undo", {}),
            ("history.redo", {}),
            ("history.restore", {"target_id": baseline}),
            ("history.undo", {}),
        ]
        messages = []
        for revision, (method, fields) in enumerate(operations):
            request = {
                "type": "request",
                "id": str(revision),
                "method": method,
                "payload": {
                    "project_id": str(self.project.project_id),
                    "expected_revision": revision,
                    **fields,
                },
            }
            messages.append({"type": "websocket.receive", "text": json.dumps(request)})

        receive = AsyncMock(
            side_effect=[
                {"type": "websocket.connect"},
                *messages,
                {"type": "websocket.disconnect"},
            ]
        )
        send = AsyncMock()
        websocket = WebSocket(self.connection.websocket.scope, receive, send)
        await self.server.handle_connection(websocket)
        await self.wait_for_updates()
        frames = [json.loads(call.args[0]["text"]) for call in send.call_args_list[1:]]
        initial = frames[0]
        self.assertEqual(initial["event"], "session.initialized")
        payload = initial["payload"]
        self.assertEqual(payload["project"]["project_id"], str(self.project.project_id))
        self.assertEqual(
            payload["parameter_definitions"], ImageParameters.definitions()
        )
        formats = payload["export_formats"]
        self.assertEqual(set(formats), OUTPUT_FORMATS)
        for name, options in formats.items():
            info = IMAGE_FORMATS[name]
            self.assertEqual(options["display_name"], info.display_name)
            self.assertEqual(options["media_type"], info.media_type)
            self.assertEqual(options["extension"], info.extension)
            self.assertEqual(options["bit_depths"], list(info.bit_depths))
            self.assertEqual(options["default_quality"], info.default_quality)
            self.assertEqual(
                options["accepts_lossless_option"], info.accepts_lossless_option
            )

        responses = [frame for frame in frames if frame["type"] == "response"]
        self.assertEqual(
            [r["request_id"] for r in responses], ["0", "1", "2", "3", "4"]
        )
        self.assertTrue(all(r["success"] for r in responses))
        self.assertEqual([r["payload"]["revision"] for r in responses], [1, 2, 3, 4, 4])
        self.assertEqual(self.schedule_autosave.call_count, 4)
        history = self.project.editor.snapshot.history
        self.assertEqual(history.cursor, 0)
        self.assertEqual(history.entries[0].parameters.exposure, 1)
        self.assertEqual(history.entries[0].parameters.gamma, 1.2)

    async def test_invalid_or_stale_requests_preserve_project_state(self) -> None:
        for parameters in ({}, {"gamma": True}, {"gamma": 5}, {"unknown": 1}):
            result = await self.request("parameters.set", 0, parameters=parameters)
            self.assertEqual(result["code"], "INVALID_PARAMS")
        for target in ("invalid", str(uuid4())):
            result = await self.request("history.restore", 0, target_id=target)
            self.assertEqual(result["code"], "INVALID_PARAMS")
        result = await self.request("history.undo", 0, project_id=str(uuid4()))
        self.assertEqual(result["code"], "PROJECT_CHANGED")
        result = await self.request("history.undo", 1)
        self.assertEqual(result["code"], "REVISION_CONFLICT")
        self.assertEqual(result["payload"], {"revision": 0})
        self.connection.websocket.scope["client"] = ("192.168.1.2", 12345)
        result = await self.request("preview.retry", 0)
        self.assertEqual(result["code"], "FORBIDDEN")
        self.assertEqual(self.project.editor.snapshot.revision, 0)
        self.schedule_autosave.assert_not_called()

    async def test_suggestion_request_checks_project_revision_and_permission(
        self,
    ) -> None:
        method = "suggestions.recalculate"
        result = await self.request(method, 0, project_id=str(uuid4()))
        self.assertEqual(result["code"], "PROJECT_CHANGED")
        result = await self.request(method, 1)
        self.assertEqual(result["code"], "REVISION_CONFLICT")
        self.connection.websocket.scope["client"] = ("192.168.1.2", 12345)
        result = await self.request(method, 0)
        self.assertEqual(result["code"], "FORBIDDEN")
        self.assertIsNone(self.server._suggestion_task)

    async def test_recalculation_retains_last_result_until_success(self) -> None:
        method = "suggestions.recalculate"
        initial = self.project.editor.snapshot
        updated = SuggestedParameters(
            exposure=0.0, gamma=1.5, contrast=0.0, denoising=0.0, sharpening=0.0
        )
        with (
            patch.object(
                self.project, "compute_suggestions", side_effect=[RuntimeError, updated]
            ) as compute,
            self.assertLogs("prismtune.socket", level="ERROR"),
        ):
            response = await self.request(method, 0)
            self.assertEqual(response["payload"], {"revision": 0})
            await self.request(method, 0)
            await self.server._suggestion_task
            await self.wait_for_updates()
            compute.assert_called_once()
            self.assertEqual(self.last_project()["suggestion_status"], "failed")
            self.assertIs(self.project.editor.snapshot, initial)
            self.schedule_autosave.assert_not_called()

            await self.request(method, 0)
            await self.server._suggestion_task
            await self.wait_for_updates()
        project = self.last_project()
        self.assertEqual(project["suggestion_status"], "idle")
        self.assertEqual(project["parameters"]["revision"], 0)
        self.assertEqual(project["parameters"]["suggested_parameters"]["gamma"], 1.5)
        self.assertIs(self.project.editor.snapshot.history, initial.history)

    def last_project(self) -> dict:
        """获取最近一次推送的项目快照"""
        message = self.connection.websocket.send_json.call_args.args[0]
        self.assertEqual(message["event"], "project.state")
        return message["payload"]["project"]

    @asynccontextmanager
    async def pause_first_stage(self, name: str):
        """让第一次渲染停在指定阶段，期间可在事件循环中提交新的操作"""
        started, resume = Event(), Event()
        stage = getattr(project_module, name)

        def pause(*args, **kwargs):
            if not started.is_set():
                started.set()
                self.assertTrue(resume.wait(5))
            return stage(*args, **kwargs)

        with patch.object(project_module, name, side_effect=pause) as calls:
            self.edit_gamma(1.1)
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                yield calls
            finally:
                resume.set()
                await self.wait_for_updates()

    async def test_only_latest_edit_renders_after_obsolete_adjustments(self) -> None:
        with (
            patch.object(
                project_module,
                "compute_image_metrics",
                wraps=project_module.compute_image_metrics,
            ) as metrics,
            patch.object(
                project_module, "encode_image", wraps=project_module.encode_image
            ) as encode,
        ):
            async with self.pause_first_stage("render_image") as render:
                for gamma in (1.2, 1.3, 1.4, 1.5):
                    self.edit_gamma(gamma)
                await self.server._broadcast_task
                render.assert_called_once()
                pending = self.last_project()
                self.assertEqual(pending["parameters"]["revision"], 5)
                self.assertIsNone(pending["preview"])

        rendered = [call.args[1].gamma for call in render.call_args_list]
        self.assertEqual(rendered, [1.1, 1.5])
        self.assertEqual(self.schedule_autosave.call_count, 5)
        metrics.assert_called_once()
        encode.assert_called_once()
        ready = self.last_project()
        self.assertEqual(ready, self.project.snapshot.model_dump(mode="json"))
        self.assertIsNotNone(ready["preview"])

    async def test_undo_publishes_cached_preview_while_metrics_are_running(
        self,
    ) -> None:
        initial = self.project.snapshot.preview
        with patch.object(project_module, "encode_image") as encode:
            async with self.pause_first_stage("compute_image_metrics"):
                self.server.apply_edit(
                    ParameterEditor.undo,
                    self.connection,
                    self.project.project_id,
                    RevisionRequest(expected_revision=1),
                )
                await self.server._broadcast_task
                sent = self.last_project()
                self.assertEqual(sent["preview"]["preview_key"], initial.preview_key)
                self.assertEqual(sent["parameters"]["revision"], 2)
        encode.assert_not_called()
        self.assertEqual(self.project.snapshot.preview, initial)

    async def test_switch_during_encoding_discards_old_result(self) -> None:
        replacement = ImageProject(
            self.project.source_bytes, parameter_snapshot=self.project.editor.snapshot
        )
        async with self.pause_first_stage("encode_image"):
            await self.server.activate_project(replacement)
            self.assertEqual(
                self.last_project()["project_id"], str(replacement.project_id)
            )
            self.connection.websocket.send_json.reset_mock()
        self.assertFalse(self.project.preview_ready)
        self.connection.websocket.send_json.assert_not_called()

    async def test_failed_preview_can_be_retried_without_an_edit(self) -> None:
        with (
            patch.object(
                project_module, "render_image", side_effect=RuntimeError
            ) as render,
            self.assertLogs("prismtune.socket", level="ERROR"),
        ):
            self.edit_gamma(1.1)
            await self.wait_for_updates()
        render.assert_called_once()
        self.assertFalse(self.project.preview_ready)
        self.assertTrue(self.last_project()["preview_failed"])
        result = await self.request("preview.retry", 0)
        self.assertEqual(result["code"], "REVISION_CONFLICT")
        result = await self.request("preview.retry", 1, project_id=str(uuid4()))
        self.assertEqual(result["code"], "PROJECT_CHANGED")

        # 重试只向发起者确认受理，渲染结束时广播一次结果
        state = self.project.editor.snapshot
        send = self.connection.websocket.send_json
        send.reset_mock()
        result = await self.request("preview.retry", 1)
        self.assertEqual(result["payload"], {"revision": 1})
        await self.wait_for_updates()
        self.assertEqual(
            [call.args[0]["type"] for call in send.call_args_list],
            ["response", "event"],
        )
        self.assertIs(self.project.editor.snapshot, state)
        self.assertTrue(self.project.preview_ready)
        self.assertFalse(self.last_project()["preview_failed"])
        self.schedule_autosave.assert_called_once()

    async def test_slow_broadcast_preserves_order_without_blocking_render(self) -> None:
        started, resume = asyncio.Event(), asyncio.Event()
        delivered = []

        async def send(message):
            started.set()
            await resume.wait()
            delivered.append(message["payload"]["project"])

        self.connection.websocket.send_json.side_effect = send
        self.edit_gamma(1.1)
        try:
            await asyncio.wait_for(started.wait(), 2)
            self.edit_gamma(1.2)
            await asyncio.wait_for(self.server._preview_task, 3)
            self.assertTrue(self.project.preview_ready)
        finally:
            resume.set()
            await self.wait_for_updates()

        self.assertEqual([p["parameters"]["revision"] for p in delivered], [1, 2])
        self.assertEqual(delivered[-1], self.project.snapshot.model_dump(mode="json"))
