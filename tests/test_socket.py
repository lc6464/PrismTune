"""活动项目编辑权限、自动保存与交互预览调度测试"""

import asyncio
import unittest
from contextlib import asynccontextmanager
from io import BytesIO
from threading import Event
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from fastapi import WebSocket
from PIL import Image

from prismtune import project as project_module
from prismtune.connection import ClientConnection
from prismtune.editor import ParameterEditor, RevisionConflictError
from prismtune.models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from prismtune.project import ImageProject
from prismtune.socket import SocketServer


class ProjectEditTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        with BytesIO() as data:
            Image.new("RGB", (32, 32)).save(data, "PNG")
            self.project = ImageProject(data.getvalue())
        self.schedule_autosave = Mock()
        self.server = SocketServer(schedule_autosave=self.schedule_autosave)
        self.connection = ClientConnection(
            WebSocket(
                {"type": "websocket", "client": ("127.0.0.1", 12345)}, Mock(), Mock()
            )
        )
        self.connection.websocket.send_json = AsyncMock()
        self.update = ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2})

    async def asyncSetUp(self) -> None:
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
        changed = apply(*target, ParameterEditor.commit, self.update)
        undone = apply(
            *target, ParameterEditor.undo, RevisionRequest(expected_revision=1)
        )
        redone = apply(
            *target, ParameterEditor.redo, RevisionRequest(expected_revision=2)
        )
        restored = apply(
            *target,
            ParameterEditor.restore,
            HistoryRestore(expected_revision=3, target_id=changed.history.baseline.id),
        )

        self.assertEqual(self.schedule_autosave.call_count, 4)
        for call, state in zip(
            self.schedule_autosave.call_args_list,
            (changed, undone, redone, restored),
            strict=True,
        ):
            self.assertIs(call.args[0], self.project)
            self.assertIs(call.args[1], state)
        await self.wait_for_updates()

    def test_unchanged_and_failed_edits_skip_autosave(self) -> None:
        apply = self.server.apply_edit
        target = self.connection, self.project.project_id
        initial = self.project.editor.snapshot
        self.assertIs(
            apply(*target, ParameterEditor.undo, RevisionRequest(expected_revision=0)),
            initial,
        )
        with self.assertRaises(RevisionConflictError):
            apply(*target, ParameterEditor.redo, RevisionRequest(expected_revision=1))
        with self.assertRaises(ValueError):
            apply(
                *target,
                ParameterEditor.commit,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 0}),
            )
        self.schedule_autosave.assert_not_called()
        self.assertIs(self.project.editor.snapshot, initial)

    def test_stale_project_remote_and_disconnected_clients_cannot_edit(self) -> None:
        apply = self.server.apply_edit
        with self.assertRaises(LookupError):
            apply(self.connection, uuid4(), ParameterEditor.commit, self.update)
        self.connection.websocket.scope["client"] = ("192.168.1.2", 12345)
        with self.assertRaises(PermissionError):
            apply(
                self.connection,
                self.project.project_id,
                ParameterEditor.commit,
                self.update,
            )
        self.connection.websocket.scope["client"] = ("::1", 12345)
        self.server.connections.remove(self.connection)
        with self.assertRaises(PermissionError):
            apply(
                self.connection,
                self.project.project_id,
                ParameterEditor.commit,
                self.update,
            )
        self.schedule_autosave.assert_not_called()
        self.assertEqual(self.project.editor.snapshot.revision, 0)

    async def test_autosave_scheduling_error_preserves_committed_state(self) -> None:
        self.schedule_autosave.side_effect = RuntimeError
        with self.assertLogs("prismtune.socket", level="ERROR"):
            result = self.server.apply_edit(
                self.connection,
                self.project.project_id,
                ParameterEditor.commit,
                self.update,
            )
        self.assertIs(result, self.project.editor.snapshot)
        self.assertEqual(result.revision, 1)
        await self.wait_for_updates()
        self.assertTrue(self.project.preview_ready)

    def edit_gamma(self, gamma: float) -> None:
        self.server.apply_edit(
            self.connection,
            self.project.project_id,
            ParameterEditor.commit,
            ParameterUpdate(
                expected_revision=self.project.editor.snapshot.revision,
                parameters={"gamma": gamma},
            ),
        )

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
                    self.connection,
                    self.project.project_id,
                    ParameterEditor.undo,
                    RevisionRequest(expected_revision=1),
                )
                await self.server._broadcast_task
                sent = self.last_project()
                self.assertEqual(sent["preview"]["preview_key"], initial.preview_key)
                self.assertEqual(sent["parameters"]["revision"], 2)
        encode.assert_not_called()
        self.assertEqual(self.project.snapshot.preview, initial)

    async def test_switch_during_encoding_discards_old_result(self) -> None:
        replacement = ImageProject(self.project.source_bytes)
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
        self.server.schedule_preview()
        await self.wait_for_updates()
        self.assertTrue(self.project.preview_ready)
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
