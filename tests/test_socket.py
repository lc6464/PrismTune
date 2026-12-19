"""活动项目编辑权限与参数变更通知测试"""

import unittest
from io import BytesIO
from unittest.mock import Mock
from uuid import uuid4

from fastapi import WebSocket
from PIL import Image

from prismtune.connection import ClientConnection
from prismtune.editor import ParameterEditor, RevisionConflictError
from prismtune.models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from prismtune.project import ImageProject
from prismtune.socket import SocketServer


class ProjectEditTests(unittest.TestCase):
    def setUp(self) -> None:
        with BytesIO() as data:
            Image.new("RGB", (32, 32)).save(data, "PNG")
            self.project = ImageProject(data.getvalue())
        self.schedule_autosave = Mock()
        self.server = SocketServer(schedule_autosave=self.schedule_autosave)
        self.server.active_project = self.project
        self.connection = ClientConnection(
            WebSocket(
                {"type": "websocket", "client": ("127.0.0.1", 12345)}, Mock(), Mock()
            )
        )
        self.server.connections.add(self.connection)
        self.update = ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2})

    def test_each_effective_edit_schedules_autosave_with_its_snapshot(self) -> None:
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

    def test_autosave_scheduling_error_preserves_committed_state(self) -> None:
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
