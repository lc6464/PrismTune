"""项目命名确认、首次创建、自动保存接入与切换恢复测试"""

import asyncio
import threading
import unittest
from hashlib import sha256
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from prismtune import app as app_module
from prismtune import imports as imports_module
from prismtune.editor import ParameterEditor
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.models.socket import SocketRequest
from prismtune.project import ImageProject
from prismtune.project_storage import ProjectDurabilityError
from tests.app_helpers import AppTestCase, asgi_request


class ProjectLifecycleTests(AppTestCase):
    async def _begin_naming(self, app, client):
        response = await self._request(
            app, client, "import.prepare", size=len(self.png16_bytes)
        )
        import_id = response["payload"]["import_id"]
        status = await self._upload(app, f"/api/imports/{import_id}", self.png16_bytes)
        self.assertEqual(status, 202)
        event = await asyncio.wait_for(client[1].get(), 5)
        self.assertEqual(event["payload"]["status"], "awaiting_name")
        return import_id

    async def _confirm(self, app, client, import_id, name):
        """核对创建已受理，最终发布结果由导入事件报告"""
        response = await self._request(
            app, client, "import.confirm", import_id=import_id, name=name
        )
        self.assertTrue(response["success"], response)
        self.assertEqual(response["payload"]["import_id"], import_id)

    async def test_lifespan_flushes_registered_edits_when_recapture_fails(self) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        client = self._connect(app)
        state = await self._request(app, client, "project.get_state")
        self.assertIsNone(state["payload"]["save"])
        self.assertEqual(
            state["payload"]["project"]["project_id"], str(project.project_id)
        )
        initial = project.create_file("关闭刷新")
        project.disk_project = server.storage.create_project(
            initial, project.source_bytes
        )

        with self.assertLogs("prismtune.autosave", level="ERROR"):
            async with app.router.lifespan_context(app):
                saved = server.apply_edit(
                    ParameterEditor.commit,
                    client[0],
                    project.project_id,
                    ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}),
                )
                self.enterContext(
                    patch.object(project, "capture_file", side_effect=ValueError)
                )
                server.apply_edit(
                    ParameterEditor.commit,
                    client[0],
                    project.project_id,
                    ParameterUpdate(expected_revision=1, parameters={"gamma": 1.3}),
                )
        restored, _ = server.storage.load_project(initial.project_id)
        self.assertEqual(restored.parameters, saved)
        self.assertEqual(project.editor.snapshot.current_parameters.gamma, 1.3)
        state = await self._request(app, self._connect(app), "project.get_state")
        self.assertEqual(state["payload"]["save"]["status"], "failed")

    async def test_registration_failure_survives_older_write_and_retry(self) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        initial = project.create_file("登记失败")
        project.disk_project = server.storage.create_project(
            initial, project.source_bytes
        )
        local = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        def edit(gamma):
            return server.apply_edit(
                ParameterEditor.commit,
                local[0],
                project.project_id,
                ParameterUpdate(
                    expected_revision=project.editor.snapshot.revision,
                    parameters={"gamma": gamma},
                ),
            )

        async with app.router.lifespan_context(app):
            edit(1.1)
            with (
                self.assertLogs("prismtune.autosave"),
                patch.object(project, "capture_file", side_effect=ValueError),
            ):
                edit(1.2)
            await server.autosave.flush()
            state = await self._request(app, self._connect(app), "project.get_state")
            self.assertEqual(state["payload"]["save"]["status"], "failed")
            latest = edit(1.3)
            reconnected = self._connect(app)
            state = await self._request(app, reconnected, "project.get_state")
            save = state["payload"]["save"]
            self.assertEqual(save["status"], "pending")
            self.assertEqual(save["unresolved_error"]["code"], "SAVE_SNAPSHOT_FAILED")
            await server.autosave.flush()
            state = await self._request(app, self._connect(app), "project.get_state")
            self.assertEqual(
                state["payload"]["save"], {"status": "saved", "unresolved_error": None}
            )
            await server.broadcast_project_state()
            failures = []
            while not local[1].empty():
                event = local[1].get_nowait()
                if event["event"] == "project.save_failed":
                    failures.append(event["payload"])
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["disk_project_id"], str(initial.project_id))
            self.assertEqual(failures[0]["project_id"], str(project.project_id))
            self.assertFalse(remote[1].empty())
            while not remote[1].empty():
                event = remote[1].get_nowait()
                self.assertEqual(event["event"], "project.state")
                self.assertIsNone(event["payload"]["save"])
                self.assertNotIn(str(initial.project_id), str(event))
                self.assertNotIn(initial.name, str(event))
        self.assertEqual(
            server.storage.load_project(initial.project_id)[0].parameters, latest
        )

    async def test_only_owner_can_confirm_or_cancel_before_decode(self) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        owner, other = self._connect(app), self._connect(app)
        with patch.object(imports_module, "ImageProject") as decode:
            import_id = await self._begin_naming(app, owner)
            for method in ("import.cancel", "import.confirm"):
                response = await self._request(
                    app, other, method, import_id=import_id, name="他人"
                )
                self.assertEqual(response["code"], "FORBIDDEN")
            invalid = await self._request(
                app, owner, "import.confirm", import_id=import_id, name="  "
            )
            self.assertEqual(invalid["code"], "INVALID_PARAMS")
            task = server.imports.active.task
            await self._request(app, owner, "import.cancel", import_id=import_id)
            await asyncio.wait_for(task, 5)
            self.assertEqual(owner[1].get_nowait()["payload"]["status"], "cancelled")
            decode.assert_not_called()
        self.assertIs(server.active_project, old)
        self.assertIsNone(server.imports.active)
        self.assertFalse(self.root.exists())

    async def test_disconnect_during_upload_or_naming_releases_slot(self) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        for during_upload in (True, False):
            with self.subTest(during_upload=during_upload):
                incoming, outgoing = asyncio.Queue(), asyncio.Queue()
                socket = Mock()
                socket.client.host = "127.0.0.1"
                socket.accept = AsyncMock()
                socket.receive = incoming.get
                socket.send_json = outgoing.put
                connection = asyncio.create_task(server.handle_connection(socket))
                await asyncio.wait_for(outgoing.get(), 5)
                request = SocketRequest(
                    type="request",
                    id=str(uuid4()),
                    method="import.prepare",
                    payload={"size": len(self.png16_bytes)},
                )
                incoming.put_nowait(
                    {"type": "websocket.receive", "text": request.model_dump_json()}
                )
                response = await asyncio.wait_for(outgoing.get(), 5)
                import_id = response["payload"]["import_id"]
                pending = server.imports.active

                async def disconnect(incoming=incoming, connection=connection):
                    incoming.put_nowait({"type": "websocket.disconnect"})
                    await asyncio.wait_for(connection, 5)

                with (
                    patch.object(imports_module, "ImageProject") as decode,
                    patch.object(imports_module, "sha256", wraps=sha256) as digest,
                ):
                    status, _, _ = await asgi_request(
                        app,
                        "POST",
                        f"/api/imports/{import_id}",
                        body=self.png16_bytes,
                        headers={"content-type": "application/octet-stream"},
                        before_receive=disconnect if during_upload else None,
                    )
                    self.assertEqual(status, 202)
                    if not during_upload:
                        prompt = await asyncio.wait_for(outgoing.get(), 5)
                        self.assertEqual(prompt["payload"]["status"], "awaiting_name")
                        await disconnect()
                    await asyncio.wait_for(pending.task, 5)
                    if during_upload:
                        digest.assert_not_called()
                    decode.assert_not_called()
                self.assertIsNone(server.imports.active)
                self.assertIs(server.active_project, old)
                self.assertFalse(self.root.exists())

    async def test_concurrent_imports_share_one_slot_and_count_unavailable(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        barrier = threading.Barrier(2, timeout=5)
        read = server.storage.list_projects

        def simultaneous_reads():
            library = read()
            barrier.wait()
            return library

        with patch.object(server.storage, "list_projects", simultaneous_reads):
            results = await asyncio.gather(
                *(
                    self._request(app, self._connect(app), "import.prepare", size=1)
                    for _ in range(2)
                )
            )
        self.assertCountEqual(
            [r.get("code", "ok") for r in results], ["ok", "IMPORT_IN_PROGRESS"]
        )
        await server.close()
        (self.root / str(uuid4())).mkdir(parents=True)
        app = app_module.create_app(project_root=self.root)
        with patch("prismtune.project_storage.MAX_PROJECTS", 1):
            result = await self._request(
                app, self._connect(app), "import.prepare", size=1
            )
        self.assertEqual(result["code"], "LIBRARY_FULL")

    async def test_expired_choice_cannot_be_confirmed_after_name_check(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)
        with patch.object(imports_module, "_NAME_TIMEOUT", 0.1):
            import_id = await self._begin_naming(app, client)
            task = server.imports.active.task
            release = threading.Event()
            library = server.storage.list_projects()

            def wait_for_timeout():
                if not release.wait(5):
                    raise TimeoutError
                return library

            with patch.object(server.storage, "list_projects", wait_for_timeout):
                try:
                    confirm = asyncio.create_task(
                        self._request(
                            app,
                            client,
                            "import.confirm",
                            import_id=import_id,
                            name="迟到",
                        )
                    )
                    await asyncio.wait_for(task, 5)
                    event = client[1].get_nowait()
                    self.assertEqual(event["payload"]["code"], "IMPORT_EXPIRED")
                finally:
                    release.set()
                self.assertEqual((await confirm)["code"], "IMPORT_EXPIRED")
        self.assertIsNone(server.imports.active)
        self.assertIsNone(server.active_project)

    async def test_accepted_confirmation_wins_over_simultaneous_timeout(self) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        client = self._connect(app)
        import_id = await self._begin_naming(app, client)
        task = server.imports.active.task
        checked, resume = asyncio.Event(), asyncio.Event()
        to_thread = asyncio.to_thread

        async def pause_after_check(function, *args, **kwargs):
            result = await to_thread(function, *args, **kwargs)
            if function == server.storage.list_projects:
                checked.set()
                await resume.wait()
            return result

        with patch.object(asyncio, "to_thread", pause_after_check):
            confirm = asyncio.create_task(self._confirm(app, client, import_id, "新图"))
            await asyncio.wait_for(checked.wait(), 5)
            # 让确认先进入就绪队列，命名超时回调在同一轮紧随其后执行
            loop = asyncio.get_running_loop()
            deadline = loop.time() + imports_module._NAME_TIMEOUT + 1
            with (
                patch.object(loop, "slow_callback_duration", float("inf")),
                patch.object(loop, "time", return_value=deadline),
            ):
                resume.set()
                await confirm

        await asyncio.wait_for(task, 5)
        events = []
        while not client[1].empty():
            event = client[1].get_nowait()
            if event["event"] == "import.updated":
                events.append(event["payload"]["status"])
        self.assertEqual(events, ["completed"])
        self.assertIsNone(server.imports.active)
        self.assertIsNot(server.active_project, old)
        self.assertEqual(len(server.storage.list_projects().projects), 1)
        if server._suggestion_task:
            await server._suggestion_task
        await server.close()

    async def test_switch_failure_preserves_old_project_and_allows_retry(self) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        initial = old.create_file("Old")
        old.disk_project = server.storage.create_project(initial, old.source_bytes)
        client = self._connect(app)
        import_id = await self._begin_naming(app, client)
        conflict = await self._request(
            app, client, "import.confirm", import_id=import_id, name=" old "
        )
        self.assertEqual(conflict["code"], "NAME_CONFLICT")
        target = client[0], old.project_id
        server.apply_edit(
            ParameterEditor.commit,
            *target,
            ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}),
        )
        task = server.imports.active.task
        with (
            self.assertLogs("prismtune.autosave"),
            patch.object(server.storage, "save_project", side_effect=OSError),
        ):
            await self._confirm(app, client, import_id, "New")
            with self.assertRaises(PermissionError):
                server.apply_edit(
                    ParameterEditor.undo, *target, RevisionRequest(expected_revision=1)
                )
            await asyncio.wait_for(task, 5)
        self.assertIs(server.active_project, old)
        self.assertIsNone(server.imports.active)
        events = []
        while not client[1].empty():
            events.append(client[1].get_nowait())
        self.assertIn("project.save_failed", [item.get("event") for item in events])
        self.assertIn(
            "PROJECT_FLUSH_FAILED",
            [item["payload"].get("code") for item in events if item.get("payload")],
        )
        latest = server.apply_edit(
            ParameterEditor.undo, *target, RevisionRequest(expected_revision=1)
        )
        await server.close()
        self.assertEqual(
            server.storage.load_project(initial.project_id)[0].parameters, latest
        )
        self.assertEqual(len(server.storage.list_projects().projects), 1)

    async def test_publication_conflict_reopens_prompt_before_retry(self) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        client = self._connect(app)
        import_id = await self._begin_naming(app, client)
        create = server.storage.create_project
        competing = old.create_file("同名")

        def conflict(file, data):
            create(competing, old.source_bytes)
            return create(file, data)

        with patch.object(server.storage, "create_project", conflict):
            await self._confirm(app, client, import_id, "同名")
            prompt = await asyncio.wait_for(client[1].get(), 5)
        self.assertEqual(prompt["payload"]["code"], "NAME_CONFLICT")
        self.assertEqual(prompt["payload"]["status"], "awaiting_name")
        server.apply_edit(
            ParameterEditor.commit,
            client[0],
            old.project_id,
            ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}),
        )
        task = server.imports.active.task
        with patch(
            "prismtune.project_storage._confirm_publication",
            side_effect=ProjectDurabilityError,
        ):
            await self._confirm(app, client, import_id, " 新名 ")
            await asyncio.wait_for(task, 5)
        self.assertEqual(server.active_project.disk_project.name, "新名")
        self.assertEqual(len(server.storage.list_projects().projects), 2)
        messages = []
        while not client[1].empty():
            messages.append(client[1].get_nowait())
        result = next(
            m["payload"] for m in messages if m.get("event") == "import.updated"
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["warning"]["code"], "CREATE_DURABILITY_UNCONFIRMED")
        await server.close()

    async def test_failed_verification_keeps_published_project_and_old_session(
        self,
    ) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        client = self._connect(app)
        import_id = await self._begin_naming(app, client)
        task = server.imports.active.task
        with (
            self.assertLogs("prismtune.socket", level="ERROR"),
            patch(
                "prismtune.project_storage._confirm_publication",
                side_effect=ProjectDurabilityError,
            ),
            patch.object(server.storage, "load_project", side_effect=OSError),
        ):
            await self._confirm(app, client, import_id, "已发布")
            await asyncio.wait_for(task, 5)

        event = client[1].get_nowait()
        self.assertEqual(event["event"], "import.updated")
        result = event["payload"]
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["code"], "PROJECT_BIND_FAILED")
        self.assertEqual(result["warning"]["code"], "CREATE_DURABILITY_UNCONFIRMED")
        self.assertIsNone(server.imports.active)
        self.assertIs(server.active_project, old)
        (published,) = server.storage.list_projects().projects
        self.assertEqual(published.name, "已发布")
        server.apply_edit(
            ParameterEditor.commit,
            client[0],
            old.project_id,
            ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}),
        )
        await server.close()

    async def test_close_does_not_restart_naming_after_publication_conflict(
        self,
    ) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        client = self._connect(app)
        import_id = await self._begin_naming(app, client)
        create = server.storage.create_project
        competing = old.create_file("冲突")
        entered, release = threading.Event(), threading.Event()

        def conflict(file, data):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            create(competing, old.source_bytes)
            return create(file, data)

        with patch.object(server.storage, "create_project", conflict):
            try:
                await self._confirm(app, client, import_id, "冲突")
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                closing = asyncio.create_task(server.close())
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
            finally:
                release.set()
            await asyncio.wait_for(closing, 5)
        self.assertEqual(client[1].get_nowait()["payload"]["status"], "cancelled")
        self.assertIsNone(server.imports.active)
        self.assertIs(server.active_project, old)

    async def test_failed_creation_resumes_suggestions_finished_during_switch(
        self,
    ) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        client = self._connect(app)
        import_id = await self._begin_naming(app, client)
        initial = old.create_file("原项目")
        old.disk_project = server.storage.create_project(initial, old.source_bytes)
        previous = old.editor.snapshot.suggested_parameters
        updated = previous.model_copy(update={"gamma": 1.6})
        resume_compute, publishing, release = (threading.Event() for _ in range(3))

        def compute():
            if not resume_compute.wait(5):
                raise TimeoutError
            return updated

        def fail(*args):
            publishing.set()
            if not release.wait(5):
                raise TimeoutError
            raise OSError("项目库写入失败")

        with (
            patch.object(old, "compute_suggestions", compute),
            patch.object(server.storage, "create_project", fail),
            self.assertLogs("prismtune.socket"),
        ):
            task = server.imports.active.task
            server.schedule_suggestions()
            computing = server._suggestion_task
            try:
                await self._confirm(app, client, import_id, "新项目")
                self.assertTrue(await asyncio.to_thread(publishing.wait, 5))
                resume_compute.set()
                await asyncio.wait_for(computing, 5)
                self.assertEqual(old.editor.snapshot.suggested_parameters, previous)
                self.assertEqual(server.autosave.status, "saved")
            finally:
                resume_compute.set()
                release.set()
            await asyncio.wait_for(task, 5)
            if server._suggestion_task:
                await asyncio.wait_for(server._suggestion_task, 5)
        self.assertIs(server.active_project, old)
        self.assertEqual(old.suggestion_status, "idle")
        self.assertEqual(old.editor.snapshot.suggested_parameters, updated)
        await server.close()
        saved, _ = server.storage.load_project(initial.project_id)
        self.assertEqual(saved.parameters.suggested_parameters, updated)
        self.assertEqual(saved.parameters.revision, initial.parameters.revision)

    async def test_import_holds_slot_until_publish(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)
        response = await self._request(
            app, client, "import.prepare", size=len(self.png16_bytes)
        )
        import_id = response["payload"]["import_id"]
        started, release = threading.Event(), threading.Event()
        broadcast_started, publish = asyncio.Event(), asyncio.Event()
        broadcast = server.broadcast_project_state

        def create_project(data):
            started.set()
            if not release.wait(5):
                raise TimeoutError
            return ImageProject(data)

        async def wait_to_publish():
            broadcast_started.set()
            await asyncio.wait_for(publish.wait(), 5)
            await broadcast()

        with (
            patch.object(imports_module, "ImageProject", side_effect=create_project),
            patch.object(
                server, "broadcast_project_state", side_effect=wait_to_publish
            ),
        ):
            try:
                status = await self._upload(
                    app, f"/api/imports/{import_id}", self.png16_bytes
                )
                self.assertEqual(status, 202)
                prompt = await asyncio.wait_for(client[1].get(), 5)
                self.assertEqual(prompt["payload"]["status"], "awaiting_name")
                self.assertFalse(started.is_set())
                await self._confirm(app, client, import_id, "样本")
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
                self.assertIsNone(server.active_project)
                release.set()
                await asyncio.wait_for(broadcast_started.wait(), 5)
                # 新项目的建议可以在首次广播结束前发布并登记保存
                if server._suggestion_task:
                    await asyncio.wait_for(server._suggestion_task, 5)
                self.assertIsNotNone(
                    server.active_project.editor.snapshot.suggested_parameters
                )
                self.assertEqual(
                    server.autosave.disk_project_id,
                    server.active_project.disk_project.project_id,
                )
                busy = await self._request(app, client, "import.prepare", size=1)
                self.assertEqual(busy["code"], "IMPORT_IN_PROGRESS")
            finally:
                release.set()
                publish.set()
            await asyncio.wait_for(server.imports.active.task, 5)

        first = client[1].get_nowait()
        self.assertEqual(first["event"], "project.state")
        event = first
        while event["event"] == "project.state":
            event = client[1].get_nowait()
        self.assertEqual(event["event"], "import.updated")
        self.assertEqual(
            event["payload"],
            {
                "import_id": import_id,
                "status": "completed",
                "project_id": first["payload"]["project"]["project_id"],
            },
        )
        self.assertIsNone(server.imports.active)
        project = server.active_project
        if server._suggestion_task:
            await server._suggestion_task
        await server.close()
        file, source = server.storage.load_project(project.disk_project.project_id)
        self.assertEqual(source, self.png16_bytes)
        self.assertEqual(file.parameters, project.editor.snapshot)
        self.assertIsNotNone(file.suggestion_metadata)


if __name__ == "__main__":
    unittest.main()
