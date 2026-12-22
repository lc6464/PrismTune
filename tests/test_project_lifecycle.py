"""项目命名确认、首次创建、自动保存接入与切换恢复测试"""

import asyncio
import threading
import unittest
from hashlib import sha256
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from prismtune import app as app_module
from prismtune import autosave as autosave_module
from prismtune import exports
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
                socket.headers = {}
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

    async def test_open_project_restores_disk_state_across_restart_and_full_library(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)
        import_id = await self._begin_naming(app, client)
        task = server.imports.active.task
        await self._confirm(app, client, import_id, "重启恢复")
        await asyncio.wait_for(task, 5)
        if server._suggestion_task:
            await asyncio.wait_for(server._suggestion_task, 5)

        original = server.active_project
        disk_id = original.disk_project.project_id
        old_runtime_id = original.project_id
        generated_at = original._suggestion_metadata.generated_at
        server.apply_edit(
            ParameterEditor.commit,
            client[0],
            old_runtime_id,
            ParameterUpdate(
                expected_revision=0,
                parameters={"red_gain": 1.15, "saturation": 0.0},
            ),
        )
        server.apply_edit(
            ParameterEditor.commit,
            client[0],
            old_runtime_id,
            ParameterUpdate(expected_revision=1, parameters={"exposure": 0.4}),
        )
        expected_snapshot = server.apply_edit(
            ParameterEditor.undo,
            client[0],
            old_runtime_id,
            RevisionRequest(expected_revision=2),
        )
        await server.close()

        # 模拟服务重启，并在项目库已满时从列表打开恢复
        restarted = app_module.create_app(project_root=self.root)
        restarted_server = restarted.state.socket_server
        peer = self._connect(restarted)
        opener = self._connect(restarted)
        with (
            patch("prismtune.project_storage.MAX_PROJECTS", 1),
            patch.object(ImageProject, "compute_suggestions") as recompute,
        ):
            response = await self._request(
                restarted, opener, "project.open", disk_project_id=str(disk_id)
            )
            self.assertTrue(response["success"], response)
            self.assertEqual(response["payload"]["status"], "accepted")
            open_id = response["payload"]["open_id"]
            await asyncio.wait_for(restarted_server._opening_task, 5)
            recompute.assert_not_called()

        events = []
        while not opener[1].empty():
            events.append(opener[1].get_nowait())
        self.assertEqual(events[0]["event"], "project.state")
        open_event = next(e for e in events if e["event"] == "project.open_updated")
        reopened = restarted_server.active_project
        self.assertEqual(
            open_event["payload"],
            {
                "open_id": open_id,
                "status": "completed",
                "project_id": str(reopened.project_id),
            },
        )
        # 广播先于打开完成通知，所有连接都能同步恢复后的项目
        self.assertEqual(peer[1].get_nowait()["event"], "project.state")
        self.assertEqual(reopened.disk_project.project_id, disk_id)
        self.assertNotEqual(reopened.project_id, old_runtime_id)
        self.assertEqual(reopened.source_bytes, self.png16_bytes)
        self.assertEqual(reopened.editor.snapshot, expected_snapshot)
        self.assertEqual(reopened.editor.snapshot.current_parameters.red_gain, 1.15)
        self.assertEqual(reopened.editor.snapshot.current_parameters.saturation, 0.0)
        self.assertEqual(reopened._suggestion_metadata.generated_at, generated_at)
        self.assertIsNone(restarted_server._opening_task)

        redone = restarted_server.apply_edit(
            ParameterEditor.redo,
            opener[0],
            reopened.project_id,
            RevisionRequest(expected_revision=expected_snapshot.revision),
        )
        self.assertEqual(redone.current_parameters.exposure, 0.4)
        await restarted_server.close()

    async def test_open_current_project_keeps_state_without_reload(self) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        initial = project.create_file("当前项")
        project.disk_project = server.storage.create_project(
            initial, project.source_bytes
        )
        client = self._connect(app)
        with (
            patch.object(server.storage, "load_project") as load_disk,
            patch.object(ImageProject, "from_file") as restore,
        ):
            response = await self._request(
                app,
                client,
                "project.open",
                disk_project_id=str(initial.project_id),
            )
            load_disk.assert_not_called()
            restore.assert_not_called()
        self.assertTrue(response["success"], response)
        self.assertEqual(
            response["payload"],
            {"status": "already_open", "project_id": str(project.project_id)},
        )
        self.assertIs(server.active_project, project)
        self.assertIsNone(server._opening_task)
        self.assertTrue(client[1].empty())
        await server.close()

    async def test_open_shares_slot_with_import_and_export(self) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        first = old.create_file("项目一")
        old.disk_project = server.storage.create_project(first, old.source_bytes)
        second_project = ImageProject(self.png16_bytes)
        second = second_project.create_file("项目二")
        server.storage.create_project(second, second_project.source_bytes)

        client = self._connect(app)
        remote = self._connect(app, "192.0.2.1")
        denied = await self._request(
            app, remote, "project.open", disk_project_id=str(second.project_id)
        )
        self.assertEqual(denied["code"], "FORBIDDEN")
        for bad_id in (None, 123, "not-a-uuid"):
            bad = await self._request(
                app, client, "project.open", disk_project_id=bad_id
            )
            self.assertEqual(bad["code"], "INVALID_PARAMS")

        entered, release = threading.Event(), threading.Event()
        load = server.storage.load_project

        def blocking_load(disk_id):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return load(disk_id)

        with patch.object(server.storage, "load_project", blocking_load):
            try:
                accepted = await self._request(
                    app,
                    client,
                    "project.open",
                    disk_project_id=str(second.project_id),
                )
                self.assertEqual(accepted["payload"]["status"], "accepted")
                task = server._opening_task
                # 受理后立即拒绝编辑旧项目及并发打开、导入、导出
                with self.assertRaises(PermissionError):
                    server.apply_edit(
                        ParameterEditor.commit,
                        client[0],
                        old.project_id,
                        ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}),
                    )
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                self.assertEqual(
                    (
                        await self._request(
                            app,
                            client,
                            "project.open",
                            disk_project_id=str(second.project_id),
                        )
                    )["code"],
                    "IMPORT_IN_PROGRESS",
                )
                self.assertEqual(
                    (await self._request(app, client, "import.prepare", size=1))[
                        "code"
                    ],
                    "IMPORT_IN_PROGRESS",
                )
                self.assertEqual(
                    (await self._request(app, client))["code"], "IMPORT_IN_PROGRESS"
                )
            finally:
                release.set()
            await asyncio.wait_for(task, 5)

        # 导出进行期间同样禁止打开其他项目
        export_started, export_release = threading.Event(), threading.Event()

        def blocking_render():
            export_started.set()
            export_release.wait(5)
            return b"png"

        with patch.object(exports.ExportJob, "render", side_effect=blocking_render):
            try:
                await self._request(app, client)
                self.assertTrue(await asyncio.to_thread(export_started.wait, 5))
                blocked = await self._request(
                    app,
                    client,
                    "project.open",
                    disk_project_id=str(first.project_id),
                )
                self.assertEqual(blocked["code"], "EXPORT_IN_PROGRESS")
            finally:
                export_release.set()
                if server.exports._worker:
                    await server.exports._worker
        await server.close()

    async def test_open_aborts_when_old_project_flush_fails_and_recovers(self) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        first = old.create_file("旧项目")
        old.disk_project = server.storage.create_project(first, old.source_bytes)
        other = ImageProject(self.png16_bytes)
        second = other.create_file("目标项目")
        server.storage.create_project(second, other.source_bytes)
        client = self._connect(app)

        server.apply_edit(
            ParameterEditor.commit,
            client[0],
            old.project_id,
            ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}),
        )
        with (
            self.assertLogs("prismtune.autosave"),
            patch.object(server.storage, "save_project", side_effect=OSError),
        ):
            response = await self._request(
                app, client, "project.open", disk_project_id=str(second.project_id)
            )
            self.assertEqual(response["payload"]["status"], "accepted")
            await asyncio.wait_for(server._opening_task, 5)

        self.assertIs(server.active_project, old)
        self.assertIsNone(server._opening_task)
        events = []
        while not client[1].empty():
            events.append(client[1].get_nowait())
        self.assertIn("project.save_failed", [e["event"] for e in events])
        open_event = next(e for e in events if e["event"] == "project.open_updated")
        self.assertEqual(open_event["payload"]["status"], "failed")
        self.assertEqual(open_event["payload"]["code"], "PROJECT_FLUSH_FAILED")

        latest = server.apply_edit(
            ParameterEditor.undo,
            client[0],
            old.project_id,
            RevisionRequest(expected_revision=1),
        )
        await server.close()
        self.assertEqual(
            server.storage.load_project(first.project_id)[0].parameters, latest
        )

    async def test_open_missing_or_corrupted_project_keeps_active_and_resumes_suggestions(
        self,
    ) -> None:
        app, old = await self._create_app_with_project()
        server = app.state.socket_server
        first = old.create_file("活动项")
        old.disk_project = server.storage.create_project(first, old.source_bytes)
        client = self._connect(app)

        # 不存在的项目返回 PROJECT_NOT_FOUND
        missing = await self._request(
            app, client, "project.open", disk_project_id=str(uuid4())
        )
        await asyncio.wait_for(server._opening_task, 5)
        missing_event = client[1].get_nowait()
        self.assertEqual(missing_event["event"], "project.open_updated")
        self.assertEqual(
            missing_event["payload"]["open_id"], missing["payload"]["open_id"]
        )
        self.assertEqual(missing_event["payload"]["code"], "PROJECT_NOT_FOUND")
        self.assertIs(server.active_project, old)

        # 目录存在但原图缺失返回 PROJECT_UNAVAILABLE，且失败后恢复被暂停的旧建议
        broken = ImageProject(self.png16_bytes)
        broken_file = broken.create_file("缺原图")
        server.storage.create_project(broken_file, broken.source_bytes)
        (self.root / str(broken_file.project_id) / broken_file.source_filename).unlink()

        previous = old.editor.snapshot.suggested_parameters
        updated = previous.model_copy(update={"gamma": 1.5})
        resume_compute, loading, release = (threading.Event() for _ in range(3))
        orig_load = server.storage.load_project

        def compute():
            if not resume_compute.wait(5):
                raise TimeoutError
            return updated

        def delayed_load(disk_id):
            loading.set()
            if not release.wait(5):
                raise TimeoutError
            return orig_load(disk_id)

        with (
            patch.object(old, "compute_suggestions", compute),
            patch.object(server.storage, "load_project", delayed_load),
        ):
            server.schedule_suggestions()
            computing = server._suggestion_task
            try:
                await self._request(
                    app,
                    client,
                    "project.open",
                    disk_project_id=str(broken_file.project_id),
                )
                task = server._opening_task
                self.assertTrue(await asyncio.to_thread(loading.wait, 5))
                resume_compute.set()
                await asyncio.wait_for(computing, 5)
                self.assertEqual(old.editor.snapshot.suggested_parameters, previous)
            finally:
                resume_compute.set()
                release.set()
            await asyncio.wait_for(task, 5)
            if server._suggestion_task:
                await asyncio.wait_for(server._suggestion_task, 5)

        open_event = next(
            e
            for e in [client[1].get_nowait() for _ in range(client[1].qsize())]
            if e["event"] == "project.open_updated"
        )
        self.assertEqual(open_event["payload"]["code"], "PROJECT_UNAVAILABLE")
        self.assertIs(server.active_project, old)
        self.assertIsNone(server._opening_task)
        self.assertEqual(old.editor.snapshot.suggested_parameters, updated)
        await server.close()

    async def test_close_waits_for_accepted_open_before_final_flush(self) -> None:
        app, _ = await self._create_app_with_project()
        server = app.state.socket_server
        target_project = ImageProject(self.png16_bytes)
        target_file = target_project.create_file("关闭前打开")
        server.storage.create_project(target_file, target_project.source_bytes)
        client = self._connect(app)

        entered, release = threading.Event(), threading.Event()
        orig_load = server.storage.load_project

        def blocking_load(disk_id):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return orig_load(disk_id)

        with patch.object(server.storage, "load_project", blocking_load):
            try:
                await self._request(
                    app,
                    client,
                    "project.open",
                    disk_project_id=str(target_file.project_id),
                )
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                closing = asyncio.create_task(server.close())
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
            finally:
                release.set()
            await asyncio.wait_for(closing, 5)

        self.assertEqual(
            server.active_project.disk_project.project_id, target_file.project_id
        )
        self.assertIsNone(server._opening_task)
        self.assertIsNone(server._suggestion_task)

    async def test_manual_save_flushes_immediately_without_mutating_edit_state(
        self,
    ) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        initial = project.create_file("立即保存")
        project.disk_project = server.storage.create_project(
            initial, project.source_bytes
        )
        client = self._connect(app)

        with patch.object(autosave_module, "_DEBOUNCE_SECONDS", 60.0):
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project.project_id,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.25}),
            )
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project.project_id,
                ParameterUpdate(expected_revision=1, parameters={"exposure": 0.5}),
            )
            before_save = server.apply_edit(
                ParameterEditor.undo,
                client[0],
                project.project_id,
                RevisionRequest(expected_revision=2),
            )
            old_runtime_id = project.project_id
            old_disk_id = project.disk_project.project_id

            response = await self._request(
                app,
                client,
                "project.save",
                project_id=str(old_runtime_id),
                expected_revision=before_save.revision,
            )

        self.assertTrue(response["success"], response)
        self.assertEqual(response["payload"], {"revision": before_save.revision})
        self.assertEqual(project.project_id, old_runtime_id)
        self.assertEqual(project.disk_project.project_id, old_disk_id)
        self.assertEqual(project.editor.snapshot, before_save)

        saved, raw_source = server.storage.load_project(old_disk_id)
        self.assertEqual(saved.parameters, before_save)
        self.assertEqual(raw_source, self.png16_bytes)
        self.assertGreaterEqual(saved.updated_at, initial.updated_at)
        state = await self._request(app, client, "project.get_state")
        self.assertEqual(
            state["payload"]["save"], {"status": "saved", "unresolved_error": None}
        )
        await server.close()

    async def test_manual_save_failures_preserve_state_and_allow_retry(self) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        initial = project.create_file("保存失败重试")
        project.disk_project = server.storage.create_project(
            initial, project.source_bytes
        )
        client = self._connect(app)

        server.apply_edit(
            ParameterEditor.commit,
            client[0],
            project.project_id,
            ParameterUpdate(expected_revision=0, parameters={"gamma": 1.15}),
        )

        # 捕获失败返回 SAVE_SNAPSHOT_FAILED，且不撤销内存修改
        with (
            self.assertLogs("prismtune.autosave", level="ERROR"),
            patch.object(project, "capture_file", side_effect=ValueError),
        ):
            failed_capture = await self._request(
                app,
                client,
                "project.save",
                project_id=str(project.project_id),
                expected_revision=1,
            )
        self.assertEqual(failed_capture["code"], "SAVE_SNAPSHOT_FAILED")
        self.assertEqual(project.editor.snapshot.current_parameters.gamma, 1.15)

        # 磁盘 PermissionError 必须映射为 SAVE_FAILED，不得误报 FORBIDDEN
        with (
            self.assertLogs("prismtune.autosave", level="ERROR"),
            patch.object(
                server.storage,
                "save_project",
                side_effect=PermissionError("磁盘只读"),
            ),
        ):
            failed_write = await self._request(
                app,
                client,
                "project.save",
                project_id=str(project.project_id),
                expected_revision=1,
            )
        self.assertEqual(failed_write["code"], "SAVE_FAILED")

        # 目录同步失败返回 SAVE_DURABILITY_UNCONFIRMED，同时文件已发布
        with (
            self.assertLogs("prismtune.autosave", level="ERROR"),
            patch(
                "prismtune.project_storage._confirm_publication",
                side_effect=ProjectDurabilityError("目录同步失败"),
            ),
        ):
            durability = await self._request(
                app,
                client,
                "project.save",
                project_id=str(project.project_id),
                expected_revision=1,
            )
        self.assertEqual(durability["code"], "SAVE_DURABILITY_UNCONFIRMED")

        # 失败后继续编辑并重试保存，磁盘应写入最新快照并清除未解决错误
        latest = server.apply_edit(
            ParameterEditor.commit,
            client[0],
            project.project_id,
            ParameterUpdate(expected_revision=1, parameters={"gamma": 1.45}),
        )
        retried = await self._request(
            app,
            client,
            "project.save",
            project_id=str(project.project_id),
            expected_revision=latest.revision,
        )
        self.assertTrue(retried["success"], retried)
        self.assertEqual(
            server.storage.load_project(initial.project_id)[0].parameters, latest
        )
        state = await self._request(app, client, "project.get_state")
        self.assertEqual(
            state["payload"]["save"], {"status": "saved", "unresolved_error": None}
        )
        await server.close()

    async def test_manual_save_permissions_validation_and_switch_guard(self) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        local = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        # 未绑定磁盘的内存项目拒绝手动保存
        unbound = await self._request(
            app,
            local,
            "project.save",
            project_id=str(project.project_id),
            expected_revision=0,
        )
        self.assertEqual(unbound["code"], "PROJECT_NOT_BOUND")

        initial = project.create_file("权限校验")
        project.disk_project = server.storage.create_project(
            initial, project.source_bytes
        )
        other = ImageProject(self.png16_bytes)
        other_file = other.create_file("切换目标")
        server.storage.create_project(other_file, other.source_bytes)

        self.assertEqual(
            (
                await self._request(
                    app,
                    remote,
                    "project.save",
                    project_id=str(project.project_id),
                    expected_revision=0,
                )
            )["code"],
            "FORBIDDEN",
        )
        self.assertEqual(
            (
                await self._request(
                    app,
                    local,
                    "project.save",
                    project_id=str(uuid4()),
                    expected_revision=0,
                )
            )["code"],
            "PROJECT_CHANGED",
        )
        conflict = await self._request(
            app,
            local,
            "project.save",
            project_id=str(project.project_id),
            expected_revision=1,
        )
        self.assertEqual(conflict["code"], "REVISION_CONFLICT")
        self.assertEqual(conflict["payload"], {"revision": 0})
        self.assertEqual(
            (
                await self._request(
                    app,
                    local,
                    "project.save",
                    project_id=str(project.project_id),
                    expected_revision=True,
                )
            )["code"],
            "INVALID_PARAMS",
        )

        # 项目处于切换保护期间拒绝手动保存
        entered, release = threading.Event(), threading.Event()
        orig_load = server.storage.load_project

        def blocking_load(disk_id):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return orig_load(disk_id)

        with patch.object(server.storage, "load_project", blocking_load):
            try:
                await self._request(
                    app,
                    local,
                    "project.open",
                    disk_project_id=str(other_file.project_id),
                )
                task = server._opening_task
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                blocked = await self._request(
                    app,
                    local,
                    "project.save",
                    project_id=str(project.project_id),
                    expected_revision=0,
                )
                self.assertEqual(blocked["code"], "FORBIDDEN")
            finally:
                release.set()
            await asyncio.wait_for(task, 5)
        await server.close()

    async def test_manual_save_allows_concurrent_edits_disconnect_and_open(
        self,
    ) -> None:
        app, project = await self._create_app_with_project()
        server = app.state.socket_server
        initial = project.create_file("并发保存")
        project.disk_project = server.storage.create_project(
            initial, project.source_bytes
        )
        other = ImageProject(self.png16_bytes)
        other_file = other.create_file("切入项目")
        server.storage.create_project(other_file, other.source_bytes)
        client = self._connect(app)

        loop = asyncio.get_running_loop()
        entered = [asyncio.Event(), asyncio.Event(), asyncio.Event()]
        release = [threading.Event(), threading.Event(), threading.Event()]
        writes: list[float] = []
        orig_save = server.storage.save_project

        def controlled_save(file):
            idx = len(writes)
            writes.append(file.parameters.current_parameters.gamma)
            if idx < len(entered):
                loop.call_soon_threadsafe(entered[idx].set)
                if not release[idx].wait(5):
                    raise TimeoutError("未放行写入")
            orig_save(file)

        with patch.object(server.storage, "save_project", controlled_save):
            try:
                edit_b = server.apply_edit(
                    ParameterEditor.commit,
                    client[0],
                    project.project_id,
                    ParameterUpdate(expected_revision=0, parameters={"gamma": 1.1}),
                )
                save_b = asyncio.create_task(
                    self._request(
                        app,
                        client,
                        "project.save",
                        project_id=str(project.project_id),
                        expected_revision=edit_b.revision,
                    )
                )
                await asyncio.wait_for(entered[0].wait(), 5)

                # B 正在写盘时，同一连接发起的新编辑 C 立即成功并排队接续保存
                edit_c = await self._request(
                    app,
                    client,
                    "parameters.set",
                    project_id=str(project.project_id),
                    expected_revision=edit_b.revision,
                    parameters={"gamma": 1.3},
                )
                self.assertTrue(edit_c["success"], edit_c)
                self.assertEqual(edit_c["payload"]["revision"], 2)

                # B 落盘后手动保存立即返回，同时 C 仍在继续写入
                release[0].set()
                await asyncio.wait_for(entered[1].wait(), 5)
                save_b_res = await asyncio.wait_for(save_b, 5)
                self.assertTrue(save_b_res["success"], save_b_res)
                self.assertEqual(save_b_res["payload"], {"revision": edit_b.revision})
                self.assertEqual(server.autosave.status, "saving")
                release[1].set()
                await server.autosave.flush()
                self.assertEqual(
                    server.storage.load_project(initial.project_id)[
                        0
                    ].parameters.current_parameters.gamma,
                    1.3,
                )

                # 已受理的手动保存在客户端断线和打开新项目时仍会完成落盘
                edit_d = server.apply_edit(
                    ParameterEditor.commit,
                    client[0],
                    project.project_id,
                    ParameterUpdate(expected_revision=2, parameters={"gamma": 1.6}),
                )
                cancelled_waiter = asyncio.create_task(
                    self._request(
                        app,
                        client,
                        "project.save",
                        project_id=str(project.project_id),
                        expected_revision=edit_d.revision,
                    )
                )
                await asyncio.wait_for(entered[2].wait(), 5)
                cancelled_waiter.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await cancelled_waiter
                server.connections.discard(client[0])

                opener = self._connect(app)
                open_res = await self._request(
                    app,
                    opener,
                    "project.open",
                    disk_project_id=str(other_file.project_id),
                )
                self.assertEqual(open_res["payload"]["status"], "accepted")
                open_task = server._opening_task
                release[2].set()
                await asyncio.wait_for(open_task, 5)
            finally:
                for gate in release:
                    gate.set()

        self.assertEqual(writes, [1.1, 1.3, 1.6])
        self.assertEqual(
            server.storage.load_project(initial.project_id)[
                0
            ].parameters.current_parameters.gamma,
            1.6,
        )
        self.assertEqual(
            server.active_project.disk_project.project_id, other_file.project_id
        )
        await server.close()


if __name__ == "__main__":
    unittest.main()
