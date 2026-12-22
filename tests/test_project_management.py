"""同源导入恢复、覆盖项目与项目库重命名删除测试"""

import asyncio
import threading
import unittest
from hashlib import sha256
from unittest.mock import patch
from uuid import uuid4

from prismtune import app as app_module
from prismtune import project_storage
from prismtune.editor import ParameterEditor
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.project_storage import ProjectDurabilityError
from tests.app_helpers import AppTestCase, make_png16_bytes


class ProjectManagementTests(AppTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.other_png_bytes, _ = make_png16_bytes(120, 90)

    async def _next_event(self, client, name: str) -> dict:
        while True:
            event = await asyncio.wait_for(client[1].get(), 5)
            if event["event"] == name:
                return event

    async def _upload_to_naming(self, app, client, data: bytes | None = None) -> dict:
        payload_bytes = self.png16_bytes if data is None else data
        prepare = await self._request(
            app, client, "import.prepare", size=len(payload_bytes)
        )
        self.assertTrue(prepare["success"], prepare)
        import_id = prepare["payload"]["import_id"]
        status = await self._upload(app, f"/api/imports/{import_id}", payload_bytes)
        self.assertEqual(status, 202)
        event = await self._next_event(client, "import.updated")
        self.assertEqual(event["payload"]["status"], "awaiting_name")
        return event["payload"]

    async def _create_named_project(
        self, app, client, name: str, data: bytes | None = None
    ) -> dict:
        prompt = await self._upload_to_naming(app, client, data)
        confirm = await self._request(
            app,
            client,
            "import.confirm",
            import_id=prompt["import_id"],
            name=name,
        )
        self.assertTrue(confirm["success"], confirm)
        completed = await self._next_event(client, "import.updated")
        self.assertEqual(completed["payload"]["status"], "completed", completed)
        server = app.state.socket_server
        if server._suggestion_task is not None:
            await server._suggestion_task
        await server.autosave.flush()
        return completed["payload"]

    async def test_duplicate_source_detection_and_independent_create(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        local = self._connect(app)
        peer = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, local, "校园晚霞")
            project_a = server.active_project
            assert project_a is not None and project_a.disk_project is not None
            disk_a = project_a.disk_project.project_id
            runtime_a = project_a.project_id

            server.apply_edit(
                ParameterEditor.commit,
                local[0],
                project_a.project_id,
                ParameterUpdate(
                    expected_revision=0, parameters={"gamma": 1.35, "saturation": 0.0}
                ),
            )
            await server.autosave.flush()

            # 不同原图字节不得误判为同源项目
            other_prompt = await self._upload_to_naming(
                app, local, self.other_png_bytes
            )
            self.assertEqual(other_prompt["matching_count"], 0)
            self.assertEqual(other_prompt["matches"], [])
            cancel = await self._request(
                app, local, "import.cancel", import_id=other_prompt["import_id"]
            )
            self.assertTrue(cancel["success"], cancel)
            cancelled = await self._next_event(local, "import.updated")
            self.assertEqual(cancelled["payload"]["status"], "cancelled")

            # 清空此前事件，验证同源匹配及另存新建后的独立身份与多端通知权限
            while not peer[1].empty():
                peer[1].get_nowait()
            while not remote[1].empty():
                remote[1].get_nowait()

            dup_prompt = await self._upload_to_naming(app, local, self.png16_bytes)
            self.assertEqual(dup_prompt["matching_count"], 1)
            self.assertEqual(len(dup_prompt["matches"]), 1)
            self.assertEqual(dup_prompt["matches"][0]["project_id"], str(disk_a))
            self.assertEqual(dup_prompt["active_project_id"], str(disk_a))

            confirm = await self._request(
                app,
                local,
                "import.confirm",
                import_id=dup_prompt["import_id"],
                name="晚霞冷调",
            )
            self.assertTrue(confirm["success"], confirm)
            completed = await self._next_event(local, "import.updated")
            self.assertEqual(completed["payload"]["status"], "completed")
            if server._suggestion_task is not None:
                await server._suggestion_task
            await server.autosave.flush()

            project_b = server.active_project
            assert project_b is not None and project_b.disk_project is not None
            self.assertNotEqual(project_b.disk_project.project_id, disk_a)
            self.assertNotEqual(project_b.project_id, runtime_a)
            self.assertEqual(project_b.editor.snapshot.current_parameters.gamma, 1.0)
            self.assertEqual(
                project_b.editor.snapshot.current_parameters.saturation, 1.0
            )
            self.assertEqual(len(project_b.editor.snapshot.history.entries), 0)

            saved_a, _ = server.storage.load_project(disk_a)
            self.assertEqual(saved_a.parameters.current_parameters.gamma, 1.35)
            self.assertEqual(saved_a.parameters.current_parameters.saturation, 0.0)

            peer_notice = await self._next_event(peer, "project.library_updated")
            self.assertEqual(peer_notice["payload"], {})
            if server._notifications:
                await asyncio.gather(*server._notifications)
            remote_events = []
            while not remote[1].empty():
                remote_events.append(remote[1].get_nowait()["event"])
            self.assertNotIn("project.library_updated", remote_events)

    async def test_restore_same_source_reuses_import_slot_and_preserves_old_on_failure(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, client, "原版项目")
            project_a = server.active_project
            assert project_a is not None and project_a.disk_project is not None
            disk_a = project_a.disk_project.project_id
            runtime_a = project_a.project_id
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project_a.project_id,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.35}),
            )
            await server.autosave.flush()

            await self._create_named_project(app, client, "新分身")
            project_b = server.active_project
            assert project_b is not None and project_b.disk_project is not None
            disk_b = project_b.disk_project.project_id
            # 对 B 留下尚未自动落盘的修改，验证恢复 A 前自动排空旧项目
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project_b.project_id,
                ParameterUpdate(expected_revision=0, parameters={"exposure": 0.5}),
            )

            prompt = await self._upload_to_naming(app, client, self.png16_bytes)
            self.assertEqual(prompt["matching_count"], 2)
            self.assertEqual(prompt["active_project_id"], str(disk_b))
            match_ids = {item["project_id"] for item in prompt["matches"]}
            self.assertEqual(match_ids, {str(disk_a), str(disk_b)})

            restore = await self._request(
                app,
                client,
                "import.restore",
                import_id=prompt["import_id"],
                disk_project_id=str(disk_a),
            )
            self.assertTrue(restore["success"], restore)
            completed = await self._next_event(client, "import.updated")
            self.assertEqual(completed["payload"]["status"], "completed")
            self.assertNotIn("already_open", completed["payload"])
            self.assertFalse(server._import_busy)

            restored_a = server.active_project
            assert restored_a is not None and restored_a.disk_project is not None
            self.assertEqual(restored_a.disk_project.project_id, disk_a)
            self.assertNotEqual(restored_a.project_id, runtime_a)
            self.assertEqual(restored_a.editor.snapshot.current_parameters.gamma, 1.35)
            self.assertEqual(len(restored_a.editor.snapshot.history.entries), 1)
            self.assertIsNotNone(restored_a.editor.snapshot.suggested_parameters)

            # 旧项目 B 在切换前已安全落盘
            saved_b, _ = server.storage.load_project(disk_b)
            self.assertEqual(saved_b.parameters.current_parameters.exposure, 0.5)

            # 磁盘原图核验失败时必须保留当前活动项目并恢复可编辑状态
            fail_prompt = await self._upload_to_naming(app, client, self.png16_bytes)
            with patch.object(
                server.storage, "load_project", side_effect=ValueError("原图摘要不匹配")
            ):
                restore_fail = await self._request(
                    app,
                    client,
                    "import.restore",
                    import_id=fail_prompt["import_id"],
                    disk_project_id=str(disk_b),
                )
                self.assertTrue(restore_fail["success"], restore_fail)
                failed = await self._next_event(client, "import.updated")
            self.assertEqual(failed["payload"]["status"], "failed")
            self.assertEqual(failed["payload"]["code"], "PROJECT_UNAVAILABLE")
            self.assertIs(server.active_project, restored_a)
            self.assertFalse(server._import_busy)
            edited = server.apply_edit(
                ParameterEditor.commit,
                client[0],
                restored_a.project_id,
                ParameterUpdate(
                    expected_revision=restored_a.editor.snapshot.revision,
                    parameters={"contrast": 0.3},
                ),
            )
            self.assertEqual(edited.current_parameters.contrast, 0.3)

    async def test_restore_active_same_source_preserves_memory_state_and_updated_at(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, client, "当前活动项目")
            project = server.active_project
            assert project is not None and project.disk_project is not None
            disk_id = project.disk_project.project_id
            runtime_id = project.project_id
            before_saved, _ = server.storage.load_project(disk_id)
            before_updated_at = before_saved.updated_at

            # 保留未落盘修改，验证恢复当前项目不重载也不覆盖内存状态
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project.project_id,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.45}),
            )

            prompt = await self._upload_to_naming(app, client, self.png16_bytes)
            with patch.object(
                server.storage, "load_project", side_effect=AssertionError("不应重载")
            ):
                restore = await self._request(
                    app,
                    client,
                    "import.restore",
                    import_id=prompt["import_id"],
                    disk_project_id=str(disk_id),
                )
                self.assertTrue(restore["success"], restore)
                completed = await self._next_event(client, "import.updated")

            self.assertEqual(completed["payload"]["status"], "completed")
            self.assertTrue(completed["payload"]["already_open"])
            self.assertEqual(completed["payload"]["project_id"], str(runtime_id))
            self.assertIs(server.active_project, project)
            self.assertEqual(project.editor.snapshot.current_parameters.gamma, 1.45)
            self.assertFalse(server._import_busy)

            after_saved, _ = server.storage.load_project(disk_id)
            self.assertEqual(after_saved.updated_at, before_updated_at)

    async def test_restore_rejects_forged_target_unauthorized_and_expired(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        owner = self._connect(app)
        other_local = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        async with app.router.lifespan_context(app):
            await self._create_named_project(
                app, owner, "不同原图", self.other_png_bytes
            )
            other_project = server.active_project
            assert other_project is not None and other_project.disk_project is not None
            other_disk_id = other_project.disk_project.project_id

            prompt = await self._upload_to_naming(app, owner, self.png16_bytes)
            import_id = prompt["import_id"]

            # 伪造非同源磁盘标识必须拒绝，且保留当前等待供用户继续选择
            mismatch = await self._request(
                app,
                owner,
                "import.restore",
                import_id=import_id,
                disk_project_id=str(other_disk_id),
            )
            self.assertFalse(mismatch["success"])
            self.assertEqual(mismatch["code"], "SOURCE_MISMATCH")

            missing = await self._request(
                app,
                owner,
                "import.restore",
                import_id=import_id,
                disk_project_id=str(uuid4()),
            )
            self.assertFalse(missing["success"])
            self.assertEqual(missing["code"], "PROJECT_NOT_FOUND")

            wrong_owner = await self._request(
                app,
                other_local,
                "import.restore",
                import_id=import_id,
                disk_project_id=str(other_disk_id),
            )
            self.assertFalse(wrong_owner["success"])
            self.assertEqual(wrong_owner["code"], "FORBIDDEN")

            remote_resp = await self._request(
                app,
                remote,
                "import.restore",
                import_id=import_id,
                disk_project_id=str(other_disk_id),
            )
            self.assertFalse(remote_resp["success"])
            self.assertEqual(remote_resp["code"], "FORBIDDEN")

            cancel = await self._request(
                app, owner, "import.cancel", import_id=import_id
            )
            self.assertTrue(cancel["success"], cancel)
            cancelled = await self._next_event(owner, "import.updated")
            self.assertEqual(cancelled["payload"]["status"], "cancelled")

            expired = await self._request(
                app,
                owner,
                "import.restore",
                import_id=import_id,
                disk_project_id=str(other_disk_id),
            )
            self.assertFalse(expired["success"])
            self.assertEqual(expired["code"], "IMPORT_EXPIRED")

    async def test_overwrite_non_active_preserves_identity_and_resets_editing_state(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        local = self._connect(app)
        peer = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, local, "校园晚霞")
            project_a = server.active_project
            assert project_a is not None and project_a.disk_project is not None
            disk_a = project_a.disk_project.project_id
            runtime_a = project_a.project_id
            server.apply_edit(
                ParameterEditor.commit,
                local[0],
                project_a.project_id,
                ParameterUpdate(
                    expected_revision=0, parameters={"gamma": 1.35, "saturation": 0.0}
                ),
            )
            await server.autosave.flush()
            before_a, before_bytes = server.storage.load_project(disk_a)

            await self._create_named_project(app, local, "晚霞分身")
            project_b = server.active_project
            assert project_b is not None and project_b.disk_project is not None
            disk_b = project_b.disk_project.project_id
            # B 保留尚未自动落盘的编辑，验证覆盖 A 前先安全排空 B
            server.apply_edit(
                ParameterEditor.commit,
                local[0],
                project_b.project_id,
                ParameterUpdate(expected_revision=0, parameters={"exposure": 0.4}),
            )

            while not peer[1].empty():
                peer[1].get_nowait()
            while not remote[1].empty():
                remote[1].get_nowait()

            prompt = await self._upload_to_naming(app, local, self.png16_bytes)
            overwrite = await self._request(
                app,
                local,
                "import.overwrite",
                import_id=prompt["import_id"],
                disk_project_id=str(disk_a),
            )
            self.assertTrue(overwrite["success"], overwrite)
            completed = await self._next_event(local, "import.updated")
            self.assertEqual(completed["payload"]["status"], "completed")
            if server._suggestion_task is not None:
                await server._suggestion_task
            await server.autosave.flush()

            after_project = server.active_project
            assert after_project is not None and after_project.disk_project is not None
            self.assertEqual(after_project.disk_project.project_id, disk_a)
            self.assertEqual(after_project.disk_project.name, "校园晚霞")
            self.assertEqual(after_project.disk_project.created_at, before_a.created_at)
            self.assertNotEqual(after_project.project_id, runtime_a)
            self.assertEqual(after_project.editor.snapshot.revision, 0)
            self.assertEqual(after_project.editor.snapshot.history.entries, ())
            self.assertEqual(
                after_project.editor.snapshot.current_parameters.gamma, 1.0
            )
            self.assertEqual(
                after_project.editor.snapshot.current_parameters.saturation, 1.0
            )
            self.assertIsNotNone(after_project.editor.snapshot.suggested_parameters)

            after_a, after_bytes = server.storage.load_project(disk_a)
            self.assertEqual(after_a.project_id, disk_a)
            self.assertEqual(after_a.name, "校园晚霞")
            self.assertEqual(after_a.created_at, before_a.created_at)
            self.assertGreaterEqual(after_a.updated_at, before_a.updated_at)
            self.assertEqual(after_bytes, before_bytes)
            self.assertEqual(
                sha256(after_bytes).hexdigest(), before_a.source_image.sha256
            )
            self.assertEqual(after_a.parameters.history.entries, ())
            self.assertEqual(after_a.parameters.current_parameters.gamma, 1.0)

            saved_b, _ = server.storage.load_project(disk_b)
            self.assertEqual(saved_b.parameters.current_parameters.exposure, 0.4)
            self.assertEqual(len(server.storage.list_projects().projects), 2)

            peer_notice = await self._next_event(peer, "project.library_updated")
            self.assertEqual(peer_notice["payload"], {})
            if server._notifications:
                await asyncio.gather(*server._notifications)
            remote_events = []
            while not remote[1].empty():
                remote_events.append(remote[1].get_nowait()["event"])
            self.assertNotIn("project.library_updated", remote_events)

    async def test_overwrite_active_drains_in_flight_autosave_before_publishing(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, client, "当前被覆盖项目")
            old_project = server.active_project
            assert old_project is not None and old_project.disk_project is not None
            disk_id = old_project.disk_project.project_id
            old_runtime_id = old_project.project_id

            entered_old_save = threading.Event()
            release_old_save = threading.Event()
            original_save = server.storage.save_project
            calls = 0

            def gated_save(project_file):
                nonlocal calls
                calls += 1
                if calls == 1:
                    entered_old_save.set()
                    release_old_save.wait(timeout=5)
                return original_save(project_file)

            with patch.object(server.storage, "save_project", side_effect=gated_save):
                server.apply_edit(
                    ParameterEditor.commit,
                    client[0],
                    old_project.project_id,
                    ParameterUpdate(expected_revision=0, parameters={"gamma": 1.3}),
                )
                # 触发在途自动保存并等待其进入工作线程
                old_flush = server.autosave.start_flush()
                await asyncio.to_thread(entered_old_save.wait, 5)

                prompt = await self._upload_to_naming(app, client, self.png16_bytes)
                overwrite = await self._request(
                    app,
                    client,
                    "import.overwrite",
                    import_id=prompt["import_id"],
                    disk_project_id=str(disk_id),
                )
                self.assertTrue(overwrite["success"], overwrite)

                # 受理覆盖后同步锁定旧活动项目，禁止继续提交编辑
                with self.assertRaises(PermissionError):
                    server.apply_edit(
                        ParameterEditor.commit,
                        client[0],
                        old_project.project_id,
                        ParameterUpdate(
                            expected_revision=1, parameters={"exposure": 0.2}
                        ),
                    )
                await asyncio.sleep(0.05)
                # 旧写入未放行前，覆盖发布不会抢先写入
                self.assertEqual(calls, 1)

                release_old_save.set()
                await old_flush
                completed = await self._next_event(client, "import.updated")
                self.assertEqual(completed["payload"]["status"], "completed")

            if server._suggestion_task is not None:
                await server._suggestion_task
            await server.autosave.flush()

            active = server.active_project
            assert active is not None and active.disk_project is not None
            self.assertEqual(active.disk_project.project_id, disk_id)
            self.assertNotEqual(active.project_id, old_runtime_id)
            reloaded, _ = server.storage.load_project(disk_id)
            self.assertEqual(reloaded.parameters.current_parameters.gamma, 1.0)
            self.assertEqual(reloaded.parameters.history.entries, ())

    async def test_overwrite_flush_or_load_failure_preserves_original_project(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, client, "受保护项目")
            project = server.active_project
            assert project is not None and project.disk_project is not None
            disk_id = project.disk_project.project_id
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project.project_id,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.25}),
            )

            # 旧项目刷新失败时取消覆盖，旧项目仍保持可编辑与可重试保存
            prompt = await self._upload_to_naming(app, client, self.png16_bytes)
            with (
                self.assertLogs("prismtune.autosave", level="ERROR"),
                patch.object(
                    server.storage, "save_project", side_effect=OSError("磁盘已满")
                ),
            ):
                resp = await self._request(
                    app,
                    client,
                    "import.overwrite",
                    import_id=prompt["import_id"],
                    disk_project_id=str(disk_id),
                )
                self.assertTrue(resp["success"], resp)
                failed = await self._next_event(client, "import.updated")
            self.assertEqual(failed["payload"]["status"], "failed")
            self.assertEqual(failed["payload"]["code"], "PROJECT_FLUSH_FAILED")
            self.assertIs(server.active_project, project)
            self.assertFalse(server._import_busy)
            await server.autosave.flush()
            saved, _ = server.storage.load_project(disk_id)
            self.assertEqual(saved.parameters.current_parameters.gamma, 1.25)

            # 发布前读取目标失败时原磁盘内容与活动项目均不受损
            prompt2 = await self._upload_to_naming(app, client, self.png16_bytes)
            with patch.object(
                server.storage, "load_project", side_effect=ValueError("原图损坏")
            ):
                resp2 = await self._request(
                    app,
                    client,
                    "import.overwrite",
                    import_id=prompt2["import_id"],
                    disk_project_id=str(disk_id),
                )
                self.assertTrue(resp2["success"], resp2)
                failed2 = await self._next_event(client, "import.updated")
            self.assertEqual(failed2["payload"]["status"], "failed")
            self.assertEqual(failed2["payload"]["code"], "PROJECT_OVERWRITE_FAILED")
            self.assertIs(server.active_project, project)
            reloaded, _ = server.storage.load_project(disk_id)
            self.assertEqual(reloaded.parameters.current_parameters.gamma, 1.25)
            edited = server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project.project_id,
                ParameterUpdate(
                    expected_revision=project.editor.snapshot.revision,
                    parameters={"exposure": 0.3},
                ),
            )
            self.assertEqual(edited.current_parameters.exposure, 0.3)

    async def test_overwrite_durability_error_verifies_or_unbinds_active_session(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, client, "持久性覆盖")
            project = server.active_project
            assert project is not None and project.disk_project is not None
            disk_id = project.disk_project.project_id
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                project.project_id,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.4}),
            )
            await server.autosave.flush()

            # 情形 1：发布成功但目录同步失败，重新读取核验一致后完成激活并带警告
            original_save = server.storage.save_project

            def save_then_durability(project_file):
                original_save(project_file)
                raise ProjectDurabilityError("目录同步失败")

            prompt = await self._upload_to_naming(app, client, self.png16_bytes)
            with patch.object(
                server.storage, "save_project", side_effect=save_then_durability
            ):
                resp = await self._request(
                    app,
                    client,
                    "import.overwrite",
                    import_id=prompt["import_id"],
                    disk_project_id=str(disk_id),
                )
                self.assertTrue(resp["success"], resp)
                completed = await self._next_event(client, "import.updated")
            self.assertEqual(completed["payload"]["status"], "completed")
            self.assertEqual(
                completed["payload"]["warning"]["code"],
                "OVERWRITE_DURABILITY_UNCONFIRMED",
            )
            if server._suggestion_task is not None:
                await server._suggestion_task
            await server.autosave.flush()

            # 情形 2：覆盖当前活动项目已发布但核验失败，必须解绑旧会话避免旧历史写回磁盘
            active = server.active_project
            assert active is not None and active.disk_project is not None
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                active.project_id,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.6}),
            )
            await server.autosave.flush()

            original_load = server.storage.load_project
            load_calls = 0

            def fail_second_load(pid):
                nonlocal load_calls
                load_calls += 1
                if load_calls == 2:
                    raise OSError("二次核验读取失败")
                return original_load(pid)

            prompt2 = await self._upload_to_naming(app, client, self.png16_bytes)
            with (
                self.assertLogs("prismtune.socket", level="ERROR"),
                patch.object(
                    server.storage, "save_project", side_effect=save_then_durability
                ),
                patch.object(
                    server.storage, "load_project", side_effect=fail_second_load
                ),
            ):
                resp2 = await self._request(
                    app,
                    client,
                    "import.overwrite",
                    import_id=prompt2["import_id"],
                    disk_project_id=str(disk_id),
                )
                self.assertTrue(resp2["success"], resp2)
                failed = await self._next_event(client, "import.updated")

            self.assertEqual(failed["payload"]["status"], "failed")
            self.assertEqual(failed["payload"]["code"], "PROJECT_BIND_FAILED")
            self.assertEqual(
                failed["payload"]["warning"]["code"],
                "OVERWRITE_DURABILITY_UNCONFIRMED",
            )
            self.assertIs(server.active_project, active)
            self.assertIsNone(active.disk_project)
            state = await self._request(app, client, "project.get_state")
            self.assertIsNone(state["payload"]["save"])

            # 继续编辑已解绑的旧内存会话不得把旧历史写回已覆盖的磁盘项目
            server.apply_edit(
                ParameterEditor.commit,
                client[0],
                active.project_id,
                ParameterUpdate(
                    expected_revision=active.editor.snapshot.revision,
                    parameters={"exposure": 0.7},
                ),
            )
            await server.autosave.flush()
            disk_file, _ = server.storage.load_project(disk_id)
            self.assertEqual(disk_file.parameters.current_parameters.gamma, 1.0)
            self.assertEqual(disk_file.parameters.current_parameters.exposure, 0.0)

    async def test_overwrite_rejects_mismatched_renamed_expired_and_unauthorized(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        owner = self._connect(app)
        other_local = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, owner, "目标同源", self.png16_bytes)
            same_project = server.active_project
            assert same_project is not None and same_project.disk_project is not None
            same_disk_id = same_project.disk_project.project_id

            await self._create_named_project(
                app, owner, "非同源图", self.other_png_bytes
            )
            other_project = server.active_project
            assert other_project is not None and other_project.disk_project is not None
            other_disk_id = other_project.disk_project.project_id

            prompt = await self._upload_to_naming(app, owner, self.png16_bytes)
            import_id = prompt["import_id"]

            mismatch = await self._request(
                app,
                owner,
                "import.overwrite",
                import_id=import_id,
                disk_project_id=str(other_disk_id),
            )
            self.assertFalse(mismatch["success"])
            self.assertEqual(mismatch["code"], "SOURCE_MISMATCH")

            wrong_owner = await self._request(
                app,
                other_local,
                "import.overwrite",
                import_id=import_id,
                disk_project_id=str(same_disk_id),
            )
            self.assertFalse(wrong_owner["success"])
            self.assertEqual(wrong_owner["code"], "FORBIDDEN")

            remote_resp = await self._request(
                app,
                remote,
                "import.overwrite",
                import_id=import_id,
                disk_project_id=str(same_disk_id),
            )
            self.assertFalse(remote_resp["success"])
            self.assertEqual(remote_resp["code"], "FORBIDDEN")

            # 弹窗打开期间目标被改名后，不得静默覆盖
            server.storage.rename_project(same_disk_id, "已改名项目")
            changed = await self._request(
                app,
                owner,
                "import.overwrite",
                import_id=import_id,
                disk_project_id=str(same_disk_id),
            )
            self.assertFalse(changed["success"])
            self.assertEqual(changed["code"], "PROJECT_CHANGED")

            cancel = await self._request(
                app, owner, "import.cancel", import_id=import_id
            )
            self.assertTrue(cancel["success"], cancel)
            cancelled = await self._next_event(owner, "import.updated")
            self.assertEqual(cancelled["payload"]["status"], "cancelled")

            expired = await self._request(
                app,
                owner,
                "import.overwrite",
                import_id=import_id,
                disk_project_id=str(same_disk_id),
            )
            self.assertFalse(expired["success"])
            self.assertEqual(expired["code"], "IMPORT_EXPIRED")

    async def test_rename_active_project_preserves_session_and_late_autosave_keeps_new_name(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        local = self._connect(app)
        peer = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, local, "保留名")
            await self._create_named_project(app, local, "校园晚霞")
            project = server.active_project
            assert project is not None and project.disk_project is not None
            disk_id = project.disk_project.project_id
            runtime_id = project.project_id
            before_suggestions = project.editor.snapshot.suggested_parameters

            server.apply_edit(
                ParameterEditor.commit,
                local[0],
                project.project_id,
                ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}),
            )
            server.apply_edit(
                ParameterEditor.commit,
                local[0],
                project.project_id,
                ParameterUpdate(expected_revision=1, parameters={"gamma": 1.4}),
            )
            server.apply_edit(
                ParameterEditor.undo,
                local[0],
                project.project_id,
                RevisionRequest(expected_revision=2),
            )
            # 此时仍有未刷新的防抖快照（携带旧名称）和可重做分支
            before_revision = project.editor.snapshot.revision
            before_history = project.editor.snapshot.history

            while not peer[1].empty():
                peer[1].get_nowait()
            while not remote[1].empty():
                remote[1].get_nowait()

            conflict = await self._request(
                app,
                local,
                "project.rename",
                disk_project_id=str(disk_id),
                name="保留名",
            )
            self.assertFalse(conflict["success"])
            self.assertEqual(conflict["code"], "NAME_CONFLICT")

            invalid = await self._request(
                app,
                local,
                "project.rename",
                disk_project_id=str(disk_id),
                name="   ",
            )
            self.assertFalse(invalid["success"])
            self.assertEqual(invalid["code"], "INVALID_PARAMS")

            remote_resp = await self._request(
                app,
                remote,
                "project.rename",
                disk_project_id=str(disk_id),
                name="远端改名",
            )
            self.assertFalse(remote_resp["success"])
            self.assertEqual(remote_resp["code"], "FORBIDDEN")

            missing = await self._request(
                app,
                local,
                "project.rename",
                disk_project_id=str(uuid4()),
                name="不存在",
            )
            self.assertFalse(missing["success"])
            self.assertEqual(missing["code"], "PROJECT_NOT_FOUND")

            renamed = await self._request(
                app,
                local,
                "project.rename",
                disk_project_id=str(disk_id),
                name="晚霞终稿",
            )
            self.assertTrue(renamed["success"], renamed)
            self.assertEqual(renamed["payload"]["project"]["name"], "晚霞终稿")
            self.assertIs(server.active_project, project)
            self.assertEqual(project.project_id, runtime_id)
            self.assertEqual(project.disk_project.name, "晚霞终稿")
            self.assertEqual(project.editor.snapshot.revision, before_revision)
            self.assertEqual(project.editor.snapshot.history, before_history)
            self.assertEqual(
                project.editor.snapshot.suggested_parameters, before_suggestions
            )

            # 改名前已登记但尚未落盘的编辑快照刷新时必须保留新名称
            await server.autosave.flush()
            saved, _ = server.storage.load_project(disk_id)
            self.assertEqual(saved.name, "晚霞终稿")
            self.assertEqual(saved.parameters.current_parameters.gamma, 1.2)
            self.assertEqual(len(saved.parameters.history.entries), 2)
            self.assertEqual(saved.parameters.history.cursor, 1)

            # 重做分支仍完整可用
            redone = server.apply_edit(
                ParameterEditor.redo,
                local[0],
                project.project_id,
                RevisionRequest(expected_revision=before_revision),
            )
            self.assertEqual(redone.current_parameters.gamma, 1.4)

            peer_notice = await self._next_event(peer, "project.library_updated")
            self.assertEqual(peer_notice["payload"], {})
            if server._notifications:
                await asyncio.gather(*server._notifications)
            remote_events = []
            while not remote[1].empty():
                remote_events.append(remote[1].get_nowait()["event"])
            self.assertNotIn("project.library_updated", remote_events)

    async def test_rename_durability_error_reconciles_and_syncs_active_project(
        self,
    ) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client = self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, client, "原名")
            project = server.active_project
            assert project is not None and project.disk_project is not None
            disk_id = project.disk_project.project_id

            original_rename = server.storage.rename_project

            def rename_then_durability(pid, new_name):
                original_rename(pid, new_name)
                raise ProjectDurabilityError("目录同步失败")

            with patch.object(
                server.storage, "rename_project", side_effect=rename_then_durability
            ):
                resp = await self._request(
                    app,
                    client,
                    "project.rename",
                    disk_project_id=str(disk_id),
                    name="已改名但同步未确认",
                )
            self.assertTrue(resp["success"], resp)
            self.assertEqual(resp["payload"]["project"]["name"], "已改名但同步未确认")
            self.assertEqual(
                resp["payload"]["warning"]["code"], "RENAME_DURABILITY_UNCONFIRMED"
            )
            self.assertEqual(project.disk_project.name, "已改名但同步未确认")

            # 若实际未能落盘新名称，不得伪装成成功
            with patch.object(
                server.storage,
                "rename_project",
                side_effect=ProjectDurabilityError("未写入"),
            ):
                failed = await self._request(
                    app,
                    client,
                    "project.rename",
                    disk_project_id=str(disk_id),
                    name="不会生效的名称",
                )
            self.assertFalse(failed["success"])
            self.assertEqual(failed["code"], "RENAME_FAILED")

    async def test_delete_requires_the_name_confirmed_for_this_project(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        local, peer = self._connect(app), self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, local, "原稿")
            first = server.active_project
            assert first is not None and first.disk_project is not None
            target = first.disk_project.project_id
            await self._create_named_project(app, local, "另一版")
            second = server.active_project
            assert second is not None and second.disk_project is not None
            current = second.disk_project.project_id

            # 确认框打开后，另一标签页给目标改名并把旧名用于另一项目
            for disk_id, name in ((target, "终稿"), (current, "原稿")):
                renamed = await self._request(
                    app, peer, "project.rename", disk_project_id=str(disk_id), name=name
                )
                self.assertTrue(renamed["success"], renamed)

            stale = await self._request(
                app,
                local,
                "project.delete",
                disk_project_id=str(target),
                expected_name="原稿",
            )
            self.assertFalse(stale["success"], stale)
            self.assertEqual(stale["code"], "PROJECT_CHANGED")
            for fields in ({}, {"expected_name": " "}, {"expected_name": True}):
                with self.subTest(fields=fields):
                    invalid = await self._request(
                        app,
                        local,
                        "project.delete",
                        disk_project_id=str(target),
                        **fields,
                    )
                    self.assertEqual(invalid["code"], "INVALID_PARAMS")
            self.assertEqual(server.storage.load_project(target)[0].name, "终稿")
            self.assertEqual(server.storage.load_project(current)[0].name, "原稿")

            # 重新确认后仍能删除，原名称的现有使用者保持不变
            deleted = await self._request(
                app,
                local,
                "project.delete",
                disk_project_id=str(target),
                expected_name="终稿",
            )
            self.assertTrue(deleted["success"], deleted)
            self.assertFalse((self.root / str(target)).exists())
            self.assertEqual(server.storage.load_project(current)[0].name, "原稿")

    async def test_delete_rules_capacity_extra_files_and_durability(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        local = self._connect(app)
        remote = self._connect(app, "192.0.2.1")

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, local, "项目甲", self.png16_bytes)
            project_a = server.active_project
            assert project_a is not None and project_a.disk_project is not None
            disk_a = project_a.disk_project.project_id

            await self._create_named_project(app, local, "项目乙", self.other_png_bytes)
            project_b = server.active_project
            assert project_b is not None and project_b.disk_project is not None
            disk_b = project_b.disk_project.project_id

            # 当前活动项目禁止删除
            active_del = await self._request(
                app,
                local,
                "project.delete",
                disk_project_id=str(disk_b),
                expected_name="项目乙",
            )
            self.assertFalse(active_del["success"])
            self.assertEqual(active_del["code"], "PROJECT_ACTIVE")

            remote_del = await self._request(
                app,
                remote,
                "project.delete",
                disk_project_id=str(disk_a),
                expected_name="项目甲",
            )
            self.assertFalse(remote_del["success"])
            self.assertEqual(remote_del["code"], "FORBIDDEN")

            missing_del = await self._request(
                app,
                local,
                "project.delete",
                disk_project_id=str(uuid4()),
                expected_name="不存在",
            )
            self.assertFalse(missing_del["success"])
            self.assertEqual(missing_del["code"], "PROJECT_NOT_FOUND")

            # 目录含额外文件时拒绝删除并保留完整目录
            extra = self.root / str(disk_a) / "notes.txt"
            extra.write_text("user note", encoding="utf-8")
            extra_del = await self._request(
                app,
                local,
                "project.delete",
                disk_project_id=str(disk_a),
                expected_name="项目甲",
            )
            self.assertFalse(extra_del["success"])
            self.assertEqual(extra_del["code"], "DELETE_FAILED")
            self.assertIn("其他文件", extra_del["message"])
            self.assertTrue((self.root / str(disk_a)).exists())
            extra.unlink()

            # 满库时删除非活动项目后立即释放容量名额
            with patch.object(project_storage, "MAX_PROJECTS", 2):
                full_prepare = await self._request(
                    app, local, "import.prepare", size=len(self.png16_bytes)
                )
                self.assertFalse(full_prepare["success"])
                self.assertEqual(full_prepare["code"], "LIBRARY_FULL")

                deleted = await self._request(
                    app,
                    local,
                    "project.delete",
                    disk_project_id=str(disk_a),
                    expected_name="项目甲",
                )
                self.assertTrue(deleted["success"], deleted)
                self.assertFalse((self.root / str(disk_a)).exists())

                retry_prepare = await self._request(
                    app, local, "import.prepare", size=len(self.png16_bytes)
                )
                self.assertTrue(retry_prepare["success"], retry_prepare)
                # 释放本轮预占名额后再验证删除持久性警告
                server.imports.release(server.imports.active)

            # 创建项目丙后切回项目乙，模拟删除项目丙触发 ProjectDurabilityError
            await self._create_named_project(app, local, "项目丙", self.png16_bytes)
            project_c = server.active_project
            assert project_c is not None and project_c.disk_project is not None
            disk_c = project_c.disk_project.project_id
            open_b = await self._request(
                app, local, "project.open", disk_project_id=str(disk_b)
            )
            self.assertTrue(open_b["success"], open_b)
            opened_b = await self._next_event(local, "project.open_updated")
            self.assertEqual(opened_b["payload"]["status"], "completed")

            original_delete = server.storage.delete_project

            def delete_then_durability(pid, *, expected_name):
                original_delete(pid, expected_name=expected_name)
                raise ProjectDurabilityError("根目录同步失败")

            with patch.object(
                server.storage, "delete_project", side_effect=delete_then_durability
            ):
                warn_del = await self._request(
                    app,
                    local,
                    "project.delete",
                    disk_project_id=str(disk_c),
                    expected_name="项目丙",
                )
            self.assertTrue(warn_del["success"], warn_del)
            self.assertEqual(
                warn_del["payload"]["warning"]["code"], "DELETE_DURABILITY_UNCONFIRMED"
            )
            self.assertFalse((self.root / str(disk_c)).exists())

    async def test_rename_blocks_open_and_import_after_capacity_query(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        local, peer = self._connect(app), self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, local, "旧名")
            target = server.active_project
            assert target is not None and target.disk_project is not None
            disk_id = str(target.disk_project.project_id)
            await self._create_named_project(app, local, "当前项目")
            current = server.active_project

            # 让容量查询先开始，再受理改名，确保申请在占用名额前复查互斥条件
            queried, resume_query = threading.Event(), threading.Event()
            renaming, resume_rename = threading.Event(), threading.Event()
            list_projects = server.storage.list_projects
            rename_project = server.storage.rename_project

            def delayed_list():
                library = list_projects()
                queried.set()
                if not resume_query.wait(5):
                    raise TimeoutError
                return library

            def delayed_rename(pid, name):
                renaming.set()
                if not resume_rename.wait(5):
                    raise TimeoutError
                return rename_project(pid, name)

            with (
                patch.object(server.storage, "list_projects", delayed_list),
                patch.object(server.storage, "rename_project", delayed_rename),
            ):
                try:
                    prepare = asyncio.create_task(
                        self._request(
                            app, peer, "import.prepare", size=len(self.png16_bytes)
                        )
                    )
                    self.assertTrue(await asyncio.to_thread(queried.wait, 5))
                    rename = asyncio.create_task(
                        self._request(
                            app,
                            local,
                            "project.rename",
                            disk_project_id=disk_id,
                            name="新名",
                        )
                    )
                    self.assertTrue(await asyncio.to_thread(renaming.wait, 5))
                    resume_query.set()
                    blocked_import = await prepare
                    blocked_open = await self._request(
                        app, peer, "project.open", disk_project_id=disk_id
                    )
                finally:
                    resume_query.set()
                    resume_rename.set()
                renamed = await rename

            self.assertTrue(renamed["success"], renamed)
            for reply in (blocked_import, blocked_open):
                self.assertFalse(reply["success"], reply)
                self.assertEqual(reply["code"], "PROJECT_BUSY")
            self.assertIs(server.active_project, current)
            prompt = await self._upload_to_naming(app, peer)
            matches = {item["project_id"]: item["name"] for item in prompt["matches"]}
            self.assertEqual(matches[disk_id], "新名")

    async def test_delete_and_open_and_rename_concurrency_guards(self) -> None:
        app = app_module.create_app(project_root=self.root)
        server = app.state.socket_server
        client1 = self._connect(app)
        client2 = self._connect(app)

        async with app.router.lifespan_context(app):
            await self._create_named_project(app, client1, "项目一", self.png16_bytes)
            project_1 = server.active_project
            assert project_1 is not None and project_1.disk_project is not None
            disk_1 = project_1.disk_project.project_id

            await self._create_named_project(
                app, client1, "项目二", self.other_png_bytes
            )
            project_2 = server.active_project
            assert project_2 is not None and project_2.disk_project is not None
            disk_2 = project_2.disk_project.project_id

            # 情形 1：删除进行中时，并发打开、导入预申请、同目标改名与重复删除均被拦截
            entered_delete = threading.Event()
            release_delete = threading.Event()
            original_delete = server.storage.delete_project

            def gated_delete(pid, *, expected_name):
                entered_delete.set()
                if not release_delete.wait(5):
                    raise TimeoutError
                return original_delete(pid, expected_name=expected_name)

            with patch.object(
                server.storage, "delete_project", side_effect=gated_delete
            ):
                delete_task = asyncio.create_task(
                    self._request(
                        app,
                        client1,
                        "project.delete",
                        disk_project_id=str(disk_1),
                        expected_name="项目一",
                    )
                )
                self.assertTrue(await asyncio.to_thread(entered_delete.wait, 5))

                open_blocked = await self._request(
                    app, client2, "project.open", disk_project_id=str(disk_1)
                )
                self.assertFalse(open_blocked["success"])
                self.assertEqual(open_blocked["code"], "PROJECT_BUSY")

                import_blocked = await self._request(
                    app, client2, "import.prepare", size=len(self.png16_bytes)
                )
                self.assertFalse(import_blocked["success"])
                self.assertEqual(import_blocked["code"], "PROJECT_BUSY")

                rename_blocked = await self._request(
                    app,
                    client2,
                    "project.rename",
                    disk_project_id=str(disk_1),
                    name="改名被拦截",
                )
                self.assertFalse(rename_blocked["success"])
                self.assertEqual(rename_blocked["code"], "PROJECT_BUSY")

                dup_delete = await self._request(
                    app,
                    client2,
                    "project.delete",
                    disk_project_id=str(disk_1),
                    expected_name="项目一",
                )
                self.assertFalse(dup_delete["success"])
                self.assertEqual(dup_delete["code"], "PROJECT_BUSY")

                release_delete.set()
                delete_result = await delete_task
                self.assertTrue(delete_result["success"], delete_result)

            # 情形 2：打开项目进行中时，并发删除和改名均被拦截
            await self._create_named_project(app, client1, "项目三", self.png16_bytes)
            project_3 = server.active_project
            assert project_3 is not None and project_3.disk_project is not None
            disk_3 = project_3.disk_project.project_id

            entered_open = threading.Event()
            release_open = threading.Event()
            original_load = server.storage.load_project

            def gated_load(pid):
                entered_open.set()
                if not release_open.wait(5):
                    raise TimeoutError
                return original_load(pid)

            with patch.object(server.storage, "load_project", side_effect=gated_load):
                open_resp = await self._request(
                    app, client1, "project.open", disk_project_id=str(disk_2)
                )
                self.assertTrue(open_resp["success"], open_resp)
                self.assertTrue(await asyncio.to_thread(entered_open.wait, 5))

                del_blocked = await self._request(
                    app,
                    client2,
                    "project.delete",
                    disk_project_id=str(disk_2),
                    expected_name="项目二",
                )
                self.assertFalse(del_blocked["success"])
                self.assertEqual(del_blocked["code"], "IMPORT_IN_PROGRESS")

                ren_blocked = await self._request(
                    app,
                    client2,
                    "project.rename",
                    disk_project_id=str(disk_3),
                    name="打开中改名",
                )
                self.assertFalse(ren_blocked["success"])
                self.assertEqual(ren_blocked["code"], "IMPORT_IN_PROGRESS")

                release_open.set()
                opened = await self._next_event(client1, "project.open_updated")
                self.assertEqual(opened["payload"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
