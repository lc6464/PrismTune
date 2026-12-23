"""视觉对话与项目编辑、保存及切换的联调测试"""

import asyncio
from unittest.mock import AsyncMock, patch

from prismtune.agent import AgentService
from tests.app_helpers import AppTestCase


class AgentProjectTests(AppTestCase):
    """仅替换外部模型调用，保留工具执行、编辑权校验和磁盘读写"""

    async def asyncSetUp(self) -> None:
        self.app, self.project = await self._create_app_with_project()
        self.server = self.app.state.socket_server
        self.client = self._connect(self.app)
        self.initial = self.project.create_file("调节前")

    async def _start_turn(self):
        """取得本轮真实工具入口，让模型等待下一步操作"""
        self.project.disk_project = self.server.storage.create_project(
            self.initial, self.png16_bytes
        )
        ready = asyncio.get_running_loop().create_future()

        async def run(prompt, image, history, execute, report):
            ready.set_result(execute)
            await asyncio.Event().wait()

        service = AsyncMock(spec=AgentService)
        service.run.side_effect = run
        with patch.object(AgentService, "from_provider", return_value=service):
            response = await self._request(
                self.app,
                self.client,
                "agent.start",
                project_id=str(self.project.project_id),
                prompt="提高对比度",
                provider={
                    "endpoint": "http://127.0.0.1/v1",
                    "model": "test",
                    "api_key": "test",
                },
            )
            self.assertTrue(response["success"], response)
            return service, await asyncio.wait_for(ready, 5)

    async def test_shutdown_preserves_agent_edit_and_limits_project_state(self) -> None:
        peer = self._connect(self.app)
        viewer = self._connect(self.app, "192.0.2.1")
        async with self.app.router.lifespan_context(self.app):
            service, execute = await self._start_turn()
            result = await execute("set_parameters", {"contrast": 0.25})
            self.assertEqual(result["revision"], 1)
            blocked = await self._request(
                self.app,
                peer,
                "history.undo",
                project_id=str(self.project.project_id),
                expected_revision=1,
            )
            self.assertEqual(blocked["code"], "AGENT_BUSY")

            # 两类连接都能看到编辑权，旁观者不能从广播获知磁盘项目身份
            response = await self._request(self.app, peer, "project.get_state")
            local = response["payload"]
            self.assertTrue(local["agent_busy"])
            self.assertEqual(local["disk_project_id"], str(self.initial.project_id))
            self.assertIsNotNone(local["save"])
            async with asyncio.timeout(5):
                while True:
                    message = await viewer[1].get()
                    if message["event"] == "project.state":
                        state = message["payload"]
                        if state["project"]["parameters"]["revision"] == 1:
                            break
            self.assertTrue(state["agent_busy"])
            self.assertIsNone(state["disk_project_id"])
            self.assertIsNone(state["save"])
            response = await self._request(self.app, viewer, "project.get_state")
            self.assertIsNone(response["payload"]["disk_project_id"])
            self.assertIsNone(response["payload"]["save"])

        # 关闭时模型仍在等待，已提交的调节必须能从真实项目文件恢复
        service.close.assert_awaited_once()
        saved, _ = self.server.storage.load_project(self.initial.project_id)
        self.assertEqual(saved.parameters.current_parameters.contrast, 0.25)
        self.assertEqual(saved.parameters.history.current.source, "agent")
        self.assertIn("error", await execute("set_parameters", {"gamma": 1.2}))

    async def test_switch_rejects_late_tools_and_preserves_both_projects(self) -> None:
        async with self.app.router.lifespan_context(self.app):
            second = self.project.create_file("独立副本")
            self.server.storage.create_project(second, self.png16_bytes)
            service, execute = await self._start_turn()
            await execute("set_parameters", {"contrast": 0.25})
            response = await self._request(
                self.app,
                self.client,
                "project.open",
                disk_project_id=str(second.project_id),
            )
            self.assertEqual(response["payload"]["status"], "accepted")

            # 打开已受理而新项目尚未激活，此时旧回合仍在运行
            self.assertIn("error", await execute("set_parameters", {"gamma": 1.3}))
            await asyncio.wait_for(self.server._opening_task, 5)
            service.close.assert_awaited_once()
            self.assertIn("error", await execute("set_parameters", {"exposure": 0.5}))
            active = self.server.active_project
            self.assertEqual(active.disk_project.project_id, second.project_id)
            self.assertEqual(active.editor.snapshot, second.parameters)
            saved, _ = self.server.storage.load_project(self.initial.project_id)
            self.assertEqual(saved.parameters.revision, 1)
            self.assertEqual(saved.parameters.current_parameters.contrast, 0.25)
