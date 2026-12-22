"""项目快照的防抖保存、并发刷新与失败恢复"""

import asyncio
import threading
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

from prismtune.autosave import ProjectAutosave, SaveFailure
from prismtune.models.parameters import SuggestedParameters
from prismtune.models.persistence import ProjectFile
from prismtune.models.requests import ParameterUpdate
from prismtune.project import ImageProject
from prismtune.project_storage import ProjectDurabilityError, ProjectStorage


class ProjectAutosaveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.storage = ProjectStorage(Path(self.enterContext(TemporaryDirectory())))
        with Image.new("RGB", (96, 64), "red") as image, BytesIO() as buffer:
            image.save(buffer, "PNG")
            self.project = ImageProject(buffer.getvalue())
        self.initial = self.project.create_file("校园")
        self.project.disk_project = self.storage.create_project(
            self.initial, self.project.source_bytes
        )
        self.failures: list[SaveFailure] = []
        self.statuses: list[str] = []
        self.saved = asyncio.Event()
        self.autosave = ProjectAutosave(self.storage, self.notify)

    def notify(self, failure: SaveFailure | None) -> None:
        self.statuses.append(self.autosave.status)
        if failure is not None:
            self.failures.append(failure)
        if self.autosave.status == "saved":
            self.saved.set()

    def edit(self, gamma: float) -> ProjectFile:
        editor = self.project.editor
        editor.commit(
            ParameterUpdate(
                expected_revision=editor.snapshot.revision, parameters={"gamma": gamma}
            )
        )
        return self.project.capture_file()

    def read_saved(self) -> ProjectFile:
        return self.storage.load_project(self.initial.project_id)[0]

    async def test_debounce_keeps_suggestions_at_same_revision(self) -> None:
        edited = self.edit(1.1)
        self.project.set_suggestions(
            SuggestedParameters(
                exposure=0.5, gamma=1.1, contrast=0.2, denoising=0.4, sharpening=0.1
            )
        )
        latest = self.project.capture_file()
        self.assertEqual(edited.parameters.revision, latest.parameters.revision)

        loop = asyncio.get_running_loop()
        start = loop.time()
        with patch.object(
            self.storage, "save_project", wraps=self.storage.save_project
        ) as write:
            # 推进模拟时间时避免触发事件循环的慢回调警告
            with (
                patch.object(loop, "time", return_value=start) as clock,
                patch.object(loop, "slow_callback_duration", 2),
            ):
                self.autosave.schedule(edited)
                clock.return_value = start + 0.4
                self.autosave.schedule(latest)

                async def advance_to(elapsed: float) -> None:
                    # 先让事件循环处理截至该时刻已到期的定时器
                    checkpoint = asyncio.Event()
                    clock.return_value = start + elapsed
                    loop.call_at(clock.return_value, checkpoint.set)
                    await checkpoint.wait()

                await advance_to(0.75)
                self.assertEqual(self.autosave.status, "pending")
                write.assert_not_called()

                await advance_to(1.15)
                self.assertIn("saving", self.statuses)
            await asyncio.wait_for(self.saved.wait(), 5)
            await self.autosave.close()
            write.assert_called_once_with(latest)
        self.assertEqual(self.read_saved(), latest)

    async def test_cancelled_waiter_and_flush_during_continuous_edits(self) -> None:
        loop = asyncio.get_running_loop()
        entered = [asyncio.Event() for _ in range(3)]
        release = [threading.Event() for _ in entered]
        writes: list[ProjectFile] = []
        save = self.storage.save_project

        def write(file: ProjectFile) -> None:
            index = len(writes)
            writes.append(file)
            loop.call_soon_threadsafe(entered[index].set)
            if not release[index].wait(10):
                raise TimeoutError("未放行写入")
            save(file)

        with patch.object(self.storage, "save_project", write):
            try:
                first = self.edit(1.1)
                self.autosave.schedule(first)
                cancelled = asyncio.create_task(self.autosave.flush())
                await asyncio.wait_for(entered[0].wait(), 5)
                # 取消等待者后，首次写入仍须独占写入名额
                cancelled.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await cancelled

                # 目标快照已包含中间编辑，首次写入结束后可以直接保存目标快照
                self.autosave.schedule(self.edit(1.2))
                target = self.edit(1.3)
                self.autosave.schedule(target)
                waiter = asyncio.create_task(self.autosave.flush())
                await asyncio.sleep(0)
                self.assertFalse(waiter.done())
                release[0].set()
                await asyncio.wait_for(entered[1].wait(), 5)
                self.assertEqual(self.read_saved(), first)
                self.assertFalse(waiter.done())

                # 目标落盘即可结束本次刷新，后续编辑仍在后台写入
                latest = self.edit(1.4)
                self.autosave.schedule(latest)
                release[1].set()
                await asyncio.wait_for(entered[2].wait(), 5)
                await asyncio.wait_for(waiter, 5)
                self.assertEqual(self.read_saved(), target)
                self.assertEqual(self.autosave.status, "saving")
            finally:
                for gate in release:
                    gate.set()
                await self.autosave.close()
        self.assertEqual(writes, [first, target, latest])
        self.assertEqual(self.read_saved(), latest)
        self.assertEqual(self.statuses, ["pending", "saving", "saved"])

    async def test_failed_write_preserves_newer_edit_for_retry(self) -> None:
        first = self.edit(1.1)
        latest = self.edit(1.2)
        loop = asyncio.get_running_loop()

        def fail(file: ProjectFile) -> None:
            loop.call_soon_threadsafe(self.autosave.schedule, latest)
            raise PermissionError("写入失败")

        self.autosave.schedule(first)
        with self.assertLogs("prismtune.autosave"), patch.object(
            self.storage, "save_project", fail
        ):
            results = await asyncio.gather(
                self.autosave.flush(), self.autosave.flush(), return_exceptions=True
            )
        for result in results:
            self.assertIsInstance(result, PermissionError)
        self.assertEqual(self.autosave.status, "failed")
        self.assertEqual(len(self.failures), 1)
        self.assertEqual(self.failures[0].disk_project_id, first.project_id)
        self.assertEqual(self.failures[0].code, "SAVE_FAILED")
        self.assertEqual(self.read_saved(), self.initial)
        with self.assertRaises(RuntimeError):
            self.autosave.schedule(first.model_copy(update={"project_id": uuid4()}))
        await self.autosave.flush()
        self.assertEqual(self.read_saved(), latest)
        self.assertIsNone(self.autosave.unresolved_error)

    async def test_repeated_publication_warning_and_broken_notification(self) -> None:
        def notify(failure: SaveFailure | None) -> None:
            self.notify(failure)
            raise RuntimeError("通知失败")

        self.autosave = ProjectAutosave(self.storage, notify)
        latest = self.edit(1.1)
        with self.assertLogs("prismtune.autosave"):
            self.autosave.schedule(latest)
            with patch(
                "prismtune.project_storage._confirm_publication",
                side_effect=ProjectDurabilityError("目录同步失败"),
            ):
                for _ in range(2):
                    with self.assertRaises(ProjectDurabilityError):
                        await self.autosave.flush()
                    self.assertEqual(self.read_saved(), latest)
            self.assertEqual(
                [failure.code for failure in self.failures],
                ["SAVE_DURABILITY_UNCONFIRMED"] * 2,
            )
            latest = self.edit(1.2)
            self.autosave.schedule(latest)
            self.assertEqual(self.autosave.unresolved_error, self.failures[-1])
            # 新编辑应自行触发重试，关闭时的最终刷新不能掩盖防抖失效
            await asyncio.wait_for(self.saved.wait(), 5)
            self.assertEqual(self.read_saved(), latest)
            self.assertIsNone(self.autosave.unresolved_error)

            # 关闭时仍在防抖期的编辑也必须落盘
            final = self.edit(1.3)
            self.autosave.schedule(final)
            await self.autosave.close()
        self.assertEqual(self.read_saved(), final)
        self.assertEqual(self.autosave.status, "saved")
        with self.assertRaises(RuntimeError):
            self.autosave.schedule(latest)

    async def test_close_flushes_latest_after_inflight_failure(self) -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        save = self.storage.save_project
        first = self.edit(1.1)
        latest = self.edit(1.2)

        def write(file: ProjectFile) -> None:
            if file == first:
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(10):
                    raise TimeoutError("未放行写入")
                raise OSError("首次写入失败")
            save(file)

        with self.assertLogs("prismtune.autosave"), patch.object(
            self.storage, "save_project", write
        ):
            self.autosave.schedule(first)
            try:
                await asyncio.wait_for(entered.wait(), 5)
                self.autosave.schedule(latest)
                closing = asyncio.create_task(self.autosave.close())
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
                with self.assertRaises(RuntimeError):
                    self.autosave.schedule(first)
            finally:
                release.set()
            await asyncio.wait_for(closing, 5)
        self.assertEqual(len(self.failures), 1)
        self.assertEqual(self.read_saved(), latest)
        self.assertIsNone(self.autosave.unresolved_error)

    async def test_project_registration_failure_and_clean_flush(self) -> None:
        # 干净项目切换刷新不得重新捕获快照
        with patch.object(
            self.project, "capture_file", wraps=self.project.capture_file
        ) as capture:
            self.assertTrue(await self.autosave.flush_project(self.project))
            capture.assert_not_called()
        self.assertEqual(
            self.autosave.state_for(self.project),
            {"status": "saved", "unresolved_error": None},
        )

        # 较早快照落盘成功不能清除更新修改的登记失败，直至覆盖它的快照写入成功
        self.edit(1.1)
        self.assertTrue(self.autosave.schedule_project(self.project))
        self.edit(1.2)
        with (
            self.assertLogs("prismtune.autosave", level="ERROR"),
            patch.object(self.project, "capture_file", side_effect=ValueError),
        ):
            self.assertFalse(self.autosave.schedule_project(self.project))
            self.assertFalse(await self.autosave.flush_project(self.project))
        await self.autosave.flush()
        self.assertEqual(
            self.autosave.state_for(self.project),
            {
                "status": "failed",
                "unresolved_error": {
                    "code": "SAVE_SNAPSHOT_FAILED",
                    "message": "无法记录最新编辑状态，请重新保存",
                },
            },
        )
        self.assertEqual(self.read_saved().parameters.current_parameters.gamma, 1.1)

        latest = self.edit(1.3)
        self.assertTrue(self.autosave.schedule_project(self.project))
        pending_state = self.autosave.state_for(self.project)
        self.assertEqual(pending_state["status"], "pending")
        self.assertEqual(
            pending_state["unresolved_error"]["code"], "SAVE_SNAPSHOT_FAILED"
        )
        self.assertTrue(await self.autosave.flush_project(self.project))
        self.assertEqual(
            self.autosave.state_for(self.project),
            {"status": "saved", "unresolved_error": None},
        )
        self.assertEqual(self.read_saved().parameters, latest.parameters)

    async def test_close_project_flushes_earlier_edit_when_recapture_fails(self) -> None:
        first = self.edit(1.1)
        self.assertTrue(self.autosave.schedule_project(self.project))
        self.edit(1.2)
        with (
            self.assertLogs("prismtune.autosave", level="ERROR"),
            patch.object(self.project, "capture_file", side_effect=ValueError),
        ):
            self.assertFalse(self.autosave.schedule_project(self.project))
            await self.autosave.close_project(self.project)
        self.assertEqual(self.read_saved().parameters, first.parameters)
        self.assertEqual(self.autosave.state_for(self.project)["status"], "failed")
