"""图像项目的源图、预览资源与参数版本测试"""

import asyncio
import unittest
from contextlib import ExitStack
from io import BytesIO
from unittest.mock import patch

from PIL import Image

import prismtune.project as project_module
from prismtune.editor import ParameterEditor
from prismtune.models.project import ProjectSnapshot
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.project import ImageProject


class ImageProjectTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 使用宽度超过预览上限的纯白图，通过直方图计数核对指标的计算分辨率
        with BytesIO() as buffer:
            Image.new("RGB", (1600, 80), "white").save(buffer, "PNG")
            cls.data = buffer.getvalue()

    def test_source_and_preview_have_distinct_resolutions(self) -> None:
        project = ImageProject(self.data)
        state = project.snapshot
        self.assertEqual(project.source_bytes, self.data)
        self.assertEqual(
            (state.source_image.width, state.source_image.height), (1600, 80)
        )
        self.assertEqual(project.source_preview.shape, (64, 1280, 3))
        self.assertFalse(project.source_preview.flags.writeable)
        histogram = state.original_metrics.brightness.luma_histogram
        self.assertEqual(histogram[-1], 1280 * 64)
        assert state.preview is not None
        self.assertEqual(state.preview.metrics, state.original_metrics)

        data = project.get_preview_bytes(state.project_id, state.preview.preview_key)
        assert data is not None
        with Image.open(BytesIO(data)) as image:
            self.assertEqual(image.format, "WEBP")
            self.assertEqual(image.size, (1280, 64))
        restored = ProjectSnapshot.model_validate_json(state.model_dump_json())
        self.assertEqual(restored, state)

    def test_reopening_same_file_isolates_projects_and_previews(self) -> None:
        first = ImageProject(self.data).snapshot
        reopened = ImageProject(self.data)
        self.assertEqual(first.source_image, reopened.snapshot.source_image)
        self.assertNotEqual(first.project_id, reopened.snapshot.project_id)
        assert first.preview is not None
        assert reopened.snapshot.preview is not None
        self.assertEqual(
            first.preview.preview_key, reopened.snapshot.preview.preview_key
        )
        self.assertIsNone(
            reopened.get_preview_bytes(first.project_id, first.preview.preview_key)
        )
        self.assertIsNone(reopened.get_preview_bytes(first.project_id, "original"))

    async def test_original_preview_survives_edits_eviction_and_recovery(self) -> None:
        project = ImageProject(self.data)
        initial = project.snapshot
        assert initial.preview is not None
        key = initial.preview.preview_key
        original = project.get_preview_bytes(initial.project_id, key)
        self.assertIsNotNone(original)
        self.assertIs(
            project.get_preview_bytes(project.project_id, "original"), original
        )

        self.assertFalse(project._preview_cache)
        edited = project.editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"exposure": -1.0})
        )
        self.assertIsNone(project.snapshot.preview)
        await project.ensure_preview()
        self.assertIsNone(project.get_preview_bytes(project.project_id, key))
        self.assertIs(
            project.get_preview_bytes(project.project_id, "original"), original
        )

        reopened = ImageProject(self.data, parameter_snapshot=edited)
        self.assertEqual(
            reopened.get_preview_bytes(reopened.project_id, "original"), original
        )
        self.assertEqual(reopened.editor.snapshot, edited)

        # 新建和恢复的项目重置后都应立即返回各自的原图，保留已缓存的调节结果
        for current in (project, reopened):
            source = current.get_preview_bytes(current.project_id, "original")
            current.editor.commit(
                ParameterUpdate(expected_revision=1, parameters={"exposure": 0.0})
            )
            self.assertTrue(current.preview_ready)
            with patch.object(current, "_render_preview", side_effect=AssertionError):
                self.assertEqual(await current.ensure_preview(), initial.preview)
            self.assertIs(current.get_preview_bytes(current.project_id, key), source)
            self.assertIs(
                current.snapshot.preview.metrics, current.snapshot.original_metrics
            )
            self.assertEqual(len(current._preview_cache), 1)

    async def test_recovery_renders_only_current_parameters_and_keeps_original_metrics(
        self,
    ) -> None:
        project = ImageProject(self.data)
        original = project.snapshot
        adjusted = project.editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"exposure": -1.0})
        )
        preview = await project.ensure_preview()

        with patch.object(
            project_module, "render_image", wraps=project_module.render_image
        ) as render:
            recovered = ImageProject(self.data, parameter_snapshot=adjusted)
            state = recovered.snapshot
            self.assertEqual(await recovered.ensure_preview(), preview)
            render.assert_called_once()

        self.assertNotEqual(state.project_id, original.project_id)
        self.assertEqual(state.parameters, adjusted)
        self.assertEqual(state.original_metrics, original.original_metrics)
        self.assertEqual(state.preview, preview)
        recovered.editor.undo(RevisionRequest(expected_revision=adjusted.revision))
        self.assertEqual(await recovered.ensure_preview(), original.preview)

    def test_parameter_change_invalidates_preview_and_preserves_source(self) -> None:
        project = ImageProject(self.data)
        initial = project.snapshot
        project.editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"exposure": -1.0})
        )
        current = project.snapshot
        self.assertEqual(current.parameters.revision, 1)
        self.assertEqual(current.original_metrics, initial.original_metrics)
        self.assertIsNone(current.preview)
        assert initial.preview is not None
        self.assertIsNone(
            project.get_preview_bytes(initial.project_id, initial.preview.preview_key)
        )

    async def test_undo_and_redo_reuse_preview_and_metrics(self) -> None:
        project = ImageProject(self.data)
        initial = project.snapshot
        assert initial.preview is not None
        project.editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"exposure": -1.0})
        )
        adjusted = await project.ensure_preview()
        assert adjusted is not None
        self.assertNotEqual(adjusted.preview_key, initial.preview.preview_key)
        self.assertNotEqual(adjusted.metrics, initial.original_metrics)
        self.assertIsNone(
            project.get_preview_bytes(initial.project_id, initial.preview.preview_key)
        )

        # 两组参数均已缓存，历史操作触发重新渲染时直接判定测试失败
        with patch("prismtune.project.render_image", side_effect=AssertionError):
            project.editor.undo(RevisionRequest(expected_revision=1))
            self.assertEqual(await project.ensure_preview(), initial.preview)
            project.editor.redo(RevisionRequest(expected_revision=2))
            self.assertEqual(await project.ensure_preview(), adjusted)

    async def test_eviction_preserves_recently_reused_preview(self) -> None:
        project = ImageProject(
            self.data, parameter_snapshot=ParameterEditor(history_limit=2).snapshot
        )
        original = project.snapshot.preview
        # 填满两项后再次使用第一项，下一次插入应淘汰第二项
        for revision, gamma in enumerate((1.1, 1.2, 1.1, 1.3)):
            project.editor.commit(
                ParameterUpdate(expected_revision=revision, parameters={"gamma": gamma})
            )
            await project.ensure_preview()

        self.assertEqual([p.gamma for p in project._preview_cache], [1.1, 1.3])
        project.editor.commit(
            ParameterUpdate(expected_revision=4, parameters={"gamma": 1.0})
        )
        self.assertIs(project.snapshot.preview, original)

    async def test_webp_budget_applies_before_insertion(self) -> None:
        project = ImageProject(
            self.data, parameter_snapshot=ParameterEditor(history_limit=3).snapshot
        )
        # 前两项正好用完预算，第三项允许超出预算
        # 第四次插入时同时触发长度与字节限制，淘汰两项后恰好回到预算
        # 第四项自身超过预算，第五次插入时仅字节限制就会淘汰全部旧项
        sizes = (4, 6, 10, 12, 3)
        expected = [[4], [4, 6], [4, 6, 10], [10, 12], [3]]
        with (
            patch.object(project_module, "_PREVIEW_CACHE_BYTE_LIMIT", 10),
            patch.object(project_module, "encode_image", side_effect=map(bytes, sizes)),
        ):
            for revision, lengths in enumerate(expected):
                project.editor.commit(
                    ParameterUpdate(
                        expected_revision=revision,
                        parameters={"gamma": 1.1 + revision / 10},
                    )
                )
                await project.ensure_preview()
                self.assertEqual(
                    [len(entry.data) for entry in project._preview_cache.values()],
                    lengths,
                )

    async def test_late_render_cannot_replace_restored_preview(self) -> None:
        project = ImageProject(self.data)
        initial = project.snapshot.preview
        project.editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"gamma": 2.0})
        )
        pending = asyncio.create_task(project.ensure_preview())
        # 让渲染任务提交到线程池，在事件循环接收计算结果前撤销
        await asyncio.sleep(0)
        project.editor.undo(RevisionRequest(expected_revision=1))
        self.assertIsNone(await pending)
        self.assertEqual(project.snapshot.preview, initial)

    async def test_internal_preview_chain_skips_redundant_input_validation(
        self,
    ) -> None:
        with (
            patch.object(
                project_module,
                "prepare_preview_from_bytes",
                wraps=project_module.prepare_preview_from_bytes,
            ) as prepare_preview,
            patch.object(
                project_module,
                "render_image",
                wraps=project_module.render_image,
            ) as render,
            patch.object(
                project_module,
                "compute_image_metrics",
                wraps=project_module.compute_image_metrics,
            ) as compute_metrics,
            patch.object(
                project_module,
                "encode_image",
                wraps=project_module.encode_image,
            ) as encode,
            ExitStack() as stack,
        ):
            for target in (
                "prismtune.image.io.validate_image",
                "prismtune.image.preview.validate_image",
                "prismtune.image.pipeline.validate_image",
                "prismtune.image.metrics.aggregate.validate_image",
            ):
                stack.enter_context(patch(target, side_effect=AssertionError))

            project = ImageProject(self.data)
            project.editor.commit(
                ParameterUpdate(expected_revision=0, parameters={"exposure": 0.5})
            )
            snapshot = await project.ensure_preview()

        self.assertIsNotNone(snapshot)
        prepare_preview.assert_called_once_with(self.data)
        self.assertEqual(render.call_count, 1)
        self.assertEqual(compute_metrics.call_count, 2)
        self.assertEqual(encode.call_count, 2)
        for mocked in (render, compute_metrics, encode):
            for call in mocked.call_args_list:
                self.assertIs(call.kwargs.get("validate_input"), False)
