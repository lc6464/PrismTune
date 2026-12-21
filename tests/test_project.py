"""图像项目的源图、预览资源与参数版本测试"""

import asyncio
import threading
import unittest
from contextlib import ExitStack
from io import BytesIO
from unittest.mock import PropertyMock, patch
from uuid import uuid4

import imagecodecs
import numpy as np
from PIL import Image

import prismtune.project as project_module
from prismtune.editor import ParameterEditor, RevisionConflictError
from prismtune.image.algorithms import (
    adjust_contrast,
    adjust_exposure,
    adjust_gamma,
    bilateral_filter,
    unsharp_mask,
)
from prismtune.image.io import (
    OUTPUT_FORMATS,
    ImageDecodeError,
    ImageEncoder,
    decode_image,
    encode_image,
)
from prismtune.models.parameters import ImageParameters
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

    async def test_export_uses_full_resolution_source_and_matches_unified_pipeline(
        self,
    ) -> None:
        # 构造超过预览上限、长宽不对称且包含细节与 16 位梯度的原图
        width, height = 1600, 240
        x = np.linspace(0, 65535, width, dtype=np.float32)
        y = np.linspace(0, 65535, height, dtype=np.float32)
        grid_r = np.rint(np.broadcast_to(x[None, :], (height, width))).astype(np.uint16)
        grid_g = np.rint(np.broadcast_to(y[:, None], (height, width))).astype(np.uint16)
        grid_b = ((grid_r.astype(np.uint32) + grid_g.astype(np.uint32)) // 2).astype(
            np.uint16
        )
        # 加入细小纹理和阶跃，使漏掉降噪或锐化能在预览像素中观察到。
        grid_b[:, width // 2 :] //= 2
        grid_b ^= np.random.default_rng(73).integers(
            0, 2048, grid_b.shape, dtype=np.uint16
        )
        raw_pixels = np.stack([grid_r, grid_g, grid_b], axis=-1)
        source_bytes = bytes(imagecodecs.png_encode(raw_pixels, level=6))

        project = ImageProject(source_bytes)
        project.editor.commit(
            ParameterUpdate(
                expected_revision=0,
                parameters={
                    "denoising": 0.2,
                    "exposure": 0.25,
                    "gamma": 1.1,
                    "contrast": 0.3,
                    "sharpening": 0.2,
                },
            )
        )
        with patch.object(project_module, "encode_image", wraps=encode_image) as encode:
            await project.ensure_preview()
        state = project.snapshot

        # 禁止访问预览源图，验证导出从原始字节重新渲染
        with (
            patch.object(
                ImageProject,
                "source_preview",
                new_callable=PropertyMock,
                side_effect=AssertionError("导出不得读取预览源图"),
            ),
            patch.object(
                project_module,
                "render_image",
                wraps=project_module.render_image,
            ) as mocked_render,
        ):
            exported = await project.export_image(
                state.project_id,
                state.parameters.revision,
                ImageEncoder("PNG", bit_depth=16),
            )

        assert exported is not None
        self.assertEqual((exported.width, exported.height), (width, height))
        self.assertEqual(exported.format, "PNG")
        self.assertEqual(exported.bit_depth, 16)
        self.assertEqual(exported.media_type, "image/png")
        self.assertIn(state.project_id.hex[:8], exported.filename)
        self.assertIn(f"-r{state.parameters.revision}.png", exported.filename)
        self.assertEqual(exported.data[24], 16)

        # 验证导出调用统一管线的参数与预期一致，且输出像素与独立全分辨率渲染完全吻合
        mocked_render.assert_called_once()
        self.assertEqual(
            mocked_render.call_args.args[1], state.parameters.current_parameters
        )

        # 逐步调用独立算子作为对照，避免预览和导出同时漏掉相同的处理阶段。
        def reference(source: np.ndarray) -> np.ndarray:
            result = bilateral_filter(
                source, radius=2, sigma_space=2.0, sigma_color=0.2 * 0.2
            )
            result = adjust_exposure(result, exposure=0.25)
            result = adjust_gamma(result, gamma=1.1)
            result = adjust_contrast(result, contrast=0.3)
            result = unsharp_mask(result, sigma=1.0, amount=0.4)
            return np.clip(result, 0.0, 1.0)

        expected = reference(raw_pixels.astype(np.float32) / 65535)
        expected_u16 = np.rint(expected.astype(np.float64) * 65535).astype(np.uint16)
        np.testing.assert_array_equal(
            imagecodecs.png_decode(exported.data), expected_u16
        )

        # 在有损压缩前逐像素核对，再检查缓存实际交付的 WebP。
        expected_preview = reference(project.source_preview)
        self.assertEqual(expected_preview.shape, (192, 1280, 3))
        encode.assert_called_once()
        np.testing.assert_array_equal(encode.call_args.args[0], expected_preview)
        assert state.preview is not None
        preview_bytes = project.get_preview_bytes(
            state.project_id, state.preview.preview_key
        )
        self.assertEqual(preview_bytes, encode_image(expected_preview, "WEBP"))
        decoded_preview, _ = decode_image(preview_bytes)
        self.assertLess(
            float(np.mean(np.abs(decoded_preview - expected_preview))), 0.02
        )

    async def test_export_preserves_exif_orientation_once_and_supports_formats(
        self,
    ) -> None:
        # 原始存储 1600x200，EXIF Orientation=6 旋转后应为 200x1600
        exif = Image.Exif()
        exif[274] = 6
        # 四个象限亮度互异，单靠长宽互换无法区分旋转方向和镜像。
        quadrants = np.array([[32, 96], [160, 224]], dtype=np.uint8)
        gray = quadrants.repeat(100, axis=0).repeat(800, axis=1)
        pixels = np.repeat(gray[:, :, None], 3, axis=2)
        with BytesIO() as buffer, Image.fromarray(pixels) as image:
            image.save(buffer, format="JPEG", quality=92, exif=exif)
            rotated_jpeg = buffer.getvalue()
        with Image.open(BytesIO(rotated_jpeg)) as stored:
            expected = np.rot90(np.asarray(stored), k=-1)

        project = ImageProject(rotated_jpeg)
        state = project.snapshot
        self.assertEqual(
            (state.source_image.width, state.source_image.height), (200, 1600)
        )

        formats: list[tuple[str, dict[str, object], str]] = [
            ("JPEG", {"quality": 90}, "image/jpeg"),
            ("PNG", {}, "image/png"),
            ("WEBP", {"lossless": True, "quality": 80}, "image/webp"),
        ]
        if "HEIF" in OUTPUT_FORMATS:
            formats.append(("HEIC", {"quality": 85}, "image/heic"))

        for fmt, kwargs, expected_mime in formats:
            with self.subTest(format=fmt):
                result = await project.export_image(
                    state.project_id,
                    state.parameters.revision,
                    ImageEncoder(fmt, **kwargs),
                )
                assert result is not None
                self.assertEqual(result.media_type, expected_mime)
                self.assertEqual((result.width, result.height), (200, 1600))
                with Image.open(BytesIO(result.data)) as output:
                    self.assertEqual(output.size, (200, 1600))
                    self.assertEqual(output.getexif().get(274, 1), 1)
                    decoded = np.asarray(output)
                if fmt == "PNG":
                    np.testing.assert_array_equal(decoded, expected)
                else:
                    # 按四个亮度区间识别象限，避开有损编码的边缘误差
                    np.testing.assert_array_equal(
                        decoded[400::800, 50::100, 0] // 64,
                        np.rot90(quadrants, k=-1) // 64,
                    )

    async def test_export_freezes_snapshot_and_rejects_stale_revision_or_project(
        self,
    ) -> None:
        project = ImageProject(self.data)
        initial = project.snapshot

        # 项目标识不匹配返回 None，版本过期抛 RevisionConflictError
        self.assertIsNone(await project.export_image(uuid4(), 0, ImageEncoder("PNG")))
        with self.assertRaises(RevisionConflictError):
            await project.export_image(initial.project_id, 1, ImageEncoder("PNG"))

        # 导出启动后修改参数，已启动的导出必须继续使用开始时冻结的 revision=0 中性参数
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        original_render = project_module._render_export_bytes

        def blocked_render(*args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            self.assertTrue(release.wait(timeout=5.0))
            return original_render(*args, **kwargs)

        with patch.object(
            project_module, "_render_export_bytes", side_effect=blocked_render
        ):
            task = asyncio.create_task(
                project.export_image(initial.project_id, 0, ImageEncoder("PNG"))
            )
            await asyncio.wait_for(started.wait(), timeout=5.0)
            project.editor.commit(
                ParameterUpdate(expected_revision=0, parameters={"exposure": -2.0})
            )
            release.set()
            exported = await task

        assert exported is not None
        self.assertEqual(exported.revision, 0)
        # 初始纯白图在中性参数下导出仍为全白 255，未混入后续 -2.0 曝光修改
        decoded = imagecodecs.png_decode(exported.data)
        self.assertTrue(np.all(decoded == 255))
        # 项目状态保持 revision=1 不受导出影响
        self.assertEqual(project.snapshot.parameters.revision, 1)

    async def test_export_failure_preserves_project_state_and_cache(self) -> None:
        project = ImageProject(self.data)
        before_snapshot = project.snapshot
        before_bytes = project.source_bytes
        before_cache_keys = list(project._preview_cache.keys())

        with patch.object(
            project_module,
            "decode_image",
            side_effect=ImageDecodeError("模拟解码失败"),
        ):
            with self.assertRaises(ImageDecodeError):
                await project.export_image(
                    before_snapshot.project_id, 0, ImageEncoder("PNG")
                )

        with patch.object(
            project_module.ImageEncoder,
            "encode",
            side_effect=RuntimeError("模拟编码失败"),
        ):
            with self.assertRaises(RuntimeError):
                await project.export_image(
                    before_snapshot.project_id, 0, ImageEncoder("PNG")
                )

        self.assertEqual(project.source_bytes, before_bytes)
        self.assertEqual(project.snapshot, before_snapshot)
        self.assertEqual(list(project._preview_cache.keys()), before_cache_keys)
