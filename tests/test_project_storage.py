"""项目原图、状态文件及发布失败时的恢复契约"""

import errno
import json
import os
import unittest
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from PIL import Image
from pydantic import ValidationError

from prismtune import project_storage as storage
from prismtune.models.parameters import SuggestedParameters
from prismtune.models.persistence import ProjectFile, SuggestionMetadata
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.project import ImageProject


class ProjectStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory())) / "projects"
        with Image.new("RGB", (96, 64), "red") as image, BytesIO() as buffer:
            image.save(buffer, "PNG")
            self.source = buffer.getvalue()

        self.project = ImageProject(self.source)
        self.disk_id = uuid4()
        self.directory = self.root / str(self.disk_id)
        self.original = self.directory / "source/original.png"
        self.state = self.directory / "project.json"
        self.initial = ProjectFile.from_project_snapshot(
            self.project.snapshot,
            project_id=self.disk_id,
            source_path="source/original.png",
            source_format="PNG",
            updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        self.changed = self.initial.model_copy(
            update={"updated_at": datetime(2026, 1, 2, tzinfo=timezone.utc)}
        )

    def test_reopen_preserves_source_history_and_suggestions(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        self.assertEqual(self.original.read_bytes(), self.source)
        self.assertEqual(
            json.loads(self.state.read_bytes()), self.initial.model_dump(mode="json")
        )
        original_stat = self.original.stat()

        editor = self.project.editor
        editor.commit(ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}))
        latest = editor.commit(
            ParameterUpdate(expected_revision=1, parameters={"contrast": 0.25})
        )
        editor.undo(RevisionRequest(expected_revision=2))
        suggestions = SuggestedParameters(
            exposure=0.5, gamma=1.1, contrast=0.2, denoising=None, sharpening=0.1
        )
        editor.set_suggestions(suggestions)
        metadata = SuggestionMetadata(
            source_sha256=self.initial.source_image.sha256,
            algorithm_version="test-1",
            generated_at=self.initial.updated_at,
        )
        updated = ProjectFile.from_project_snapshot(
            self.project.snapshot,
            project_id=self.disk_id,
            source_path=self.initial.source_path,
            source_format=self.initial.source_format,
            suggestion_metadata=metadata,
        )
        storage.save_project(self.root, updated)
        saved, source = storage.load_project(self.root, self.disk_id)
        self.assertEqual(saved.project_id, self.disk_id)
        self.assertEqual(saved.suggestion_metadata, metadata)
        self.assertEqual(source, self.source)
        self.assertTrue(os.path.samestat(original_stat, self.original.stat()))
        self.assertEqual(original_stat.st_mtime_ns, self.original.stat().st_mtime_ns)

        reopened = ImageProject(
            source, parameter_snapshot=saved.to_parameter_snapshot()
        )
        self.assertNotEqual(reopened.project_id, self.project.project_id)
        self.assertEqual(reopened.editor.snapshot, editor.snapshot)
        self.assertEqual(
            reopened.snapshot.original_metrics, self.initial.original_metrics
        )
        redone = reopened.editor.redo(RevisionRequest(expected_revision=3))
        self.assertEqual(redone.current_parameters, latest.current_parameters)

    def test_creation_requires_canonical_path_and_matching_source(self) -> None:
        for kind, extension in (
            ("JPEG", "jpg"), ("PNG", "png"), ("WEBP", "webp"), ("HEIF", "heif")
        ):
            with self.subTest(kind=kind):
                self.assertEqual(
                    storage.source_path_for_format(kind), f"source/original.{extension}"
                )
        other = self.initial.model_copy(update={"source_path": "source/照片.bin"})
        with self.assertRaises(ValueError):
            storage.create_project(self.root, other, self.source)
        with self.assertRaises(ValueError):
            storage.create_project(self.root, self.initial, self.source + b"x")
        self.assertFalse(self.directory.exists())

    def test_duplicate_creation_preserves_even_an_empty_directory(self) -> None:
        self.directory.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            storage.create_project(self.root, self.initial, self.source)
        self.assertEqual(list(self.directory.iterdir()), [])
        self.directory.rmdir()
        storage.create_project(self.root, self.initial, self.source)
        # 目标已存在时，即使磁盘无法写入，也应直接报告项目冲突。
        with (
            patch.object(os, "fsync", side_effect=PermissionError),
            self.assertRaises(FileExistsError),
        ):
            storage.create_project(self.root, self.changed, self.source)
        saved, _ = storage.load_project(self.root, self.disk_id)
        self.assertEqual(saved, self.initial)
        self.assertEqual(list(self.root.iterdir()), [self.directory])

    def test_legacy_source_path_is_preserved_but_cannot_be_rebound(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        relative = "source/旧版/照片.BIN"
        legacy = self.directory / relative
        legacy.parent.mkdir()
        self.original.rename(legacy)
        payload = json.loads(self.state.read_bytes())
        payload["source_path"] = relative
        self.state.write_text(json.dumps(payload), encoding="utf-8")
        saved, source = storage.load_project(self.root, self.disk_id)
        self.assertEqual(source, self.source)
        self.assertEqual(saved.source_path, relative)
        storage.save_project(self.root, saved)
        before = self.state.read_bytes()
        other = saved.source_image.model_copy(update={"sha256": "0" * 64})
        for field, value in (
            ("source_path", "source/original.png"),
            ("source_format", "JPEG"),
            ("source_image", other),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    storage.save_project(
                        self.root, saved.model_copy(update={field: value})
                    )
                self.assertEqual(self.state.read_bytes(), before)

    def test_invalid_copy_cannot_overwrite_valid_state(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        broken = self.changed.model_copy(update={"schema_version": 2})
        with self.assertRaises(ValidationError):
            storage.save_project(self.root, broken)
        saved, _ = storage.load_project(self.root, self.disk_id)
        self.assertEqual(saved, self.initial)

    def test_inconsistent_history_cannot_be_published(self) -> None:
        editor = self.project.editor
        initial_snapshot = editor.snapshot
        editor.commit(ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}))
        snapshot = editor.undo(RevisionRequest(expected_revision=1))

        # 游标停在基线，重做分支的标识也必须唯一。
        duplicate = snapshot.model_dump()
        history = duplicate["history"]
        history["entries"][0]["id"] = history["baseline"]["id"]
        mismatch = snapshot.model_dump()
        mismatch["current_parameters"]["gamma"] = 1.2

        for reason, parameters in (("重复标识", duplicate), ("游标不一致", mismatch)):
            # 两份文件都满足字段契约，只有恢复时的历史约束被破坏。
            broken = ProjectFile.model_validate(
                self.changed.model_dump() | {"parameters": parameters}
            )
            with self.subTest(reason=reason, operation="create"):
                root = self.root / reason / "create"
                with self.assertRaises(ValueError):
                    storage.create_project(root, broken, self.source)
                self.assertFalse((root / str(self.disk_id)).exists())

            with self.subTest(reason=reason, operation="save"):
                root = self.root / reason / "save"
                storage.create_project(root, self.initial, self.source)
                state = root / str(self.disk_id) / "project.json"
                before = state.read_bytes()
                with self.assertRaises(ValueError):
                    storage.save_project(root, broken)
                self.assertEqual(state.read_bytes(), before)
                saved, source = storage.load_project(root, self.disk_id)
                reopened = ImageProject(
                    source, parameter_snapshot=saved.to_parameter_snapshot()
                )
                self.assertEqual(reopened.editor.snapshot, initial_snapshot)

    def test_load_and_update_reject_invalid_existing_project(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        data = json.loads(self.state.read_bytes())
        for reason, damaged in (
            ("损坏", b"{"),
            ("身份", json.dumps(data | {"project_id": str(uuid4())}).encode()),
            ("控制文件", json.dumps(data | {"source_path": "project.json"}).encode()),
            ("缓存", json.dumps(data | {"source_path": "cache/preview.webp"}).encode()),
        ):
            with self.subTest(reason=reason):
                self.state.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    storage.load_project(self.root, self.disk_id)
                with self.assertRaises(ValueError):
                    storage.save_project(self.root, self.changed)
                self.assertEqual(self.state.read_bytes(), damaged)

    def test_missing_or_changed_source_is_not_loaded(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        self.original.write_bytes(self.source[:-1] + b"x")
        with self.assertRaises(ValueError):
            storage.load_project(self.root, self.disk_id)
        self.original.unlink()
        with self.assertRaises(FileNotFoundError):
            storage.load_project(self.root, self.disk_id)
        with self.assertRaises(FileNotFoundError):
            storage.save_project(self.root, self.changed)

    def test_non_regular_resources_are_rejected(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        for path in (self.state, self.original):
            with self.subTest(path=path):
                content = path.read_bytes()
                path.unlink()
                path.mkdir()
                with self.assertRaises(ValueError):
                    storage.load_project(self.root, self.disk_id)
                with self.assertRaises(ValueError):
                    storage.save_project(self.root, self.changed)
                path.rmdir()
                path.write_bytes(content)

    def test_links_cannot_redirect_project_resources(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        for path in (self.directory, self.state, self.original.parent, self.original):
            with self.subTest(path=path):
                outside = self.root.parent / "other"
                path.rename(outside)
                try:
                    path.symlink_to(outside, target_is_directory=outside.is_dir())
                    with self.assertRaises(ValueError):
                        storage.load_project(self.root, self.disk_id)
                    with self.assertRaises(ValueError):
                        storage.save_project(self.root, self.changed)
                finally:
                    path.unlink(missing_ok=True)
                    outside.rename(path)
        saved, _ = storage.load_project(self.root, self.disk_id)
        self.assertEqual(saved, self.initial)

    def test_hardlinked_resources_are_rejected(self) -> None:
        for resource in ("project.json", self.initial.source_path):
            for operation, argument in (
                (storage.load_project, self.disk_id),
                (storage.save_project, self.changed),
            ):
                with self.subTest(resource=resource, operation=operation.__name__):
                    root = self.root / Path(resource).name / operation.__name__
                    storage.create_project(root, self.initial, self.source)
                    directory = root / str(self.disk_id)
                    state = directory / "project.json"
                    original = directory / self.initial.source_path
                    before = state.read_bytes()
                    alias = root / "alias"
                    try:
                        alias.hardlink_to(directory / resource)
                    except NotImplementedError:
                        self.skipTest("当前平台不支持硬链接")
                    except OSError as error:
                        if errno.errorcode.get(error.errno) in (
                            "ENOSYS", "ENOTSUP", "EOPNOTSUPP"
                        ) or getattr(error, "winerror", None) == 50:
                            self.skipTest(f"当前文件系统不支持硬链接：{error}")
                        raise
                    self.assertTrue(alias.samefile(directory / resource))

                    with self.assertRaises(ValueError):
                        operation(root, argument)
                    self.assertEqual(state.read_bytes(), before)
                    self.assertEqual(original.read_bytes(), self.source)

                    alias.unlink()
                    storage.save_project(root, self.changed)
                    saved, source = storage.load_project(root, self.disk_id)
                    self.assertEqual(saved, self.changed)
                    self.assertEqual(source, self.source)

    def test_json_growth_after_stat_is_still_bounded(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        data = self.state.read_bytes()
        # 打开时模拟多出一个空格的合法 JSON，只有实际读取上限能区分。
        original_open = Path.open

        class GrowingFile(BytesIO):
            def read(self, size: int = -1) -> bytes:
                if size < 0 or size > len(data) + 1:
                    raise AssertionError("读取增长中的文件时必须限制字节数")
                return super().read(size)

        def open_growing_file(path, *args, **kwargs):
            if path == self.state:
                return GrowingFile(data + b" ")
            return original_open(path, *args, **kwargs)

        with (
            patch.object(storage, "_MAX_PROJECT_JSON_BYTES", len(data)),
            patch.object(Path, "open", open_growing_file),
            self.assertRaises(ValueError),
        ):
            storage.load_project(self.root, self.disk_id)

    def test_byte_limits_apply_before_publication_and_on_read(self) -> None:
        # 用样本自身的字节数作边界，不在每次回归中分配大图。
        source_size = len(self.source)
        json_size = len(self.initial.model_dump_json().encode("utf-8"))
        for name, size in (
            ("MAX_INPUT_BYTES", source_size),
            ("_MAX_PROJECT_JSON_BYTES", json_size),
        ):
            with self.subTest(resource=name), patch.object(storage, name, size - 1):
                with self.assertRaises(ValueError):
                    storage.create_project(self.root, self.initial, self.source)
                self.assertFalse(self.directory.exists())

        with (
            patch.object(storage, "MAX_INPUT_BYTES", source_size),
            patch.object(storage, "_MAX_PROJECT_JSON_BYTES", json_size),
        ):
            storage.create_project(self.root, self.initial, self.source)
            saved, _ = storage.load_project(self.root, self.disk_id)
            self.assertEqual(saved, self.initial)
            # 比原文件多出小数秒，旧文件仍符合上限。
            larger = self.initial.model_copy(
                update={"updated_at": self.initial.updated_at.replace(microsecond=1)}
            )
            with self.assertRaises(ValueError):
                storage.save_project(self.root, larger)
            saved, _ = storage.load_project(self.root, self.disk_id)
            self.assertEqual(saved, self.initial)
            self.state.write_bytes(self.state.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                storage.load_project(self.root, self.disk_id)
            self.state.write_bytes(self.initial.model_dump_json().encode())
            self.original.write_bytes(self.source + b"x")
            with self.assertRaises(ValueError):
                storage.save_project(self.root, self.initial)
            with self.assertRaises(ValueError):
                storage.load_project(self.root, self.disk_id)

    def test_history_capacity_is_bounded_even_for_an_empty_history(self) -> None:
        data = self.initial.model_dump()
        data["parameters"]["history"]["limit"] = 1000
        allowed = ProjectFile.model_validate(data)
        storage.create_project(self.root, allowed, self.source)
        data["parameters"]["history"]["limit"] = 1001
        excessive = ProjectFile.model_validate(data)
        with self.assertRaises(ValueError):
            storage.save_project(self.root, excessive)
        saved, source = storage.load_project(self.root, self.disk_id)
        self.assertEqual(saved, allowed)
        reopened = ImageProject(
            source, parameter_snapshot=saved.to_parameter_snapshot()
        )
        self.assertEqual(reopened.editor.snapshot.history.limit, 1000)
        self.state.write_bytes(excessive.model_dump_json().encode())
        with self.assertRaises(ValueError):
            storage.load_project(self.root, self.disk_id)

    def test_failed_creation_leaves_no_partial_project_and_can_retry(self) -> None:
        original_open = Path.open

        def fail_json_write(path, *args, **kwargs):
            if path.name == "project.json":
                raise PermissionError("无法创建项目文件")
            return original_open(path, *args, **kwargs)

        for stage, operation in (
            ("原图同步", patch.object(os, "fsync", side_effect=OSError)),
            ("创建状态文件", patch.object(Path, "open", fail_json_write)),
            ("发布目录", patch.object(Path, "rename", side_effect=OSError)),
        ):
            with self.subTest(stage=stage):
                with operation, self.assertRaises(OSError):
                    storage.create_project(self.root, self.initial, self.source)
                self.assertEqual(list(self.root.iterdir()), [])
        storage.create_project(self.root, self.initial, self.source)
        saved, _ = storage.load_project(self.root, self.disk_id)
        self.assertEqual(saved, self.initial)

    def test_failed_update_preserves_previous_file_and_can_retry(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        before = self.state.read_bytes()
        for operation in ("fsync", "replace"):
            with self.subTest(operation=operation):
                with patch.object(os, operation, side_effect=OSError):
                    with self.assertRaises(OSError) as caught:
                        storage.save_project(self.root, self.changed)
                self.assertNotIsInstance(
                    caught.exception, storage.ProjectDurabilityError
                )
                self.assertEqual(self.state.read_bytes(), before)
                self.assertEqual(
                    set(self.directory.iterdir()), {self.original.parent, self.state}
                )
                saved, _ = storage.load_project(self.root, self.disk_id)
                self.assertEqual(saved, self.initial)
        storage.save_project(self.root, self.changed)
        self.assertEqual(storage.load_project(self.root, self.disk_id)[0], self.changed)

    def test_cleanup_failure_preserves_original_save_error(self) -> None:
        storage.create_project(self.root, self.initial, self.source)
        before = self.state.read_bytes()
        failure = OSError("文件同步失败")
        cleanup = PermissionError("临时文件删除失败")
        with (
            patch.object(os, "fsync", side_effect=failure),
            patch.object(Path, "unlink", side_effect=cleanup),
            self.assertRaises(OSError) as caught,
        ):
            storage.save_project(self.root, self.changed)
        self.assertIs(caught.exception, failure)
        self.assertTrue(any(str(cleanup) in note for note in failure.__notes__))
        self.assertEqual(self.state.read_bytes(), before)
        self.assertEqual(storage.load_project(self.root, self.disk_id)[0], self.initial)

    def test_directory_sync_failure_reports_already_published_state(self) -> None:
        def fail_root_sync(path: Path) -> None:
            if path == self.root:
                raise OSError("项目根目录同步失败")

        with patch.object(storage, "_sync_directory", fail_root_sync):
            with self.assertRaises(storage.ProjectDurabilityError):
                storage.create_project(self.root, self.initial, self.source)
        self.assertEqual(storage.load_project(self.root, self.disk_id)[0], self.initial)
        with patch.object(storage, "_sync_directory", side_effect=OSError):
            with self.assertRaises(storage.ProjectDurabilityError):
                storage.save_project(self.root, self.changed)
        self.assertEqual(storage.load_project(self.root, self.disk_id)[0], self.changed)
