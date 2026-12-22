"""项目创建、保存、重新打开与写入失败后的恢复"""

import errno
import json
import os
import unittest
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from PIL import Image
from pydantic import ValidationError

from prismtune import project_storage as storage
from prismtune.history import MAX_HISTORY_ENTRIES
from prismtune.models.parameters import SuggestedParameters
from prismtune.models.persistence import ProjectFile
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.project import ImageProject


class ProjectStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory())) / "projects"
        self.storage = storage.ProjectStorage(self.root)
        with Image.new("RGB", (96, 64), "red") as image, BytesIO() as buffer:
            image.save(buffer, "PNG")
            self.source = buffer.getvalue()

        self.project = ImageProject(self.source)
        self.disk_id = uuid4()
        self.directory = self.root / str(self.disk_id)
        self.original = self.directory / "original.png"
        self.state = self.directory / "project.json"
        self.initial = ProjectFile.from_project_snapshot(
            self.project.snapshot,
            project_id=self.disk_id,
            name="Sample",
            updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        self.changed = self.initial.model_copy(
            update={"updated_at": datetime(2026, 1, 2, tzinfo=UTC)}
        )

    def test_reopen_preserves_source_history_and_suggestions(self) -> None:
        self.project.disk_project = self.storage.create_project(
            self.initial, self.source
        )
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
        self.project.set_suggestions(suggestions)
        updated = self.project.capture_file()
        self.storage.save_project(updated)
        saved, source = self.storage.load_project(self.disk_id)
        self.assertEqual(saved.project_id, self.disk_id)
        self.assertEqual(saved.suggestion_metadata, updated.suggestion_metadata)
        self.assertEqual(source, self.source)
        self.assertTrue(os.path.samestat(original_stat, self.original.stat()))
        self.assertEqual(original_stat.st_mtime_ns, self.original.stat().st_mtime_ns)

        reopened = ImageProject.from_file(saved, source)
        self.assertNotEqual(reopened.project_id, self.project.project_id)
        self.assertEqual(reopened.editor.snapshot, editor.snapshot)
        self.assertEqual(
            reopened.snapshot.original_metrics, self.initial.original_metrics
        )
        redone = reopened.editor.redo(RevisionRequest(expected_revision=3))
        self.assertEqual(redone.current_parameters, latest.current_parameters)
        self.assertEqual(
            reopened.capture_file().suggestion_metadata, updated.suggestion_metadata
        )

    def test_library_preserves_names_across_pending_saves(self) -> None:
        with patch.object(storage, "MAX_PROJECTS", 2):
            first = self.storage.create_project(self.initial, self.source)
            second = self.project.create_file(" sample ")
            with self.assertRaises(FileExistsError):
                self.storage.create_project(second, self.source)
            second = self.project.create_file("另一版")
            self.storage.create_project(second, self.source)
            library = self.storage.list_projects()
            self.assertEqual(
                library.matching_source(first.source_image.sha256), library.projects
            )
            self.assertEqual(len(library.projects), 2)
            with self.assertRaises(ValueError):
                self.storage.create_project(
                    self.project.create_file("第三版"), self.source
                )

            with self.assertRaises(FileExistsError):
                self.storage.rename_project(second.project_id, first.name)
            # 删除确认按显示名称精确匹配，不能沿用重名检查的大小写折叠
            with self.assertRaises(storage.ProjectNameChangedError):
                self.storage.delete_project(first.project_id, expected_name="sample")
            self.storage.rename_project(first.project_id, "原始版本")
            self.storage.save_project(self.changed)
            saved, _ = self.storage.load_project(first.project_id)
            self.assertEqual(saved.name, "原始版本")
            self.storage.delete_project(second.project_id, expected_name=second.name)
            self.assertEqual(self.storage.list_projects().projects, (saved.summary,))
            self.storage.create_project(second, self.source)

    def test_unavailable_project_does_not_hide_healthy_projects(self) -> None:
        self.storage.create_project(self.initial, self.source)
        broken = uuid4()
        (self.root / str(broken)).mkdir()
        extra = self.directory / "note.txt"
        extra.write_text("保留", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.storage.delete_project(self.disk_id, expected_name=self.initial.name)
        self.assertTrue(extra.exists())
        # 外部新增的损坏目录在服务重启重建索引时发现
        library = storage.ProjectStorage(self.root).list_projects()
        self.assertEqual(library.unavailable, (broken,))
        self.assertEqual(library.projects, (self.initial.summary,))

    def test_creation_uses_fixed_filename_and_checks_digest(self) -> None:
        for kind, extension in (
            ("JPEG", "jpg"),
            ("PNG", "png"),
            ("WEBP", "webp"),
            ("HEIF", "heic"),
        ):
            with self.subTest(kind=kind):
                project = self.initial.model_copy(update={"source_format": kind})
                self.assertEqual(project.source_filename, f"original.{extension}")
        with self.assertRaises(ValueError):
            self.storage.create_project(self.initial, self.source + b"x")
        self.assertFalse(self.directory.exists())

    def test_duplicate_creation_preserves_even_an_empty_directory(self) -> None:
        self.directory.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.storage.create_project(self.initial, self.source)
        self.assertEqual(list(self.directory.iterdir()), [])
        self.directory.rmdir()
        self.storage.create_project(self.initial, self.source)
        # 目标已存在时，即使磁盘无法写入，也应直接报告项目冲突
        with (
            patch.object(os, "fsync", side_effect=PermissionError),
            self.assertRaises(FileExistsError),
        ):
            self.storage.create_project(self.changed, self.source)
        saved, _ = self.storage.load_project(self.disk_id)
        self.assertEqual(saved, self.initial)
        self.assertEqual(list(self.root.iterdir()), [self.directory])

    def test_save_preserves_creation_time_and_source_binding(self) -> None:
        self.storage.create_project(self.initial, self.source)
        saved, _ = self.storage.load_project(self.disk_id)
        before = self.state.read_bytes()
        other = saved.source_image.model_copy(update={"sha256": "0" * 64})
        for field, value in (
            ("created_at", self.changed.updated_at),
            ("source_format", "JPEG"),
            ("source_image", other),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    self.storage.save_project(saved.model_copy(update={field: value}))
                self.assertEqual(self.state.read_bytes(), before)

    def test_invalid_copy_cannot_overwrite_valid_state(self) -> None:
        self.storage.create_project(self.initial, self.source)
        # model_copy 可以跳过字段校验，保存前仍须发现嵌套快照中的非法值
        snapshot = self.changed.parameters
        invalid = snapshot.current_parameters.model_copy(update={"gamma": 0.0})
        parameters = snapshot.model_copy(update={"current_parameters": invalid})
        broken = self.changed.model_copy(update={"parameters": parameters})
        with self.assertRaises(ValidationError):
            self.storage.save_project(broken)
        saved, _ = self.storage.load_project(self.disk_id)
        self.assertEqual(saved, self.initial)

    def test_inconsistent_history_cannot_be_published(self) -> None:
        editor = self.project.editor
        editor.commit(ParameterUpdate(expected_revision=0, parameters={"gamma": 1.2}))
        snapshot = editor.undo(RevisionRequest(expected_revision=1))

        # 游标停在基线，重做分支的标识也必须唯一
        duplicate = snapshot.model_dump()
        history = duplicate["history"]
        history["entries"][0]["id"] = history["baseline"]["id"]
        mismatch = snapshot.model_dump()
        mismatch["current_parameters"]["gamma"] = 1.2

        for reason, parameters in (("重复标识", duplicate), ("游标不一致", mismatch)):
            with self.subTest(reason=reason):
                broken = ProjectFile.model_validate(
                    self.changed.model_dump() | {"parameters": parameters}
                )
                root = self.root / reason
                library = storage.ProjectStorage(root)
                with self.assertRaises(ValueError):
                    library.create_project(broken, self.source)
                self.assertFalse((root / str(self.disk_id)).exists())

                library.create_project(self.initial, self.source)
                with self.assertRaises(ValueError):
                    library.save_project(broken)
                self.assertEqual(library.load_project(self.disk_id)[0], self.initial)

    def test_load_and_update_reject_invalid_existing_project(self) -> None:
        self.storage.create_project(self.initial, self.source)
        data = json.loads(self.state.read_bytes())
        for reason, damaged in (
            ("损坏", b"{"),
            ("身份", json.dumps(data | {"project_id": str(uuid4())}).encode()),
            ("非法名称", json.dumps(data | {"name": " "}).encode()),
            ("未知格式", json.dumps(data | {"source_format": "BIN"}).encode()),
        ):
            with self.subTest(reason=reason):
                self.state.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    self.storage.load_project(self.disk_id)
                with self.assertRaises(ValueError):
                    self.storage.save_project(self.changed)
                self.assertEqual(self.state.read_bytes(), damaged)

    def test_missing_or_changed_source_is_not_loaded(self) -> None:
        self.storage.create_project(self.initial, self.source)
        self.original.write_bytes(self.source[:-1] + b"x")
        with self.assertRaises(ValueError):
            self.storage.load_project(self.disk_id)
        self.original.unlink()
        with self.assertRaises(FileNotFoundError):
            self.storage.load_project(self.disk_id)
        with self.assertRaises(FileNotFoundError):
            self.storage.save_project(self.changed)

    def test_invalid_resources_cannot_be_read_or_updated(self) -> None:
        self.storage.create_project(self.initial, self.source)
        for path in (self.state, self.original):
            with self.subTest(path=path):
                outside = self.root / "other"
                path.rename(outside)
                path.mkdir()
                self._assert_rejected()
                path.rmdir()
                path.symlink_to(outside)
                self._assert_rejected()
                path.unlink()
                outside.rename(path)

        # 项目目录本身也可能被替换为指向其他目录的链接
        outside = self.root / "other"
        self.directory.rename(outside)
        self.directory.symlink_to(outside, target_is_directory=True)
        self._assert_rejected()

    def _assert_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.storage.load_project(self.disk_id)
        with self.assertRaises(ValueError):
            self.storage.save_project(self.changed)

    def test_hardlinked_resources_are_rejected(self) -> None:
        self.storage.create_project(self.initial, self.source)
        alias = self.root / "alias"
        for path in (self.state, self.original):
            with self.subTest(path=path):
                try:
                    alias.hardlink_to(path)
                except NotImplementedError:
                    self.skipTest("当前平台不支持硬链接")
                except OSError as error:
                    if (
                        error.errno in (errno.ENOSYS, errno.ENOTSUP)
                        or getattr(error, "winerror", None) == 50
                    ):
                        self.skipTest("当前文件系统不支持硬链接")
                    raise
                self._assert_rejected()
                alias.unlink()
        self.assertEqual(self.storage.load_project(self.disk_id)[0], self.initial)

    def test_byte_limits_apply_before_publication_and_on_read(self) -> None:
        # 用样本自身的字节数作边界，不在每次回归中分配大图
        source_size = len(self.source)
        json_size = len(self.initial.model_dump_json().encode("utf-8"))
        for name, size in (
            ("MAX_INPUT_BYTES", source_size),
            ("_MAX_PROJECT_JSON_BYTES", json_size),
        ):
            with self.subTest(resource=name), patch.object(storage, name, size - 1):
                with self.assertRaises(ValueError):
                    self.storage.create_project(self.initial, self.source)
                self.assertFalse(self.directory.exists())

        with (
            patch.object(storage, "MAX_INPUT_BYTES", source_size),
            patch.object(storage, "_MAX_PROJECT_JSON_BYTES", json_size),
        ):
            self.storage.create_project(self.initial, self.source)
            saved, _ = self.storage.load_project(self.disk_id)
            self.assertEqual(saved, self.initial)
            # 比原文件多出小数秒，旧文件仍符合上限
            larger = self.initial.model_copy(
                update={"updated_at": self.initial.updated_at.replace(microsecond=1)}
            )
            with self.assertRaises(ValueError):
                self.storage.save_project(larger)
            saved, _ = self.storage.load_project(self.disk_id)
            self.assertEqual(saved, self.initial)
            self.state.write_bytes(self.state.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                self.storage.load_project(self.disk_id)
            self.state.write_bytes(self.initial.model_dump_json().encode())
            self.original.write_bytes(self.source + b"x")
            with self.assertRaises(ValueError):
                self.storage.save_project(self.initial)
            with self.assertRaises(ValueError):
                self.storage.load_project(self.disk_id)

    def test_history_capacity_is_bounded_even_for_an_empty_history(self) -> None:
        self.storage.create_project(self.initial, self.source)
        saved, source = self.storage.load_project(self.disk_id)
        reopened = ImageProject(source, parameter_snapshot=saved.parameters)
        self.assertEqual(reopened.editor.snapshot.history.limit, MAX_HISTORY_ENTRIES)
        payload = json.loads(self.state.read_bytes())
        payload["parameters"]["history"]["limit"] = MAX_HISTORY_ENTRIES + 1
        self.state.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.storage.load_project(self.disk_id)

    def test_failed_creation_leaves_no_partial_project_and_can_retry(self) -> None:
        for operation in (
            patch.object(os, "fsync", side_effect=OSError),
            patch.object(Path, "rename", side_effect=OSError),
        ):
            with operation, self.assertRaises(OSError):
                self.storage.create_project(self.initial, self.source)
            self.assertEqual(list(self.root.iterdir()), [])
        self.storage.create_project(self.initial, self.source)
        saved, _ = self.storage.load_project(self.disk_id)
        self.assertEqual(saved, self.initial)

    def test_failed_update_preserves_previous_file_and_can_retry(self) -> None:
        self.storage.create_project(self.initial, self.source)
        before = self.state.read_bytes()
        for module, operation in (
            (storage, "NamedTemporaryFile"),
            (os, "fsync"),
            (os, "replace"),
        ):
            with self.subTest(operation=operation):
                with (
                    patch.object(module, operation, side_effect=OSError),
                    self.assertRaises(OSError) as caught,
                ):
                    self.storage.save_project(self.changed)
                self.assertNotIsInstance(
                    caught.exception, storage.ProjectDurabilityError
                )
                self.assertEqual(self.state.read_bytes(), before)
                self.assertEqual(
                    set(self.directory.iterdir()), {self.original, self.state}
                )
                saved, _ = self.storage.load_project(self.disk_id)
                self.assertEqual(saved, self.initial)
        self.storage.save_project(self.changed)
        self.assertEqual(self.storage.load_project(self.disk_id)[0], self.changed)

    def test_directory_sync_failure_reports_already_published_state(self) -> None:
        def fail_root_sync(path: Path) -> None:
            if path == self.root:
                raise OSError("项目根目录同步失败")

        with (
            patch.object(storage, "_sync_directory", fail_root_sync),
            self.assertRaises(storage.ProjectDurabilityError),
        ):
            self.storage.create_project(self.initial, self.source)
        self.assertEqual(self.storage.load_project(self.disk_id)[0], self.initial)
        with (
            patch.object(storage, "_sync_directory", side_effect=OSError),
            self.assertRaises(storage.ProjectDurabilityError),
        ):
            self.storage.save_project(self.changed)
        self.assertEqual(self.storage.load_project(self.disk_id)[0], self.changed)
        self.assertEqual(self.storage.list_projects().projects, (self.changed.summary,))
