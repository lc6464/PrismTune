"""项目持久化文件的字段契约、JSON 往返与恢复兼容测试"""

import json
import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import ValidationError

from prismtune.editor import ParameterEditor
from prismtune.models.parameters import ImageParameters, SuggestedParameters
from prismtune.models.persistence import ProjectFile, SuggestionMetadata
from prismtune.models.project import ProjectSnapshot, SourceImageInfo
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot
from prismtune.project import ImageProject

_FIXTURES = Path(__file__).with_name("fixtures")
_CURRENT_FILE = _FIXTURES / "project-v1.json"
_SOURCE_PATH = "source/original.png"


def _commit(editor: ParameterEditor, **parameters: float) -> ParameterSnapshot:
    return editor.commit(
        ParameterUpdate(
            expected_revision=editor.snapshot.revision, parameters=parameters
        )
    )


def _revision(editor: ParameterEditor) -> RevisionRequest:
    return RevisionRequest(expected_revision=editor.snapshot.revision)


class ProjectRoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 随机纹理使原图对比度偏离零值，便于发现合法但错误的指标替换
        pixels = np.random.default_rng(26).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        with Image.fromarray(pixels) as image, BytesIO() as buffer:
            image.save(buffer, "PNG")
            cls.source_bytes = buffer.getvalue()

        project = ImageProject(cls.source_bytes)
        cls.without_suggestions = project.snapshot
        cls.suggested = SuggestedParameters(
            exposure=0.25, gamma=1.2, contrast=0.1, denoising=0.05, sharpening=0.3
        )
        project.editor.set_suggestions(cls.suggested)
        cls.snapshot = project.snapshot
        cls.disk_id = uuid4()
        cls.saved_at = datetime(
            2026, 12, 19, 21, 30, tzinfo=timezone(timedelta(hours=8))
        )
        cls.metadata = SuggestionMetadata(
            source_sha256=cls.snapshot.source_image.sha256,
            algorithm_version="test-1.2",
            generated_at=cls.saved_at - timedelta(minutes=5),
        )

    def _project_file(
        self,
        state: ProjectSnapshot,
        *,
        metadata: SuggestionMetadata | None,
        updated_at: datetime | None = None,
    ) -> ProjectFile:
        return ProjectFile.from_project_snapshot(
            state,
            project_id=self.disk_id,
            source_path=_SOURCE_PATH,
            source_format="PNG",
            suggestion_metadata=metadata,
            updated_at=updated_at,
        )

    def _save_parameters(self, parameters: ParameterSnapshot) -> str:
        """复用原图及其指标，编辑状态由各个用例独立创建"""
        state = self.without_suggestions.model_copy(update={"parameters": parameters})
        return self._project_file(state, metadata=None).model_dump_json()

    def test_project_file_preserves_metadata_and_original_metrics(self) -> None:
        state = self.snapshot
        saved = self._project_file(
            state, metadata=self.metadata, updated_at=self.saved_at
        )
        raw = saved.model_dump_json()
        data = json.loads(raw)

        # 固定样本约束磁盘字段，实际值与运行时快照对照
        self.assertEqual(data.keys(), json.loads(_CURRENT_FILE.read_bytes()).keys())
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["project_id"], str(self.disk_id))
        self.assertNotEqual(data["project_id"], str(state.project_id))
        self.assertEqual(data["source_path"], _SOURCE_PATH)
        self.assertEqual(data["source_format"], "PNG")
        self.assertEqual(
            datetime.fromisoformat(data["updated_at"]),
            datetime(2026, 12, 19, 13, 30, tzinfo=timezone.utc),
        )

        # 原图信息与指标直接对照原始项目快照，防止保存另一组合法但错误的数值
        source = data["source_image"]
        self.assertEqual((source["width"], source["height"]), (96, 64))
        self.assertEqual(source, state.source_image.model_dump(mode="json"))
        metrics = data["original_metrics"]
        self.assertGreater(metrics["contrast"]["luma_std"], 0.0)
        self.assertEqual(metrics, state.original_metrics.model_dump(mode="json"))

        restored = ProjectFile.model_validate_json(raw)
        self.assertEqual(restored.source_image, state.source_image)
        self.assertEqual(restored.original_metrics, state.original_metrics)

    def test_source_format_is_independent_of_filename(self) -> None:
        for source_format in ("JPEG", "PNG", "WEBP", "HEIF"):
            with self.subTest(source_format=source_format):
                path = "Source/照片🌈_AbC.BIN"
                saved = ProjectFile.from_project_snapshot(
                    self.without_suggestions,
                    project_id=self.disk_id,
                    source_path=path,
                    source_format=source_format,
                )
                payload = saved.model_dump_json()
                encoded = json.loads(payload)
                self.assertEqual(encoded["source_format"], source_format)
                self.assertEqual(encoded["source_path"], path)
                restored = ProjectFile.model_validate_json(payload)
                self.assertEqual(restored.source_format, source_format)
                self.assertEqual(restored.source_path, path)

    def test_unavailable_neutral_color_remains_null(self) -> None:
        # 纯红图没有近中性色样本，缺少统计结果与均值为零含义不同
        with Image.new("RGB", (96, 64), "red") as image, BytesIO() as buffer:
            image.save(buffer, "PNG")
            state = ImageProject(buffer.getvalue()).snapshot
        self.assertIsNone(state.original_metrics.color.neutral_ab_mean)

        raw = self._project_file(state, metadata=None).model_dump_json()
        color = json.loads(raw)["original_metrics"]["color"]
        self.assertIsNone(color["neutral_ab_mean"])
        restored = ProjectFile.model_validate_json(raw)
        self.assertIsNone(restored.original_metrics.color.neutral_ab_mean)

    def test_reopen_recomputes_metrics_and_preserves_suggestion_metadata(self) -> None:
        project = ImageProject(
            self.source_bytes, parameter_snapshot=self.snapshot.parameters
        )
        edited = _commit(project.editor, exposure=0.5)
        saved = self._project_file(
            project.snapshot, metadata=self.metadata, updated_at=self.saved_at
        )

        # 打开项目应按原图重算指标，不能把文件中的旧统计值写回
        payload = json.loads(saved.model_dump_json())
        payload["original_metrics"]["contrast"]["luma_std"] = 0.125
        previous = ProjectFile.model_validate_json(json.dumps(payload))
        restored = ImageProject(
            self.source_bytes, parameter_snapshot=previous.to_parameter_snapshot()
        )
        state = restored.snapshot
        self.assertNotEqual(state.project_id, project.project_id)
        self.assertNotEqual(state.original_metrics, previous.original_metrics)
        self.assertEqual(state.original_metrics, self.snapshot.original_metrics)
        self.assertEqual(state.parameters, edited)

        # 后续编辑只更新保存时间，沿用磁盘身份和建议生成记录
        changed = _commit(restored.editor, gamma=1.1)
        later = self.saved_at + timedelta(minutes=1)
        next_file = ProjectFile.from_project_snapshot(
            restored.snapshot,
            project_id=previous.project_id,
            source_path=previous.source_path,
            source_format=previous.source_format,
            suggestion_metadata=previous.suggestion_metadata,
            updated_at=later,
        )
        result = ProjectFile.model_validate_json(next_file.model_dump_json())
        self.assertEqual(result.project_id, self.disk_id)
        self.assertEqual(result.original_metrics, state.original_metrics)
        self.assertEqual(result.to_parameter_snapshot(), changed)
        self.assertEqual(result.updated_at, later)
        self.assertEqual(result.suggestion_metadata, self.metadata)
        generated = result.suggestion_metadata.generated_at
        self.assertEqual(generated.utcoffset(), timedelta(0))
        self.assertEqual(generated, self.saved_at - timedelta(minutes=5))

    def test_factory_requires_metadata_exactly_when_suggestions_exist(self) -> None:
        # 两种快照来自同一项目，单独改变元数据是否存在
        for state, metadata in (
            (self.without_suggestions, self.metadata),
            (self.snapshot, None),
        ):
            with self.subTest(has_metadata=metadata is not None):
                with self.assertRaises(ValidationError) as caught:
                    self._project_file(state, metadata=metadata)
                self.assertEqual([e["loc"] for e in caught.exception.errors()], [()])

    def test_same_revision_keeps_each_suggestion_and_its_metadata(self) -> None:
        project = ImageProject(self.source_bytes)
        before = _commit(project.editor, denoising=0.35)
        files = []

        # 连续发布后再回读，区分无法估计、明确关闭和建议指定强度
        for index, strength in enumerate((None, 0.0, 0.4)):
            suggestions = SuggestedParameters(
                **(self.suggested.model_dump() | {"denoising": strength})
            )
            metadata = SuggestionMetadata(
                source_sha256=project.snapshot.source_image.sha256,
                algorithm_version=f"test-{index}",
                generated_at=self.saved_at - timedelta(minutes=3 - index),
            )
            project.editor.set_suggestions(suggestions)
            saved = self._project_file(project.snapshot, metadata=metadata)
            files.append((saved, suggestions, metadata))

        for saved, expected, metadata in files:
            with self.subTest(denoising=expected.denoising):
                raw = saved.model_dump_json()
                encoded = json.loads(raw)["parameters"]["suggested_parameters"]
                self.assertEqual(encoded["denoising"], expected.denoising)
                self.assertIs(type(encoded["denoising"]), type(expected.denoising))
                restored = ProjectFile.model_validate_json(raw)
                self.assertEqual(restored.suggestion_metadata, metadata)
                snapshot = restored.to_parameter_snapshot()
                current = ParameterEditor.from_snapshot(snapshot).snapshot
                self.assertEqual(current.suggested_parameters, expected)
                self.assertEqual(current.current_parameters, before.current_parameters)
                self.assertEqual(current.history, before.history)
                self.assertEqual(current.revision, before.revision)

    def test_later_edits_leave_captured_snapshot_and_file_unchanged(self) -> None:
        project = ImageProject(
            self.source_bytes, parameter_snapshot=self.snapshot.parameters
        )
        _commit(project.editor, contrast=-0.2)
        project.editor.undo(_revision(project.editor))
        captured = project.snapshot
        before = captured.model_dump_json()
        saved = self._project_file(captured, metadata=self.metadata)
        raw = saved.model_dump_json()
        # 在重做分支上提交新编辑，旧快照仍须能恢复原先的重做目标
        changed = _commit(project.editor, gamma=1.1)
        self.assertFalse(changed.history.can_redo)
        self.assertEqual(captured.model_dump_json(), before)
        self.assertEqual(saved.model_dump_json(), raw)
        editor = ParameterEditor.from_snapshot(saved.to_parameter_snapshot())
        redone = editor.redo(_revision(editor))
        self.assertEqual(redone.current_parameters.contrast, -0.2)

    def test_project_file_preserves_parameters_and_history(self) -> None:
        # 保留一条重做记录，按提交时的身份核对文件中的顺序
        project = ImageProject(
            self.source_bytes, parameter_snapshot=self.snapshot.parameters
        )
        editor = project.editor
        _commit(
            editor,
            exposure=-1.25,
            gamma=1.6,
            contrast=0.45,
            denoising=0.35,
            sharpening=0.65,
        )
        _commit(editor, exposure=0.5)
        latest = _commit(editor, contrast=-0.2)
        current = editor.undo(_revision(editor))
        saved = self._project_file(project.snapshot, metadata=self.metadata)
        raw = saved.model_dump_json()
        parameters = json.loads(raw)["parameters"]
        self.assertEqual(parameters["revision"], current.revision)
        self.assertEqual(
            parameters["current_parameters"], current.current_parameters.model_dump()
        )
        self.assertEqual(
            parameters["suggested_parameters"], self.suggested.model_dump()
        )

        history = parameters["history"]
        self.assertEqual(history["baseline"]["id"], str(current.history.baseline.id))
        self.assertEqual(
            [entry["id"] for entry in history["entries"]],
            [str(entry.id) for entry in latest.history.entries],
        )
        self.assertEqual(history["cursor"], current.history.cursor)
        self.assertEqual(history["limit"], current.history.limit)
        self.assertEqual(history["entries"][-1]["parameters"]["contrast"], -0.2)

        restored = ProjectFile.model_validate_json(raw)
        snapshot = restored.to_parameter_snapshot()
        self.assertIsInstance(snapshot, ParameterSnapshot)
        self.assertEqual(snapshot, current)
        recovered = ParameterEditor.from_snapshot(snapshot)
        redone = recovered.redo(_revision(recovered))
        self.assertEqual(redone.current_parameters, latest.current_parameters)

    def test_initial_neutral_project_is_accepted(self) -> None:
        # 零版本、空历史和尚无建议都是新项目的合法状态，不能被当成缺失字段
        neutral = ParameterEditor().snapshot
        text = self._save_parameters(neutral)

        data = json.loads(text)
        parameters = data["parameters"]
        self.assertEqual(parameters["revision"], 0)
        self.assertIsNone(parameters["suggested_parameters"])
        self.assertIsNone(data["suggestion_metadata"])
        self.assertEqual(parameters["history"]["entries"], [])
        self.assertEqual(parameters["history"]["cursor"], 0)
        restored = ProjectFile.model_validate_json(text)
        recovered = ParameterEditor.from_snapshot(restored.to_parameter_snapshot())
        self.assertEqual(recovered.snapshot, neutral)

    def test_evicted_history_keeps_non_neutral_baseline(self) -> None:
        editor = ParameterEditor(history_limit=2)
        for exposure in (0.4, 0.8, 1.2, 1.6):
            _commit(editor, exposure=exposure)
        editor.undo(_revision(editor))
        text = self._save_parameters(editor.snapshot)

        history = json.loads(text)["parameters"]["history"]
        self.assertEqual(history["baseline"]["parameters"]["exposure"], 0.8)
        self.assertEqual(
            [entry["parameters"]["exposure"] for entry in history["entries"]],
            [1.2, 1.6],
        )
        self.assertEqual((history["cursor"], history["limit"]), (1, 2))

        restored = ProjectFile.model_validate_json(text)
        self.assertEqual(restored.to_parameter_snapshot(), editor.snapshot)

    def test_identical_parameters_keep_distinct_history_ids(self) -> None:
        editor = ParameterEditor()
        first = _commit(editor, exposure=0.5)
        _commit(editor, exposure=1.0)
        third = _commit(editor, exposure=0.5)

        restored = ProjectFile.model_validate_json(self._save_parameters(third))
        entries = restored.parameters.history.entries
        self.assertEqual(entries[0].parameters, entries[2].parameters)
        self.assertEqual(
            (entries[0].id, entries[2].id),
            (first.history.entries[0].id, third.history.entries[2].id),
        )
        self.assertNotEqual(entries[0].id, entries[2].id)

    def test_updated_at_defaults_to_current_utc_and_requires_timezone(self) -> None:
        before = datetime.now(timezone.utc)
        project_file = ProjectFile.from_project_snapshot(
            self.without_suggestions,
            project_id=self.disk_id,
            source_path=_SOURCE_PATH,
            source_format="PNG",
        )
        after = datetime.now(timezone.utc)
        self.assertLessEqual(before, project_file.updated_at)
        self.assertLessEqual(project_file.updated_at, after)
        self.assertEqual(project_file.updated_at.utcoffset(), timedelta(0))

        stamp = datetime(2026, 1, 1, 8, tzinfo=timezone(timedelta(hours=8)))
        saved = self._project_file(
            self.snapshot, metadata=self.metadata, updated_at=stamp
        )
        self.assertEqual(saved.updated_at, datetime(2026, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(saved.updated_at.utcoffset(), timedelta(0))

        with self.assertRaises(ValidationError):
            self._project_file(
                self.snapshot, metadata=self.metadata, updated_at=datetime(2026, 12, 19)
            )

    def test_factory_revalidates_nested_models(self) -> None:
        with self.assertRaises(TypeError):
            ProjectFile.from_project_snapshot(
                self.snapshot.model_dump(),  # type: ignore[arg-type]
                project_id=self.disk_id,
                source_path=_SOURCE_PATH,
                source_format="PNG",
            )

        # 每个来源分别验证非模型输入、错置的模型和深层损坏的值
        parameters = self.snapshot.parameters
        source = self.snapshot.source_image
        metrics = self.snapshot.original_metrics
        bad_contrast = metrics.contrast.model_copy(update={"luma_std": float("nan")})
        bad_history = parameters.history.model_copy(update={"cursor": 9})
        for field, value in (
            ("source_image", None),
            ("source_image", parameters),
            ("source_image", source.model_copy(update={"width": 0})),
            ("original_metrics", "text"),
            ("original_metrics", source),
            ("original_metrics", metrics.model_copy(update={"contrast": bad_contrast})),
            ("parameters", 7),
            ("parameters", {}),
            ("parameters", source),
            ("parameters", parameters.model_copy(update={"history": bad_history})),
        ):
            broken = self.snapshot.model_copy(update={field: value})
            with self.subTest(field=field, value=type(value).__name__):
                with self.assertRaises(ValidationError) as caught:
                    self._project_file(broken, metadata=self.metadata)
                roots = {e["loc"][:1] for e in caught.exception.errors()}
                self.assertEqual(roots, {(field,)})

    def test_manual_defaults_cannot_complete_partial_suggestions(self) -> None:
        parameters = self.snapshot.parameters.model_copy(
            update={"suggested_parameters": ImageParameters(exposure=0.5)}
        )
        broken = self.snapshot.model_copy(update={"parameters": parameters})
        with self.assertRaises(ValidationError) as caught:
            self._project_file(broken, metadata=self.metadata)
        self.assertIn(
            ("parameters", "suggested_parameters", "denoising"),
            {error["loc"] for error in caught.exception.errors()},
        )

    def test_factory_revalidates_metadata(self) -> None:
        broken = self.metadata.model_copy(update={"algorithm_version": ""})
        with self.assertRaises(ValidationError) as caught:
            self._project_file(self.snapshot, metadata=broken)
        self.assertEqual(
            caught.exception.errors()[0]["loc"],
            ("suggestion_metadata", "algorithm_version"),
        )

    def test_evicted_baseline_requires_parameters(self) -> None:
        # 非中性历史基线缺失 exposure 时同样必须拒绝，不能静默回退为 0.0
        evicted_editor = ParameterEditor(history_limit=2)
        for exposure in (0.4, 0.8, 1.2):
            _commit(evicted_editor, exposure=exposure)
        evicted_payload = json.loads(self._save_parameters(evicted_editor.snapshot))
        del evicted_payload["parameters"]["history"]["baseline"]["parameters"][
            "exposure"
        ]
        with self.assertRaises(ValidationError) as caught:
            ProjectFile.model_validate_json(json.dumps(evicted_payload))
        self.assertEqual(
            caught.exception.errors()[0]["loc"],
            ("parameters", "history", "baseline", "parameters", "exposure"),
        )

    def test_missing_entries_with_redo_at_baseline(self) -> None:
        # 游标位于基线时，缺失 entries 会静默丢弃整条重做分支
        editor = ParameterEditor()
        _commit(editor, exposure=0.5)
        undone = editor.undo(_revision(editor))
        undone_payload = json.loads(self._save_parameters(undone))
        del undone_payload["parameters"]["history"]["entries"]
        with self.assertRaises(ValidationError) as caught:
            ProjectFile.model_validate_json(json.dumps(undone_payload))
        self.assertEqual(
            caught.exception.errors()[0]["loc"], ("parameters", "history", "entries")
        )


class ProjectFileJsonTests(unittest.TestCase):
    """从重构前的固定文件验证读取契约，避免写入和读取同时改变掩盖问题"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.valid_json = _CURRENT_FILE.read_text(encoding="utf-8")

    def _payload(self) -> dict:
        return json.loads(self.valid_json)

    def _assert_field_rejected(
        self, payload: object, expected_loc: tuple[str | int, ...]
    ) -> None:
        """断言 JSON 被拒绝，且结构化错误位置精确命中目标字段"""
        with self.assertRaises(ValidationError) as context:
            ProjectFile.model_validate_json(json.dumps(payload))
        locs = {error["loc"] for error in context.exception.errors()}
        self.assertIn(expected_loc, locs, f"错误位置 {locs} 未命中 {expected_loc}")

    def _assert_invalid_values(
        self, path: tuple[str | int, ...], *values: object
    ) -> None:
        """每次只替换一个字段，错误须定位到该字段"""
        for value in values:
            with self.subTest(path=path, value=value):
                payload = self._payload()
                parent = payload
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                self._assert_field_rejected(payload, path)

    def test_development_file_before_color_metrics(self) -> None:
        # 旧开发文件缺少颜色指标，不能把它当作完整的当前文件读取
        path = _FIXTURES / "project-93ec871.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        self.assertEqual(data["schema_version"], 1)
        self.assertNotIn("color", data["original_metrics"])
        with self.assertRaises(ValidationError) as caught:
            ProjectFile.model_validate_json(raw)
        self.assertEqual(
            [(e["loc"], e["type"]) for e in caught.exception.errors()],
            [(("original_metrics", "color"), "missing")],
        )

    def test_current_file_restores_history_and_suggestions(self) -> None:
        saved = ProjectFile.model_validate_json(self.valid_json)
        # 重复读取同一文件时不得重新生成历史标识
        self.assertEqual(ProjectFile.model_validate_json(self.valid_json), saved)
        editor = ParameterEditor.from_snapshot(saved.to_parameter_snapshot())
        self.assertEqual(editor.snapshot.revision, 4)
        self.assertEqual(editor.snapshot.history.cursor, 2)
        self.assertEqual(editor.snapshot.suggested_parameters.denoising, 0.05)
        self.assertEqual(saved.suggestion_metadata.algorithm_version, "test-1.2")
        self.assertEqual(
            str(editor.snapshot.history.baseline.id),
            "537d357d-a3bd-4b0e-9791-22418a9cf0d0",
        )
        redone = editor.redo(_revision(editor))
        self.assertEqual(redone.current_parameters.contrast, -0.2)

    def test_parameter_definitions_match_editor_and_reject_changes(self) -> None:
        data = self._payload()
        self.assertEqual(data["neutral_parameters"], ImageParameters().model_dump())
        bounds = data["parameter_bounds"]
        for name, field in ImageParameters.model_json_schema()["properties"].items():
            self.assertEqual(bounds["minimum"][name], field["minimum"])
            self.assertEqual(bounds["maximum"][name], field["maximum"])

        # 这些值都能作为合法编辑值，只有核对参数定义才能发现替换。
        for group, name, value in (
            ("neutral_parameters", "gamma", 1.1),
            ("minimum", "exposure", -2.5),
            ("maximum", "sharpening", 0.9),
        ):
            payload = self._payload()
            if group == "neutral_parameters":
                field = group
                payload[group][name] = value
            else:
                field = "parameter_bounds"
                payload[field][group][name] = value
            with self.subTest(group=group):
                self._assert_field_rejected(payload, (field,))

    def test_suggestion_metadata_must_match_suggestions_and_source(self) -> None:
        payload = self._payload()
        payload["suggestion_metadata"] = None
        self._assert_field_rejected(payload, ())

        payload = self._payload()
        payload["parameters"]["suggested_parameters"] = None
        self._assert_field_rejected(payload, ())

        payload = self._payload()
        payload["suggestion_metadata"]["source_sha256"] = "0" * 64
        self._assert_field_rejected(payload, ())

    def test_invalid_suggestion_algorithm_version(self) -> None:
        self._assert_invalid_values(
            ("suggestion_metadata", "algorithm_version"), "  ", "1.0\nbeta", "1.0\x00"
        )

    def test_json_requires_aware_timestamps(self) -> None:
        for path in (("updated_at",), ("suggestion_metadata", "generated_at")):
            self._assert_invalid_values(
                path,
                "2026-12-19T13:30:00",
                1766150000,
                1766150000.25,
                "1766150000",
                "+1766150000",
                "-0.5",
                "1766150000000",
                "1.76615E+9",
                "2026-01-01_08:00:00Z",
                "2026-02-30T00:00:00Z",
                "invalid",
                None,
            )

        # 两种时区表示同一时刻，超出微秒的部分沿用解析器的截断规则。
        payload = self._payload()
        payload["updated_at"] = "2026-01-01T08:00:00.1234569+08:00"
        utc = "2026-01-01T00:00:00.123456Z"
        payload["suggestion_metadata"]["generated_at"] = utc
        saved = ProjectFile.model_validate_json(json.dumps(payload))
        raw = saved.model_dump_json()
        encoded = json.loads(raw)
        self.assertEqual(encoded["updated_at"], utc)
        self.assertEqual(encoded["suggestion_metadata"]["generated_at"], utc)
        expected = datetime(2026, 1, 1, microsecond=123456, tzinfo=timezone.utc)
        for item in (saved, ProjectFile.model_validate_json(raw)):
            self.assertEqual(item.updated_at, expected)
            self.assertEqual(item.updated_at.utcoffset(), timedelta(0))
            generated = item.suggestion_metadata.generated_at
            self.assertEqual(generated, expected)
            self.assertEqual(generated.utcoffset(), timedelta(0))

    def test_required_top_level_fields(self) -> None:
        source = self._payload()
        for field in source:
            payload = source.copy()
            del payload[field]
            with self.subTest(missing=field):
                self._assert_field_rejected(payload, (field,))

    def test_nested_fields_cannot_fall_back_to_defaults(self) -> None:
        missing_paths: list[tuple[str | int, ...]] = [
            ("neutral_parameters", "gamma"),
            ("parameter_bounds", "minimum", "denoising"),
            ("parameter_bounds", "maximum", "contrast"),
            ("suggestion_metadata", "algorithm_version"),
            ("suggestion_metadata", "source_sha256"),
            ("suggestion_metadata", "generated_at"),
            ("parameters", "revision"),
            ("parameters", "current_parameters"),
            ("parameters", "suggested_parameters"),
            ("parameters", "history"),
            ("parameters", "current_parameters", "gamma"),
            ("parameters", "suggested_parameters", "exposure"),
            ("parameters", "suggested_parameters", "denoising"),
            ("parameters", "history", "baseline"),
            ("parameters", "history", "cursor"),
            ("parameters", "history", "limit"),
            ("parameters", "history", "baseline", "id"),
            ("parameters", "history", "baseline", "parameters"),
            ("parameters", "history", "entries", 0, "id"),
            ("parameters", "history", "entries", 0, "parameters"),
            ("parameters", "history", "entries", 0, "parameters", "gamma"),
            ("parameters", "history", "entries", 2, "parameters", "contrast"),
        ]
        for path in missing_paths:
            payload = self._payload()
            parent = payload
            for step in path[:-1]:
                parent = parent[step]
            del parent[path[-1]]
            with self.subTest(missing=path):
                self._assert_field_rejected(payload, path)

        payload = self._payload()
        payload["parameters"] = {}
        self._assert_field_rejected(payload, ("parameters", "revision"))

    def test_null_snapshot_fields(self) -> None:
        payload = self._payload()
        payload["parameters"]["suggested_parameters"] = None
        payload["suggestion_metadata"] = None
        restored = ProjectFile.model_validate_json(json.dumps(payload))
        self.assertIsNone(restored.parameters.suggested_parameters)

        for key in ("revision", "current_parameters", "history"):
            self._assert_invalid_values(("parameters", key), None)

    def test_scalar_fields_reject_bool_and_wrong_types(self) -> None:
        self._assert_invalid_values(("source_format",), "TIFF")
        self._assert_invalid_values(
            ("schema_version",), 0, 2, True, False, 1.0, "1", None
        )
        self._assert_invalid_values(("parameters", "revision"), -1, True, 1.5, "1")
        self._assert_invalid_values(("parameters", "history", "limit"), 0, True)
        self._assert_invalid_values(("parameters", "history", "cursor"), -1)

    def test_history_cursor_and_capacity_bound_the_entries(self) -> None:
        count = len(self._payload()["parameters"]["history"]["entries"])
        for name, value in (("cursor", count + 1), ("limit", count - 1)):
            with self.subTest(field=name):
                payload = self._payload()
                payload["parameters"]["history"][name] = value
                self._assert_field_rejected(payload, ("parameters", "history"))

    def test_invalid_identifiers_and_nested_values(self) -> None:
        self._assert_invalid_values(("project_id",), "not-a-uuid")
        self._assert_invalid_values(
            ("parameters", "history", "entries", 1, "id"), "not-a-uuid"
        )
        self._assert_invalid_values(("parameters", "current_parameters", "gamma"), 0.1)
        self._assert_invalid_values(("source_image", "width"), 0)

    def test_non_finite_parameters_and_metrics(self) -> None:
        # Python 的 json 模块允许写出非有限数，文件读取时仍须拒绝
        invalid = float("nan"), float("inf"), float("-inf")
        self._assert_invalid_values(
            ("parameters", "current_parameters", "exposure"), *invalid
        )
        self._assert_invalid_values(
            ("original_metrics", "contrast", "luma_std"), *invalid
        )

    def test_unexpected_fields_at_each_level(self) -> None:
        self._assert_invalid_values(("preview",), None)
        self._assert_invalid_values(("source_image", "source_bytes"), "")
        self._assert_invalid_values(
            ("parameters", "history", "entries", 0, "parameters", "radius"), 2.0
        )

    def test_source_path_must_stay_inside_project(self) -> None:
        payload = self._payload()
        payload["source_path"] = "source/原图 样本.heic"
        self.assertEqual(
            ProjectFile.model_validate_json(json.dumps(payload)).source_path,
            "source/原图 样本.heic",
        )

        self._assert_invalid_values(
            ("source_path",),
            "",
            " source/original.png",
            "/source/original.png",
            "source/",
            "source\\original.png",
            "D:/source/original.png",
            "c:original.png",
            "../original.png",
            "source/../original.png",
            "./source/original.png",
            "source//original.png",
            "source/original\x00.png",
        )

    def test_corrupted_json_is_rejected(self) -> None:
        for text in ("", "{", self.valid_json.rstrip()[:-1], "[]", "null"):
            with self.subTest(text=text[:20]), self.assertRaises(ValidationError):
                ProjectFile.model_validate_json(text)

    def test_history_invariants_are_checked_when_restoring_editor(self) -> None:
        # 文件模型只校验结构，历史身份唯一和游标一致由编辑器恢复入口负责
        payload = self._payload()
        entries = payload["parameters"]["history"]["entries"]
        entries[1]["id"] = entries[0]["id"]
        duplicated = ProjectFile.model_validate_json(json.dumps(payload))
        snapshot = duplicated.to_parameter_snapshot()
        with self.assertRaises(ValueError):
            ParameterEditor.from_snapshot(snapshot)

        payload = self._payload()
        payload["parameters"]["current_parameters"]["exposure"] = -0.5
        mismatched = ProjectFile.model_validate_json(json.dumps(payload))
        snapshot = mismatched.to_parameter_snapshot()
        with self.assertRaises(ValueError):
            ParameterEditor.from_snapshot(snapshot)


class ProjectFilePythonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.valid_json = _CURRENT_FILE.read_bytes()
        cls.valid = ProjectFile.model_validate_json(cls.valid_json)

    def test_strict_python_types(self) -> None:
        # 严格模式下 Python 对象须使用原生 UUID 与 datetime，字符串只在 JSON 中解析
        data = self.valid.model_dump()
        self.assertEqual(ProjectFile.model_validate(data), self.valid)
        for key, value in (
            ("schema_version", True),
            ("project_id", str(data["project_id"])),
            ("updated_at", data["updated_at"].isoformat()),
        ):
            with self.subTest(python=key), self.assertRaises(ValidationError):
                ProjectFile.model_validate(data | {key: value})

    def test_python_history_requires_tuple_even_when_json_accepts_arrays(self) -> None:
        data = self.valid.model_dump()
        history = data["parameters"]["history"]
        history["entries"] = list(history["entries"])
        with self.assertRaises(ValidationError) as caught:
            ProjectFile.model_validate(data)
        self.assertEqual(
            caught.exception.errors()[0]["loc"], ("parameters", "history", "entries")
        )

    def test_source_path_requires_utf8_encodable_text(self) -> None:
        data = self.valid.model_dump()
        for path in ("source/\ud800.png", "source/\udfff.png"):
            with self.subTest(path=path):
                with self.assertRaises(ValidationError) as caught:
                    ProjectFile(**(data | {"source_path": path}))
                self.assertEqual(caught.exception.errors()[0]["loc"], ("source_path",))

    def test_both_timestamps_preserve_subminute_offsets(self) -> None:
        data = self.valid.model_dump()
        for offset in (
            timedelta(seconds=75),
            -timedelta(seconds=75, microseconds=123456),
        ):
            stamp = datetime(2026, 1, 1, microsecond=654321, tzinfo=timezone(offset))
            expected = stamp.replace(tzinfo=timezone.utc) - offset
            with self.subTest(offset=offset):
                metadata = SuggestionMetadata(
                    **(data["suggestion_metadata"] | {"generated_at": stamp})
                )
                saved = ProjectFile(
                    **(data | {"updated_at": stamp, "suggestion_metadata": metadata})
                )
                restored = ProjectFile.model_validate_json(saved.model_dump_json())
                for item in (saved, restored):
                    self.assertEqual(item.updated_at, expected)
                    self.assertEqual(item.updated_at.utcoffset(), timedelta(0))
                    generated = item.suggestion_metadata.generated_at
                    self.assertEqual(generated, expected)
                    self.assertEqual(generated.utcoffset(), timedelta(0))

    def test_utc_conversion_rejects_overflow(self) -> None:
        data = self.valid.model_dump()
        # 有效的本地时间也可能在转换为 UTC 时越过 datetime 的表示边界
        for stamp in (
            datetime.min.replace(tzinfo=timezone(timedelta(hours=1))),
            datetime.max.replace(tzinfo=timezone(-timedelta(hours=1))),
        ):
            with self.subTest(boundary=stamp), self.assertRaises(ValidationError):
                ProjectFile(**(data | {"updated_at": stamp}))

    def test_python_dictionary_requires_explicit_revision(self) -> None:
        data = self.valid.model_dump()
        del data["parameters"]["revision"]
        with self.assertRaises(ValidationError) as caught:
            ProjectFile.model_validate(data)
        self.assertEqual(
            caught.exception.errors()[0]["loc"], ("parameters", "revision"),
        )

    def test_file_and_metadata_are_frozen(self) -> None:
        for model, field in (
            (self.valid, "source_path"),
            (self.valid.suggestion_metadata, "algorithm_version"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValidationError) as caught:
                    setattr(model, field, "changed")
                self.assertEqual(
                    caught.exception.errors()[0]["type"], "frozen_instance",
                )

    def test_python_input_cannot_supply_implicit_defaults(self) -> None:
        data = self.valid.model_dump()
        data["suggestion_metadata"] = None
        # 运行时模型合法，但直接构造文件时仍需显式给出版本和历史
        snapshot = ParameterEditor().snapshot
        with self.assertRaises(ValidationError) as caught:
            ProjectFile.model_validate(data | {"parameters": snapshot})
        self.assertIn(
            ("parameters", "revision"), [e["loc"] for e in caught.exception.errors()]
        )

    def test_conversion_rejects_incomplete_history_baseline(self) -> None:
        parameters = self.valid.parameters
        history = parameters.history
        for missing in (("id",), ("parameters",), ("parameters", "gamma")):
            with self.subTest(missing=missing):
                baseline = history.baseline.model_dump()
                parent = baseline
                for key in missing[:-1]:
                    parent = parent[key]
                del parent[missing[-1]]
                damaged = history.model_copy(update={"baseline": baseline})
                state = parameters.model_copy(update={"history": damaged})
                broken = self.valid.model_copy(update={"parameters": state})
                with self.assertRaises(ValidationError) as caught:
                    broken.to_parameter_snapshot()
                error = caught.exception.errors()[0]
                self.assertEqual(error["type"], "missing")
                self.assertEqual(error["loc"], ("history", "baseline", *missing))

    def test_mixed_input_revalidates_embedded_instances(self) -> None:
        saved = self.valid
        current = saved.parameters.current_parameters
        baseline = saved.parameters.history.baseline
        bad_parameters = baseline.parameters.model_copy(update={"gamma": 0.0})
        suggestions = saved.parameters.suggested_parameters
        sharpness = saved.original_metrics.sharpness
        for path, model, field in (
            (
                ("parameters", "current_parameters"),
                current.model_copy(update={"gamma": 0.0}),
                ("gamma",),
            ),
            (
                ("parameters", "history", "baseline"),
                baseline.model_copy(update={"parameters": bad_parameters}),
                ("parameters", "gamma"),
            ),
            (
                ("parameters", "suggested_parameters"),
                suggestions.model_copy(update={"sharpening": -1.0}),
                ("sharpening",),
            ),
            (
                ("original_metrics", "sharpness"),
                sharpness.model_copy(update={"luma_laplacian_variance": -1.0}),
                ("luma_laplacian_variance",),
            ),
        ):
            with self.subTest(path=path):
                data = saved.model_dump()
                parent = data
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = model
                with self.assertRaises(ValidationError) as caught:
                    ProjectFile.model_validate(data)
                self.assertEqual(caught.exception.errors()[0]["loc"], path + field)

    def _assert_rejected_at_both_entries(
        self, field: str, value: object, *path: str
    ) -> None:
        """直接构造和重验文件实例都必须定位到同一损坏字段"""
        update = {field: value}
        with self.subTest(field=field, path=path, entry="constructor"):
            with self.assertRaises(ValidationError) as caught:
                ProjectFile(**(self.valid.model_dump() | update))
            self.assertIn((field, *path), {e["loc"] for e in caught.exception.errors()})

        with self.subTest(field=field, path=path, entry="instance"):
            broken = self.valid.model_copy(update=update)
            with self.assertRaises(ValidationError) as caught:
                ProjectFile.model_validate(broken)
            self.assertIn((field, *path), {e["loc"] for e in caught.exception.errors()})

    def test_revalidate_nested_instances(self) -> None:
        # 即使外层定义比较也会拒绝错误输入，仍须先报告具体的损坏字段
        for field, name, value in (
            ("neutral_parameters", "gamma", 0.0),
            ("parameter_bounds", "minimum", None),
            ("parameters", "revision", -1),
            ("parameters", "history", None),
            ("parameters", "current_parameters", None),
            ("source_image", "width", 0),
            ("original_metrics", "contrast", None),
            ("suggestion_metadata", "algorithm_version", ""),
        ):
            nested = getattr(self.valid, field).model_copy(update={name: value})
            self._assert_rejected_at_both_entries(field, nested, name)

    def test_nested_subclasses_cannot_relax_file_constraints(self) -> None:
        class LooseSource(SourceImageInfo):
            width: int

        class LooseParameters(ParameterSnapshot):
            revision: int

        valid = self.valid
        for field, subclass, name, invalid in (
            ("source_image", LooseSource, "width", 0),
            ("parameters", LooseParameters, "revision", -1),
        ):
            values = getattr(valid, field).model_dump()
            with self.subTest(field=field, valid=True):
                # 子类本身可以作为输入，保存时仍须满足文件声明的字段约束。
                good = valid.model_copy(update={field: subclass(**values)})
                checked = ProjectFile.model_validate(good)
                self.assertEqual(checked, valid)
                self.assertEqual(
                    ProjectFile.model_validate_json(checked.model_dump_json()), valid
                )

            bad = subclass(**(values | {name: invalid}))
            self._assert_rejected_at_both_entries(field, bad, name)

    def test_existing_project_file_instances_are_revalidated(self) -> None:
        valid = self.valid
        checked = ProjectFile.model_validate(valid)
        self.assertEqual(checked, valid)
        self.assertEqual(
            ProjectFile.model_validate_json(checked.model_dump_json()), valid,
        )

        for field, value in (
            ("schema_version", 2),
            ("schema_version", True),
            ("source_path", ""),
            ("source_path", "source/\ud800.png"),
            ("parameters", None),
            ("updated_at", datetime(2026, 1, 1)),
        ):
            with self.subTest(field=field, value=repr(value)):
                broken = valid.model_copy(update={field: value})
                with self.assertRaises(ValidationError) as caught:
                    ProjectFile.model_validate(broken)
                self.assertIn((field,), {e["loc"] for e in caught.exception.errors()})
        self.assertEqual(
            json.loads(valid.model_dump_json()), json.loads(self.valid_json),
        )


if __name__ == "__main__":
    unittest.main()
