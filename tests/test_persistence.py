"""项目文件的保存、恢复与损坏数据校验"""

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
from prismtune.models.project import ProjectSnapshot
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot
from prismtune.project import ImageProject

_CURRENT_FILE = Path(__file__).with_name("fixtures") / "project-v1.json"
_NAME = "Sample"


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
            name=_NAME,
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
        self.assertEqual(data["name"], _NAME)
        self.assertEqual(data["created_at"], data["updated_at"])
        self.assertNotIn("source_path", data)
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
        edited = _commit(project.editor, exposure=0.5, blue_gain=1.2, saturation=0.8)
        saved = self._project_file(
            project.snapshot, metadata=self.metadata, updated_at=self.saved_at
        )

        # 打开项目应按原图重算指标，不能把文件中的旧统计值写回
        payload = json.loads(saved.model_dump_json())
        payload["original_metrics"]["contrast"]["luma_std"] = 0.125
        previous = ProjectFile.model_validate_json(json.dumps(payload))
        restored = ImageProject(
            self.source_bytes, parameter_snapshot=previous.parameters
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
            name=previous.name,
            created_at=previous.created_at,
            suggestion_metadata=previous.suggestion_metadata,
            updated_at=later,
        )
        result = ProjectFile.model_validate_json(next_file.model_dump_json())
        self.assertEqual(result.project_id, self.disk_id)
        self.assertEqual(result.original_metrics, state.original_metrics)
        self.assertEqual(result.parameters, changed)
        self.assertEqual(result.updated_at, later)
        self.assertEqual(result.created_at, previous.created_at)
        self.assertEqual(result.suggestion_metadata, self.metadata)
        generated = result.suggestion_metadata.generated_at
        self.assertEqual(generated.utcoffset(), timedelta(0))
        self.assertEqual(generated, self.saved_at - timedelta(minutes=5))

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
                snapshot = restored.parameters
                current = ParameterEditor(snapshot=snapshot).snapshot
                self.assertEqual(current.suggested_parameters, expected)
                self.assertEqual(current.current_parameters, before.current_parameters)
                self.assertEqual(current.history, before.history)
                self.assertEqual(current.revision, before.revision)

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
        self.assertEqual(restored.parameters, editor.snapshot)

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


class ProjectFileJsonTests(unittest.TestCase):
    """用独立的 v1 样本检查文件读取和编辑状态恢复"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.valid_json = _CURRENT_FILE.read_text(encoding="utf-8")

    def _payload(self) -> dict:
        return json.loads(self.valid_json)

    def test_current_file_restores_history_and_suggestions(self) -> None:
        saved = ProjectFile.model_validate_json(self.valid_json)
        # 重复读取同一文件时不得重新生成历史标识
        self.assertEqual(ProjectFile.model_validate_json(self.valid_json), saved)
        editor = ParameterEditor(snapshot=saved.parameters)
        self.assertEqual(editor.snapshot.revision, 4)
        self.assertEqual(editor.snapshot.history.cursor, 2)
        # 旧文件没有记录操作来源，恢复时不能将历史一律标为手动调节
        self.assertIsNone(editor.snapshot.history.current.source)
        self.assertEqual(editor.snapshot.suggested_parameters.denoising, 0.05)
        self.assertEqual(saved.suggestion_metadata.algorithm_version, "test-1.2")
        self.assertEqual(
            str(editor.snapshot.history.baseline.id),
            "537d357d-a3bd-4b0e-9791-22418a9cf0d0",
        )
        redone = editor.redo(_revision(editor))
        self.assertEqual(redone.current_parameters.contrast, -0.2)
        self.assertIsNone(redone.history.current.source)

    def test_incompatible_parameters_and_suggestions(self) -> None:
        # 这些修改仍符合单个字段的取值范围，但会改变编辑含义或建议归属
        for path, value in (
            (("neutral_parameters", "gamma"), 1.1),
            (("parameter_bounds", "minimum", "exposure"), -2.5),
            (("parameters", "suggested_parameters"), None),
            (("suggestion_metadata",), None),
            (("suggestion_metadata", "source_sha256"), "0" * 64),
        ):
            with self.subTest(path=path):
                data = self._payload()
                field = data
                for key in path[:-1]:
                    field = field[key]
                field[path[-1]] = value
                with self.assertRaises(ValidationError):
                    ProjectFile.model_validate_json(json.dumps(data))

    def test_incomplete_edits_cannot_use_runtime_defaults(self) -> None:
        data = self._payload()
        parameters = data["parameters"]
        history = parameters["history"]
        # 基线和游标之后的重做记录都要能完整恢复
        for values in (
            parameters["current_parameters"],
            parameters["suggested_parameters"],
            history["baseline"]["parameters"],
            history["entries"][-1]["parameters"],
        ):
            gamma = values.pop("gamma")
            with self.assertRaises(ValidationError):
                ProjectFile.model_validate_json(json.dumps(data))
            values["gamma"] = gamma

    def test_invalid_project_metadata(self) -> None:
        data = self._payload()
        data["name"] = "  " + "图" * 128 + "  "
        saved = ProjectFile.model_validate_json(json.dumps(data))
        self.assertEqual(saved.name, "图" * 128)
        for field, value in (
            ("name", "   "),
            ("name", "a\x00b"),
            ("name", "x" * 129),
            ("schema_version", True),
            ("schema_version", 2),
            ("created_at", "2026-01-01T00:00:00"),
            ("updated_at", "123456"),
            ("source_path", "other.png"),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError):
                    ProjectFile.model_validate_json(json.dumps(data | {field: value}))
