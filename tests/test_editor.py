"""参数编辑器的提交、历史、版本与快照兼容测试"""

import json
import unittest

from pydantic import ValidationError

from prismtune.editor import ParameterEditor, RevisionConflictError
from prismtune.models.parameters import ImageParameters, SuggestedParameters
from prismtune.models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot


def _commit(editor: ParameterEditor, **parameters: float) -> ParameterSnapshot:
    return editor.commit(
        ParameterUpdate(
            expected_revision=editor.snapshot.revision, parameters=parameters
        )
    )


def _revision(editor: ParameterEditor) -> RevisionRequest:
    return RevisionRequest(expected_revision=editor.snapshot.revision)


class ParameterCommitTests(unittest.TestCase):
    def test_single_field_update_preserves_other_parameters(self) -> None:
        editor = ParameterEditor()
        _commit(editor, exposure=0.5, gamma=1.5, denoising=0.3)

        snapshot = _commit(editor, sharpening=0.4)

        self.assertEqual(
            snapshot.current_parameters,
            ImageParameters(exposure=0.5, gamma=1.5, denoising=0.3, sharpening=0.4),
        )

    def test_integer_patch_values_are_accepted(self) -> None:
        editor = ParameterEditor()
        update = ParameterUpdate.model_validate_json(
            '{"expected_revision": 0, "parameters": {"gamma": 2, "denoising": 1}}'
        )

        snapshot = editor.commit(update)

        self.assertEqual(snapshot.current_parameters.gamma, 2.0)
        self.assertEqual(snapshot.current_parameters.denoising, 1.0)

    def test_invalid_patch_is_rejected_without_state_change(self) -> None:
        editor = ParameterEditor()
        before = editor.snapshot
        for parameters in ({"sharpening": 1.5}, {"unknown": 1.0}):
            with (
                self.subTest(parameters=parameters),
                self.assertRaises(ValidationError),
            ):
                editor.commit(
                    ParameterUpdate(expected_revision=0, parameters=parameters)
                )
        with self.assertRaises(ValidationError):
            ParameterUpdate(expected_revision=0, parameters={"denoising": True})

        self.assertIs(editor.snapshot, before)

    def test_unchanged_parameters_do_not_create_revision(self) -> None:
        editor = ParameterEditor()
        first = _commit(editor, exposure=0.5)

        second = _commit(editor, exposure=0.5)

        self.assertIs(second, first)
        self.assertEqual(second.revision, 1)

    def test_stale_revision_is_rejected_without_state_change(self) -> None:
        editor = ParameterEditor()
        current = _commit(editor, gamma=1.5)

        with self.assertRaises(RevisionConflictError) as context:
            editor.commit(
                ParameterUpdate(expected_revision=0, parameters={"gamma": 2.0})
            )

        self.assertEqual(
            (context.exception.expected_revision, context.exception.current_revision),
            (0, 1),
        )
        self.assertIs(editor.snapshot, current)


class HistoryTests(unittest.TestCase):
    def test_undo_redo_restore_and_monotonic_revision(self) -> None:
        editor = ParameterEditor()
        first = _commit(editor, exposure=0.5)
        _commit(editor, denoising=0.5)
        revisions = [editor.snapshot.revision]

        undone = editor.undo(_revision(editor))
        revisions.append(undone.revision)
        self.assertEqual(undone.current_parameters, ImageParameters(exposure=0.5))

        redone = editor.redo(_revision(editor))
        revisions.append(redone.revision)
        self.assertEqual(
            redone.current_parameters, ImageParameters(exposure=0.5, denoising=0.5)
        )

        restored = editor.restore(
            HistoryRestore(
                expected_revision=editor.snapshot.revision,
                target_id=first.history.entries[0].id,
            )
        )
        revisions.append(restored.revision)
        self.assertEqual(restored.current_parameters, first.current_parameters)

        baseline = editor.restore(
            HistoryRestore(
                expected_revision=editor.snapshot.revision,
                target_id=restored.history.baseline.id,
            )
        )
        revisions.append(baseline.revision)
        self.assertEqual(baseline.current_parameters, ImageParameters())

        self.assertEqual(revisions, [2, 3, 4, 5, 6])

    def test_undo_and_redo_at_history_ends_keep_revision(self) -> None:
        editor = ParameterEditor()
        start = editor.snapshot

        self.assertIs(editor.undo(_revision(editor)), start)
        _commit(editor, sharpening=0.2)
        current = editor.snapshot
        self.assertIs(editor.redo(_revision(editor)), current)

    def test_new_commit_after_undo_discards_redo_branch(self) -> None:
        editor = ParameterEditor()
        _commit(editor, exposure=0.5)
        _commit(editor, exposure=1.0)
        editor.undo(_revision(editor))

        snapshot = _commit(editor, gamma=2.0)

        self.assertFalse(snapshot.history.can_redo)
        self.assertEqual(
            snapshot.current_parameters, ImageParameters(exposure=0.5, gamma=2.0)
        )


class SnapshotRecoveryTests(unittest.TestCase):
    def test_recovered_editor_keeps_baseline_redo_and_suggestions(self) -> None:
        editor = ParameterEditor(history_limit=2)
        for exposure in (0.5, 1.0, 1.5):
            _commit(editor, exposure=exposure)
        editor.undo(_revision(editor))
        snapshot = editor.set_suggestions(
            SuggestedParameters(
                exposure=0.0, gamma=1.2, contrast=0.0, denoising=0.0, sharpening=0.0
            )
        )

        recovered = ParameterEditor(snapshot=snapshot)
        self.assertEqual(recovered.snapshot, snapshot)
        redone = recovered.redo(_revision(recovered))
        self.assertEqual(redone.revision, snapshot.revision + 1)
        self.assertEqual(redone.current_parameters.exposure, 1.5)
        self.assertEqual(redone.suggested_parameters, snapshot.suggested_parameters)
        baseline = recovered.restore(
            HistoryRestore(
                expected_revision=redone.revision,
                target_id=snapshot.history.baseline.id,
            )
        )
        self.assertEqual(baseline.current_parameters.exposure, 0.5)

    def test_recovery_rejects_inconsistent_history_and_invalid_parameters(self) -> None:
        editor = ParameterEditor()
        _commit(editor, exposure=0.5)
        _commit(editor, exposure=1.0)
        snapshot = editor.undo(_revision(editor))
        history = snapshot.history
        current, redo = history.entries
        invalid = ImageParameters().model_copy(update={"gamma": 0.0})
        for change in (
            {"limit": 1},
            {"cursor": 3},
            {"cursor": 0},
            {"entries": (current, current)},
            {"entries": (current, history.baseline)},
            {"entries": (current, redo.model_copy(update={"parameters": invalid}))},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ParameterEditor(
                    snapshot=snapshot.model_copy(
                        update={"history": history.model_copy(update=change)}
                    )
                )
        suggestions = SuggestedParameters(
            exposure=0.0, gamma=1.0, contrast=0.0, denoising=0.0, sharpening=0.0
        )
        invalid_suggestions = suggestions.model_copy(update={"gamma": 0.0})
        with self.assertRaises(ValidationError):
            ParameterEditor(
                snapshot=snapshot.model_copy(
                    update={"suggested_parameters": invalid_suggestions}
                )
            )


class SnapshotSerializationTests(unittest.TestCase):
    def test_suggestion_roundtrip_distinguishes_unavailable_and_zero(self) -> None:
        for strength in (None, 0.0, 0.4):
            suggestions = SuggestedParameters(
                exposure=0.0, gamma=1.0, contrast=0.0, denoising=strength, sharpening=0.0
            )
            snapshot = ParameterEditor().set_suggestions(suggestions)
            restored = ParameterSnapshot.model_validate_json(snapshot.model_dump_json())
            self.assertEqual(restored.suggested_parameters.denoising, strength)
            self.assertEqual(ParameterEditor(snapshot=restored).snapshot, snapshot)

    def test_snapshot_json_roundtrip(self) -> None:
        editor = ParameterEditor()
        _commit(editor, exposure=0.5, sharpening=0.3)
        _commit(editor, gamma=1.5)
        editor.undo(_revision(editor))

        restored = ParameterSnapshot.model_validate_json(
            editor.snapshot.model_dump_json()
        )

        self.assertEqual(restored, editor.snapshot)

    def test_partial_runtime_parameters_use_neutral_defaults(self) -> None:
        payload = _commit(ParameterEditor(), exposure=0.5).model_dump(mode="json")
        payload["current_parameters"] = {"exposure": 0.5}
        payload["history"]["baseline"]["parameters"] = {"exposure": 0.0}

        snapshot = ParameterSnapshot.model_validate_json(json.dumps(payload))

        self.assertEqual(snapshot.current_parameters, ImageParameters(exposure=0.5))
        self.assertEqual(snapshot.history.baseline.parameters, ImageParameters())


if __name__ == "__main__":
    unittest.main()
