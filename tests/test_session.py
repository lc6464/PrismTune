"""项目会话的参数提交、历史、版本与快照兼容测试。"""

import json
import unittest

from pydantic import ValidationError

from prismtune.models.parameters import ImageParameters
from prismtune.models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot
from prismtune.parameter_mapping import to_render_params
from prismtune.session import ProjectSession, RevisionConflictError


def _commit(session: ProjectSession, **parameters: float) -> ParameterSnapshot:
    return session.commit(
        ParameterUpdate(
            expected_revision=session.snapshot.revision, parameters=parameters
        )
    )


def _revision(session: ProjectSession) -> RevisionRequest:
    return RevisionRequest(expected_revision=session.snapshot.revision)


class ParameterCommitTests(unittest.TestCase):
    def test_single_field_update_preserves_other_parameters(self) -> None:
        session = ProjectSession()
        _commit(session, exposure=0.5, gamma=1.5, denoising=0.3)

        snapshot = _commit(session, sharpening=0.4)

        self.assertEqual(
            snapshot.current_parameters,
            ImageParameters(exposure=0.5, gamma=1.5, denoising=0.3, sharpening=0.4),
        )

    def test_integer_patch_values_are_accepted(self) -> None:
        session = ProjectSession()
        update = ParameterUpdate.model_validate_json(
            '{"expected_revision": 0, "parameters": {"gamma": 2, "denoising": 1}}'
        )

        snapshot = session.commit(update)

        self.assertEqual(snapshot.current_parameters.gamma, 2.0)
        self.assertEqual(snapshot.current_parameters.denoising, 1.0)

    def test_invalid_patch_is_rejected_without_state_change(self) -> None:
        session = ProjectSession()
        before = session.snapshot
        for parameters in ({"sharpening": 1.5}, {"unknown": 1.0}):
            with self.subTest(parameters=parameters), self.assertRaises(
                ValidationError
            ):
                session.commit(
                    ParameterUpdate(expected_revision=0, parameters=parameters)
                )
        with self.assertRaises(ValidationError):
            ParameterUpdate(expected_revision=0, parameters={"denoising": True})

        self.assertIs(session.snapshot, before)

    def test_unchanged_parameters_do_not_create_revision(self) -> None:
        session = ProjectSession()
        first = _commit(session, exposure=0.5)

        second = _commit(session, exposure=0.5)

        self.assertIs(second, first)
        self.assertEqual(second.revision, 1)

    def test_stale_revision_is_rejected_without_state_change(self) -> None:
        session = ProjectSession()
        current = _commit(session, gamma=1.5)

        with self.assertRaises(RevisionConflictError) as context:
            session.commit(
                ParameterUpdate(expected_revision=0, parameters={"gamma": 2.0})
            )

        self.assertEqual(
            (context.exception.expected_revision, context.exception.current_revision),
            (0, 1),
        )
        self.assertIs(session.snapshot, current)


class HistoryTests(unittest.TestCase):
    def test_undo_redo_restore_and_monotonic_revision(self) -> None:
        session = ProjectSession()
        first = _commit(session, exposure=0.5)
        _commit(session, denoising=0.5)
        revisions = [session.snapshot.revision]

        undone = session.undo(_revision(session))
        revisions.append(undone.revision)
        self.assertEqual(
            undone.current_parameters, ImageParameters(exposure=0.5)
        )

        redone = session.redo(_revision(session))
        revisions.append(redone.revision)
        self.assertEqual(
            redone.current_parameters, ImageParameters(exposure=0.5, denoising=0.5)
        )

        restored = session.restore(
            HistoryRestore(
                expected_revision=session.snapshot.revision,
                target_id=first.history.entries[0].id,
            )
        )
        revisions.append(restored.revision)
        self.assertEqual(restored.current_parameters, first.current_parameters)

        baseline = session.restore(
            HistoryRestore(
                expected_revision=session.snapshot.revision,
                target_id=restored.history.baseline.id,
            )
        )
        revisions.append(baseline.revision)
        self.assertEqual(baseline.current_parameters, ImageParameters())

        self.assertEqual(revisions, [2, 3, 4, 5, 6])

    def test_undo_and_redo_at_history_ends_keep_revision(self) -> None:
        session = ProjectSession()
        start = session.snapshot

        self.assertIs(session.undo(_revision(session)), start)
        _commit(session, sharpening=0.2)
        current = session.snapshot
        self.assertIs(session.redo(_revision(session)), current)

    def test_new_commit_after_undo_discards_redo_branch(self) -> None:
        session = ProjectSession()
        _commit(session, exposure=0.5)
        _commit(session, exposure=1.0)
        session.undo(_revision(session))

        snapshot = _commit(session, gamma=2.0)

        self.assertFalse(snapshot.history.can_redo)
        self.assertEqual(
            snapshot.current_parameters, ImageParameters(exposure=0.5, gamma=2.0)
        )

    def test_restored_snapshot_maps_to_same_render_params(self) -> None:
        session = ProjectSession()
        target = _commit(session, exposure=0.5, gamma=1.5, denoising=0.25)
        _commit(session, sharpening=0.75)

        restored = session.restore(
            HistoryRestore(
                expected_revision=session.snapshot.revision,
                target_id=target.history.current.id,
            )
        )

        self.assertEqual(
            to_render_params(restored.current_parameters),
            to_render_params(target.current_parameters),
        )


class SnapshotSerializationTests(unittest.TestCase):
    def test_snapshot_json_roundtrip(self) -> None:
        session = ProjectSession()
        _commit(session, exposure=0.5, sharpening=0.3)
        _commit(session, gamma=1.5)
        session.undo(_revision(session))

        restored = ParameterSnapshot.model_validate_json(
            session.snapshot.model_dump_json()
        )

        self.assertEqual(restored, session.snapshot)

    def test_legacy_exposure_only_history_loads_with_neutral_defaults(self) -> None:
        legacy = ParameterSnapshot(
            revision=1,
            current_parameters=ImageParameters(exposure=0.5),
        ).model_dump(mode="json")
        legacy["current_parameters"] = {"exposure": 0.5}
        legacy["history"]["baseline"]["parameters"] = {"exposure": 0.0}

        snapshot = ParameterSnapshot.model_validate_json(json.dumps(legacy))

        self.assertEqual(snapshot.current_parameters, ImageParameters(exposure=0.5))
        self.assertEqual(snapshot.history.baseline.parameters, ImageParameters())


if __name__ == "__main__":
    unittest.main()
