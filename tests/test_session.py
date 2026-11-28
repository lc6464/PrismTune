"""项目会话的参数提交、历史、版本与快照兼容测试。"""

import json
import unittest

import numpy as np
from pydantic import ValidationError

from prismtune.image.metrics import compute_image_metrics
from prismtune.models.parameters import ImageParameters
from prismtune.models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot
from prismtune.parameter_mapping import to_render_params
from prismtune.render_service import PreviewResult, SourceImages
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


def _source(source_hash: str = "a" * 64) -> SourceImages:
    preview = np.full((2, 3, 3), 0.5, dtype=np.float32)
    preview.flags.writeable = False
    return SourceImages(
        source_hash=source_hash,
        preview_source=preview,
        original_width=3,
        original_height=2,
        original_format="PNG",
        original_metrics=_METRICS,
    )


def _result(render_key: str = "k" * 64) -> PreviewResult:
    return PreviewResult(render_key=render_key, webp=b"webp", metrics=_METRICS)


_METRICS = compute_image_metrics(np.full((2, 3, 3), 0.5, dtype=np.float32))


def _with_source(session: ProjectSession) -> ParameterSnapshot:
    return session.accept_source(session.begin_upload(), _source())


class AcceptSourceTests(unittest.TestCase):
    def test_begin_upload_issues_increasing_tickets_without_revision(self) -> None:
        session = ProjectSession()

        tickets = [session.begin_upload() for _ in range(3)]

        self.assertEqual(tickets, [1, 2, 3])
        self.assertEqual(session.snapshot.revision, 0)

    def test_accept_increments_revision_once_and_resets_project_state(self) -> None:
        session = ProjectSession(history_limit=7)
        _with_source(session)
        _commit(session, exposure=0.5, sharpening=0.3)
        before = session.snapshot

        snapshot = session.accept_source(session.begin_upload(), _source("b" * 64))

        self.assertEqual(snapshot.revision, before.revision + 1)
        self.assertEqual(snapshot.current_parameters, ImageParameters())
        self.assertIsNone(snapshot.suggested_parameters)
        self.assertEqual(snapshot.history.entries, ())
        self.assertFalse(snapshot.history.can_undo)
        self.assertEqual(snapshot.history.limit, 7)
        self.assertIs(session.snapshot, snapshot)
        self.assertEqual(session.source_images.source_hash, "b" * 64)

    def test_undo_after_accept_cannot_return_to_previous_image_parameters(
        self,
    ) -> None:
        session = ProjectSession()
        _with_source(session)
        _commit(session, gamma=2.0)
        accepted = session.accept_source(session.begin_upload(), _source("b" * 64))

        self.assertIs(session.undo(_revision(session)), accepted)
        self.assertEqual(session.snapshot.current_parameters, ImageParameters())

    def test_stale_reused_or_unknown_tickets_are_rejected_without_change(self) -> None:
        session = ProjectSession()
        stale = session.begin_upload()
        latest = session.begin_upload()

        self.assertIsNone(session.accept_source(stale, _source()))
        self.assertIsNone(session.accept_source(latest + 1, _source()))
        accepted = session.accept_source(latest, _source())
        self.assertIsNone(session.accept_source(latest, _source("b" * 64)))

        self.assertIs(session.snapshot, accepted)
        self.assertEqual(session.source_images.source_hash, "a" * 64)

    def test_failed_upload_keeps_accepted_image_and_state(self) -> None:
        session = ProjectSession()
        _with_source(session)
        _commit(session, exposure=1.0)
        before = (session.snapshot, session.source_images, session.preview_state)

        session.begin_upload()

        self.assertEqual(
            (session.snapshot, session.source_images, session.preview_state), before
        )

    def test_rejects_invalid_ticket_and_source_types(self) -> None:
        session = ProjectSession()
        ticket = session.begin_upload()
        with self.assertRaises(TypeError):
            session.accept_source(True, _source())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            session.accept_source(ticket, object())  # type: ignore[arg-type]


class InstallPreviewTests(unittest.TestCase):
    def test_valid_install_updates_state_without_revision_or_history(self) -> None:
        session = ProjectSession()
        snapshot = _with_source(session)
        before = session.preview_state

        self.assertTrue(session.install_preview(snapshot.revision, _result()))

        state = session.preview_state
        self.assertIsNot(state, before)
        self.assertEqual(state.preview_version, before.preview_version + 1)
        self.assertEqual(state.rendered_revision, snapshot.revision)
        self.assertEqual(state.render_key, "k" * 64)
        self.assertEqual(state.current_metrics, _METRICS)
        self.assertEqual(state.result.webp, b"webp")
        self.assertIs(session.snapshot, snapshot)

    def test_stale_revision_is_rejected(self) -> None:
        session = ProjectSession()
        old = _with_source(session)
        _commit(session, exposure=0.5)

        self.assertFalse(session.install_preview(old.revision, _result()))
        self.assertIsNone(session.preview_state.result)
        self.assertEqual(session.preview_state.preview_version, 0)

    def test_install_without_source_is_rejected(self) -> None:
        session = ProjectSession()

        self.assertFalse(session.install_preview(0, _result()))

    def test_duplicate_install_does_not_bump_version(self) -> None:
        session = ProjectSession()
        snapshot = _with_source(session)
        session.install_preview(snapshot.revision, _result())

        self.assertFalse(session.install_preview(snapshot.revision, _result()))
        self.assertEqual(session.preview_state.preview_version, 1)

    def test_same_result_for_new_revision_installs_again(self) -> None:
        session = ProjectSession()
        first = _with_source(session)
        session.install_preview(first.revision, _result())
        second = _commit(session, exposure=0.5)

        self.assertTrue(session.install_preview(second.revision, _result()))
        self.assertEqual(session.preview_state.rendered_revision, second.revision)

    def test_new_image_invalidates_preview_but_keeps_version_monotonic(self) -> None:
        session = ProjectSession()
        first = _with_source(session)
        session.install_preview(first.revision, _result("x" * 64))
        version = session.preview_state.preview_version

        replaced = session.accept_source(session.begin_upload(), _source("b" * 64))

        state = session.preview_state
        self.assertIsNone(state.result)
        self.assertIsNone(state.rendered_revision)
        self.assertIsNone(state.current_metrics)
        self.assertEqual(state.preview_version, version)
        self.assertFalse(session.install_preview(first.revision, _result("x" * 64)))
        self.assertTrue(session.install_preview(replaced.revision, _result("y" * 64)))
        self.assertEqual(session.preview_state.preview_version, version + 1)

    def test_rejects_non_preview_result(self) -> None:
        session = ProjectSession()
        snapshot = _with_source(session)
        with self.assertRaises(TypeError):
            invalid = object()
            session.install_preview(snapshot.revision, invalid)  # type: ignore[arg-type]

    def test_commits_leave_previous_preview_visible_but_stale(self) -> None:
        session = ProjectSession()
        snapshot = _with_source(session)
        session.install_preview(snapshot.revision, _result())

        newer = _commit(session, exposure=0.5)

        self.assertEqual(session.preview_state.render_key, "k" * 64)
        self.assertLess(session.preview_state.rendered_revision, newer.revision)



class ProjectIdentityTests(unittest.TestCase):
    def test_accept_records_project_id_and_relative_source_path(self) -> None:
        session = ProjectSession()

        session.accept_source(
            session.begin_upload(),
            _source(),
            project_id="p1",
            source_path="projects/p1/source/original.png",
        )

        self.assertEqual(session.project_id, "p1")
        self.assertEqual(session.source_path, "projects/p1/source/original.png")

    def test_rejected_upload_keeps_previous_project_identity(self) -> None:
        session = ProjectSession()
        stale = session.begin_upload()
        latest = session.begin_upload()
        session.accept_source(latest, _source(), project_id="new", source_path="n")

        rejected = session.accept_source(
            stale, _source("b" * 64), project_id="old", source_path="o"
        )
        self.assertIsNone(rejected)
        self.assertEqual((session.project_id, session.source_path), ("new", "n"))

    def test_identity_is_none_before_any_image(self) -> None:
        session = ProjectSession()

        self.assertIsNone(session.project_id)
        self.assertIsNone(session.source_path)


class PreviewFailureTests(unittest.TestCase):
    def test_current_revision_failure_is_recorded_without_side_effects(self) -> None:
        session = ProjectSession()
        snapshot = _with_source(session)
        session.install_preview(snapshot.revision, _result())
        newer = _commit(session, exposure=0.5)
        installed = session.preview_state

        self.assertTrue(session.mark_preview_failed(newer.revision, "失败"))

        state = session.preview_state
        self.assertIsNot(state, installed)
        self.assertEqual((state.failed_revision, state.error), (newer.revision, "失败"))
        self.assertEqual(state.preview_version, installed.preview_version)
        self.assertIs(state.result, installed.result)
        self.assertIs(session.snapshot, newer)

    def test_failure_for_old_revision_or_without_image_is_ignored(self) -> None:
        session = ProjectSession()
        self.assertFalse(session.mark_preview_failed(0, "失败"))
        old = _with_source(session)
        _commit(session, exposure=0.5)

        self.assertFalse(session.mark_preview_failed(old.revision, "失败"))
        self.assertIsNone(session.preview_state.failed_revision)

    def test_successful_install_and_new_image_clear_failure(self) -> None:
        session = ProjectSession()
        snapshot = _with_source(session)
        session.mark_preview_failed(snapshot.revision, "失败")

        session.install_preview(snapshot.revision, _result())
        self.assertIsNone(session.preview_state.error)

        replaced = session.accept_source(session.begin_upload(), _source("b" * 64))
        session.mark_preview_failed(replaced.revision, "失败")
        again = session.accept_source(session.begin_upload(), _source("c" * 64))
        self.assertIsNone(session.preview_state.failed_revision)
        self.assertGreater(again.revision, replaced.revision)

    def test_empty_message_is_rejected(self) -> None:
        session = ProjectSession()
        snapshot = _with_source(session)
        with self.assertRaises(ValueError):
            session.mark_preview_failed(snapshot.revision, "")


if __name__ == "__main__":
    unittest.main()
