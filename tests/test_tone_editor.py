"""参数编辑器对曝光与 Gamma 的历史和快照集成测试"""

import unittest

from pydantic import ValidationError

from prismtune.editor import ParameterEditor
from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot


class ToneEditorTests(unittest.TestCase):
    def test_gamma_patch_undo_and_snapshot_roundtrip(self) -> None:
        editor = ParameterEditor()
        snapshot = editor.commit(
            ParameterUpdate(expected_revision=0, parameters={"gamma": 2.0})
        )
        self.assertEqual(snapshot.current_parameters.gamma, 2.0)
        self.assertEqual(snapshot.current_parameters.exposure, 0.0)
        restored = ParameterSnapshot.model_validate_json(snapshot.model_dump_json())
        self.assertEqual(restored, snapshot)

        unchanged = editor.snapshot
        with self.assertRaises(ValidationError):
            editor.commit(
                ParameterUpdate(expected_revision=1, parameters={"gamma": 0.0})
            )
        self.assertIs(editor.snapshot, unchanged)
        snapshot = editor.undo(RevisionRequest(expected_revision=1))
        self.assertEqual(snapshot.current_parameters.gamma, 1.0)
        self.assertEqual(snapshot.revision, 2)


if __name__ == "__main__":
    unittest.main()
