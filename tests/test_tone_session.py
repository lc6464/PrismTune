"""曝光与 Gamma 参数在项目会话中的历史和快照集成测试"""

import unittest

from pydantic import ValidationError

from prismtune.models.requests import ParameterUpdate, RevisionRequest
from prismtune.models.snapshot import ParameterSnapshot
from prismtune.session import ProjectSession


class ToneSessionTests(unittest.TestCase):
    def test_gamma_patch_undo_and_snapshot_roundtrip(self) -> None:
        session = ProjectSession()
        snapshot = session.commit(
            ParameterUpdate(expected_revision=0, parameters={"gamma": 2.0})
        )
        self.assertEqual(snapshot.current_parameters.gamma, 2.0)
        self.assertEqual(snapshot.current_parameters.exposure, 0.0)
        restored = ParameterSnapshot.model_validate_json(snapshot.model_dump_json())
        self.assertEqual(restored, snapshot)

        unchanged = session.snapshot
        with self.assertRaises(ValidationError):
            session.commit(
                ParameterUpdate(expected_revision=1, parameters={"gamma": 0.0})
            )
        self.assertIs(session.snapshot, unchanged)
        snapshot = session.undo(RevisionRequest(expected_revision=1))
        self.assertEqual(snapshot.current_parameters.gamma, 1.0)
        self.assertEqual(snapshot.revision, 2)


if __name__ == "__main__":
    unittest.main()
