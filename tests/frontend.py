"""前端模块测试的 Node.js 执行环境"""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "frontend/scripts"


@unittest.skipUnless(shutil.which("node"), "前端模块验证需要 Node.js")
class FrontendTestCase(unittest.TestCase):
    def _run_module(self, script: str, payload: object = None):
        """在 Node.js 中执行前端模块并读取 JSON 结果"""
        result = subprocess.run(
            [shutil.which("node"), "--input-type=module", "-e", script],
            cwd=_SCRIPTS,
            input=json.dumps(payload),
            capture_output=True,
            encoding="utf-8",
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)
