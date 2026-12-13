from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class MakeCiTests(unittest.TestCase):
    def test_release_ci_stops_after_the_first_failed_command(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paper_data = root / "paper_data"
            paper_data.mkdir()
            log = root / "calls.txt"
            runner = root / "fake_python.py"
            runner.write_text(
                "from __future__ import annotations\n"
                "import os\n"
                "import sys\n"
                "from pathlib import Path\n"
                "log = Path(os.environ['FAKE_PYTHON_LOG'])\n"
                "with log.open('a', encoding='utf-8') as stream:\n"
                "    stream.write(' '.join(sys.argv[1:]) + '\\n')\n"
                "if any(value.endswith('validate_paper_data.py') "
                "for value in sys.argv[1:]):\n"
                "    raise SystemExit(23)\n",
                encoding="utf-8",
            )
            environment = dict(os.environ, FAKE_PYTHON_LOG=str(log))

            completed = subprocess.run(
                [
                    "make",
                    "ci-release",
                    f"PYTHON={sys.executable} {runner}",
                    f"PAPER_DATA={paper_data}",
                ],
                cwd=PROJECT_ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )

            self.assertNotEqual(completed.returncode, 0, completed.stdout)
            calls = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 1, calls)
            self.assertIn("validate_paper_data.py", calls[0])
            self.assertNotIn("unittest", calls[0])


if __name__ == "__main__":
    unittest.main()
