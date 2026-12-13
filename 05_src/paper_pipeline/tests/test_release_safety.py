from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from release import build_paper_data  # noqa: E402


PASS_REPORT = {
    "checks": {"test": True},
    "checks_passed": 1,
    "checks_total": 1,
    "all_pass": True,
}
FAIL_REPORT = {
    "checks": {"test": False},
    "checks_passed": 0,
    "checks_total": 1,
    "all_pass": False,
}


class ReleaseSafetyTests(unittest.TestCase):
    def test_existing_output_is_untouched_without_replace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "paper_data"
            target.mkdir()
            sentinel = target / "sentinel.txt"
            sentinel.write_text("original\n", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                build_paper_data.prepare_output(target, replace=False)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "original\n")

    def test_replace_is_restricted_before_staging(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "unrelated"
            target.mkdir()
            sentinel = target / "sentinel.txt"
            sentinel.write_text("original\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                build_paper_data.prepare_output(target, replace=True)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "original\n")

    def test_valid_staging_replaces_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            target = parent / "paper_data"
            staging = parent / ".paper_data.build-test"
            target.mkdir()
            staging.mkdir()
            (target / "sentinel.txt").write_text("old\n", encoding="utf-8")
            (staging / "sentinel.txt").write_text("new\n", encoding="utf-8")

            with patch.object(
                build_paper_data, "validate", return_value=PASS_REPORT
            ):
                report = build_paper_data.publish_output(
                    staging, target, replace=True
                )

            self.assertTrue(report["all_pass"])
            self.assertEqual(
                (target / "sentinel.txt").read_text(encoding="utf-8"), "new\n"
            )
            self.assertFalse(staging.exists())
            self.assertEqual(list(parent.glob(".paper_data.backup-*")), [])

    def test_failed_post_swap_validation_restores_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            target = parent / "paper_data"
            staging = parent / ".paper_data.build-test"
            target.mkdir()
            staging.mkdir()
            (target / "sentinel.txt").write_text("old\n", encoding="utf-8")
            (staging / "sentinel.txt").write_text("new\n", encoding="utf-8")

            with patch.object(
                build_paper_data,
                "validate",
                side_effect=(PASS_REPORT, FAIL_REPORT),
            ):
                with self.assertRaises(RuntimeError):
                    build_paper_data.publish_output(staging, target, replace=True)

            self.assertEqual(
                (target / "sentinel.txt").read_text(encoding="utf-8"), "old\n"
            )
            self.assertEqual(list(parent.glob(".paper_data.backup-*")), [])
            self.assertEqual(list(parent.glob(".paper_data.failed-*")), [])


if __name__ == "__main__":
    unittest.main()
