from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TOOLS_ROOT = PROJECT_ROOT / "workflows/tools"
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from audit_public_repository import audit, machine_path_pattern_names  # noqa: E402


class PublicRepositoryBoundaryTests(unittest.TestCase):
    def test_relative_dataset_links_and_absolute_mounts(self):
        self.assertFalse(machine_path_pattern_names(b"../data/analysis/metadata/"))
        self.assertIn("research_compute_mount", machine_path_pattern_names(b"/" + b"data/analysis/a.csv"))

    def test_general_macos_and_linux_machine_paths_are_detected(self) -> None:
        cases = {
            "macos_user_home": b"/" + b"Users/alice/Downloads/source.csv",
            "linux_user_home": b"/" + b"home/bob/project/input.csv",
            "linux_root_home": b"/" + b"root/private/input.csv",
            "macos_external_volume": b"/" + b"Volumes/LabDisk/data/input.csv",
            "linux_external_mount": b"/" + b"mnt/research/data/input.csv",
            "research_compute_mount": b"/" + b"scratch/job42/output.csv",
            "macos_private_runtime": b"/" + b"private/var/folders/xy/cache",
            "local_software_prefix": b"/" + b"opt/custom-python/bin/python",
            "macos_application": b"/" + b"Applications/Local Tool.app/bin/run",
        }
        for expected, value in cases.items():
            with self.subTest(expected=expected):
                self.assertIn(expected, machine_path_pattern_names(value))

    def test_portable_tokens_and_documented_placeholders_are_allowed(self) -> None:
        values = (
            b"PROJECT_ROOT/01_raw/input.csv",
            b"LOCAL_HOME/Downloads/source.csv",
            b"EXTERNAL_VOLUME/data/input.csv",
            b"/absolute/path/to/input.csv",
            b"/path/to/paper_data",
            b"/tmp/isd_all",
            b"/usr/bin/env python3",
        )
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(machine_path_pattern_names(value), [])

    def test_pending_policy_checks_do_not_fail_the_technical_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / ".gitignore").write_text("", encoding="utf-8")
            (root / "README.md").write_text("safe\n", encoding="utf-8")
            admin = root / "docs"
            admin.mkdir()
            (admin / "data_publication_review.csv").write_text(
                "rights_review_status\npending\n", encoding="utf-8"
            )

            report = audit(root)

            self.assertTrue(report["technical_boundary_pass"])
            self.assertFalse(report["public_release_ready"])
            self.assertEqual(report["technical_checks_passed"], 4)
            self.assertEqual(report["release_policy_checks_passed"], 0)

    def test_machine_path_fails_the_technical_gate_without_echoing_value(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / ".gitignore").write_text("", encoding="utf-8")
            private_value = "/" + "home/researcher/private/input.csv"
            (root / "record.txt").write_text(
                private_value + "\n", encoding="utf-8"
            )

            report = audit(root)

            self.assertFalse(report["technical_boundary_pass"])
            self.assertEqual(report["machine_path_files"], ["record.txt"])
            self.assertEqual(
                report["machine_path_findings"],
                [{"path": "record.txt", "pattern": "linux_user_home"}],
            )
            self.assertNotIn(
                private_value,
                str(report["machine_path_findings"]),
            )


if __name__ == "__main__":
    unittest.main()
