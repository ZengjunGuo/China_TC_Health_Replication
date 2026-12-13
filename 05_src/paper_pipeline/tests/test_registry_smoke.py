from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
TOOLS_ROOT = PROJECT_ROOT / "05_src/tools"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from audit_public_repository import machine_path_pattern_names  # noqa: E402
from smoke_registry import validate_registry  # noqa: E402


COLUMNS = [
    "stage_id",
    "scientific_role",
    "stable_entrypoint",
    "validated_backend",
    "status",
    "normal_rerun_required",
]


def write_registry(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


class RegistrySmokeTests(unittest.TestCase):
    def test_current_registry_passes_without_importing_backends(self) -> None:
        report = validate_registry(
            PROJECT_ROOT / "05_src/paper_pipeline/code_registry.csv", PROJECT_ROOT
        )
        self.assertTrue(report["all_pass"], report["errors"])
        self.assertEqual(report["stages"], 16)
        self.assertEqual(report["wrappers_checked"], 11)

    def test_current_registered_sources_have_no_machine_path_literals(self) -> None:
        registry = PROJECT_ROOT / "05_src/paper_pipeline/code_registry.csv"
        with registry.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        paths = {
            PROJECT_ROOT / row["validated_backend"]
            for row in rows
            if row["validated_backend"]
        }
        paths.add(PROJECT_ROOT / "05_src/paper_pipeline/config.py")
        for path in sorted(paths):
            source = path.read_text(encoding="utf-8")
            with self.subTest(path=path):
                self.assertEqual(
                    machine_path_pattern_names(source.encode()),
                    [],
                )

    def test_wrapper_target_must_match_registered_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "code").mkdir()
            (root / "code/wrapper.py").write_text(
                "def run_backend(path): pass\n"
                "if __name__ == '__main__':\n"
                "    run_backend('code/wrong.py')\n",
                encoding="utf-8",
            )
            (root / "code/backend.py").write_text("VALUE = 1\n", encoding="utf-8")
            registry = root / "registry.csv"
            write_registry(
                registry,
                [
                    {
                        "stage_id": "01",
                        "scientific_role": "test",
                        "stable_entrypoint": "code/wrapper.py",
                        "validated_backend": "code/backend.py",
                        "status": "frozen_validated_kernel",
                        "normal_rerun_required": "no",
                    }
                ],
            )

            report = validate_registry(registry, root)

            self.assertFalse(report["all_pass"])
            self.assertTrue(
                any("does not match" in error for error in report["errors"])
            )

    def test_duplicate_stage_and_missing_file_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "entry.py").write_text("VALUE = 1\n", encoding="utf-8")
            registry = root / "registry.csv"
            row = {
                "stage_id": "01",
                "scientific_role": "test",
                "stable_entrypoint": "entry.py",
                "validated_backend": "",
                "status": "canonical_entrypoint",
                "normal_rerun_required": "yes",
            }
            second = dict(row, stable_entrypoint="missing.py")
            write_registry(registry, [row, second])

            report = validate_registry(registry, root)

            self.assertFalse(report["all_pass"])
            self.assertIn("stage_id values are not unique", report["errors"])
            self.assertTrue(
                any("missing stable_entrypoint" in error for error in report["errors"])
            )

    def test_backend_call_must_be_main_guarded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "wrapper.py").write_text(
                "def run_backend(path): pass\nrun_backend('backend.py')\n",
                encoding="utf-8",
            )
            (root / "backend.py").write_text("VALUE = 1\n", encoding="utf-8")
            registry = root / "registry.csv"
            write_registry(
                registry,
                [
                    {
                        "stage_id": "01",
                        "scientific_role": "test",
                        "stable_entrypoint": "wrapper.py",
                        "validated_backend": "backend.py",
                        "status": "frozen_validated_kernel",
                        "normal_rerun_required": "no",
                    }
                ],
            )

            report = validate_registry(registry, root)

            self.assertFalse(report["all_pass"])
            self.assertTrue(
                any("__main__ guard" in error for error in report["errors"])
            )


if __name__ == "__main__":
    unittest.main()
