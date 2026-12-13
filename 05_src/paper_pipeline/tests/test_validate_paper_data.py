from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from release.validate_paper_data import (  # noqa: E402
    CHECKSUM_FILE,
    actual_package_files,
    read_checksum_manifest,
    sha256,
    validate,
)


def source_package() -> Path:
    return PROJECT_ROOT / "release/paper_data"


class ValidatePaperDataTests(unittest.TestCase):
    def copy_package(self, parent: Path) -> Path:
        destination = parent / "paper_data"
        shutil.copytree(source_package(), destination)
        return destination

    def refresh_integrity(self, root: Path, changed_table: str) -> None:
        manifest_path = root / "metadata/table_manifest.csv"
        manifest = pd.read_csv(manifest_path)
        manifest.loc[
            manifest["package_file"].eq(changed_table), "sha256"
        ] = sha256(root / changed_table)
        manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")

        checksum_path = root / CHECKSUM_FILE
        checksum_path.write_text(
            "\n".join(
                f"{sha256(root / relative)}  {relative}"
                for relative in sorted(actual_package_files(root))
            )
            + "\n",
            encoding="utf-8",
        )

    def test_current_package_passes_without_writes(self) -> None:
        root = source_package()
        before = {
            path.relative_to(root).as_posix(): (
                path.stat().st_size,
                path.stat().st_mtime_ns,
            )
            for path in root.rglob("*")
            if path.is_file()
        }

        report = validate(root)

        after = {
            path.relative_to(root).as_posix(): (
                path.stat().st_size,
                path.stat().st_mtime_ns,
            )
            for path in root.rglob("*")
            if path.is_file()
        }
        self.assertTrue(report["all_pass"])
        self.assertEqual(before, after)

    def test_tracked_release_uses_strict_metadata_checks(self) -> None:
        tracked = PROJECT_ROOT / "release/paper_data"
        if not tracked.is_dir():
            self.skipTest("Tracked release is not present")

        report = validate(tracked)

        strict_checks = {
            "variable_dictionary_columns_exact",
            "variable_dictionary_coverage_exact",
            "variable_dictionary_table_uses_exact",
            "variable_dictionary_has_no_placeholders",
            "metadata_tables_contain_no_local_absolute_paths",
            "package_version_is_portable",
        }
        self.assertTrue(strict_checks.issubset(report["checks"]))
        self.assertTrue(all(report["checks"][name] for name in strict_checks))

    def test_placeholder_definition_fails_after_valid_rehash(self) -> None:
        if not (PROJECT_ROOT / "release/paper_data").is_dir():
            self.skipTest("Strict tracked release is not present")
        with tempfile.TemporaryDirectory() as temporary:
            root = self.copy_package(Path(temporary))
            relative = "metadata/variable_dictionary.csv"
            path = root / relative
            dictionary = pd.read_csv(path, keep_default_na=False)
            dictionary.loc[0, "unit_or_scale"] = "varies"
            dictionary.to_csv(path, index=False, encoding="utf-8-sig")
            self.refresh_integrity(root, relative)

            report = validate(root)

            self.assertTrue(report["checks"]["manifest_hashes_match"])
            self.assertTrue(report["checks"]["package_checksums_match"])
            self.assertFalse(
                report["checks"]["variable_dictionary_has_no_placeholders"]
            )
            self.assertFalse(report["all_pass"])

    def test_unlisted_file_fails_exhaustiveness(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.copy_package(Path(temporary))
            (root / "unlisted.txt").write_text("not listed\n", encoding="utf-8")

            report = validate(root)

            self.assertFalse(report["all_pass"])
            self.assertFalse(
                report["checks"]["package_checksum_list_exhaustive"]
            )

    def test_missing_listed_file_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.copy_package(Path(temporary))
            (root / "metadata/artifact_status.csv").unlink()

            report = validate(root)

            self.assertFalse(report["all_pass"])
            self.assertFalse(report["checks"]["manifest_files_exist"])
            self.assertFalse(
                report["checks"]["package_checksum_list_exhaustive"]
            )

    def test_checksum_parser_rejects_duplicate_and_unsafe_lines(self) -> None:
        digest = "a" * 64
        with tempfile.TemporaryDirectory() as temporary:
            checksum_file = Path(temporary) / "SHA256SUMS.txt"
            checksum_file.write_text(
                f"{digest}  README.md\n"
                f"{digest}  README.md\n"
                f"{digest}  ../outside.txt\n"
                f"{'A' * 64}  uppercase.txt\n",
                encoding="utf-8",
            )

            entries, flags = read_checksum_manifest(checksum_file)

            self.assertEqual(entries, {"README.md": digest})
            self.assertFalse(flags["checksum_manifest_format_valid"])
            self.assertFalse(flags["checksum_manifest_paths_unique"])
            self.assertFalse(flags["checksum_manifest_paths_safe"])

    def test_symlink_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = self.copy_package(Path(temporary))
            (root / "linked_readme").symlink_to(root / "README.md")

            report = validate(root)

            self.assertFalse(report["all_pass"])
            self.assertFalse(report["checks"]["package_contains_no_symlinks"])


if __name__ == "__main__":
    unittest.main()
