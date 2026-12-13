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

from release.compare_paper_data import compare  # noqa: E402
from release.validate_paper_data import (  # noqa: E402
    CHECKSUM_FILE,
    actual_package_files,
    sha256,
    validate,
)


class ComparePaperDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.release = PROJECT_ROOT / "release/paper_data"
        if not self.release.is_dir():
            self.skipTest("Tracked paper-data release is not present")

    def copy_release(self, parent: Path) -> Path:
        destination = parent / "candidate"
        shutil.copytree(self.release, destination)
        return destination

    def refresh_integrity(self, root: Path, changed_table: str) -> None:
        manifest_path = root / "metadata/table_manifest.csv"
        manifest = pd.read_csv(manifest_path)
        manifest.loc[
            manifest["package_file"].eq(changed_table), "sha256"
        ] = sha256(root / changed_table)
        manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
        (root / CHECKSUM_FILE).write_text(
            "\n".join(
                f"{sha256(root / relative)}  {relative}"
                for relative in sorted(actual_package_files(root))
            )
            + "\n",
            encoding="utf-8",
        )

    def test_identical_release_matches(self) -> None:
        report = compare(self.release, self.release)
        self.assertTrue(report["all_semantic_equal"])
        self.assertEqual(report["semantically_identical_tables"], 47)
        self.assertEqual(report["byte_identical_tables"], 47)

    def test_parquet_reencoding_is_not_a_scientific_difference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            candidate = self.copy_release(Path(temporary))
            relative = "drivers/exposure_driver_effects_city.parquet"
            path = candidate / relative
            frame = pd.read_parquet(path)
            frame.to_parquet(path, index=False, compression="gzip")
            self.refresh_integrity(candidate, relative)
            self.assertTrue(validate(candidate)["all_pass"])

            report = compare(self.release, candidate)

            row = next(
                item
                for item in report["table_results"]
                if item["package_file"] == relative
            )
            self.assertFalse(row["byte_equal"])
            self.assertTrue(row["semantic_equal"])
            self.assertTrue(report["all_semantic_equal"])

    def test_changed_table_value_is_detected_after_valid_rehash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            candidate = self.copy_release(Path(temporary))
            relative = "metadata/variable_dictionary.csv"
            path = candidate / relative
            frame = pd.read_csv(path, keep_default_na=False)
            frame.loc[0, "description"] = "Deliberately changed definition."
            frame.to_csv(path, index=False, encoding="utf-8-sig")
            self.refresh_integrity(candidate, relative)
            self.assertTrue(validate(candidate)["all_pass"])

            report = compare(self.release, candidate)

            self.assertFalse(report["all_semantic_equal"])
            self.assertEqual(report["semantically_identical_tables"], 46)


if __name__ == "__main__":
    unittest.main()
