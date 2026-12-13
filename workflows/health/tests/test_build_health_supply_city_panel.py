from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "build_health_supply_city_panel.py"
SPEC = importlib.util.spec_from_file_location("build_health_supply_city_panel", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class HealthSupplyCityPanelTests(unittest.TestCase):
    @staticmethod
    def fixtures(root: Path) -> tuple[Path, Path, Path, Path]:
        sample_rows = []
        reviewed_rows = []
        initial_rows = []
        for city_index in range(52):
            city_code = str(100000 + city_index)
            city_name = f"测试市{city_index:02d}"
            sample_rows.append(
                {
                    "sample_included": 1,
                    "province": "测试省",
                    "city_name": city_name,
                    "city_code": city_code,
                }
            )
            for year in range(2015, 2025):
                index = city_index * 10 + (year - 2015)
                beds = float(1000 + index)
                physicians = float(500 + index)
                reviewed_rows.append(
                    {
                        "city_name": city_name,
                        "city_code": city_code,
                        "data_year": year,
                        "beds_indicator_name": "医院床位数",
                        "physicians_indicator_name": "执业（助理）医师数",
                        "hospitals_indicator_name": "医院数",
                        "source_file": f"01_raw/yearbook_{year + 1}.pdf",
                        "source_table": "医院、床位和医生数",
                        "source_page": 200 + city_index // 10,
                        "beds_raw": beds,
                        "physicians_raw": physicians,
                        "hospitals_raw": 10 + city_index,
                        "notes": "reviewed against source page",
                        "extraction_stage": (
                            "manual_official_yearbook_user_provided"
                            if index == 519
                            else "rechecked_600dpi_direct"
                        ),
                    }
                )
                if index == 0:
                    continue
                initial_rows.append(
                    {
                        "source_file": f"01_raw/yearbook_{year + 1}.pdf",
                        "yearbook_year": year + 1,
                        "data_year": year,
                        "page_no": 200 + city_index // 10,
                        "city_name_cn": city_name,
                        "raw_city_name_ocr": city_name,
                        "table_name_ocr": "医院、床位和医生数",
                        "hospital_indicator_raw": "医院数",
                        "hospital_indicator_group": "hospitals",
                        "beds_indicator_raw": "医院床位数",
                        "beds_series_segment": "2017_2024",
                        "doctor_indicator_raw": "执业（助理）医师数",
                        "doctor_indicator_group": "licensed_assistant_doctors",
                        "hospital_count_raw": 10 + city_index,
                        "hospital_beds_raw": np.nan if index == 1 else beds,
                        "doctor_count_raw": physicians - 1 if index == 2 else physicians,
                    }
                )

        sample_path = root / "city_sample_52.csv"
        reviewed_path = root / "health_supply_raw.csv"
        initial_path = root / "health_supply_city_year_raw.csv"
        reference_path = root / "health_supply_2015_2024.csv"
        pd.DataFrame(sample_rows).to_csv(sample_path, index=False)
        reviewed_frame = pd.DataFrame(reviewed_rows)
        reviewed_frame.to_csv(reviewed_path, index=False)
        pd.DataFrame(initial_rows).to_csv(initial_path, index=False)

        sample = MODULE.read_city_sample(sample_path)
        reviewed = MODULE.read_reviewed_raw(reviewed_path, sample)
        MODULE.build_formal_panel(reviewed).to_csv(reference_path, index=False)
        return sample_path, reviewed_path, initial_path, reference_path

    def test_builds_complete_panel_and_explicit_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sample, reviewed, initial, reference = self.fixtures(root)
            output_dir = root / "build"
            paths, summary = MODULE.run(
                reviewed_raw_path=reviewed,
                initial_ocr_path=initial,
                city_sample_path=sample,
                output_dir=output_dir,
                reference_path=reference,
            )

            self.assertEqual(summary["rows"], 520)
            self.assertEqual(summary["cities"], 52)
            self.assertEqual(summary["initial_ocr_rows_missing"], 1)
            self.assertEqual(
                summary["beds_change_counts"],
                {
                    "unchanged": 518,
                    "initial_ocr_row_missing": 1,
                    "added_from_missing_initial_ocr": 1,
                },
            )
            self.assertEqual(
                summary["physicians_change_counts"],
                {
                    "unchanged": 518,
                    "initial_ocr_row_missing": 1,
                    "value_changed_after_review": 1,
                },
            )
            self.assertEqual(summary["rows_with_any_initial_ocr_value_change"], 3)
            self.assertTrue(
                summary["reference_validation"]["all_fields_match"]
            )

            panel = pd.read_csv(paths["panel"], dtype={"city_code": str})
            reconciliation = pd.read_csv(paths["reconciliation"])
            self.assertEqual(panel.shape, (520, 16))
            self.assertEqual(len(reconciliation), 520)
            changed = reconciliation[reconciliation["any_value_change"]]
            self.assertTrue(
                changed["review_reason"].eq("review_reason_not_recorded").all()
            )

    def test_municipal_correction_requires_and_preserves_reason(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sample, reviewed, initial, _ = self.fixtures(root)
            data = pd.read_csv(reviewed)
            data.loc[2, "extraction_stage"] = "verified_municipal_table"
            data.loc[2, "notes"] = " "
            data.to_csv(reviewed, index=False)
            with self.assertRaisesRegex(ValueError, "documented reason"):
                MODULE.run(reviewed, initial, sample, root / "build", None)
            reason = "市年鉴卫生人员表列全市合计"
            data.loc[2, "notes"] = reason
            data.to_csv(reviewed, index=False)
            paths, _ = MODULE.run(reviewed, initial, sample, root / "build", None)
            rows = pd.read_csv(paths["reconciliation"])
            source = rows.extraction_stage.eq("verified_municipal_table")
            self.assertEqual(rows.loc[source, "review_reason"].tolist(), [reason])

    def test_reference_value_drift_fails_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sample, reviewed, initial, reference = self.fixtures(root)
            reference_frame = pd.read_csv(reference)
            reference_frame.loc[0, "beds"] += 1
            reference_frame.to_csv(reference, index=False)

            with self.assertRaisesRegex(ValueError, "reference field mismatch"):
                MODULE.run(
                    reviewed_raw_path=reviewed,
                    initial_ocr_path=initial,
                    city_sample_path=sample,
                    output_dir=root / "build",
                    reference_path=reference,
                )
            self.assertFalse((root / "build").exists())

    def test_unregistered_review_stage_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sample, reviewed, _initial, _reference = self.fixtures(root)
            reviewed_frame = pd.read_csv(reviewed)
            reviewed_frame.loc[0, "extraction_stage"] = "unknown_stage"
            reviewed_frame.to_csv(reviewed, index=False)

            sample_frame = MODULE.read_city_sample(sample)
            with self.assertRaisesRegex(ValueError, "unregistered extraction_stage"):
                MODULE.read_reviewed_raw(reviewed, sample_frame)

    def test_protected_output_directory_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "protected directory"):
            MODULE.ensure_safe_output_dir(MODULE.ROOT / "03_clean/test-h10-output")


if __name__ == "__main__":
    unittest.main()
