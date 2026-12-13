from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "extract_city_yearbook_health_supply.py"
SPEC = importlib.util.spec_from_file_location("city_yearbook_health_ocr", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class CityYearbookHealthOCRTests(unittest.TestCase):
    def test_page_hint_window_precedes_full_scan(self) -> None:
        self.assertEqual(MODULE.ordered_search_pages(2025)[0], 181)
        self.assertIn(196, MODULE.ordered_search_pages(2025)[:31])

    def test_indicator_scope_segments(self) -> None:
        early = MODULE.table_metadata("医院、卫生院数 床位数 医生数", 2015)
        late = MODULE.table_metadata("医院数 医院床位数 执业（助理）医师数", 2024)
        self.assertEqual(early["hospital_indicator_group"], "hospitals_plus_health_centers")
        self.assertEqual(early["beds_series_segment"], "2015_2016")
        self.assertEqual(late["doctor_indicator_group"], "licensed_assistant_doctors")
        self.assertEqual(late["beds_series_segment"], "2017_2024")

    def test_reference_comparison_normalizes_source_path(self) -> None:
        row = {column: "value" for column in MODULE.OUTPUT_COLUMNS}
        row.update(
            {
                "source_file": "01_raw/04_health/city_yearbooks/中国城市统计年鉴2025.pdf",
                "yearbook_year": 2025,
                "data_year": 2024,
                "page_no": 196,
                "city_name_cn": "天津市",
                "hospital_count_raw": 1,
                "hospital_beds_raw": 2,
                "doctor_count_raw": 3,
            }
        )
        candidate = pd.DataFrame([row])
        reference = candidate.copy()
        reference["source_file"] = "/machine/path/中国城市统计年鉴2025.pdf"
        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.csv"
            reference.to_csv(reference_path, index=False)
            report = MODULE.compare_reference(candidate, reference_path)
        self.assertTrue(report["exact_semantic_match"])

    def test_reference_comparison_rejects_duplicate_keys(self) -> None:
        row = {column: "value" for column in MODULE.OUTPUT_COLUMNS}
        row.update(
            {
                "yearbook_year": 2025,
                "data_year": 2024,
                "page_no": 196,
                "city_name_cn": "天津市",
                "hospital_count_raw": 1,
                "hospital_beds_raw": 2,
                "doctor_count_raw": 3,
            }
        )
        candidate = pd.DataFrame([row])
        reference = pd.DataFrame([row, row])
        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.csv"
            reference.to_csv(reference_path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate city-year keys"):
                MODULE.compare_reference(candidate, reference_path)

    def test_duplicate_ocr_rule_is_explicit_and_keeps_first_page(self) -> None:
        frame = pd.DataFrame(
            {
                "data_year": [2019, 2019, 2019],
                "city_name_cn": ["天津市", "天津市", "上海市"],
                "page_no": [292, 300, 293],
                "hospital_beds_raw": [100, 999, 200],
            }
        )
        resolved, report = MODULE.resolve_duplicate_ocr_rows(frame)
        tianjin = resolved[resolved["city_name_cn"].eq("天津市")].iloc[0]
        self.assertEqual(tianjin["page_no"], 292)
        self.assertEqual(tianjin["hospital_beds_raw"], 100)
        self.assertEqual(report["duplicate_key_count"], 1)
        self.assertEqual(report["rows_discarded"], 1)

    def test_formal_output_roots_are_protected(self) -> None:
        protected = MODULE.PROJECT_ROOT / "03_clean" / "city_panel" / "candidate"
        with self.assertRaisesRegex(ValueError, "protected directory"):
            MODULE.ensure_safe_output_dir(protected)

        with tempfile.TemporaryDirectory() as directory:
            MODULE.ensure_safe_output_dir(Path(directory) / "candidate")

    def test_logical_project_path_does_not_follow_external_symlink(self) -> None:
        yearbook = MODULE.DEFAULT_YEARBOOK_DIR / "中国城市统计年鉴2025.pdf"
        self.assertEqual(
            MODULE.display_path(yearbook),
            "01_raw/04_health/city_yearbooks/中国城市统计年鉴2025.pdf",
        )


if __name__ == "__main__":
    unittest.main()
