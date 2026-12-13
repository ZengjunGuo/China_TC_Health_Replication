from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PIPELINE_ROOT.parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from release import build_paper_data  # noqa: E402


class VariableSchemaTests(unittest.TestCase):
    def test_schema_exactly_covers_current_release_variables(self) -> None:
        schema = build_paper_data.load_variable_schema()
        current = pd.read_csv(
            PROJECT_ROOT
            / "release/paper_data/metadata/variable_dictionary.csv"
        )
        self.assertEqual(set(schema["variable"]), set(current["variable"]))
        self.assertEqual(len(schema), 397)

    def test_high_risk_definitions_are_explicit(self) -> None:
        schema = build_paper_data.load_variable_schema().set_index("variable")
        expected = {
            "B_physician_population_ratio_mean": ("ratio", "ratio"),
            "physician_population_location_quotient": ("ratio", "ratio"),
            "relative_change_ead_loss_rmb_2020": (
                "relative_change",
                "proportion",
            ),
            "absolute_change_ead_loss_rmb_2020": (
                "annual_loss_change",
                "2020 constant RMB/year",
            ),
            "older_population_65plus_person_years_2015_2024": (
                "population_time",
                "person-years",
            ),
            "general_hospital_physician_person_years_2015_2024": (
                "resource_time",
                "physician-years",
            ),
            "exposure_location_quotient_state": ("category", "category"),
            "within_city_population_weight": ("proportion", "proportion"),
        }
        for variable, (semantic_type, unit) in expected.items():
            with self.subTest(variable=variable):
                self.assertEqual(schema.at[variable, "semantic_type"], semantic_type)
                self.assertEqual(schema.at[variable, "unit_or_scale"], unit)

    def test_row_and_table_dependent_units_are_declared(self) -> None:
        schema = build_paper_data.load_variable_schema().set_index("variable")
        expected_sources = {
            "value": "row:unit",
            "return_level": "row:unit",
            "estimate": "row:metric",
            "standard_error": "row:metric",
            "observed": "row:check",
            "expected_or_tolerance": "row:check",
            "asset": "table_override",
            "pop65": "table_override",
            "exposed65": "table_override",
        }
        for variable, source in expected_sources.items():
            with self.subTest(variable=variable):
                self.assertEqual(schema.at[variable, "unit_source"], source)
                self.assertNotIn("varies", schema.at[variable, "unit_or_scale"].lower())

    def test_unknown_release_variable_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            writer = build_paper_data.PackageWriter(Path(temporary))
            writer.tables["test.csv"] = pd.DataFrame({"unreviewed_field": [1]})
            schema_path = Path(temporary) / "schema.csv"
            with schema_path.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerow(
                    [
                        "variable",
                        "description",
                        "semantic_type",
                        "unit_or_scale",
                        "logical_dtype",
                        "unit_source",
                        "notes",
                    ]
                )
            with self.assertRaisesRegex(ValueError, "without reviewed schema"):
                build_paper_data.build_variable_dictionary(writer, schema_path)

    def test_dictionary_reports_all_observed_storage_types(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            writer = build_paper_data.PackageWriter(Path(temporary))
            writer.tables["a.csv"] = pd.DataFrame({"field": [1]})
            writer.tables["b.csv"] = pd.DataFrame({"field": [1.5]})
            schema_path = Path(temporary) / "schema.csv"
            pd.DataFrame(
                [
                    {
                        "variable": "field",
                        "description": "Reviewed test quantity.",
                        "semantic_type": "test",
                        "unit_or_scale": "unitless",
                        "logical_dtype": "number",
                        "unit_source": "fixed",
                        "notes": "",
                    }
                ]
            ).to_csv(schema_path, index=False)

            dictionary = build_paper_data.build_variable_dictionary(
                writer, schema_path
            )

            self.assertEqual(
                dictionary.at[0, "observed_storage_types"], "float64 | int64"
            )
            self.assertEqual(dictionary.at[0, "tables"], "a.csv | b.csv")


if __name__ == "__main__":
    unittest.main()
