from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "rebuild_general_hospital_supply_asset_mainline.py"
)
SPEC = importlib.util.spec_from_file_location("general_hospital_mainline", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {SCRIPT}")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PhysicianDenominatorTests(unittest.TestCase):
    def setUp(self):
        years = list(MODULE.YEARS)
        self.personnel = pd.DataFrame([
            dict(data_year=y, yearbook_year=y + 1, source_file=str(y),
                 institution_type=kind, licensed_assistant_physicians=n)
            for y in years for kind, n in
            [("total", 1000), ("hospital", 500), ("general_hospital", 300 + y - 2015)]
        ])
        self.beds = pd.DataFrame(dict(
            data_year=years, yearbook_year=[y + 1 for y in years], province="A",
            general_hospital_beds=60, hospital_beds=100, health_center_beds=20))
        self.assets = pd.DataFrame(dict(
            data_year=years, institution_type="general_hospital",
            average_fixed_assets_per_bed=2, source_file="assets"))
        self.scope = pd.DataFrame(dict(
            year=years, physicians_scope_interpreted="city_licensed_assistant_physicians",
            beds_scope_interpreted=["hospital_and_health_center_beds" if y < 2017
                                    else "hospital_beds" for y in years]))

    def factors(self):
        return MODULE.build_conversion_factors(
            self.beds, self.personnel, self.assets, self.beds[["province"]], self.scope)

    def test_bed_scope_changes_do_not_change_physician_denominators(self):
        factors = self.factors()
        self.assertEqual(factors.physician_conversion_share.tolist(),
                         [n / 1000 for n in range(300, 310)])
        self.assertEqual(factors.province_general_hospital_bed_share.tolist(),
                         [0.5] * 2 + [0.6] * 8)

    def test_incompatible_physician_scope(self):
        self.scope.loc[0, "physicians_scope_interpreted"] = "hospital_only"
        with self.assertRaises(ValueError):
            self.factors()
        self.scope = pd.concat([self.scope, self.scope.iloc[:1].assign(
            physicians_scope_interpreted="city_licensed_assistant_physicians")])
        with self.assertRaises(ValueError):
            self.factors()

    def test_invalid_national_sources(self):
        rows = self.personnel
        for bad in [rows.drop(0), rows.iloc[3:], pd.concat([rows, rows.iloc[:1]]),
                    rows.assign(yearbook_year=rows.data_year)]:
            with self.assertRaises(ValueError):
                MODULE.national_physician_counts(bad)
        for n in [0, 400, float("nan"), float("inf"), 900.5]:
            invalid = rows.copy()
            invalid["licensed_assistant_physicians"] = invalid.licensed_assistant_physicians.astype(float)
            invalid.loc[0, "licensed_assistant_physicians"] = n
            with self.assertRaises(ValueError):
                MODULE.national_physician_counts(invalid)


class ConfigurableAnchorTests(unittest.TestCase):
    @staticmethod
    def sample() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "city_code": ["000001", "000002"],
                "province": ["甲省", "乙省"],
                "city_name": ["甲市", "乙市"],
            }
        )

    @staticmethod
    def city() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "year": [2020, 2020],
                "city_code": ["000001", "000002"],
                "general_hospital_beds_est": [100.0, 80.0],
                "general_hospital_physicians_est": [40.0, 20.0],
                "general_hospital_fixed_asset_rmb": [1_000.0, 800.0],
            }
        )

    @staticmethod
    def anchor() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "city_code": ["000001", "000001", "000002"],
                "province": ["甲省", "甲省", "乙省"],
                "city_name": ["甲市", "甲市", "乙市"],
                "centroid_id": [11, 12, 21],
                "centroid_lon": [0.25, 0.75, 1.5],
                "centroid_lat": [0.5, 0.5, 0.5],
                "poi_id": ["poi-a", "poi-b", "poi-c"],
            }
        )

    def test_build_grid_reads_explicit_h12_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            anchor_path = Path(temporary_dir) / "h12-candidate.parquet"
            self.anchor().to_parquet(anchor_path, index=False)
            grid, qa, overall = MODULE.build_grid(
                self.city(),
                self.sample(),
                anchor_path=anchor_path,
            )

        self.assertEqual(grid["centroid_id"].tolist(), [11, 12, 21])
        self.assertEqual(grid["general_hospital_beds_grid"].tolist(), [50.0, 50.0, 80.0])
        self.assertTrue(qa["qa_flag"].eq("pass").all())
        self.assertEqual(overall.loc[0, "qa_flag"], "pass")

    def test_missing_explicit_anchor_path_fails_with_that_path(self) -> None:
        missing = Path("/private/tmp/does-not-exist-h12-anchor.parquet")
        with self.assertRaisesRegex(FileNotFoundError, str(missing)):
            MODULE.build_grid(self.city(), self.sample(), anchor_path=missing)

    def test_cli_default_and_override_are_stable(self) -> None:
        with patch("sys.argv", [str(SCRIPT)]):
            args = MODULE.parse_args()
            self.assertEqual(args.anchor, MODULE.ANCHOR_PARQUET)
            self.assertEqual(args.output_root, MODULE.DEFAULT_OUTPUT_ROOT)
            self.assertIsNone(args.reference_root)
        candidate = Path("build/hospital_poi_anchor/candidate.parquet")
        output_root = Path("build/h13-test")
        with patch(
            "sys.argv",
            [
                str(SCRIPT),
                "--anchor",
                str(candidate),
                "--output-root",
                str(output_root),
                "--reference-root",
            ],
        ):
            args = MODULE.parse_args()
            self.assertEqual(args.anchor, candidate)
            self.assertEqual(args.output_root, output_root)
            self.assertEqual(args.reference_root, MODULE.ROOT)

    def test_candidate_output_root_must_be_new_and_outside_formal_dirs(self) -> None:
        protected = MODULE.ROOT / "04_model" / "h13-candidate"
        with self.assertRaisesRegex(ValueError, "protected directory"):
            MODULE.ensure_safe_output_root(protected)

        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "existing"
            existing.mkdir()
            with self.assertRaisesRegex(FileExistsError, "existing H13 output root"):
                MODULE.ensure_safe_output_root(existing)
            MODULE.ensure_safe_output_root(Path(directory) / "new-candidate")

    @staticmethod
    def tiny_artifacts() -> dict[str, pd.DataFrame | str]:
        artifacts: dict[str, pd.DataFrame | str] = {}
        for name, relative_path in MODULE.OUTPUT_RELATIVE_PATHS.items():
            if relative_path.suffix == ".md":
                artifacts[name] = "# test memo\n"
            else:
                artifacts[name] = pd.DataFrame(
                    {"row_id": [1, 2], "value": [1.0, 2.0]}
                )
        return artifacts

    def test_atomic_candidate_publish_writes_all_outputs_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            reference_root = temporary / "reference"
            artifacts = self.tiny_artifacts()
            reference_paths = MODULE.write_artifacts(artifacts, reference_root)
            reference_hashes = {
                name: MODULE.sha256_file(path) for name, path in reference_paths.items()
            }

            anchor = temporary / "anchor.parquet"
            self.anchor().to_parquet(anchor, index=False)
            output_root = temporary / "candidate"
            manifest = MODULE.publish_outputs(
                artifacts,
                output_root,
                inputs={"anchor": MODULE.file_record(anchor)},
                summary={"city_rows": 2, "grid_rows": 3},
                reference_root=reference_root,
            )

            manifest_path = output_root / MODULE.MANIFEST_FILENAME
            stored = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(MODULE.output_paths(output_root)), 21)
            self.assertTrue(all(path.is_file() for path in MODULE.output_paths(output_root).values()))
            self.assertEqual(stored["output_contract"]["output_count"], 21)
            self.assertTrue(stored["output_contract"]["formal_directories_are_read_only"])
            self.assertTrue(manifest["reference_comparison"]["all_semantic_match"])
            self.assertEqual(manifest["reference_comparison"]["outputs_compared"], 21)
            self.assertEqual(
                reference_hashes,
                {name: MODULE.sha256_file(path) for name, path in reference_paths.items()},
            )

    def test_reference_mismatch_aborts_without_publishing_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            artifacts = self.tiny_artifacts()
            reference_root = temporary / "reference"
            reference_paths = MODULE.write_artifacts(artifacts, reference_root)
            pd.DataFrame({"row_id": [1, 2], "value": [1.0, 999.0]}).to_csv(
                reference_paths["city_supply_asset"], index=False, encoding="utf-8-sig"
            )
            anchor = temporary / "anchor.parquet"
            self.anchor().to_parquet(anchor, index=False)
            output_root = temporary / "candidate"

            with self.assertRaisesRegex(ValueError, "city_supply_asset"):
                MODULE.publish_outputs(
                    artifacts,
                    output_root,
                    inputs={"anchor": MODULE.file_record(anchor)},
                    summary={"city_rows": 2, "grid_rows": 3},
                    reference_root=reference_root,
                )
            self.assertFalse(output_root.exists())


if __name__ == "__main__":
    unittest.main()
