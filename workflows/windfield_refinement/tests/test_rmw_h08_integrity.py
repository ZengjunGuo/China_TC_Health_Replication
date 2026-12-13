from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
WINDFIELD_DIR = PROJECT_ROOT / "workflows/windfield_refinement"
HAZARD_DIR = PROJECT_ROOT / "workflows/hazard"
for path in (WINDFIELD_DIR, HAZARD_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_rmw_only_hazard as hazard_builder  # noqa: E402
import rmw_relation  # noqa: E402
import run_refined_hazard as refined  # noqa: E402


def record(
    sid: str,
    year: int,
    rows: list[tuple[str, float, float, float]],
) -> SimpleNamespace:
    data = pd.DataFrame(
        rows,
        columns=["time", "lat", "lon", "max_sustained_wind_mps"],
    )
    data["time"] = pd.to_datetime(data["time"], format="%Y%m%d%H")
    return SimpleNamespace(sid=sid, year=year, data=data)


class TestCmaSatelliteRmwMatching(unittest.TestCase):
    def test_canonical_sid_uses_header_sequence_not_satellite_storm_id(self):
        self.assertEqual(
            rmw_relation.canonical_cma_sid(2019, "0001"),
            "CMA20190001",
        )
        self.assertEqual(
            rmw_relation.normalize_cma_sid("cma20190001"),
            "CMA20190001",
        )
        with self.assertRaisesRegex(ValueError, "Invalid CMA SID"):
            rmw_relation.normalize_cma_sid("1901")

    def test_legacy_parquet_is_source_verified_and_same_time_storms_do_not_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size_dir = root / "V3.0"
            size_dir.mkdir()
            source = size_dir / "CH2019BST_Experimental_ANN.txt"
            source.write_text(
                "\n".join(
                    [
                        "66666 1901 1 0001 1901 0 6 ALPHA 20200417",
                        "2019010100 3 104 1200 980 35 0 0 0 40 SAT",
                        "66666 1902 1 0002 1902 0 6 BETA 20200417",
                        "2019010100 3 100 1200 980 35 0 0 0 10 SAT",
                    ]
                )
                + "\n",
                encoding="latin-1",
            )
            parsed = rmw_relation.parse(size_dir)
            legacy_path = root / "rmw_legacy.parquet"
            parsed[refined.SATELLITE_SCIENTIFIC_COLUMNS].to_parquet(
                legacy_path, index=False
            )

            grouped = refined.load_sat_grouped(legacy_path, size_dir)
            self.assertIn(
                ("CMA20190001", pd.Timestamp("2019-01-01 00:00:00")),
                grouped,
            )
            self.assertIn(
                ("CMA20190002", pd.Timestamp("2019-01-01 00:00:00")),
                grouped,
            )

            # BETA is spatially closer to ALPHA's track point. SID-scoped
            # matching must nevertheless retain ALPHA's 40 km observation.
            alpha = record(
                "CMA20190001",
                2019,
                [
                    ("2019010100", 10.0, 120.0, 35.0),
                    ("2019010106", 10.5, 120.5, 35.0),
                ],
            )
            values, diag = refined.rmw_km_for_record(
                alpha,
                grouped,
                (float(np.log(100.0)), 0.0, 0.0),
            )
            np.testing.assert_allclose(values, [40.0, 100.0])
            self.assertEqual(diag["n_sat"], 1)
            self.assertEqual(diag["n_rel"], 1)
            self.assertEqual(diag["rmw_src"], "satellite+relation")

    def test_legacy_parquet_must_match_preserved_source_before_sid_attachment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size_dir = root / "V3.0"
            size_dir.mkdir()
            (size_dir / "CH2019BST_Experimental_ANN.txt").write_text(
                "\n".join(
                    [
                        "66666 1901 1 0001 1901 0 6 ALPHA 20200417",
                        "2019010100 3 104 1200 980 35 0 0 0 40 SAT",
                    ]
                )
                + "\n",
                encoding="latin-1",
            )
            legacy = rmw_relation.parse(size_dir)[
                refined.SATELLITE_SCIENTIFIC_COLUMNS
            ].copy()
            legacy.loc[0, "rmw"] = 41
            legacy_path = root / "altered.parquet"
            legacy.to_parquet(legacy_path, index=False)

            with self.assertRaisesRegex(
                ValueError, "does not match the preserved CMA satellite source"
            ):
                refined.load_sat_grouped(legacy_path, size_dir)

    def test_rebuilt_parquet_uses_embedded_canonical_sid_without_raw_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rebuilt_path = root / "rebuilt.parquet"
            pd.DataFrame(
                {
                    "year": [2019],
                    "storm_id": ["1901"],
                    "name": ["ALPHA"],
                    "time": ["2019010100"],
                    "grade": [3],
                    "lat": [10.4],
                    "lon": [120.0],
                    "vmax": [35.0],
                    "rmw": [40],
                    "cma_sequence": ["0001"],
                    "cma_sid": ["CMA20190001"],
                }
            ).to_parquet(rebuilt_path, index=False)
            grouped = refined.load_sat_grouped(
                rebuilt_path,
                root / "raw-source-intentionally-absent",
            )
            np.testing.assert_array_equal(
                grouped[
                    (
                        "CMA20190001",
                        pd.Timestamp("2019-01-01 00:00:00"),
                    )
                ],
                [[10.4, 120.0, 40.0]],
            )

    def test_post_2020_records_use_relation_even_if_satellite_key_exists(self):
        rec = record(
            "CMA20210001",
            2021,
            [("2021010100", 10.0, 120.0, 30.0)],
        )
        grouped = {
            (
                "CMA20210001",
                pd.Timestamp("2021-01-01 00:00:00"),
            ): np.array([[10.0, 120.0, 25.0]])
        }
        values, diag = refined.rmw_km_for_record(
            rec,
            grouped,
            (float(np.log(80.0)), 0.0, 0.0),
        )
        np.testing.assert_allclose(values, [80.0])
        self.assertEqual(diag["n_sat"], 0)
        self.assertEqual(diag["n_rel"], 1)
        self.assertEqual(diag["rmw_src"], "relation_only")

    def test_kilometres_to_nautical_miles(self):
        np.testing.assert_allclose(
            refined.rmw_km_to_nautical_miles(np.array([1.852, 185.2])),
            [1.0, 100.0],
        )


class TestRmwFootprintCentroidAxis(unittest.TestCase):
    @staticmethod
    def write_footprint(
        path: Path,
        centroid_id: list[int],
        wind: list[float],
    ) -> None:
        pd.DataFrame(
            {"centroid_id": centroid_id, "max_wind_mps": wind}
        ).to_parquet(path, index=False)

    def test_shuffled_complete_axis_is_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shuffled.parquet"
            self.write_footprint(path, [3, 1, 4, 2], [30.0, 10.0, 40.0, 20.0])
            wind = hazard_builder.load_rmw_wind_parquet(path, 4)
            np.testing.assert_array_equal(wind, [10.0, 20.0, 30.0, 40.0])

    def test_duplicate_and_missing_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate_missing.parquet"
            self.write_footprint(path, [1, 2, 2, 4], [10.0, 20.0, 21.0, 40.0])
            with self.assertRaisesRegex(
                ValueError,
                r"duplicate centroid_id=\[2\].*missing centroid_id=\[3\]",
            ):
                hazard_builder.load_rmw_wind_parquet(path, 4)

    def test_short_axis_reports_missing_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.parquet"
            self.write_footprint(path, [1, 2, 4], [10.0, 20.0, 40.0])
            with self.assertRaisesRegex(
                ValueError,
                r"rows=3, expected=4.*missing centroid_id=\[3\]",
            ):
                hazard_builder.load_rmw_wind_parquet(path, 4)


if __name__ == "__main__":
    unittest.main()
