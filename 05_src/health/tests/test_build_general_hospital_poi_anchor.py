from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box


SCRIPT = Path(__file__).resolve().parents[1] / "build_general_hospital_poi_anchor.py"
SPEC = importlib.util.spec_from_file_location("hospital_poi_anchor", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {SCRIPT}")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def synthetic_inputs() -> tuple[
    pd.DataFrame,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
]:
    sample = pd.DataFrame(
        {
            "city_code": ["000001", "000002"],
            "city_name": ["甲市", "乙市"],
            "province": ["甲省", "乙省"],
        }
    )
    boundary = gpd.GeoDataFrame(
        {
            "city_code": ["000001", "000002"],
            "city_name": ["甲市", "乙市"],
            "province": ["甲省", "乙省"],
        },
        geometry=[box(0.0, 0.0, 1.0, 1.0), box(1.0, 0.0, 2.0, 1.0)],
        crs="EPSG:4326",
    )
    cells = gpd.GeoDataFrame(
        {
            "centroid_id": [11, 12, 21],
            "lon": [0.25, 0.75, 1.5],
            "lat": [0.5, 0.5, 0.5],
            "city_code": ["000001", "000001", "000002"],
        },
        geometry=[
            box(0.0, 0.0, 0.5, 1.0),
            box(0.5, 0.0, 1.0, 1.0),
            box(1.0, 0.0, 2.0, 1.0),
        ],
        crs="EPSG:4326",
    )
    poi = gpd.GeoDataFrame(
        {
            "poi_id": ["gh2020_00001", "gh2020_00002", "gh2020_00003"],
            "id": ["source-a", "source-b", "source-c"],
            "source_row_number": [1, 2, 3],
            "name": ["甲医院一", "甲医院二", "乙医院一"],
            "poi_lon": [0.2, 0.8, 1.5],
            "poi_lat": [0.5, 0.5, 0.5],
        },
        geometry=[Point(0.2, 0.5), Point(0.8, 0.5), Point(1.5, 0.5)],
        crs="EPSG:4326",
    )
    return sample, boundary, cells, poi


class AnchorConstructionTests(unittest.TestCase):
    def test_spatial_assignment_is_unique_and_complete(self) -> None:
        sample, boundary, cells, poi = synthetic_inputs()
        anchor, qa = MODULE.build_anchor(sample, boundary, cells, poi, 0)

        self.assertEqual(anchor["centroid_id"].tolist(), [11, 12, 21])
        self.assertEqual(anchor["city_code"].tolist(), ["000001", "000001", "000002"])
        self.assertEqual(anchor["source_poi_id"].tolist(), ["source-a", "source-b", "source-c"])
        self.assertEqual(qa["poi_total_within_52cities"], 3)
        self.assertEqual(qa["n_cities_with_poi"], 2)
        self.assertEqual(qa["n_unique_centroids"], 3)
        self.assertEqual(qa["qa_flag"], "pass")

    def test_duplicate_city_boundary_match_fails_closed(self) -> None:
        sample, boundary, cells, poi = synthetic_inputs()
        boundary.loc[1, "geometry"] = box(0.0, 0.0, 2.0, 1.0)
        with self.assertRaisesRegex(ValueError, "multiple city boundaries"):
            MODULE.build_anchor(sample, boundary, cells, poi, 0)

    def test_reference_comparison_is_exact(self) -> None:
        sample, boundary, cells, poi = synthetic_inputs()
        anchor, _ = MODULE.build_anchor(sample, boundary, cells, poi, 0)
        with tempfile.TemporaryDirectory() as temporary_dir:
            reference = Path(temporary_dir) / "reference.parquet"
            anchor.to_parquet(reference, index=False)
            result = MODULE.compare_reference(anchor, reference)
            self.assertTrue(result["exact_field_value_match"])

            changed = anchor.copy()
            changed.loc[0, "poi_lon"] += 1e-12
            with self.assertRaisesRegex(ValueError, "reference comparison failed"):
                MODULE.compare_reference(changed, reference)

    def test_protected_output_directories_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "protected project directory"):
            MODULE.ensure_safe_output_dir(MODULE.ROOT / "04_model/test-anchor-output")


if __name__ == "__main__":
    unittest.main()
