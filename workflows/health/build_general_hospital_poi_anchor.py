#!/usr/bin/env python3
"""Build the 2020 general-hospital POI to city and 0.01-degree grid anchor.

The script is deliberately non-destructive.  Its default output is under
``build/`` and it refuses to write below ``01_raw``, ``03_clean`` or
``04_model``.  Use ``--reference`` to compare the rebuilt table, field by
field and value by value, with the registered formal anchor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CITY_SAMPLE = ROOT / "03_clean/scope/city_sample_52.csv"
DEFAULT_BOUNDARY = ROOT / "03_clean/boundaries/city_52_boundary.gpkg"
DEFAULT_GRID_CELLS = ROOT / "03_clean/grids/city_grid_cells_52cities_0p01.gpkg"
DEFAULT_POI = ROOT / "03_clean/health/hospital_poi_general_2020.gpkg"
DEFAULT_OUTPUT_DIR = ROOT / "build/hospital_poi_anchor"
DEFAULT_REFERENCE = (
    ROOT
    / "04_model/exposure_health_general_hospital/inputs/"
    "hospital_poi_general_2020_52cities_centroid_anchor.parquet"
)

ANCHOR_FILENAME = "hospital_poi_general_2020_52cities_centroid_anchor.parquet"
QA_FILENAME = "hospital_poi_anchor_qa.csv"
MANIFEST_FILENAME = "hospital_poi_anchor_manifest.json"
TARGET_CRS = "EPSG:4326"
POI_SCOPE = "general_hospital_2020"
ALLOCATION_METHOD = "equal_weight_within_city"
ANCHOR_COLUMNS = [
    "poi_id",
    "source_poi_id",
    "source_row_number",
    "name",
    "city_code",
    "province",
    "city_name",
    "centroid_id",
    "poi_lon",
    "poi_lat",
    "centroid_lon",
    "centroid_lat",
    "poi_anchor_year",
    "poi_scope",
    "allocation_method",
]
ANCHOR_KEYS = ["city_code", "centroid_id", "poi_id"]
PROTECTED_OUTPUT_ROOTS = [ROOT / "01_raw", ROOT / "03_clean", ROOT / "04_model"]


def normalize_city_code(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def ensure_crs(frame: gpd.GeoDataFrame, path: Path) -> gpd.GeoDataFrame:
    if frame.crs is None:
        raise ValueError(f"{path} has no CRS")
    if frame.crs.to_string() != TARGET_CRS:
        return frame.to_crs(TARGET_CRS)
    return frame


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def input_record(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": display_path(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def read_city_sample(path: Path) -> pd.DataFrame:
    sample = pd.read_csv(path, dtype={"city_code": str})
    require_columns(sample, {"city_code", "city_name", "province"}, path.name)
    sample["city_code"] = normalize_city_code(sample["city_code"])

    failures: list[str] = []
    if len(sample) != 52:
        failures.append(f"row_count={len(sample)}")
    if sample["city_code"].duplicated().any():
        failures.append("duplicate_city_code")
    if sample["city_code"].isna().any() or sample["city_code"].eq("").any():
        failures.append("missing_city_code")
    if sample["city_name"].astype(str).str.contains("三沙", na=False).any():
        failures.append("contains_sansha")
    if "sample_included" in sample.columns:
        included = sample["sample_included"].astype(str).str.lower().isin(
            {"1", "1.0", "true", "yes", "y"}
        )
        if not included.all():
            failures.append("sample_included_not_all_true")
    if failures:
        raise ValueError("city sample preflight failed: " + ";".join(failures))
    return sample[["city_code", "city_name", "province"]].copy()


def read_spatial_inputs(
    boundary_path: Path,
    grid_cells_path: Path,
    sample: pd.DataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    boundary = ensure_crs(gpd.read_file(boundary_path), boundary_path)
    require_columns(
        boundary,
        {"city_code", "city_name", "province", "geometry"},
        boundary_path.name,
    )
    boundary["city_code"] = normalize_city_code(boundary["city_code"])
    if boundary["city_code"].duplicated().any():
        raise ValueError("city boundary has duplicate city_code values")
    if set(boundary["city_code"]) != set(sample["city_code"]):
        raise ValueError("city boundary set does not match the 52-city sample")

    names = boundary[["city_code", "city_name", "province"]].merge(
        sample,
        on="city_code",
        suffixes=("_boundary", "_sample"),
        validate="one_to_one",
    )
    if (
        names["city_name_boundary"].astype(str).ne(names["city_name_sample"].astype(str)).any()
        or names["province_boundary"].astype(str).ne(names["province_sample"].astype(str)).any()
    ):
        raise ValueError("city boundary names differ from the 52-city sample")

    cells = ensure_crs(gpd.read_file(grid_cells_path), grid_cells_path)
    require_columns(
        cells,
        {"centroid_id", "lon", "lat", "city_code", "geometry"},
        grid_cells_path.name,
    )
    cells["city_code"] = normalize_city_code(cells["city_code"])
    if set(cells["city_code"]) != set(sample["city_code"]):
        raise ValueError("grid-cell city set does not match the 52-city sample")
    if cells.duplicated(["city_code", "centroid_id"]).any():
        raise ValueError("grid cells contain duplicate city_code-centroid_id keys")
    if cells[["centroid_id", "lon", "lat"]].isna().any().any():
        raise ValueError("grid cells contain missing centroid identifiers or coordinates")

    return (
        boundary[["city_code", "city_name", "province", "geometry"]].copy(),
        cells[["centroid_id", "lon", "lat", "city_code", "geometry"]].copy(),
    )


def read_poi(path: Path) -> tuple[gpd.GeoDataFrame, int]:
    poi = ensure_crs(gpd.read_file(path), path).reset_index(drop=True)
    require_columns(poi, {"id", "name", "lon", "lat", "geometry"}, path.name)
    poi["poi_lon"] = pd.to_numeric(poi["lon"], errors="coerce")
    poi["poi_lat"] = pd.to_numeric(poi["lat"], errors="coerce")
    missing = (
        poi["poi_lon"].isna()
        | poi["poi_lat"].isna()
        | poi.geometry.isna()
        | poi.geometry.is_empty
    )
    missing_count = int(missing.sum())
    if missing_count:
        raise ValueError(f"clean POI contains {missing_count} rows with missing geometry or coordinates")
    if poi["id"].isna().any() or poi["id"].astype(str).eq("").any():
        raise ValueError("clean POI contains missing source identifiers")
    if poi["id"].duplicated().any():
        raise ValueError("clean POI contains duplicate source identifiers")

    lon_error = (poi.geometry.x - poi["poi_lon"]).abs().max()
    lat_error = (poi.geometry.y - poi["poi_lat"]).abs().max()
    if float(max(lon_error, lat_error)) > 1e-8:
        raise ValueError("POI geometry differs from its lon/lat fields")

    poi["source_row_number"] = np.arange(1, len(poi) + 1, dtype=np.int64)
    poi["poi_id"] = "gh2020_" + poi["source_row_number"].astype(str).str.zfill(5)
    return poi, missing_count


def build_anchor(
    sample: pd.DataFrame,
    boundary: gpd.GeoDataFrame,
    cells: gpd.GeoDataFrame,
    poi: gpd.GeoDataFrame,
    missing_coordinate_count: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    city_join = gpd.sjoin(
        poi,
        boundary[["city_code", "city_name", "province", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    city_match_counts = city_join.groupby("poi_id").size()
    duplicate_city_match_count = int((city_match_counts > 1).sum())
    if duplicate_city_match_count:
        examples = city_match_counts[city_match_counts > 1].head(10).index.tolist()
        raise ValueError(
            "POIs matched multiple city boundaries: "
            f"count={duplicate_city_match_count}, examples={examples}"
        )
    city_join = city_join.drop(columns=["index_right"]).copy()

    cell_join_input = city_join[
        [
            "poi_id",
            "id",
            "source_row_number",
            "name",
            "poi_lon",
            "poi_lat",
            "city_code",
            "city_name",
            "province",
            "geometry",
        ]
    ].copy()
    cells_for_join = cells.rename(
        columns={
            "city_code": "grid_city_code",
            "lon": "centroid_lon",
            "lat": "centroid_lat",
        }
    )[
        [
            "centroid_id",
            "centroid_lon",
            "centroid_lat",
            "grid_city_code",
            "geometry",
        ]
    ]
    grid_join = gpd.sjoin(
        cell_join_input,
        cells_for_join,
        how="left",
        predicate="intersects",
    )
    grid_join = grid_join.loc[grid_join["grid_city_code"].eq(grid_join["city_code"])].copy()

    grid_match_counts = grid_join.groupby("poi_id").size()
    duplicate_centroid_match_count = int((grid_match_counts > 1).sum())
    if duplicate_centroid_match_count:
        examples = grid_match_counts[grid_match_counts > 1].head(10).index.tolist()
        raise ValueError(
            "POIs matched multiple grid cells within the same city: "
            f"count={duplicate_centroid_match_count}, examples={examples}"
        )

    within_ids = set(cell_join_input["poi_id"])
    matched_ids = set(grid_join["poi_id"])
    unmatched_ids = sorted(within_ids - matched_ids)
    if unmatched_ids:
        raise ValueError(
            "POIs inside study-city boundaries but outside their formal grid cells: "
            f"count={len(unmatched_ids)}, examples={unmatched_ids[:10]}"
        )

    anchor = pd.DataFrame(grid_join.drop(columns=["geometry", "index_right"]))
    anchor = anchor.rename(columns={"id": "source_poi_id"})
    anchor["centroid_id"] = anchor["centroid_id"].astype("int64")
    anchor["poi_anchor_year"] = 2020
    anchor["poi_scope"] = POI_SCOPE
    anchor["allocation_method"] = ALLOCATION_METHOD
    anchor = anchor[ANCHOR_COLUMNS].sort_values(ANCHOR_KEYS).reset_index(drop=True)

    if anchor["poi_id"].duplicated().any() or anchor["source_poi_id"].duplicated().any():
        raise ValueError("anchor contains duplicate POI identifiers")
    if anchor[ANCHOR_KEYS].duplicated().any():
        raise ValueError("anchor contains duplicate row keys")
    if anchor[ANCHOR_COLUMNS].isna().any().any():
        raise ValueError("anchor contains missing values")
    if set(anchor["city_code"]) != set(sample["city_code"]):
        raise ValueError("anchor does not cover all 52 study cities")

    city_counts = anchor.groupby("city_code").size()
    centroid_counts = anchor.groupby(["city_code", "centroid_id"]).size()
    qa: dict[str, object] = {
        "poi_total_national": int(len(poi)),
        "poi_total_within_52cities": int(len(anchor)),
        "n_cities_with_poi": int(anchor["city_code"].nunique()),
        "n_cities_without_poi": int(len(set(sample["city_code"]) - set(anchor["city_code"]))),
        "n_unique_centroids": int(anchor["centroid_id"].nunique()),
        "poi_count_min": int(city_counts.min()),
        "poi_count_median": float(city_counts.median()),
        "poi_count_max": int(city_counts.max()),
        "missing_coordinate_count": int(missing_coordinate_count),
        "unmatched_city_code_count": 0,
        "unmatched_centroid_id_count": 0,
        "duplicate_city_match_count": int(duplicate_city_match_count),
        "duplicate_centroid_match_count": int(duplicate_centroid_match_count),
        "multi_poi_centroid_count": int((centroid_counts > 1).sum()),
        "max_poi_per_centroid": int(centroid_counts.max()),
        "poi_outside_52cities_count": int(len(poi) - len(anchor)),
        "max_abs_poi_centroid_lon_offset_deg": float(
            (anchor["poi_lon"] - anchor["centroid_lon"]).abs().max()
        ),
        "max_abs_poi_centroid_lat_offset_deg": float(
            (anchor["poi_lat"] - anchor["centroid_lat"]).abs().max()
        ),
        "qa_flag": "pass",
    }
    return anchor, qa


def compare_reference(anchor: pd.DataFrame, reference_path: Path) -> dict[str, object]:
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    reference = pd.read_parquet(reference_path)
    if list(reference.columns) != ANCHOR_COLUMNS:
        raise ValueError(
            "reference anchor schema differs: "
            f"expected={ANCHOR_COLUMNS}, actual={list(reference.columns)}"
        )
    if reference[ANCHOR_KEYS].duplicated().any():
        raise ValueError("reference anchor contains duplicate row keys")

    actual_sorted = anchor.sort_values(ANCHOR_KEYS).reset_index(drop=True)
    reference_sorted = reference.sort_values(ANCHOR_KEYS).reset_index(drop=True)
    try:
        assert_frame_equal(
            actual_sorted,
            reference_sorted,
            check_dtype=True,
            check_exact=True,
            check_like=False,
            obj="rebuilt versus reference hospital POI anchor",
        )
    except AssertionError as error:
        raise ValueError(f"reference comparison failed: {error}") from error
    return {
        "path": display_path(reference_path),
        "size_bytes": reference_path.stat().st_size,
        "sha256": sha256_file(reference_path),
        "row_count": int(len(reference_sorted)),
        "column_count": int(len(reference_sorted.columns)),
        "exact_field_value_match": True,
    }


def ensure_safe_output_dir(output_dir: Path) -> None:
    resolved = output_dir.resolve()
    for protected in PROTECTED_OUTPUT_ROOTS:
        protected_resolved = protected.resolve()
        if resolved == protected_resolved or protected_resolved in resolved.parents:
            raise ValueError(f"refusing to write under protected project directory: {protected}")
    if output_dir.exists():
        raise FileExistsError(
            f"output directory already exists; choose a new --output-dir: {output_dir}"
        )


def write_outputs(
    anchor: pd.DataFrame,
    qa: dict[str, object],
    manifest: dict[str, object],
    output_dir: Path,
) -> dict[str, object]:
    ensure_safe_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    anchor_path = output_dir / ANCHOR_FILENAME
    qa_path = output_dir / QA_FILENAME
    manifest_path = output_dir / MANIFEST_FILENAME

    anchor.to_parquet(anchor_path, index=False)
    pd.DataFrame([qa]).to_csv(qa_path, index=False, encoding="utf-8-sig")

    roundtrip = pd.read_parquet(anchor_path)
    assert_frame_equal(anchor, roundtrip, check_dtype=True, check_exact=True)
    manifest["outputs"] = {
        "anchor": {
            "path": display_path(anchor_path),
            "size_bytes": anchor_path.stat().st_size,
            "sha256": sha256_file(anchor_path),
        },
        "qa": {
            "path": display_path(qa_path),
            "size_bytes": qa_path.stat().st_size,
            "sha256": sha256_file(qa_path),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "anchor": display_path(anchor_path),
        "qa": display_path(qa_path),
        "manifest": display_path(manifest_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city-sample", type=Path, default=DEFAULT_CITY_SAMPLE)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--grid-cells", type=Path, default=DEFAULT_GRID_CELLS)
    parser.add_argument("--poi", type=Path, default=DEFAULT_POI)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reference",
        nargs="?",
        const=DEFAULT_REFERENCE,
        default=None,
        type=Path,
        help="compare exactly with PATH; without PATH, use the registered formal anchor",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="build and validate in memory without writing any output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample = read_city_sample(args.city_sample)
    boundary, cells = read_spatial_inputs(args.boundary, args.grid_cells, sample)
    poi, missing_coordinate_count = read_poi(args.poi)
    anchor, qa = build_anchor(
        sample,
        boundary,
        cells,
        poi,
        missing_coordinate_count,
    )

    reference = compare_reference(anchor, args.reference) if args.reference else None
    qa["reference_exact_match"] = (
        bool(reference["exact_field_value_match"]) if reference else None
    )
    manifest: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "script": display_path(Path(__file__)),
        "method": {
            "city_assignment": "point intersects exactly one 52-city boundary",
            "grid_assignment": "point intersects exactly one 0.01-degree cell in the same city",
            "poi_anchor_year": 2020,
            "poi_scope": POI_SCOPE,
            "allocation_method": ALLOCATION_METHOD,
            "sort_keys": ANCHOR_KEYS,
        },
        "inputs": {
            "city_sample": input_record(args.city_sample),
            "boundary": input_record(args.boundary),
            "grid_cells": input_record(args.grid_cells),
            "poi": input_record(args.poi),
        },
        "anchor_qa": qa,
        "reference": reference,
    }

    outputs = None
    if not args.check_only:
        outputs = write_outputs(anchor, qa, manifest, args.output_dir)

    print(
        json.dumps(
            {
                "status": "pass",
                "check_only": bool(args.check_only),
                "anchor_rows": len(anchor),
                "cities": anchor["city_code"].nunique(),
                "unique_centroids": anchor["centroid_id"].nunique(),
                "reference_exact_match": qa["reference_exact_match"],
                "outputs": outputs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
