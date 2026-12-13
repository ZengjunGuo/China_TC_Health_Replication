#!/usr/bin/env python3
"""Rebuild Chen 2050 population on the canonical 0.1-degree city-grid keys.

This repairs a boundary-alignment problem in the earlier mass-conserving table.
The earlier script assigned each 0.01-degree city-intersection cell wholesale to
the nearest 0.1-degree centroid. Fine cells centred exactly on a coarse-cell
boundary could therefore be assigned to an adjacent key outside the canonical
city-grid relation.

The repair starts again from the Chen 1 km count raster and the formal clipped
0.01-degree city-cell geometries. Each clipped fine geometry is intersected
with the canonical 0.1-degree cells, and its population is split in proportion
to the actual intersection area. City totals are preserved by construction.

The former reconstruction table is optional and is used only for regression
QA when ``--reference-grid`` is supplied. It is not an input to the rebuilt
population weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from shapely import area, box, intersection
from shapely.strtree import STRtree


ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DATA_ROOT = ROOT / "external_data"
T9_DATA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_T9_DATA",
        EXTERNAL_DATA_ROOT / "China_TC_Health_data",
    )
).expanduser()
DEFAULT_CHEN_TIF = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_CHEN_2050_RASTER",
        EXTERNAL_DATA_ROOT
        / "chen_ssp5_2050/grid_pop_count2050_SSP5_RCP8_5.tif",
    )
).expanduser()
DEFAULT_FINE_GPKG = ROOT / "03_clean/grids/city_grid_cells_52cities_0p01.gpkg"
DEFAULT_OVERLAY = (
    T9_DATA_ROOT
    / "04_model_future/grid/city_grid_cell_overlay_52cities_0p1.csv"
)
DEFAULT_CENTROIDS = (
    T9_DATA_ROOT / "04_model_future/grid/centroids_52cities_0p1.gpkg"
)
DEFAULT_REFERENCE = (
    ROOT
    / "06_results/qa/reconstruction_20260710/"
    "chen_ssp5_2050_population_0p1_mass_conserving.parquet"
)
DEFAULT_PROVINCIAL_AGE_ZIP = (
    ROOT / "01_raw/05_population/ssp_chen2020/provincial_pop.zip"
)
DEFAULT_OUTPUT = (
    ROOT
    / "04_model/future_population/"
    "population_midcentury_source_sensitivity_grid_0p1.parquet"
)
DEFAULT_CROSSWALK_OUTPUT = (
    ROOT
    / "04_model/future_population/"
    "city_grid_intersection_weights_0p01_to_0p1.parquet"
)
DEFAULT_QA_DIR = (
    ROOT / "06_results/qa/current/population_midcentury_grid"
)

EXPECTED_FINE_ROWS = 423_445
EXPECTED_ROWS = 5_904
EXPECTED_CITIES = 52
EXPECTED_CENTROIDS = 5_228

PROVINCE_SOURCE_NAMES = {
    "上海市": "Shanghai",
    "天津市": "Tianjin",
    "山东省": "Shandong",
    "广东省": "Guangdong",
    "广西壮族自治区": "Guangxi",
    "江苏省": "Jiangsu",
    "河北省": "Hebei",
    "浙江省": "Zhejiang",
    "海南省": "Hainan",
    "福建省": "Fujian",
    "辽宁省": "Liaoning",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chen-tif", type=Path, default=DEFAULT_CHEN_TIF)
    parser.add_argument("--fine-grid-gpkg", type=Path, default=DEFAULT_FINE_GPKG)
    parser.add_argument("--canonical-overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--coarse-centroids", type=Path, default=DEFAULT_CENTROIDS)
    parser.add_argument(
        "--reference-grid",
        type=Path,
        default=None,
        help=(
            "Optional old reconstruction table for regression QA only "
            f"(usual path: {DEFAULT_REFERENCE})"
        ),
    )
    parser.add_argument(
        "--provincial-age-zip", type=Path, default=DEFAULT_PROVINCIAL_AGE_ZIP
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--crosswalk-output", type=Path, default=DEFAULT_CROSSWALK_OUTPUT
    )
    parser.add_argument("--qa-dir", type=Path, default=DEFAULT_QA_DIR)
    return parser.parse_args()


def normalize_code(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def file_hash(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_provincial_age_shares(path: Path, year: int = 2050) -> pd.DataFrame:
    """Read provincial 65+ and 80+ shares directly from the source ZIP."""
    rows = []
    with zipfile.ZipFile(path) as archive:
        for province, source_name in PROVINCE_SOURCE_NAMES.items():
            member = (
                f"{source_name}/Pop_E_{source_name}_SSP5_{year}.csv"
            )
            by_age = (
                pd.read_csv(BytesIO(archive.read(member)))
                .sum(axis=1)
                .to_numpy(float)
            )
            if len(by_age) < 101:
                raise ValueError(f"Provincial age table has fewer than 101 ages: {member}")
            total = float(by_age[:101].sum())
            if total <= 0:
                raise ValueError(f"Provincial age table has non-positive total: {member}")
            rows.append(
                {
                    "province": province,
                    "age_share_65_2050": float(by_age[65:101].sum() / total),
                    "age_share_80_2050": float(by_age[80:101].sum() / total),
                }
            )
    return pd.DataFrame(rows)


def load_fine_grid(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    fine = pyogrio.read_dataframe(
        path,
        columns=[
            "centroid_id",
            "city_code",
            "city_name",
            "province",
            "lon",
            "lat",
            "overlap_fraction",
            "overlap_area_km2",
        ],
    )
    fine["city_code"] = normalize_code(fine["city_code"])
    if len(fine) != EXPECTED_FINE_ROWS:
        raise ValueError(f"Unexpected fine-grid row count: {len(fine)}")
    if fine["city_code"].nunique() != EXPECTED_CITIES:
        raise ValueError("Fine grid must contain 52 cities")
    if fine.geometry.isna().any() or fine.geometry.is_empty.any():
        raise ValueError("Fine grid contains empty geometries")
    if (fine["overlap_fraction"] <= 0).any():
        raise ValueError("Fine grid contains non-positive overlap fractions")

    lon_min = round(float(fine["lon"].min()), 2)
    lon_max = round(float(fine["lon"].max()), 2)
    lat_min = round(float(fine["lat"].min()), 2)
    lat_max = round(float(fine["lat"].max()), 2)
    width = int(round((lon_max - lon_min) / 0.01)) + 1
    height = int(round((lat_max - lat_min) / 0.01)) + 1
    transform = from_origin(lon_min - 0.005, lat_max + 0.005, 0.01, 0.01)
    fine["_col"] = np.rint(
        (fine["lon"].to_numpy(float) - lon_min) / 0.01
    ).astype("int64")
    fine["_row"] = np.rint(
        (lat_max - fine["lat"].to_numpy(float)) / 0.01
    ).astype("int64")
    return fine, {"width": width, "height": height, "transform": transform}


def reproject_population(path: Path, target: dict[str, object]) -> np.ndarray:
    destination = np.zeros(
        (int(target["height"]), int(target["width"])), dtype="float64"
    )
    with rasterio.open(path) as source_dataset:
        source = source_dataset.read(1, masked=False)
        invalid = ~np.isfinite(source)
        if source_dataset.nodata is not None:
            invalid |= source == source_dataset.nodata
        if invalid.any():
            source = source.copy()
            source[invalid] = 0.0
        reproject(
            source=source,
            destination=destination,
            src_transform=source_dataset.transform,
            src_crs=source_dataset.crs,
            src_nodata=None,
            dst_transform=target["transform"],
            dst_crs="EPSG:4326",
            dst_nodata=0.0,
            resampling=Resampling.sum,
        )
    destination[~np.isfinite(destination)] = 0.0
    destination[destination < 0] = 0.0
    return destination


def load_overlay(path: Path) -> pd.DataFrame:
    overlay = pd.read_csv(path, dtype={"city_code": "string"})
    overlay["city_code"] = normalize_code(overlay["city_code"])
    overlay["centroid_id"] = overlay["centroid_id"].astype("int64")
    if (
        len(overlay) != EXPECTED_ROWS
        or overlay["city_code"].nunique() != EXPECTED_CITIES
        or overlay["centroid_id"].nunique() != EXPECTED_CENTROIDS
    ):
        raise ValueError("Canonical overlay is not 5904 rows / 52 cities / 5228 centroids")
    if overlay.duplicated(["city_code", "centroid_id"]).any():
        raise ValueError("Canonical overlay has duplicate city-centroid keys")
    return overlay


def legacy_nearest_centroid_ids(
    fine: pd.DataFrame,
    centroid_path: Path,
) -> np.ndarray:
    """Reproduce the old nearest-centroid mapping for an auditable crosswalk."""
    coarse = pyogrio.read_dataframe(centroid_path, read_geometry=False)
    coarse["centroid_id"] = coarse["centroid_id"].astype("int64")
    lon_axis = np.sort(coarse["lon"].unique())
    lat_axis = np.sort(coarse["lat"].unique())
    lon_index = np.floor(
        (fine["lon"].to_numpy(float) - lon_axis[0]) / 0.1 + 0.5
    ).astype("int64")
    lat_index = np.floor(
        (fine["lat"].to_numpy(float) - lat_axis[0]) / 0.1 + 0.5
    ).astype("int64")
    lon_index = np.clip(lon_index, 0, len(lon_axis) - 1)
    lat_index = np.clip(lat_index, 0, len(lat_axis) - 1)
    mapped_lon = np.round(lon_axis[lon_index], 2)
    mapped_lat = np.round(lat_axis[lat_index], 2)
    key_to_id = {
        (round(float(lon), 2), round(float(lat), 2)): int(centroid_id)
        for lon, lat, centroid_id in coarse[["lon", "lat", "centroid_id"]].itertuples(
            index=False, name=None
        )
    }
    result = np.fromiter(
        (
            key_to_id[(round(float(lon), 2), round(float(lat), 2))]
            for lon, lat in zip(mapped_lon, mapped_lat)
        ),
        dtype="int64",
        count=len(fine),
    )
    return result


def aggregate_by_geometry(
    fine: pd.DataFrame,
    overlay: pd.DataFrame,
    fine_population: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output = np.zeros(len(overlay), dtype="float64")
    qa_rows: list[dict[str, object]] = []
    crosswalk_parts: list[pd.DataFrame] = []
    coverage_parts: list[pd.DataFrame] = []
    movement_parts: list[pd.DataFrame] = []

    for city_code in sorted(overlay["city_code"].unique()):
        fine_index = np.flatnonzero(fine["city_code"].to_numpy() == city_code)
        overlay_index = np.flatnonzero(overlay["city_code"].to_numpy() == city_code)
        fine_geometry = fine.geometry.to_numpy()[fine_index]
        coarse = overlay.iloc[overlay_index]
        coarse_geometry = box(
            coarse["lon"].to_numpy(float) - 0.05,
            coarse["lat"].to_numpy(float) - 0.05,
            coarse["lon"].to_numpy(float) + 0.05,
            coarse["lat"].to_numpy(float) + 0.05,
        )
        tree = STRtree(coarse_geometry)
        pairs = tree.query(fine_geometry, predicate="intersects")
        fine_pair = pairs[0]
        coarse_pair = pairs[1]
        intersection_geometry = intersection(
            fine_geometry[fine_pair], coarse_geometry[coarse_pair]
        )
        intersection_area = area(intersection_geometry)
        positive = intersection_area > 0.0
        fine_pair = fine_pair[positive]
        coarse_pair = coarse_pair[positive]
        intersection_area = intersection_area[positive]

        covered_area = np.bincount(
            fine_pair,
            weights=intersection_area,
            minlength=len(fine_geometry),
        )
        geometry_area = area(fine_geometry)
        covered_weight = np.divide(
            covered_area,
            geometry_area,
            out=np.zeros_like(covered_area),
            where=geometry_area > 0,
        )
        if (covered_weight > 1.0 + 1e-7).any():
            raise ValueError(
                f"Canonical coarse cells overlap each other for {city_code}: "
                f"max covered weight={covered_weight.max()}"
            )

        split_count = np.bincount(fine_pair, minlength=len(fine_geometry))
        weights = intersection_area / geometry_area[fine_pair]
        contribution = fine_population[fine_index][fine_pair] * weights
        city_output = np.zeros(len(coarse), dtype="float64")
        np.add.at(city_output, coarse_pair, contribution)
        output[overlay_index] = city_output

        fine_global = fine_index[fine_pair]
        coarse_global = overlay_index[coarse_pair]
        crosswalk_piece = pd.DataFrame(
            {
                "city_code": city_code,
                "city_name": fine.iloc[fine_global]["city_name"].to_numpy(),
                "province": fine.iloc[fine_global]["province"].to_numpy(),
                "fine_centroid_id": fine.iloc[fine_global]["centroid_id"].to_numpy(
                    "int64"
                ),
                "fine_lon": fine.iloc[fine_global]["lon"].to_numpy(float),
                "fine_lat": fine.iloc[fine_global]["lat"].to_numpy(float),
                "legacy_coarse_centroid_id": fine.iloc[fine_global][
                    "legacy_coarse_centroid_id"
                ].to_numpy("int64"),
                "canonical_centroid_id": overlay.iloc[coarse_global][
                    "centroid_id"
                ].to_numpy("int64"),
                "canonical_lon": overlay.iloc[coarse_global]["lon"].to_numpy(float),
                "canonical_lat": overlay.iloc[coarse_global]["lat"].to_numpy(float),
                "intersection_area_degree2": intersection_area,
                "fine_city_geometry_area_degree2": geometry_area[fine_pair],
                "fine_overlap_area_km2": fine.iloc[fine_global][
                    "overlap_area_km2"
                ].to_numpy(float),
                "cross_weight": weights,
            }
        )
        lon_hundredths = np.rint(crosswalk_piece["fine_lon"] * 100).astype("int64")
        lat_hundredths = np.rint(crosswalk_piece["fine_lat"] * 100).astype("int64")
        crosswalk_piece["fine_on_coarse_lon_boundary"] = (
            np.mod(lon_hundredths, 10) == 5
        )
        crosswalk_piece["fine_on_coarse_lat_boundary"] = (
            np.mod(lat_hundredths, 10) == 5
        )
        crosswalk_parts.append(crosswalk_piece)

        movement = crosswalk_piece[
            [
                "city_code",
                "city_name",
                "legacy_coarse_centroid_id",
                "canonical_centroid_id",
                "canonical_lon",
                "canonical_lat",
            ]
        ].copy()
        movement["population_contribution_2050"] = contribution
        movement = movement.loc[
            movement["legacy_coarse_centroid_id"].ne(
                movement["canonical_centroid_id"]
            )
        ]
        movement_parts.append(movement)

        local = fine.iloc[fine_index]
        uncovered_fraction = np.clip(1.0 - covered_weight, 0.0, 1.0)
        coverage_piece = pd.DataFrame(
            {
                "city_code": city_code,
                "city_name": local["city_name"].to_numpy(),
                "province": local["province"].to_numpy(),
                "fine_centroid_id": local["centroid_id"].to_numpy("int64"),
                "fine_lon": local["lon"].to_numpy(float),
                "fine_lat": local["lat"].to_numpy(float),
                "legacy_coarse_centroid_id": local[
                    "legacy_coarse_centroid_id"
                ].to_numpy("int64"),
                "fine_overlap_area_km2": local["overlap_area_km2"].to_numpy(float),
                "n_canonical_parts": split_count,
                "covered_cross_weight": covered_weight,
                "uncovered_cross_weight": uncovered_fraction,
                "uncovered_area_km2": local["overlap_area_km2"].to_numpy(float)
                * uncovered_fraction,
                "fine_population_2050": fine_population[fine_index],
                "uncovered_population_2050": fine_population[fine_index]
                * uncovered_fraction,
            }
        )
        coverage_parts.append(coverage_piece)

        fine_mass = float(fine_population[fine_index].sum())
        coarse_mass = float(city_output.sum())
        uncovered_population = float(
            (fine_population[fine_index] * uncovered_fraction).sum()
        )
        hundredths_lon = np.rint(local["lon"].to_numpy(float) * 100).astype(
            "int64"
        )
        hundredths_lat = np.rint(local["lat"].to_numpy(float) * 100).astype(
            "int64"
        )
        on_grid_line = (np.mod(hundredths_lon, 10) == 5) | (
            np.mod(hundredths_lat, 10) == 5
        )
        qa_rows.append(
            {
                "city_code": city_code,
                "city_name": coarse["city_name"].iloc[0],
                "province": coarse["province"].iloc[0],
                "n_fine_city_cells": int(len(fine_index)),
                "n_coarse_city_cells": int(len(overlay_index)),
                "n_split_fine_cells": int((split_count > 1).sum()),
                "maximum_coarse_parts_per_fine_cell": int(split_count.max()),
                "n_fully_uncovered_fine_cells": int((covered_weight <= 1e-12).sum()),
                "n_partially_uncovered_fine_cells": int(
                    ((covered_weight > 1e-12) & (covered_weight < 1 - 1e-7)).sum()
                ),
                "uncovered_overlap_area_km2": float(
                    (
                        local["overlap_area_km2"].to_numpy(float)
                        * uncovered_fraction
                    ).sum()
                ),
                "population_on_0p1_gridline_fine_cells_2050": float(
                    fine_population[fine_index][on_grid_line].sum()
                ),
                "maximum_covered_cross_weight": float(covered_weight.max()),
                "fine_population_2050": fine_mass,
                "coarse_population_2050": coarse_mass,
                "fine_minus_coarse_population": fine_mass - coarse_mass,
                "uncovered_population_2050": uncovered_population,
                "mass_difference_minus_uncovered_population": (
                    fine_mass - coarse_mass - uncovered_population
                ),
            }
        )
    crosswalk = pd.concat(crosswalk_parts, ignore_index=True)
    coverage = pd.concat(coverage_parts, ignore_index=True)
    movement = (
        pd.concat(movement_parts, ignore_index=True)
        .groupby(
            [
                "city_code",
                "city_name",
                "legacy_coarse_centroid_id",
                "canonical_centroid_id",
                "canonical_lon",
                "canonical_lat",
            ],
            as_index=False,
        )["population_contribution_2050"]
        .sum()
    )
    return (
        output,
        pd.DataFrame(qa_rows).sort_values("city_code"),
        crosswalk,
        coverage,
        movement,
    )


def support_mismatch_audit(
    overlay: pd.DataFrame,
    reference: pd.DataFrame,
) -> pd.DataFrame:
    left = overlay[
        ["city_code", "city_name", "province", "centroid_id", "lon", "lat"]
    ].rename(
        columns={
            "city_name": "overlay_city_name",
            "province": "overlay_province",
            "lon": "overlay_lon",
            "lat": "overlay_lat",
        }
    )
    right = reference[
        [
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
            "pop_total_2050",
        ]
    ].rename(
        columns={
            "city_name": "reference_city_name",
            "province": "reference_province",
            "lon": "reference_lon",
            "lat": "reference_lat",
            "pop_total_2050": "reference_pop_total_2050",
        }
    )
    audit = left.merge(
        right,
        on=["city_code", "centroid_id"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    audit["key_status"] = audit["_merge"].map(
        {"both": "matched", "left_only": "overlay_only", "right_only": "chen_only"}
    )
    audit.drop(columns="_merge", inplace=True)
    mismatch = audit.loc[audit["key_status"].ne("matched")].copy()
    mismatch["city_name"] = mismatch["overlay_city_name"].fillna(
        mismatch["reference_city_name"]
    )
    mismatch["province"] = mismatch["overlay_province"].fillna(
        mismatch["reference_province"]
    )
    mismatch["nearest_opposite_distance_degrees"] = np.nan
    mismatch["nearest_opposite_candidate_count"] = 0
    mismatch["nearest_opposite_centroid_ids"] = ""
    mismatch["nearest_opposite_coordinates"] = ""
    mismatch["is_exact_0p1_degree_offset"] = False

    for index, row in mismatch.iterrows():
        if row["key_status"] == "chen_only":
            candidates = overlay.loc[overlay["city_code"].eq(row["city_code"])]
            source_lon = float(row["reference_lon"])
            source_lat = float(row["reference_lat"])
        else:
            candidates = reference.loc[reference["city_code"].eq(row["city_code"])]
            source_lon = float(row["overlay_lon"])
            source_lat = float(row["overlay_lat"])
        distance = np.hypot(
            candidates["lon"].to_numpy(float) - source_lon,
            candidates["lat"].to_numpy(float) - source_lat,
        )
        minimum = float(distance.min())
        nearest = candidates.loc[np.isclose(distance, minimum, atol=1e-12)]
        mismatch.loc[index, "nearest_opposite_distance_degrees"] = minimum
        mismatch.loc[index, "nearest_opposite_candidate_count"] = int(len(nearest))
        mismatch.loc[index, "nearest_opposite_centroid_ids"] = "|".join(
            nearest["centroid_id"].astype(str)
        )
        mismatch.loc[index, "nearest_opposite_coordinates"] = "|".join(
            f"{lon:.1f},{lat:.1f}"
            for lon, lat in zip(nearest["lon"], nearest["lat"])
        )
        mismatch.loc[index, "is_exact_0p1_degree_offset"] = bool(
            np.isclose(minimum, 0.1, atol=1e-12)
        )
    return mismatch.sort_values(["key_status", "city_code", "centroid_id"])


def uncovered_fragment_audit(
    fine: pd.DataFrame,
    fine_population: np.ndarray,
    coverage: pd.DataFrame,
    centroid_path: Path,
    overlay: pd.DataFrame,
) -> pd.DataFrame:
    """Locate fine-geometry pieces outside the approved city-grid key domain."""
    flagged = coverage.loc[coverage["uncovered_cross_weight"] > 1e-7]
    flagged_keys = set(zip(flagged["city_code"], flagged["fine_centroid_id"]))
    position = [
        i
        for i, key in enumerate(zip(fine["city_code"], fine["centroid_id"]))
        if key in flagged_keys
    ]
    centroids = pyogrio.read_dataframe(centroid_path, read_geometry=False)
    centroids["centroid_id"] = centroids["centroid_id"].astype("int64")
    coarse_geometry = box(
        centroids["lon"].to_numpy(float) - 0.05,
        centroids["lat"].to_numpy(float) - 0.05,
        centroids["lon"].to_numpy(float) + 0.05,
        centroids["lat"].to_numpy(float) + 0.05,
    )
    tree = STRtree(coarse_geometry)
    official_keys = set(zip(overlay["city_code"], overlay["centroid_id"]))
    rows: list[dict[str, object]] = []
    for fine_position in position:
        record = fine.iloc[fine_position]
        geometry = record.geometry
        candidates = tree.query(geometry, predicate="intersects")
        intersections = intersection(geometry, coarse_geometry[candidates])
        areas = area(intersections)
        for coarse_position, intersection_area in zip(candidates, areas):
            if intersection_area <= 0:
                continue
            centroid = centroids.iloc[int(coarse_position)]
            key = (record.city_code, int(centroid.centroid_id))
            if key in official_keys:
                continue
            cross_weight = float(intersection_area / geometry.area)
            rows.append(
                {
                    "city_code": record.city_code,
                    "city_name": record.city_name,
                    "province": record.province,
                    "fine_centroid_id": int(record.centroid_id),
                    "fine_lon": float(record.lon),
                    "fine_lat": float(record.lat),
                    "missing_canonical_centroid_id": int(centroid.centroid_id),
                    "missing_canonical_lon": float(centroid.lon),
                    "missing_canonical_lat": float(centroid.lat),
                    "legacy_coarse_centroid_id": int(
                        record.legacy_coarse_centroid_id
                    ),
                    "uncovered_cross_weight": cross_weight,
                    "uncovered_area_km2": float(record.overlap_area_km2)
                    * cross_weight,
                    "uncovered_population_2050": float(
                        fine_population[fine_position]
                    )
                    * cross_weight,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["city_code", "missing_canonical_centroid_id", "fine_centroid_id"]
    )


def rebuild(
    chen_tif: Path,
    fine_grid_path: Path,
    overlay_path: Path,
    centroid_path: Path,
    reference_path: Path | None,
    provincial_age_zip: Path,
    output_path: Path,
    crosswalk_output_path: Path,
    qa_dir: Path,
) -> dict[str, object]:
    fine, target = load_fine_grid(fine_grid_path)
    fine["legacy_coarse_centroid_id"] = legacy_nearest_centroid_ids(
        fine, centroid_path
    )
    overlay = load_overlay(overlay_path)
    reference = None
    if reference_path is not None:
        reference = pd.read_parquet(reference_path)
        reference["city_code"] = normalize_code(reference["city_code"])
        reference["centroid_id"] = reference["centroid_id"].astype("int64")
        if reference.duplicated(["city_code", "centroid_id"]).any():
            raise ValueError(
                "Reference Chen table has duplicate city-centroid keys"
            )

    raster = reproject_population(chen_tif, target)
    fine_population = (
        raster[
            fine["_row"].to_numpy("int64"),
            fine["_col"].to_numpy("int64"),
        ]
        * fine["overlap_fraction"].to_numpy(float)
    )
    (
        rebuilt_population,
        geometry_qa,
        crosswalk,
        fine_coverage,
        movement,
    ) = aggregate_by_geometry(
        fine, overlay, fine_population
    )
    uncovered_fragments = uncovered_fragment_audit(
        fine,
        fine_population,
        fine_coverage,
        centroid_path,
        overlay,
    )

    province_age = load_provincial_age_shares(provincial_age_zip)
    rebuilt = overlay[
        ["city_code", "city_name", "province", "centroid_id", "lon", "lat"]
    ].copy()
    rebuilt["pop_total_2050"] = rebuilt_population
    rebuilt = rebuilt.merge(
        province_age[
            ["province", "age_share_65_2050", "age_share_80_2050"]
        ],
        on="province",
        how="left",
        validate="many_to_one",
    )
    if rebuilt[["age_share_65_2050", "age_share_80_2050"]].isna().any().any():
        raise ValueError("Missing Chen provincial age share")
    rebuilt["pop_65plus_2050"] = (
        rebuilt["pop_total_2050"] * rebuilt["age_share_65_2050"]
    )
    rebuilt["pop_80plus_2050"] = (
        rebuilt["pop_total_2050"] * rebuilt["age_share_80_2050"]
    )
    rebuilt = rebuilt[
        [
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
            "pop_total_2050",
            "pop_65plus_2050",
            "pop_80plus_2050",
            "age_share_65_2050",
            "age_share_80_2050",
        ]
    ].sort_values(["city_code", "centroid_id"])

    rebuilt_city = (
        rebuilt.groupby(["city_code", "city_name", "province"], as_index=False)
        .agg(rebuilt_population_2050=("pop_total_2050", "sum"))
    )
    city_comparison = rebuilt_city.merge(
        geometry_qa,
        on=["city_code", "city_name", "province"],
        how="left",
        validate="one_to_one",
    )
    support_audit = None
    if reference is not None:
        reference_city = (
            reference.groupby("city_code", as_index=False)
            .agg(reference_population_2050=("pop_total_2050", "sum"))
        )
        city_comparison = city_comparison.merge(
            reference_city,
            on="city_code",
            how="left",
            validate="one_to_one",
        )
        city_comparison["rebuilt_minus_reference_population"] = (
            city_comparison["rebuilt_population_2050"]
            - city_comparison["reference_population_2050"]
        )
        city_comparison["rebuilt_minus_reference_relative"] = (
            city_comparison["rebuilt_minus_reference_population"]
            / city_comparison["reference_population_2050"]
        )
        city_comparison["rebuilt_minus_reference_plus_uncovered"] = (
            city_comparison["rebuilt_minus_reference_population"]
            + city_comparison["uncovered_population_2050"]
        )
        support_audit = support_mismatch_audit(overlay, reference)

    canonical_key_check = crosswalk[
        ["city_code", "canonical_centroid_id"]
    ].drop_duplicates().merge(
        overlay[["city_code", "centroid_id"]].rename(
            columns={"centroid_id": "canonical_centroid_id"}
        ),
        on=["city_code", "canonical_centroid_id"],
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    crosswalk_weight_check = (
        crosswalk.groupby(["city_code", "fine_centroid_id"], as_index=False)[
            "cross_weight"
        ]
        .sum()
        .merge(
            fine_coverage[
                ["city_code", "fine_centroid_id", "covered_cross_weight"]
            ],
            on=["city_code", "fine_centroid_id"],
            how="right",
            validate="one_to_one",
        )
    )
    crosswalk_weight_check["cross_weight"] = crosswalk_weight_check[
        "cross_weight"
    ].fillna(0.0)
    qingdao = movement.loc[
        movement["city_code"].eq("370200")
        & movement["legacy_coarse_centroid_id"].eq(5694)
    ].copy()

    counts = rebuilt.groupby("centroid_id").size()
    centroid_coordinate_count = rebuilt.groupby("centroid_id")[["lon", "lat"]].nunique()
    check_rows = [
            ("row_count", len(rebuilt), EXPECTED_ROWS, len(rebuilt) == EXPECTED_ROWS),
            (
                "unique_city_count",
                rebuilt["city_code"].nunique(),
                EXPECTED_CITIES,
                rebuilt["city_code"].nunique() == EXPECTED_CITIES,
            ),
            (
                "unique_centroid_count",
                rebuilt["centroid_id"].nunique(),
                EXPECTED_CENTROIDS,
                rebuilt["centroid_id"].nunique() == EXPECTED_CENTROIDS,
            ),
            (
                "duplicate_city_centroid_count",
                rebuilt.duplicated(["city_code", "centroid_id"]).sum(),
                0,
                not rebuilt.duplicated(["city_code", "centroid_id"]).any(),
            ),
            (
                "negative_population_row_count",
                (rebuilt["pop_total_2050"] < -1e-9).sum(),
                0,
                not (rebuilt["pop_total_2050"] < -1e-9).any(),
            ),
            (
                "maximum_city_mass_difference_minus_uncovered_abs",
                geometry_qa["mass_difference_minus_uncovered_population"].abs().max(),
                1e-6,
                geometry_qa["mass_difference_minus_uncovered_population"].abs().max()
                <= 1e-6,
            ),
            (
                "fine_crosswalk_coverage_row_count",
                len(fine_coverage),
                EXPECTED_FINE_ROWS,
                len(fine_coverage) == EXPECTED_FINE_ROWS,
            ),
            (
                "fully_uncovered_fine_fragment_count",
                (fine_coverage["covered_cross_weight"] <= 1e-12).sum(),
                0,
                int((fine_coverage["covered_cross_weight"] <= 1e-12).sum()) == 0,
            ),
            (
                "total_uncovered_overlap_area_km2_upper_bound",
                fine_coverage["uncovered_area_km2"].sum(),
                0.03,
                float(fine_coverage["uncovered_area_km2"].sum()) < 0.03,
            ),
            (
                "partially_uncovered_fine_fragment_count",
                len(uncovered_fragments),
                7,
                len(uncovered_fragments) == 7,
            ),
            (
                "missing_city_coarse_key_count",
                uncovered_fragments[
                    ["city_code", "missing_canonical_centroid_id"]
                ].drop_duplicates().shape[0],
                6,
                uncovered_fragments[
                    ["city_code", "missing_canonical_centroid_id"]
                ].drop_duplicates().shape[0]
                == 6,
            ),
            (
                "maximum_crosswalk_weight_sum_excess",
                max(0.0, fine_coverage["covered_cross_weight"].max() - 1.0),
                1e-7,
                float(fine_coverage["covered_cross_weight"].max()) <= 1.0 + 1e-7,
            ),
            (
                "negative_cross_weight_count",
                (crosswalk["cross_weight"] < 0).sum(),
                0,
                not (crosswalk["cross_weight"] < 0).any(),
            ),
            (
                "duplicate_fine_to_canonical_crosswalk_key_count",
                crosswalk.duplicated(
                    ["city_code", "fine_centroid_id", "canonical_centroid_id"]
                ).sum(),
                0,
                not crosswalk.duplicated(
                    ["city_code", "fine_centroid_id", "canonical_centroid_id"]
                ).any(),
            ),
            (
                "maximum_crosswalk_weight_sum_vs_coverage_difference_abs",
                (
                    crosswalk_weight_check["cross_weight"]
                    - crosswalk_weight_check["covered_cross_weight"]
                ).abs().max(),
                1e-12,
                float(
                    (
                        crosswalk_weight_check["cross_weight"]
                        - crosswalk_weight_check["covered_cross_weight"]
                    ).abs().max()
                )
                <= 1e-12,
            ),
            (
                "crosswalk_noncanonical_key_count",
                (canonical_key_check["_merge"] != "both").sum(),
                0,
                bool((canonical_key_check["_merge"] == "both").all()),
            ),
            (
                "shared_centroid_count",
                (counts > 1).sum(),
                665,
                int((counts > 1).sum()) == 665,
            ),
            (
                "maximum_city_members_per_centroid",
                counts.max(),
                3,
                int(counts.max()) == 3,
            ),
            (
                "centroid_coordinate_inconsistency_count",
                (
                    (centroid_coordinate_count["lon"] > 1)
                    | (centroid_coordinate_count["lat"] > 1)
                ).sum(),
                0,
                bool(
                    (
                        (centroid_coordinate_count["lon"] <= 1)
                        & (centroid_coordinate_count["lat"] <= 1)
                    ).all()
                ),
            ),
            (
                "qingdao_legacy_5694_canonical_target_count",
                qingdao["canonical_centroid_id"].nunique(),
                2,
                qingdao["canonical_centroid_id"].nunique() == 2,
            ),
            (
                "qingdao_legacy_5694_target_coordinate_match",
                int(
                    set(
                        zip(
                            qingdao["canonical_lon"].round(1),
                            qingdao["canonical_lat"].round(1),
                        )
                    )
                    == {(120.3, 36.1), (120.4, 36.1)}
                ),
                1,
                set(
                    zip(
                        qingdao["canonical_lon"].round(1),
                        qingdao["canonical_lat"].round(1),
                    )
                )
                == {(120.3, 36.1), (120.4, 36.1)},
            ),
        ]
    if reference is not None and support_audit is not None:
        check_rows.extend(
            [
                (
                    "maximum_city_rebuilt_minus_reference_plus_uncovered_abs",
                    city_comparison[
                        "rebuilt_minus_reference_plus_uncovered"
                    ].abs().max(),
                    1e-5,
                    city_comparison[
                        "rebuilt_minus_reference_plus_uncovered"
                    ].abs().max()
                    <= 1e-5,
                ),
                (
                    "reference_chen_only_key_count",
                    (support_audit["key_status"] == "chen_only").sum(),
                    54,
                    int(
                        (support_audit["key_status"] == "chen_only").sum()
                    )
                    == 54,
                ),
                (
                    "reference_overlay_only_key_count",
                    (support_audit["key_status"] == "overlay_only").sum(),
                    59,
                    int(
                        (support_audit["key_status"] == "overlay_only").sum()
                    )
                    == 59,
                ),
                (
                    "chen_only_exact_0p1_offset_count",
                    support_audit.loc[
                        support_audit["key_status"] == "chen_only",
                        "is_exact_0p1_degree_offset",
                    ].sum(),
                    54,
                    bool(
                        support_audit.loc[
                            support_audit["key_status"] == "chen_only",
                            "is_exact_0p1_degree_offset",
                        ].all()
                    ),
                ),
            ]
        )
    checks = pd.DataFrame(
        check_rows,
        columns=["check", "observed", "expected_or_tolerance", "passed"],
    )
    if not checks["passed"].all():
        failed = checks.loc[~checks["passed"]]
        raise ValueError(f"Canonical Chen rebuild QA failed:\n{failed.to_string(index=False)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    crosswalk_output_path.parent.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    rebuilt.to_parquet(output_path, index=False)
    crosswalk.to_parquet(crosswalk_output_path, index=False)
    city_comparison.to_csv(
        qa_dir / "chen_canonical_rebuild_city_mass_52.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if support_audit is not None:
        support_audit.to_csv(
            qa_dir / "chen_reference_vs_canonical_key_mismatch_113.csv",
            index=False,
            encoding="utf-8-sig",
        )
    fine_coverage.to_parquet(
        qa_dir / "fine_grid_crosswalk_coverage_423445.parquet",
        index=False,
    )
    movement.to_csv(
        qa_dir / "legacy_to_canonical_population_movement.csv",
        index=False,
        encoding="utf-8-sig",
    )
    uncovered_fragments.to_csv(
        qa_dir / "canonical_overlay_uncovered_fragments_7.csv",
        index=False,
        encoding="utf-8-sig",
    )
    checks.to_csv(
        qa_dir / "chen_canonical_rebuild_integrity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    result = {
        "output": str(output_path.resolve()),
        "output_sha256": file_hash(output_path),
        "crosswalk_output": str(crosswalk_output_path.resolve()),
        "crosswalk_sha256": file_hash(crosswalk_output_path),
        "provincial_age_source": str(provincial_age_zip.resolve()),
        "provincial_age_source_sha256": file_hash(provincial_age_zip),
        "crosswalk_rows": int(len(crosswalk)),
        "rows": int(len(rebuilt)),
        "cities": int(rebuilt["city_code"].nunique()),
        "unique_centroids": int(rebuilt["centroid_id"].nunique()),
        "split_fine_city_cells": int(geometry_qa["n_split_fine_cells"].sum()),
        "population_on_0p1_gridline_fine_cells_2050": float(
            geometry_qa["population_on_0p1_gridline_fine_cells_2050"].sum()
        ),
        "fully_uncovered_fine_fragments": int(
            (fine_coverage["covered_cross_weight"] <= 1e-12).sum()
        ),
        "partially_uncovered_fine_fragments": int(len(uncovered_fragments)),
        "missing_city_coarse_keys": int(
            uncovered_fragments[
                ["city_code", "missing_canonical_centroid_id"]
            ].drop_duplicates().shape[0]
        ),
        "uncovered_overlap_area_km2": float(
            fine_coverage["uncovered_area_km2"].sum()
        ),
        "uncovered_population_2050": float(
            fine_coverage["uncovered_population_2050"].sum()
        ),
        "qingdao_legacy_5694_split": qingdao[
            ["canonical_lon", "canonical_lat", "population_contribution_2050"]
        ].to_dict(orient="records"),
        "reference_comparison_status": (
            "completed" if support_audit is not None else "skipped_not_requested"
        ),
        "chen_only_keys_in_old_reference": (
            int((support_audit["key_status"] == "chen_only").sum())
            if support_audit is not None
            else None
        ),
        "overlay_only_keys_in_old_reference": (
            int((support_audit["key_status"] == "overlay_only").sum())
            if support_audit is not None
            else None
        ),
        "all_checks_passed": bool(checks["passed"].all()),
    }
    return result


def main() -> None:
    args = parse_args()
    required_paths = [
        args.chen_tif,
        args.fine_grid_gpkg,
        args.canonical_overlay,
        args.coarse_centroids,
        args.provincial_age_zip,
    ]
    if args.reference_grid is not None:
        required_paths.append(args.reference_grid)
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    result = rebuild(
        args.chen_tif,
        args.fine_grid_gpkg,
        args.canonical_overlay,
        args.coarse_centroids,
        args.reference_grid,
        args.provincial_age_zip,
        args.output,
        args.crosswalk_output,
        args.qa_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
