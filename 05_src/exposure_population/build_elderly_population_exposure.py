#!/usr/bin/env python3
"""Build 52-city gridded elderly population exposure tables.

This script does not read hazard data. It aggregates local WorldPop r2025a
age-group rasters to the existing 0.01 degree city grid, then uses the
precomputed clipped-grid overlap fraction for city attribution.
"""

from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CITY_SAMPLE_PATH = PROJECT_ROOT / "03_clean/scope/city_sample_52.csv"
GRID_CELLS_PATH = PROJECT_ROOT / "03_clean/grids/city_grid_cells_52cities_0p01.gpkg"
OVERLAY_CSV = PROJECT_ROOT / "03_clean/grids/city_grid_cell_overlay_52cities_0p01.csv"
WORLDPOP_DIR = PROJECT_ROOT / "01_raw/05_population/worldpop/r2025a_1km_chn_2015_2024"

OUTPUT_DIR = PROJECT_ROOT / "04_model/exposure_population"
GRID_PARQUET = OUTPUT_DIR / "elderly_population_exposure_grid_52cities_2015_2024.parquet"
CITY_YEAR_CSV = OUTPUT_DIR / "elderly_population_city_year_2015_2024.csv"

QA_DIR = PROJECT_ROOT / "06_results/qa/exposure_population/tables"
INVENTORY_CSV = QA_DIR / "worldpop_input_inventory_2015_2024.csv"
GRID_QA_CSV = QA_DIR / "elderly_population_grid_qa_2015_2024.csv"
OVERALL_QA_CSV = QA_DIR / "elderly_population_overall_qa_2015_2024.csv"
YEAR_SUMMARY_CSV = QA_DIR / "elderly_population_year_summary_2015_2024.csv"

YEARS = list(range(2015, 2025))
GRID_RES_DEG = 0.01
WORLDPOP_RELEASE = "r2025a"
AGE_GROUP_DEFINITION = "65plus=t_65+t_70+t_75+t_80+t_85+t_90;80plus=t_80+t_85+t_90"
EXTRACTION_METHOD = (
    "worldpop_1km_resampling_sum_to_formal_0p01_grid_then_apply_"
    "precomputed_city_grid_clipped_overlap_fraction"
)
POP_TYPES = ["total", "t_65", "t_70", "t_75", "t_80", "t_85", "t_90"]
AGE_65 = ["t_65", "t_70", "t_75", "t_80", "t_85", "t_90"]
AGE_80 = ["t_80", "t_85", "t_90"]
FILENAME_RE = re.compile(
    r"^chn_(pop|t_65|t_70|t_75|t_80|t_85|t_90)_(\d{4})_CN_1km_R2025A_UA_v1\.tif$"
)
TOL = 1e-6


def normalize_city_code(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(6)
    )


def preflight_city_sample() -> pd.DataFrame:
    sample = pd.read_csv(CITY_SAMPLE_PATH, dtype={"city_code": str})
    required = {"city_code", "city_name", "province"}
    missing = sorted(required.difference(sample.columns))
    if missing:
        raise ValueError(f"city_sample_52.csv missing required columns: {missing}")
    sample["city_code"] = normalize_city_code(sample["city_code"])
    failures: list[str] = []
    if len(sample) != 52:
        failures.append(f"row_count={len(sample)}")
    if "sample_included" in sample.columns and not (sample["sample_included"] == 1).all():
        failures.append("sample_included_not_all_1")
    if sample["city_name"].astype(str).str.contains("三沙", na=False).any():
        failures.append("contains_sansha")
    if sample["city_code"].duplicated().any():
        failures.append("duplicate_city_code")
    if sample["city_name"].isna().any() or sample["city_name"].astype(str).str.strip().eq("").any():
        failures.append("missing_city_name")
    if failures:
        raise ValueError("city_sample_52.csv preflight failed: " + "; ".join(failures))
    return sample[["city_code", "city_name", "province"]].copy()


def scan_worldpop_files() -> dict[tuple[int, str], Path]:
    files: dict[tuple[int, str], Path] = {}
    ambiguous: list[str] = []
    for path in sorted(WORLDPOP_DIR.glob("*.tif")):
        match = FILENAME_RE.match(path.name)
        if not match:
            ambiguous.append(path.name)
            continue
        raw_type, year_text = match.groups()
        year = int(year_text)
        pop_type = "total" if raw_type == "pop" else raw_type
        key = (year, pop_type)
        if key in files:
            ambiguous.append(f"duplicate:{year}:{pop_type}")
        files[key] = path
    if ambiguous:
        raise ValueError(f"Ambiguous or duplicate WorldPop file names: {ambiguous[:20]}")

    missing: list[str] = []
    for year in YEARS:
        for pop_type in POP_TYPES:
            if (year, pop_type) not in files:
                missing.append(f"{year}:{pop_type}")
    extra = sorted(key for key in files if key[0] not in YEARS or key[1] not in POP_TYPES)
    if missing or extra:
        raise ValueError(f"WorldPop file coverage failed; missing={missing}; extra={extra}")
    return files


def inventory_one_raster(year: int, pop_type: str, path: Path) -> dict[str, object]:
    with rasterio.open(path) as src:
        nodata = src.nodata
        min_value = np.inf
        max_value = -np.inf
        negative_count = 0
        nodata_count = 0
        valid_count = 0
        for _, window in src.block_windows(1):
            arr = src.read(1, window=window, masked=False)
            finite = np.isfinite(arr)
            if nodata is None:
                valid = finite
                nodata_count += int((~finite).sum())
            else:
                valid = finite & (arr != nodata)
                nodata_count += int((~finite | (arr == nodata)).sum())
            if bool(valid.any()):
                vals = arr[valid]
                valid_count += int(vals.size)
                min_value = min(min_value, float(vals.min()))
                max_value = max(max_value, float(vals.max()))
                negative_count += int((vals < -TOL).sum())
        if valid_count == 0:
            min_out = np.nan
            max_out = np.nan
        else:
            min_out = min_value
            max_out = max_value
        qa_flag = "ok"
        if negative_count > 0:
            qa_flag = "negative_values"
        if valid_count == 0:
            qa_flag = "no_valid_pixels"
        return {
            "year": year,
            "population_type": pop_type,
            "file_path": str(path),
            "crs": str(src.crs),
            "resolution_x": float(src.res[0]),
            "resolution_y": float(src.res[1]),
            "nodata": nodata,
            "bounds": (
                f"left={src.bounds.left};bottom={src.bounds.bottom};"
                f"right={src.bounds.right};top={src.bounds.top}"
            ),
            "min_value": min_out,
            "max_value": max_out,
            "negative_count": negative_count,
            "nodata_count": nodata_count,
            "valid_pixel_count": valid_count,
            "qa_flag": qa_flag,
        }


def build_worldpop_inventory(files: dict[tuple[int, str], Path]) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        for pop_type in POP_TYPES:
            rows.append(inventory_one_raster(year, pop_type, files[(year, pop_type)]))
    inventory = pd.DataFrame(rows)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(INVENTORY_CSV, index=False, encoding="utf-8-sig")
    if not inventory["qa_flag"].eq("ok").all():
        bad = inventory.loc[inventory["qa_flag"].ne("ok"), ["year", "population_type", "qa_flag"]]
        raise ValueError(f"WorldPop inventory QA failed: {bad.to_dict(orient='records')}")
    return inventory


def preflight_city_grid_cells() -> None:
    probe = gpd.read_file(GRID_CELLS_PATH, rows=100)
    required = {
        "centroid_id",
        "lon",
        "lat",
        "city_code",
        "city_name",
        "province",
        "cell_area_km2",
        "overlap_area_km2",
        "overlap_fraction",
        "geometry",
    }
    missing = sorted(required.difference(probe.columns))
    if missing:
        raise ValueError(f"city_grid_cells_52cities_0p01.gpkg missing columns: {missing}")
    geom_types = set(probe.geometry.geom_type.dropna())
    if not geom_types.issubset({"Polygon", "MultiPolygon"}):
        raise ValueError(f"city_grid_cells_52cities_0p01.gpkg is not polygon geometry: {geom_types}")
    if probe["overlap_fraction"].isna().any():
        raise ValueError("city_grid_cells_52cities_0p01.gpkg has missing overlap_fraction in probe rows")


def read_overlay(sample: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    overlay = pd.read_csv(OVERLAY_CSV, dtype={"city_code": str})
    overlay["city_code"] = normalize_city_code(overlay["city_code"])
    required = {
        "centroid_id",
        "lon",
        "lat",
        "city_code",
        "city_name",
        "province",
        "overlap_area_km2",
        "overlap_fraction",
    }
    missing = sorted(required.difference(overlay.columns))
    if missing:
        raise ValueError(f"city_grid_cell_overlay_52cities_0p01.csv missing columns: {missing}")
    if overlay[["centroid_id", "lon", "lat", "city_code", "overlap_fraction"]].isna().any().any():
        raise ValueError("Overlay contains missing city_code/centroid_id/lon/lat/overlap_fraction")
    if overlay[["city_code", "centroid_id"]].duplicated().any():
        raise ValueError("Overlay contains duplicated city_code x centroid_id records")
    if not overlay["overlap_fraction"].between(0, 1).all():
        raise ValueError("Overlay overlap_fraction outside [0,1]")
    sample_codes = set(sample["city_code"])
    if set(overlay["city_code"]) != sample_codes:
        raise ValueError("Overlay city_code set does not match city_sample_52.csv")

    overlay = overlay.drop(columns=["city_name", "province"], errors="ignore")
    overlay = overlay.merge(sample, on="city_code", how="left", validate="many_to_one")
    if overlay[["city_name", "province"]].isna().any().any():
        raise ValueError("Overlay failed to merge formal sample city_name/province")

    lon_min = round(float(overlay["lon"].min()), 2)
    lon_max = round(float(overlay["lon"].max()), 2)
    lat_min = round(float(overlay["lat"].min()), 2)
    lat_max = round(float(overlay["lat"].max()), 2)
    width = int(round((lon_max - lon_min) / GRID_RES_DEG)) + 1
    height = int(round((lat_max - lat_min) / GRID_RES_DEG)) + 1
    west = lon_min - GRID_RES_DEG / 2
    north = lat_max + GRID_RES_DEG / 2
    transform = from_origin(west, north, GRID_RES_DEG, GRID_RES_DEG)

    col = np.rint((overlay["lon"].to_numpy(dtype="float64") - lon_min) / GRID_RES_DEG).astype("int64")
    row = np.rint((lat_max - overlay["lat"].to_numpy(dtype="float64")) / GRID_RES_DEG).astype("int64")
    if col.min() < 0 or col.max() >= width or row.min() < 0 or row.max() >= height:
        raise ValueError("Overlay lon/lat to grid row/col mapping is out of range")
    overlay["_grid_row"] = row
    overlay["_grid_col"] = col

    meta = {
        "lon_min": lon_min,
        "lon_max": lon_max,
        "lat_min": lat_min,
        "lat_max": lat_max,
        "width": width,
        "height": height,
        "west": west,
        "north": north,
        "transform": transform,
    }
    return overlay, meta


def aggregate_raster_to_grid(raster_path: Path, grid_meta: dict[str, object]) -> np.ndarray:
    dst = np.zeros((int(grid_meta["height"]), int(grid_meta["width"])), dtype="float64")
    with rasterio.open(raster_path) as src:
        source = src.read(1, masked=False).astype("float64", copy=False)
        invalid = ~np.isfinite(source)
        if src.nodata is not None:
            invalid |= source == src.nodata
        # For population sums, NoData contributes no population. This avoids
        # GDAL sum resampling carrying the -99999 nodata sentinel into target cells.
        source = np.where(invalid, 0.0, source)
        reproject(
            source=source,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=None,
            dst_transform=grid_meta["transform"],
            dst_crs="EPSG:4326",
            dst_nodata=0.0,
            resampling=Resampling.sum,
        )
    dst[~np.isfinite(dst)] = 0.0
    dst[np.abs(dst) < TOL] = 0.0
    return dst


def build_year_grid(
    year: int,
    files: dict[tuple[int, str], Path],
    overlay: pd.DataFrame,
    grid_meta: dict[str, object],
) -> pd.DataFrame:
    grids = {pop_type: aggregate_raster_to_grid(files[(year, pop_type)], grid_meta) for pop_type in POP_TYPES}
    rows = overlay["_grid_row"].to_numpy(dtype="int64")
    cols = overlay["_grid_col"].to_numpy(dtype="int64")
    overlap_fraction = overlay["overlap_fraction"].to_numpy(dtype="float64")

    out = overlay[
        [
            "centroid_id",
            "lon",
            "lat",
            "city_code",
            "city_name",
            "province",
        ]
    ].copy()
    out.insert(0, "year", year)
    out["pop_total_grid"] = grids["total"][rows, cols] * overlap_fraction
    pop_65 = np.zeros(len(out), dtype="float64")
    pop_80 = np.zeros(len(out), dtype="float64")
    for pop_type in AGE_65:
        pop_65 += grids[pop_type][rows, cols] * overlap_fraction
    for pop_type in AGE_80:
        pop_80 += grids[pop_type][rows, cols] * overlap_fraction
    out["pop_65plus_grid"] = pop_65
    out["pop_80plus_grid"] = pop_80
    out[["pop_total_grid", "pop_65plus_grid", "pop_80plus_grid"]] = out[
        ["pop_total_grid", "pop_65plus_grid", "pop_80plus_grid"]
    ].mask(lambda df: df.abs() < TOL, 0.0)
    out["elderly_share_65plus"] = np.where(
        out["pop_total_grid"] > 0,
        out["pop_65plus_grid"] / out["pop_total_grid"],
        0.0,
    )
    out["elderly_share_80plus"] = np.where(
        out["pop_total_grid"] > 0,
        out["pop_80plus_grid"] / out["pop_total_grid"],
        0.0,
    )
    out["worldpop_release"] = WORLDPOP_RELEASE
    out["age_group_definition"] = AGE_GROUP_DEFINITION
    out["extraction_method"] = EXTRACTION_METHOD
    return out


def make_city_year(grid: pd.DataFrame) -> pd.DataFrame:
    df = (
        grid.groupby(["year", "city_code", "city_name", "province"], as_index=False)
        .agg(
            pop_total=("pop_total_grid", "sum"),
            pop_65plus=("pop_65plus_grid", "sum"),
            pop_80plus=("pop_80plus_grid", "sum"),
            n_grid_cells=("centroid_id", "count"),
            n_grid_cells_with_pop=("pop_total_grid", lambda s: int((s > TOL).sum())),
            n_grid_cells_with_65plus=("pop_65plus_grid", lambda s: int((s > TOL).sum())),
            n_grid_cells_with_80plus=("pop_80plus_grid", lambda s: int((s > TOL).sum())),
        )
        .sort_values(["year", "city_code"])
        .reset_index(drop=True)
    )
    df["elderly_share_65plus"] = np.where(df["pop_total"] > 0, df["pop_65plus"] / df["pop_total"], 0.0)
    df["elderly_share_80plus"] = np.where(df["pop_total"] > 0, df["pop_80plus"] / df["pop_total"], 0.0)
    return df[
        [
            "year",
            "city_code",
            "city_name",
            "province",
            "pop_total",
            "pop_65plus",
            "pop_80plus",
            "elderly_share_65plus",
            "elderly_share_80plus",
            "n_grid_cells",
            "n_grid_cells_with_pop",
            "n_grid_cells_with_65plus",
            "n_grid_cells_with_80plus",
        ]
    ]


def make_grid_qa(grid: pd.DataFrame) -> pd.DataFrame:
    qa = (
        grid.groupby(["year", "city_code", "city_name", "province"], as_index=False)
        .agg(
            n_grid_cells=("centroid_id", "count"),
            n_missing_centroid_id=("centroid_id", lambda s: int(s.isna().sum())),
            n_negative_pop_total=("pop_total_grid", lambda s: int((s < -TOL).sum())),
            n_negative_pop_65plus=("pop_65plus_grid", lambda s: int((s < -TOL).sum())),
            n_negative_pop_80plus=("pop_80plus_grid", lambda s: int((s < -TOL).sum())),
            n_pop_80plus_gt_65plus=(
                "pop_80plus_grid",
                lambda s: 0,
            ),
            pop_total_sum=("pop_total_grid", "sum"),
            pop_65plus_sum=("pop_65plus_grid", "sum"),
            pop_80plus_sum=("pop_80plus_grid", "sum"),
        )
        .sort_values(["year", "city_code"])
        .reset_index(drop=True)
    )

    logic = (
        grid.assign(
            _pop_80_gt_65=grid["pop_80plus_grid"] > grid["pop_65plus_grid"] + TOL,
            _pop_65_gt_total=grid["pop_65plus_grid"] > grid["pop_total_grid"] + TOL,
        )
        .groupby(["year", "city_code"], as_index=False)
        .agg(
            n_pop_80plus_gt_65plus=("_pop_80_gt_65", "sum"),
            n_pop_65plus_gt_total=("_pop_65_gt_total", "sum"),
        )
    )
    qa = qa.drop(columns=["n_pop_80plus_gt_65plus"]).merge(logic, on=["year", "city_code"], how="left")
    qa["elderly_share_65plus"] = np.where(qa["pop_total_sum"] > 0, qa["pop_65plus_sum"] / qa["pop_total_sum"], 0.0)
    qa["elderly_share_80plus"] = np.where(qa["pop_total_sum"] > 0, qa["pop_80plus_sum"] / qa["pop_total_sum"], 0.0)
    fail = (
        (qa["n_missing_centroid_id"] > 0)
        | (qa["n_negative_pop_total"] > 0)
        | (qa["n_negative_pop_65plus"] > 0)
        | (qa["n_negative_pop_80plus"] > 0)
        | (qa["n_pop_80plus_gt_65plus"] > 0)
        | (qa["n_pop_65plus_gt_total"] > 0)
    )
    qa["qa_flag"] = np.where(fail, "fail", "ok")
    return qa[
        [
            "year",
            "city_code",
            "city_name",
            "province",
            "n_grid_cells",
            "n_missing_centroid_id",
            "n_negative_pop_total",
            "n_negative_pop_65plus",
            "n_negative_pop_80plus",
            "n_pop_80plus_gt_65plus",
            "n_pop_65plus_gt_total",
            "pop_total_sum",
            "pop_65plus_sum",
            "pop_80plus_sum",
            "elderly_share_65plus",
            "elderly_share_80plus",
            "qa_flag",
        ]
    ]


def make_year_summary(grid: pd.DataFrame) -> pd.DataFrame:
    ys = (
        grid.groupby("year", as_index=False)
        .agg(
            pop_total_52cities=("pop_total_grid", "sum"),
            pop_65plus_52cities=("pop_65plus_grid", "sum"),
            pop_80plus_52cities=("pop_80plus_grid", "sum"),
            n_cities=("city_code", "nunique"),
            n_grid_cells=("centroid_id", "count"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    ys["elderly_share_65plus_52cities"] = np.where(
        ys["pop_total_52cities"] > 0,
        ys["pop_65plus_52cities"] / ys["pop_total_52cities"],
        0.0,
    )
    ys["elderly_share_80plus_52cities"] = np.where(
        ys["pop_total_52cities"] > 0,
        ys["pop_80plus_52cities"] / ys["pop_total_52cities"],
        0.0,
    )
    ys["qa_flag"] = np.where(
        (ys["n_cities"] == 52)
        & (ys["pop_total_52cities"] >= -TOL)
        & (ys["pop_65plus_52cities"] <= ys["pop_total_52cities"] + TOL)
        & (ys["pop_80plus_52cities"] <= ys["pop_65plus_52cities"] + TOL),
        "ok",
        "fail",
    )
    return ys[
        [
            "year",
            "pop_total_52cities",
            "pop_65plus_52cities",
            "pop_80plus_52cities",
            "elderly_share_65plus_52cities",
            "elderly_share_80plus_52cities",
            "n_cities",
            "n_grid_cells",
            "qa_flag",
        ]
    ]


def make_overall_qa(grid: pd.DataFrame, city_year: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    sample_codes = set(sample["city_code"])
    has_negative_values = bool(
        (grid[["pop_total_grid", "pop_65plus_grid", "pop_80plus_grid"]] < -TOL).any().any()
        or (city_year[["pop_total", "pop_65plus", "pop_80plus"]] < -TOL).any().any()
    )
    pop_80_le_65 = bool((grid["pop_80plus_grid"] <= grid["pop_65plus_grid"] + TOL).all())
    pop_65_le_total = bool((grid["pop_65plus_grid"] <= grid["pop_total_grid"] + TOL).all())
    city_year_rows_is_520 = len(city_year) == 520
    city_set_matches = set(grid["city_code"]) == sample_codes and set(city_year["city_code"]) == sample_codes
    row = {
        "grid_table_rows": int(len(grid)),
        "city_year_table_rows": int(len(city_year)),
        "year_min": int(grid["year"].min()),
        "year_max": int(grid["year"].max()),
        "n_years": int(grid["year"].nunique()),
        "n_cities": int(grid["city_code"].nunique()),
        "n_city_grid_units": int(grid[["city_code", "centroid_id"]].drop_duplicates().shape[0]),
        "n_centroids": int(grid["centroid_id"].nunique()),
        "zero_pop_total_grid_count": int((grid["pop_total_grid"] <= TOL).sum()),
        "city_code_set_matches_city_sample_52": bool(city_set_matches),
        "has_missing_city_code": bool(grid["city_code"].isna().any() or city_year["city_code"].isna().any()),
        "has_missing_year": bool(grid["year"].isna().any() or city_year["year"].isna().any()),
        "has_missing_centroid_id": bool(grid["centroid_id"].isna().any()),
        "has_negative_values": has_negative_values,
        "pop_80plus_le_65plus_pass": pop_80_le_65,
        "pop_65plus_le_total_pass": pop_65_le_total,
        "city_year_rows_is_520": bool(city_year_rows_is_520),
    }
    pass_all = (
        row["year_min"] == 2015
        and row["year_max"] == 2024
        and row["n_years"] == 10
        and row["n_cities"] == 52
        and row["city_code_set_matches_city_sample_52"]
        and not row["has_missing_city_code"]
        and not row["has_missing_year"]
        and not row["has_missing_centroid_id"]
        and not row["has_negative_values"]
        and row["pop_80plus_le_65plus_pass"]
        and row["pop_65plus_le_total_pass"]
        and row["city_year_rows_is_520"]
    )
    row["qa_flag"] = "ok" if pass_all else "fail"
    return pd.DataFrame([row])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    sample = preflight_city_sample()
    files = scan_worldpop_files()
    inventory = build_worldpop_inventory(files)
    preflight_city_grid_cells()
    overlay, grid_meta = read_overlay(sample)

    year_frames: list[pd.DataFrame] = []
    for year in YEARS:
        print(f"processing_year={year}", flush=True)
        year_frames.append(build_year_grid(year, files, overlay, grid_meta))
    grid = pd.concat(year_frames, ignore_index=True)
    grid = grid.sort_values(["year", "city_code", "centroid_id"], kind="mergesort").reset_index(drop=True)

    city_year = make_city_year(grid)
    grid_qa = make_grid_qa(grid)
    year_summary = make_year_summary(grid)
    overall_qa = make_overall_qa(grid, city_year, sample)

    grid.to_parquet(GRID_PARQUET, index=False)
    city_year.to_csv(CITY_YEAR_CSV, index=False, encoding="utf-8-sig")
    grid_qa.to_csv(GRID_QA_CSV, index=False, encoding="utf-8-sig")
    overall_qa.to_csv(OVERALL_QA_CSV, index=False, encoding="utf-8-sig")
    year_summary.to_csv(YEAR_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    qa_failed = (
        not inventory["qa_flag"].eq("ok").all()
        or not grid_qa["qa_flag"].eq("ok").all()
        or not year_summary["qa_flag"].eq("ok").all()
        or overall_qa["qa_flag"].iloc[0] != "ok"
    )
    print(f"city_sample_preflight=passed")
    print(f"worldpop_inventory_rows={len(inventory)}")
    print(f"grid_rows={len(grid)}")
    print(f"city_year_rows={len(city_year)}")
    print(f"n_cities={grid['city_code'].nunique()}")
    print(f"n_city_grid_units={grid[['city_code', 'centroid_id']].drop_duplicates().shape[0]}")
    print(f"n_centroids={grid['centroid_id'].nunique()}")
    print(f"qa_flag={overall_qa['qa_flag'].iloc[0]}")
    if qa_failed:
        raise RuntimeError("Elderly population exposure QA failed; see QA tables.")


if __name__ == "__main__":
    main()
