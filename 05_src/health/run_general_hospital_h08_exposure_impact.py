#!/usr/bin/env python3
"""Build H08 exposure and impact outputs for general-hospital supply/assets."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from climada.engine import ImpactCalc
from climada.entity import Exposures
from climada.entity.impact_funcs.trop_cyclone import (
    ImpfSetTropCyclone,
    ImpfTropCyclone,
)
from climada.hazard import TropCyclone


ROOT = Path(__file__).resolve().parents[2]

PIPELINE_ROOT = ROOT / "05_src/paper_pipeline"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.event_wind import event_wind

CITY_SAMPLE = ROOT / "03_clean/scope/city_sample_52.csv"
H08_HAZARD = (
    ROOT
    / "04_model/archive/sensitivity/pre_rmw_wind_models/hazard/sensitivity"
    / "h08_maxwind/climada_hazard/tc_h08_2015_2024_wp_0p01.h5"
)
EVENTS_CSV = (
    ROOT
    / "03_clean/archive/superseded/hazard_pre_1h_rmw"
    / "tc_events_2015_2024_wp.csv"
)
MACRO_ASSET_INPUTS = ROOT / "03_clean/city_panel/macro_asset_inputs_2015_2024.csv"

GH_CITY_NOMINAL = ROOT / "03_clean/city_panel/general_hospital_supply_asset_2015_2024.csv"
GH_GRID_NOMINAL = (
    ROOT
    / "04_model/exposure_health_general_hospital/general_hospital_supply_asset_exposure_grid_52cities_2015_2024.parquet"
)
GH_CITY_QA = ROOT / "06_results/qa/city_panel/tables/general_hospital_supply_asset_2015_2024_qa.csv"
GH_GRID_QA = (
    ROOT
    / "06_results/qa/exposure_health_general_hospital/tables/general_hospital_supply_asset_exposure_grid_qa_2015_2024.csv"
)

PRICE_AUDIT_OUT = (
    ROOT
    / "06_results/qa/exposure_health_assets/tables/general_hospital_fixed_asset_price_basis_audit.csv"
)
GH_CITY_2019_OUT = ROOT / "03_clean/city_panel/general_hospital_supply_asset_2015_2024_constant2019.csv"
GH_ASSET_GRID_2019_OUT = (
    ROOT
    / "04_model/exposure_health_assets/general_hospital_fixed_asset_exposure_grid_52cities_2015_2024_constant2019.parquet"
)

SUPPLY_H08_DIR = (
    ROOT
    / "04_model/archive/historical/superseded_d089_constant2019"
    / "exposure_health_general_hospital_h08"
)
SUPPLY_EVENT_OUT = SUPPLY_H08_DIR / "general_hospital_supply_exposure_event_2015_2024.parquet"
SUPPLY_CITY_EVENT_OUT = SUPPLY_H08_DIR / "general_hospital_supply_exposure_city_event_2015_2024.parquet"
SUPPLY_CITY_YEAR_OUT = SUPPLY_H08_DIR / "general_hospital_supply_exposure_city_year_2015_2024.csv"
SUPPLY_CITY_PERIOD_OUT = SUPPLY_H08_DIR / "general_hospital_supply_exposure_city_period_2015_2024.csv"
SUPPLY_QA_OUT = (
    ROOT
    / "06_results/qa/exposure_health_general_hospital_h08/tables/general_hospital_supply_exposure_h08_qa_2015_2024.csv"
)

ASSET_EXPOSURE_H08_DIR = (
    ROOT
    / "04_model/archive/historical/superseded_d089_constant2019"
    / "exposure_health_assets_h08"
)
ASSET_EXPOSURE_EVENT_OUT = (
    ASSET_EXPOSURE_H08_DIR / "general_hospital_fixed_asset_exposure_event_2015_2024.parquet"
)
ASSET_EXPOSURE_CITY_EVENT_OUT = (
    ASSET_EXPOSURE_H08_DIR / "general_hospital_fixed_asset_exposure_city_event_2015_2024.parquet"
)
ASSET_EXPOSURE_CITY_YEAR_OUT = (
    ASSET_EXPOSURE_H08_DIR / "general_hospital_fixed_asset_exposure_city_year_2015_2024.csv"
)
ASSET_EXPOSURE_CITY_PERIOD_OUT = (
    ASSET_EXPOSURE_H08_DIR / "general_hospital_fixed_asset_exposure_city_period_2015_2024.csv"
)
ASSET_EXPOSURE_QA_OUT = (
    ROOT
    / "06_results/qa/exposure_health_assets_h08/tables/general_hospital_fixed_asset_exposure_h08_qa_2015_2024.csv"
)

IMPACT_H08_DIR = (
    ROOT
    / "04_model/archive/historical/superseded_d089_constant2019"
    / "impact/health_assets_h08"
)
IMPACT_EVENT_OUT = IMPACT_H08_DIR / "general_hospital_fixed_asset_impact_event_2015_2024.parquet"
IMPACT_CITY_EVENT_OUT = IMPACT_H08_DIR / "general_hospital_fixed_asset_impact_city_event_2015_2024.parquet"
IMPACT_CITY_YEAR_OUT = IMPACT_H08_DIR / "general_hospital_fixed_asset_impact_city_year_2015_2024.csv"
IMPACT_ANNUAL_OUT = IMPACT_H08_DIR / "general_hospital_fixed_asset_impact_annual_summary_2015_2024.csv"
IMPACT_OVERALL_OUT = IMPACT_H08_DIR / "general_hospital_fixed_asset_impact_overall_summary_2015_2024.csv"
IMPACT_QA_OUT = (
    ROOT
    / "06_results/qa/impact_health_assets_h08/tables/general_hospital_fixed_asset_impact_h08_qa_2015_2024.csv"
)

YEARS = list(range(2015, 2025))
THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("17p2", 17.2),
    ("24p5", 24.5),
    ("32p7", 32.7),
    ("41p5", 41.5),
    ("51p0", 51.0),
)
TOL = 1e-6
MONEY_TOL = 1e-2
COORD_TOL = 1e-8

OUTPUTS = [
    PRICE_AUDIT_OUT,
    GH_CITY_2019_OUT,
    GH_ASSET_GRID_2019_OUT,
    SUPPLY_EVENT_OUT,
    SUPPLY_CITY_EVENT_OUT,
    SUPPLY_CITY_YEAR_OUT,
    SUPPLY_CITY_PERIOD_OUT,
    ASSET_EXPOSURE_EVENT_OUT,
    ASSET_EXPOSURE_CITY_EVENT_OUT,
    ASSET_EXPOSURE_CITY_YEAR_OUT,
    ASSET_EXPOSURE_CITY_PERIOD_OUT,
    IMPACT_EVENT_OUT,
    IMPACT_CITY_EVENT_OUT,
    IMPACT_CITY_YEAR_OUT,
    IMPACT_ANNUAL_OUT,
    IMPACT_OVERALL_OUT,
    SUPPLY_QA_OUT,
    ASSET_EXPOSURE_QA_OUT,
    IMPACT_QA_OUT,
]


def normalize_city_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)


def bool_from_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).eq(1)
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})


def require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def check_outputs_do_not_exist() -> None:
    existing = [str(path.relative_to(ROOT)) for path in OUTPUTS if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing outputs: " + "; ".join(existing))


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def read_city_sample() -> pd.DataFrame:
    sample = pd.read_csv(CITY_SAMPLE, dtype={"city_code": str})
    require_columns(sample, {"city_code", "province", "city_name"}, "city_sample_52.csv")
    sample["city_code"] = normalize_city_code(sample["city_code"])
    failures: list[str] = []
    if len(sample) != 52:
        failures.append(f"row_count={len(sample)}")
    if "sample_included" in sample.columns and not bool_from_series(sample["sample_included"]).all():
        failures.append("sample_included_not_all_1")
    if sample["city_name"].astype(str).str.contains("三沙", na=False).any():
        failures.append("contains_sansha")
    if sample["city_code"].duplicated().any():
        failures.append("duplicate_city_code")
    if sample["city_name"].isna().any() or sample["city_name"].astype(str).str.strip().eq("").any():
        failures.append("missing_city_name")
    if failures:
        raise ValueError("city_sample_52.csv preflight failed: " + "; ".join(failures))
    return sample[["city_code", "province", "city_name"]].copy()


def read_macro_factors() -> pd.DataFrame:
    macro = pd.read_csv(MACRO_ASSET_INPUTS)
    require_columns(
        macro,
        {"year", "gdp_deflator", "fixed_price_base_year", "source_deflator"},
        "macro_asset_inputs_2015_2024.csv",
    )
    macro["year"] = macro["year"].astype(int)
    if sorted(macro["year"].unique().tolist()) != YEARS:
        raise ValueError("macro_asset_inputs_2015_2024.csv does not cover 2015-2024")
    if not macro["fixed_price_base_year"].astype(int).eq(2019).all():
        raise ValueError("macro asset input fixed price base year is not consistently 2019")
    if macro["gdp_deflator"].isna().any() or (macro["gdp_deflator"] <= 0).any():
        raise ValueError("GDP deflator is missing or non-positive")
    base = float(macro.loc[macro["year"].eq(2019), "gdp_deflator"].iloc[0])
    out = macro[["year", "gdp_deflator", "fixed_price_base_year", "source_deflator"]].copy()
    out["price_conversion_factor_to_2019"] = base / out["gdp_deflator"].astype(float)
    out["price_basis"] = "2019 constant RMB"
    out["price_conversion_source"] = (
        "WDI NY.GDP.DEFL.ZS GDP deflator; factor = gdp_deflator_2019 / gdp_deflator_year; "
        + out["source_deflator"].astype(str)
    )
    return out


def build_price_audit(factors: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "item": "general_hospital_fixed_asset_rmb_price_basis",
                "status": "confirmed_nominal_annual_statistical_value",
                "evidence_file": str(GH_CITY_NOMINAL.relative_to(ROOT)),
                "evidence_detail": (
                    "`general_hospital_fixed_asset_rmb` was built from annual China Health Yearbook "
                    "government-run general-hospital average fixed assets per bed and annual estimated beds; "
                    "no constant-price field is present."
                ),
                "recommended_action": "convert_to_2019_constant_rmb_before_h08_impact",
                "qa_note": "Treat as nominal/current-year RMB statistical value.",
            },
            {
                "item": "existing_2019_constant_price_conversion_table",
                "status": "available",
                "evidence_file": str(MACRO_ASSET_INPUTS.relative_to(ROOT)),
                "evidence_detail": (
                    "Contains WDI `NY.GDP.DEFL.ZS` GDP deflator for 2015-2024 and "
                    "`fixed_price_base_year=2019`."
                ),
                "recommended_action": "reuse_project_asset_exposure_price_conversion_basis",
                "qa_note": "All years present and factors are positive.",
            },
            {
                "item": "reuse_old_asset_exposure_price_basis",
                "status": "allowed_for_price_basis_only",
                "evidence_file": "00_admin/decision_log.md; 04_model/archive/historical/old_cwon_asset_line/exposure_assets/national_produced_capital_real_rmb_2015_2024.csv",
                "evidence_detail": (
                    "D064-D069 use current RMB multiplied by `gdp_deflator_2019 / gdp_deflator_year` "
                    "to express asset exposure in 2019 constant RMB."
                ),
                "recommended_action": "reuse_deflator_not_old_cwon_loss_values",
                "qa_note": "This reuses only the price conversion convention, not CWON produced capital as medical-service loss.",
            },
            {
                "item": "adopted_deflator",
                "status": "WDI_NY.GDP.DEFL.ZS",
                "evidence_file": str(MACRO_ASSET_INPUTS.relative_to(ROOT)),
                "evidence_detail": (
                    "factor range "
                    f"{factors['price_conversion_factor_to_2019'].min():.6f}-"
                    f"{factors['price_conversion_factor_to_2019'].max():.6f}; "
                    "base year factor for 2019 equals 1."
                ),
                "recommended_action": "proceed",
                "qa_note": "GDP deflator is the existing project convention; fixed-asset-specific deflator remains unavailable.",
            },
            {
                "item": "loss_calculation_gate",
                "status": "pass",
                "evidence_file": str(MACRO_ASSET_INPUTS.relative_to(ROOT)),
                "evidence_detail": "2019 constant RMB conversion is available for all years.",
                "recommended_action": "continue_to_h08_exposure_and_impact",
                "qa_note": "No deflator gap blocking this run.",
            },
        ]
    )


def read_general_hospital_city(sample: pd.DataFrame) -> pd.DataFrame:
    city = pd.read_csv(GH_CITY_NOMINAL, dtype={"city_code": str})
    require_columns(
        city,
        {
            "year",
            "city_code",
            "province",
            "city_name",
            "general_hospital_beds_est",
            "general_hospital_physicians_est",
            "general_hospital_fixed_asset_rmb",
        },
        "general_hospital_supply_asset_2015_2024.csv",
    )
    city["city_code"] = normalize_city_code(city["city_code"])
    failures: list[str] = []
    if len(city) != 520:
        failures.append(f"row_count={len(city)}")
    if sorted(city["year"].astype(int).unique().tolist()) != YEARS:
        failures.append("year_set_not_2015_2024")
    if city.duplicated(["year", "city_code"]).any():
        failures.append("duplicate_city_year")
    if set(city["city_code"]) != set(sample["city_code"]):
        failures.append("city_code_set_mismatch")
    value_cols = [
        "general_hospital_beds_est",
        "general_hospital_physicians_est",
        "general_hospital_fixed_asset_rmb",
    ]
    if city[value_cols].isna().any().any():
        failures.append("missing_core_values")
    if (city[value_cols] < -TOL).any().any():
        failures.append("negative_core_values")
    if GH_CITY_QA.exists():
        qa = pd.read_csv(GH_CITY_QA)
        if "qa_flag" in qa.columns and not qa["qa_flag"].astype(str).eq("pass").all():
            failures.append("existing_city_qa_not_pass")
    if failures:
        raise ValueError("general hospital city input failed: " + "; ".join(failures))
    return city


def read_general_hospital_grid(sample: pd.DataFrame) -> pd.DataFrame:
    grid = ds.dataset(GH_GRID_NOMINAL, format="parquet").to_table().to_pandas()
    require_columns(
        grid,
        {
            "year",
            "city_code",
            "province",
            "city_name",
            "centroid_id",
            "lon",
            "lat",
            "n_poi_grid",
            "n_general_hospital_poi_city",
            "general_hospital_beds_grid",
            "general_hospital_physicians_grid",
            "general_hospital_fixed_asset_rmb_grid",
            "asset_scope",
            "allocation_method",
        },
        "general_hospital_supply_asset_exposure_grid_52cities_2015_2024.parquet",
    )
    grid["city_code"] = normalize_city_code(grid["city_code"])
    failures: list[str] = []
    if sorted(grid["year"].astype(int).unique().tolist()) != YEARS:
        failures.append("year_set_not_2015_2024")
    if set(grid["city_code"]) != set(sample["city_code"]):
        failures.append("city_code_set_mismatch")
    if grid[["city_code", "year", "centroid_id", "lon", "lat"]].isna().any().any():
        failures.append("missing_required_key_or_coordinate")
    value_cols = [
        "general_hospital_beds_grid",
        "general_hospital_physicians_grid",
        "general_hospital_fixed_asset_rmb_grid",
    ]
    if grid[value_cols].isna().any().any():
        failures.append("missing_grid_values")
    if (grid[value_cols] < -TOL).any().any():
        failures.append("negative_grid_values")
    if GH_GRID_QA.exists():
        qa = pd.read_csv(GH_GRID_QA)
        if "qa_flag" in qa.columns and not qa["qa_flag"].astype(str).eq("pass").all():
            failures.append("existing_grid_qa_not_pass")
    if failures:
        raise ValueError("general hospital grid input failed: " + "; ".join(failures))
    return grid.sort_values(["year", "city_code", "centroid_id"]).reset_index(drop=True)


def build_constant_price_tables(
    city: pd.DataFrame, grid: pd.DataFrame, factors: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    factor_cols = ["year", "price_conversion_factor_to_2019", "price_basis", "price_conversion_source"]
    city19 = city.merge(factors[factor_cols], on="year", how="left")
    grid19 = grid.merge(factors[factor_cols], on="year", how="left")
    if city19["price_conversion_factor_to_2019"].isna().any() or grid19["price_conversion_factor_to_2019"].isna().any():
        raise ValueError("price conversion factor join failed")
    city19["general_hospital_fixed_asset_rmb_nominal"] = city19["general_hospital_fixed_asset_rmb"]
    city19["general_hospital_fixed_asset_rmb_2019"] = (
        city19["general_hospital_fixed_asset_rmb_nominal"]
        * city19["price_conversion_factor_to_2019"]
    )
    city19["qa_flag"] = np.where(
        city19[
            [
                "general_hospital_beds_est",
                "general_hospital_physicians_est",
                "general_hospital_fixed_asset_rmb_nominal",
                "general_hospital_fixed_asset_rmb_2019",
            ]
        ]
        .ge(-TOL)
        .all(axis=1),
        "pass",
        "fail",
    )
    city19_out = city19[
        [
            "year",
            "city_code",
            "province",
            "city_name",
            "general_hospital_beds_est",
            "general_hospital_physicians_est",
            "general_hospital_fixed_asset_rmb_nominal",
            "price_conversion_factor_to_2019",
            "general_hospital_fixed_asset_rmb_2019",
            "price_basis",
            "price_conversion_source",
            "qa_flag",
        ]
    ].copy()

    grid19["general_hospital_fixed_asset_rmb_2019_grid"] = (
        grid19["general_hospital_fixed_asset_rmb_grid"]
        * grid19["price_conversion_factor_to_2019"]
    )
    grid19["price_basis"] = "2019 constant RMB"
    grid19_out = grid19[
        [
            "year",
            "city_code",
            "province",
            "city_name",
            "centroid_id",
            "lon",
            "lat",
            "n_poi_grid",
            "n_general_hospital_poi_city",
            "general_hospital_fixed_asset_rmb_2019_grid",
            "asset_scope",
            "price_basis",
            "allocation_method",
        ]
    ].copy()

    city_sum = city19_out.set_index(["year", "city_code"])["general_hospital_fixed_asset_rmb_2019"]
    grid_sum = grid19_out.groupby(["year", "city_code"])["general_hospital_fixed_asset_rmb_2019_grid"].sum()
    max_err = float((city_sum - grid_sum).abs().max())
    if max_err > MONEY_TOL:
        raise ValueError(f"constant-price grid-city asset conservation failed: max_err={max_err}")
    if city19_out["qa_flag"].ne("pass").any() or (grid19_out["general_hospital_fixed_asset_rmb_2019_grid"] < -TOL).any():
        raise ValueError("constant-price tables contain failing rows or negative grid values")
    return city19_out, grid19_out


def load_hazard_and_events() -> tuple[TropCyclone, pd.DataFrame]:
    hazard = TropCyclone.from_hdf5(H08_HAZARD)
    hazard.check()
    if hazard.size != 284 or hazard.haz_type != "TC" or hazard.units != "m/s":
        raise ValueError(
            f"Unexpected H08 hazard metadata: size={hazard.size}, haz_type={hazard.haz_type}, units={hazard.units}"
        )
    events = pd.read_csv(EVENTS_CSV, parse_dates=["start_time", "end_time"], dtype={"sid": str})
    overlay = ROOT / "03_clean/grids/city_grid_cell_overlay_52cities_0p01.csv"
    meta = event_wind(hazard, events, overlay)
    if sorted(meta["season"].astype(int).unique().tolist()) != YEARS:
        raise ValueError("H08 formal event seasons do not cover 2015-2024")
    meta["event_order"] = np.arange(len(meta), dtype=np.int64)
    meta["event_frequency"] = np.asarray(hazard.frequency, dtype="float64")
    meta["exposure_year"] = meta["season"].astype(int)
    return hazard, meta[
        [
            "event_order",
            "sid",
            "name",
            "season",
            "start_time",
            "end_time",
            "event_frequency",
            "exposure_year",
            "max_wind_mps_max",
            "count_city_overlap_ge_17p2",
            "count_city_overlap_ge_24p5",
            "count_city_overlap_ge_32p7",
        ]
    ].copy()


def attach_centroid_positions(grid: pd.DataFrame, hazard: TropCyclone) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    centroid = (
        grid[["centroid_id", "lon", "lat"]]
        .drop_duplicates()
        .sort_values("centroid_id")
        .reset_index(drop=True)
    )
    if centroid["centroid_id"].duplicated().any():
        raise ValueError("Duplicated centroid_id with inconsistent coordinates")
    centroid["hazard_col"] = centroid["centroid_id"].astype("int64") - 1
    out_of_range = centroid["hazard_col"].lt(0) | centroid["hazard_col"].ge(hazard.centroids.size)
    if out_of_range.any() or centroid["hazard_col"].duplicated().any():
        raise ValueError("centroid_id to H08 hazard column mapping failed")
    haz_lat = hazard.centroids.lat[centroid["hazard_col"].to_numpy(dtype="int64")]
    haz_lon = hazard.centroids.lon[centroid["hazard_col"].to_numpy(dtype="int64")]
    max_lat_diff = float(np.max(np.abs(haz_lat - centroid["lat"].to_numpy(dtype="float64"))))
    max_lon_diff = float(np.max(np.abs(haz_lon - centroid["lon"].to_numpy(dtype="float64"))))
    if max_lat_diff > COORD_TOL or max_lon_diff > COORD_TOL:
        raise ValueError(f"centroid/hazard coordinate mismatch: lat={max_lat_diff}, lon={max_lon_diff}")
    wind = hazard.intensity[:, centroid["hazard_col"].to_numpy(dtype="int64")].toarray()
    wind = np.asarray(wind, dtype="float64")
    if wind.shape[0] != 284 or not np.isfinite(wind).all():
        raise ValueError(f"invalid H08 wind slice: shape={wind.shape}")
    centroid["centroid_pos"] = np.arange(len(centroid), dtype=np.int64)
    out = grid.merge(centroid[["centroid_id", "centroid_pos"]], on="centroid_id", how="left")
    if out["centroid_pos"].isna().any():
        raise ValueError("centroid position join failed")
    out["centroid_pos"] = out["centroid_pos"].astype("int64")
    return out, centroid, wind


def group_max(codes: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.zeros(n_groups, dtype="float64")
    np.maximum.at(out, codes, values)
    return out


def build_threshold_tables(
    sample: pd.DataFrame,
    grid: pd.DataFrame,
    event_meta: pd.DataFrame,
    wind: np.ndarray,
    metrics: dict[str, str],
    total_names: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    city_order = sample.reset_index(drop=True).copy()
    city_order["city_group"] = np.arange(len(city_order), dtype=np.int64)
    city_info = city_order[["city_group", "city_code", "city_name", "province"]].copy()
    event_rows: list[dict[str, object]] = []
    city_event_parts: list[pd.DataFrame] = []

    for year in YEARS:
        exp_y = grid.loc[grid["year"].eq(year)].copy()
        exp_y = exp_y.merge(city_order[["city_code", "city_group"]], on="city_code", how="left")
        if exp_y["city_group"].isna().any():
            raise ValueError(f"{year}: grid contains city outside sample")
        exp_y["city_group"] = exp_y["city_group"].astype("int64")
        codes = exp_y["city_group"].to_numpy(dtype="int64")
        pos = exp_y["centroid_pos"].to_numpy(dtype="int64")
        values = {metric: exp_y[col].to_numpy(dtype="float64") for metric, col in metrics.items()}
        totals = {metric: np.bincount(codes, weights=arr, minlength=52) for metric, arr in values.items()}

        for event in event_meta.loc[event_meta["season"].eq(year)].itertuples(index=False):
            event_wind = wind[int(event.event_order), pos]
            part = city_info.copy()
            part["year"] = int(year)
            part["sid"] = str(event.sid)
            part["name"] = str(event.name)
            part["season"] = int(event.season)
            part["max_wind_city_general_hospital_centroids_mps"] = group_max(codes, event_wind, 52)
            for metric, total_col in total_names.items():
                part[total_col] = totals[metric]
            event_record: dict[str, object] = {
                "sid": str(event.sid),
                "name": str(event.name),
                "season": int(event.season),
                "start_time": event.start_time,
                "end_time": event.end_time,
                "event_frequency": float(event.event_frequency),
                "exposure_year": int(event.exposure_year),
                "max_wind_general_hospital_centroids_mps": float(np.max(event_wind)) if len(event_wind) else 0.0,
            }
            for suffix, threshold in THRESHOLDS:
                mask = event_wind >= threshold
                any_city_affected = np.zeros(52, dtype=bool)
                for metric, arr in values.items():
                    exp = np.bincount(codes, weights=arr * mask, minlength=52)
                    part[f"{metric}_exposed_ge_{suffix}"] = exp
                    part[f"{metric}_exposure_ratio_ge_{suffix}"] = np.divide(
                        exp,
                        totals[metric],
                        out=np.zeros_like(exp, dtype="float64"),
                        where=totals[metric] > 0,
                    )
                    event_record[f"{metric}_exposed_ge_{suffix}"] = float(exp.sum())
                    any_city_affected |= exp > TOL
                part[f"n_centroids_exposed_ge_{suffix}"] = np.bincount(
                    codes, weights=mask.astype("int64"), minlength=52
                ).astype("int64")
                event_record[f"n_cities_affected_ge_{suffix}"] = int(any_city_affected.sum())
            city_event_parts.append(part.drop(columns=["city_group"]))
            event_rows.append(event_record)

    event_df = pd.DataFrame(event_rows)
    city_event = pd.concat(city_event_parts, ignore_index=True)

    base_agg = {total_names[metric]: (col, "sum") for metric, col in metrics.items()}
    base = (
        grid.groupby(["year", "city_code", "city_name", "province"], as_index=False)
        .agg(**base_agg)
        .sort_values(["year", "city_code"])
    )
    event_sum_agg: dict[str, tuple[str, str | object]] = {"n_events": ("sid", "count")}
    for metric in metrics:
        for suffix, _ in THRESHOLDS:
            event_sum_agg[f"{metric}_event_sum_exposed_ge_{suffix}"] = (f"{metric}_exposed_ge_{suffix}", "sum")
            event_sum_agg[f"{metric}_annual_max_exposed_ge_{suffix}"] = (f"{metric}_exposed_ge_{suffix}", "max")
    for suffix, _ in THRESHOLDS:
        first_metric = next(iter(metrics))
        event_sum_agg[f"n_events_with_exposure_ge_{suffix}"] = (
            f"{first_metric}_exposed_ge_{suffix}",
            lambda s: int((s > TOL).sum()),
        )
    event_sum = city_event.groupby(["year", "city_code"], as_index=False).agg(**event_sum_agg)

    any_parts: list[pd.DataFrame] = []
    for year in YEARS:
        exp_y = grid.loc[grid["year"].eq(year)].copy()
        events_y = event_meta.loc[event_meta["season"].eq(year), "event_order"].to_numpy(dtype="int64")
        max_wind = wind[events_y, :].max(axis=0)
        exp_wind = max_wind[exp_y["centroid_pos"].to_numpy(dtype="int64")]
        for suffix, threshold in THRESHOLDS:
            mask = exp_wind >= threshold
            for metric, col in metrics.items():
                exp_y[f"{metric}_any_event_exposed_ge_{suffix}"] = exp_y[col] * mask
        any_agg = {
            f"{metric}_any_event_exposed_ge_{suffix}": (f"{metric}_any_event_exposed_ge_{suffix}", "sum")
            for metric in metrics
            for suffix, _ in THRESHOLDS
        }
        any_parts.append(exp_y.groupby(["year", "city_code"], as_index=False).agg(**any_agg))
    any_event = pd.concat(any_parts, ignore_index=True)
    city_year = (
        base.merge(event_sum, on=["year", "city_code"], how="left")
        .merge(any_event, on=["year", "city_code"], how="left")
        .sort_values(["year", "city_code"])
    )

    period_agg = {}
    for metric in metrics:
        for suffix, _ in THRESHOLDS:
            period_agg[f"{metric}_event_sum_exposed_ge_{suffix}"] = (f"{metric}_exposed_ge_{suffix}", "sum")
            period_agg[f"{metric}_period_max_exposed_ge_{suffix}"] = (f"{metric}_exposed_ge_{suffix}", "max")
    city_period = (
        city_event.groupby(["city_code", "city_name", "province"], as_index=False)
        .agg(**period_agg)
        .sort_values("city_code")
    )
    return event_df, city_event, city_year, city_period


def monotonic_pass(df: pd.DataFrame, columns: list[str]) -> bool:
    a, b, c = [df[col] for col in columns]
    return bool(((a + TOL >= b) & (b + TOL >= c)).all())


def build_threshold_qa(
    sample: pd.DataFrame,
    grid: pd.DataFrame,
    event_meta: pd.DataFrame,
    event_df: pd.DataFrame,
    city_event: pd.DataFrame,
    city_year: pd.DataFrame,
    city_period: pd.DataFrame,
    metrics: list[str],
    is_asset: bool,
    city19: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows: dict[str, object] = {
        "h08_event_count": 284,
        "h08_event_count_is_284": len(event_df) == 284,
        "health_asset_exposure_year_min": int(grid["year"].min()),
        "health_asset_exposure_year_max": int(grid["year"].max()),
        "health_asset_exposure_years_are_2015_2024": sorted(grid["year"].unique().tolist()) == YEARS,
        "event_table_rows": len(event_df),
        "event_table_rows_is_284": len(event_df) == 284,
        "city_event_table_rows": len(city_event),
        "city_event_table_rows_is_14768": len(city_event) == 284 * 52,
        "city_year_table_rows": len(city_year),
        "city_year_table_rows_is_520": len(city_year) == 520,
        "city_period_table_rows": len(city_period),
        "city_period_table_rows_is_52": len(city_period) == 52,
        "city_code_set_matches_city_sample_52": set(city_year["city_code"]) == set(sample["city_code"]),
        "no_missing_city_code_year_centroid_id": not grid[["city_code", "year", "centroid_id"]].isna().any().any(),
        "no_negative": True,
        "threshold_monotonicity_pass": True,
        "exposure_ratios_within_0_1_pass": True,
        "all_zero_events_zero_exposure_loss": True,
        "city_event_aggregation_equals_event_level": True,
        "city_year_event_sum_equals_city_event": True,
        "fixed_asset_conservation_pass": np.nan,
        "price_basis": "2019 constant RMB" if is_asset else "not_applicable",
        "price_basis_is_2019_constant_rmb": (True if is_asset else np.nan),
    }
    for metric in metrics:
        value_cols = [c for c in city_event.columns if c.startswith(f"{metric}_exposed_ge_")]
        ratio_cols = [c for c in city_event.columns if c.startswith(f"{metric}_exposure_ratio_ge_")]
        if value_cols and city_event[value_cols].min().min() < -TOL:
            rows["no_negative"] = False
        if ratio_cols:
            ratio_values = city_event[ratio_cols]
            if not ((ratio_values >= -TOL) & (ratio_values <= 1 + TOL)).all().all():
                rows["exposure_ratios_within_0_1_pass"] = False
        for mid in ["exposed", "exposure_ratio"]:
            cols = [f"{metric}_{mid}_ge_17p2", f"{metric}_{mid}_ge_24p5", f"{metric}_{mid}_ge_32p7"]
            if all(c in city_event.columns for c in cols) and not monotonic_pass(city_event, cols):
                rows["threshold_monotonicity_pass"] = False
        event_agg = city_event.groupby("sid")[[f"{metric}_exposed_ge_{s}" for s, _ in THRESHOLDS]].sum()
        event_src = event_df.set_index("sid")[[f"{metric}_exposed_ge_{s}" for s, _ in THRESHOLDS]]
        max_event_err = float((event_agg - event_src).abs().max().max())
        rows[f"{metric}_city_event_to_event_max_abs_error"] = max_event_err
        if max_event_err > MONEY_TOL:
            rows["city_event_aggregation_equals_event_level"] = False
        for suffix, _ in THRESHOLDS:
            ce_sum = city_event.groupby(["year", "city_code"])[f"{metric}_exposed_ge_{suffix}"].sum()
            cy_sum = city_year.set_index(["year", "city_code"])[f"{metric}_event_sum_exposed_ge_{suffix}"]
            max_cy_err = float((ce_sum - cy_sum).abs().max())
            rows[f"{metric}_city_year_event_sum_max_abs_error_ge_{suffix}"] = max_cy_err
            if max_cy_err > MONEY_TOL:
                rows["city_year_event_sum_equals_city_event"] = False
        zero_sids = event_meta.loc[event_meta["max_wind_mps_max"].fillna(0).eq(0), "sid"].astype(str)
        zero_max = float(
            event_df.loc[event_df["sid"].astype(str).isin(set(zero_sids)), [f"{metric}_exposed_ge_{s}" for s, _ in THRESHOLDS]]
            .abs()
            .max()
            .max()
        )
        rows[f"{metric}_all_zero_event_max_abs_exposure"] = zero_max
        if zero_max > MONEY_TOL:
            rows["all_zero_events_zero_exposure_loss"] = False
    if is_asset and city19 is not None:
        grid_sum = grid.groupby(["year", "city_code"])["general_hospital_fixed_asset_rmb_2019_grid"].sum()
        city_sum = city19.set_index(["year", "city_code"])["general_hospital_fixed_asset_rmb_2019"]
        err = float((grid_sum - city_sum).abs().max())
        rows["fixed_asset_conservation_max_abs_error"] = err
        rows["fixed_asset_conservation_pass"] = err <= MONEY_TOL
    pass_cols = [
        "h08_event_count_is_284",
        "health_asset_exposure_years_are_2015_2024",
        "event_table_rows_is_284",
        "city_event_table_rows_is_14768",
        "city_year_table_rows_is_520",
        "city_period_table_rows_is_52",
        "city_code_set_matches_city_sample_52",
        "no_missing_city_code_year_centroid_id",
        "no_negative",
        "threshold_monotonicity_pass",
        "exposure_ratios_within_0_1_pass",
        "all_zero_events_zero_exposure_loss",
        "city_event_aggregation_equals_event_level",
        "city_year_event_sum_equals_city_event",
    ]
    if is_asset:
        pass_cols += ["fixed_asset_conservation_pass", "price_basis_is_2019_constant_rmb"]
    rows["qa_flag"] = "pass" if all(bool(rows[col]) for col in pass_cols) else "fail"
    return pd.DataFrame([rows])


def load_wp3_impact_function() -> tuple[ImpfSetTropCyclone, int, str]:
    impf_set = ImpfSetTropCyclone.from_calibrated_regional_ImpfSet(calibration_approach="TDR")
    impf_set.check()
    ids, regions, names = impf_set.get_impf_id_regions_per_countries(["CHN"])
    if not ids or "WP3" not in regions or "China Mainland" not in names:
        raise RuntimeError(f"Expected WP3 / China Mainland regional TC function, got ids={ids}, regions={regions}, names={names}")
    impf_id = int(ids[regions.index("WP3")])
    func = impf_set.get_func()["TC"][impf_id]
    if "China Mainland" not in func.name:
        raise RuntimeError(f"WP3 id {impf_id} does not map to China Mainland: {func.name}")
    _ = ImpfTropCyclone.from_emanuel_usa()
    return impf_set, impf_id, f"{func.name} (WP3)" if "WP3" not in func.name else func.name


def exposures_for_impact(year: int, grid19: pd.DataFrame, impf_id: int, hazard: TropCyclone) -> Exposures:
    exp_df = grid19.loc[grid19["year"].eq(year)].copy().reset_index(drop=True)
    exp_df["value"] = exp_df["general_hospital_fixed_asset_rmb_2019_grid"]
    exp_df["impf_TC"] = impf_id
    exp_df["centr_TC"] = exp_df["centroid_id"].astype("int64") - 1
    exp_df["latitude"] = exp_df["lat"]
    exp_df["longitude"] = exp_df["lon"]
    if exp_df["value"].isna().any() or (exp_df["value"] < -TOL).any():
        raise RuntimeError(f"{year}: impact exposure contains missing or negative values")
    if exp_df["centr_TC"].min() < 0 or exp_df["centr_TC"].max() >= hazard.centroids.size:
        raise RuntimeError(f"{year}: exposure centroid index outside hazard range")
    haz_lat = hazard.centroids.lat[exp_df["centr_TC"].to_numpy(dtype="int64")]
    haz_lon = hazard.centroids.lon[exp_df["centr_TC"].to_numpy(dtype="int64")]
    if (
        np.max(np.abs(haz_lat - exp_df["lat"].to_numpy(dtype="float64"))) > COORD_TOL
        or np.max(np.abs(haz_lon - exp_df["lon"].to_numpy(dtype="float64"))) > COORD_TOL
    ):
        raise RuntimeError(f"{year}: exposure centroid coordinates do not match hazard")
    cols = [
        "latitude",
        "longitude",
        "value",
        "impf_TC",
        "centr_TC",
        "city_code",
        "city_name",
        "province",
        "centroid_id",
        "year",
    ]
    exp = Exposures(exp_df[cols].copy())
    exp.value_unit = "2019 constant RMB yuan"
    exp.ref_year = year
    exp.check()
    return exp


def hazard_subset_for_year(year: int, hazard: TropCyclone, event_meta: pd.DataFrame) -> tuple[TropCyclone, pd.DataFrame]:
    meta = event_meta.loc[event_meta["season"].eq(year)].sort_values("event_order").copy()
    event_names = meta["sid"].astype(str).tolist()
    hazard_sub = hazard.select(event_names=event_names)
    if hazard_sub is None:
        raise RuntimeError(f"{year}: hazard subset returned None")
    hazard_sub.check()
    return hazard_sub, meta


def process_impact_year(
    year: int,
    hazard: TropCyclone,
    event_meta: pd.DataFrame,
    grid19: pd.DataFrame,
    city19: pd.DataFrame,
    impf_set: ImpfSetTropCyclone,
    impf_id: int,
    impf_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp = exposures_for_impact(year, grid19, impf_id, hazard)
    hazard_sub, meta = hazard_subset_for_year(year, hazard, event_meta)
    ordered_sids = [str(sid) for sid in hazard_sub.event_name]
    meta = meta.set_index("sid").loc[ordered_sids].reset_index()
    calc = ImpactCalc(exp, impf_set, hazard_sub)
    impact = calc.impact(save_mat=True, assign_centroids=False)
    at_event = np.asarray(impact.at_event, dtype="float64")
    frequency = np.asarray(hazard_sub.frequency, dtype="float64")
    exp_gdf = exp.gdf.copy().reset_index(drop=True)
    exposure_total = float(exp_gdf["value"].sum())
    city_total = float(city19.loc[city19["year"].eq(year), "general_hospital_fixed_asset_rmb_2019"].sum())
    if abs(exposure_total - city_total) > MONEY_TOL:
        raise RuntimeError(f"{year}: impact exposure total {exposure_total} != city total {city_total}")
    event_df = pd.DataFrame(
        {
            "sid": ordered_sids,
            "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019": at_event,
            "event_frequency": frequency,
        }
    )
    event_df["general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019"] = (
        event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"]
        * event_df["event_frequency"]
    )
    event_df = event_df.merge(
        meta[
            [
                "sid",
                "name",
                "season",
                "start_time",
                "end_time",
                "max_wind_mps_max",
                "count_city_overlap_ge_17p2",
                "count_city_overlap_ge_24p5",
                "count_city_overlap_ge_32p7",
            ]
        ],
        on="sid",
        how="left",
    ).rename(columns={"max_wind_mps_max": "max_wind_mps"})
    event_df["n_exposure_points"] = len(exp_gdf)
    event_df["total_general_hospital_fixed_asset_rmb_2019"] = exposure_total
    event_df["impact_function_id"] = impf_id
    event_df["impact_function_name"] = impf_name
    event_df["exposure_year"] = year
    event_df["hazard_file"] = str(H08_HAZARD.relative_to(ROOT))
    event_df["exposure_source"] = str(GH_ASSET_GRID_2019_OUT.relative_to(ROOT))
    event_df["loss_interpretation"] = "general_hospital_fixed_asset_potential_direct_loss_proxy"
    event_df["price_basis"] = "2019 constant RMB"

    imp_mat = impact.imp_mat
    if imp_mat is None:
        raise RuntimeError(f"{year}: impact matrix missing")
    city_event_parts: list[pd.DataFrame] = []
    for (yr, city_code, city_name, province), group in exp_gdf.groupby(
        ["year", "city_code", "city_name", "province"], sort=True
    ):
        idx = group.index.to_numpy(dtype="int64")
        city_loss = np.asarray(imp_mat[:, idx].sum(axis=1)).ravel().astype("float64")
        city_hazard = hazard_sub.intensity[:, exp_gdf.loc[idx, "centr_TC"].to_numpy(dtype="int64")]
        row_max = city_hazard.max(axis=1)
        if hasattr(row_max, "toarray"):
            row_max = np.asarray(row_max.toarray()).ravel()
        else:
            row_max = np.asarray(row_max).ravel()
        part = pd.DataFrame(
            {
                "year": int(yr),
                "city_code": city_code,
                "city_name": city_name,
                "province": province,
                "sid": ordered_sids,
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019": city_loss,
                "event_frequency": frequency,
                "n_exposure_points": len(group),
                "_city_event_ge17p2": row_max >= 17.2,
            }
        )
        part["general_hospital_fixed_asset_exposure_value_rmb_2019"] = float(group["value"].sum())
        city_event_parts.append(part)
    city_event = pd.concat(city_event_parts, ignore_index=True)
    city_event = city_event.merge(meta[["sid", "name", "season"]], on="sid", how="left")
    city_event["general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019"] = (
        city_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"]
        * city_event["event_frequency"]
    )
    city_event["impact_ratio"] = np.where(
        city_event["general_hospital_fixed_asset_exposure_value_rmb_2019"] > 0,
        city_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"]
        / city_event["general_hospital_fixed_asset_exposure_value_rmb_2019"],
        np.nan,
    )
    if event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"].min() < -TOL:
        raise RuntimeError(f"{year}: negative event loss")
    if city_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"].min() < -TOL:
        raise RuntimeError(f"{year}: negative city-event loss")
    del exp, hazard_sub, impact, calc, imp_mat
    gc.collect()
    return event_df, city_event


def build_impact_summaries(
    event_df: pd.DataFrame, city_event: pd.DataFrame, impf_id: int, impf_name: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    idx = (
        city_event.sort_values(
            ["year", "city_code", "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"],
            ascending=[True, True, False],
        )
        .groupby(["year", "city_code"], as_index=False)
        .head(1)[
            [
                "year",
                "city_code",
                "sid",
                "name",
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019",
            ]
        ]
        .rename(
            columns={
                "sid": "max_event_sid",
                "name": "max_event_name",
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019": "max_event_loss_rmb_2019",
            }
        )
    )
    city_year = (
        city_event.groupby(["year", "city_code", "city_name", "province"], as_index=False)
        .agg(
            general_hospital_fixed_asset_exposure_value_rmb_2019=(
                "general_hospital_fixed_asset_exposure_value_rmb_2019",
                "first",
            ),
            general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019=(
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019",
                "sum",
            ),
            general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019=(
                "general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019",
                "sum",
            ),
            n_events=("sid", "count"),
            n_events_ge_17p2_city_overlap=("_city_event_ge17p2", "sum"),
        )
        .merge(idx, on=["year", "city_code"], how="left")
    )
    city_year["impact_ratio"] = np.where(
        city_year["general_hospital_fixed_asset_exposure_value_rmb_2019"] > 0,
        city_year["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019"]
        / city_year["general_hospital_fixed_asset_exposure_value_rmb_2019"],
        np.nan,
    )
    event_idx = (
        event_df.sort_values(
            ["season", "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"],
            ascending=[True, False],
        )
        .groupby("season", as_index=False)
        .head(1)[
            [
                "season",
                "sid",
                "name",
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019",
            ]
        ]
        .rename(
            columns={
                "season": "year",
                "sid": "max_event_sid",
                "name": "max_event_name",
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019": "max_event_loss_rmb_2019",
            }
        )
    )
    annual = (
        event_df.groupby("season", as_index=False)
        .agg(
            n_events=("sid", "count"),
            total_general_hospital_fixed_asset_rmb_2019=("total_general_hospital_fixed_asset_rmb_2019", "first"),
            general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019=(
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019",
                "sum",
            ),
            general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019=(
                "general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019",
                "sum",
            ),
            n_loss_events=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2019", lambda s: int((s > TOL).sum())),
            n_zero_loss_events=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2019", lambda s: int((s <= TOL).sum())),
        )
        .rename(columns={"season": "year"})
        .merge(event_idx, on="year", how="left")
    )
    annual["impact_ratio"] = np.where(
        annual["total_general_hospital_fixed_asset_rmb_2019"] > 0,
        annual["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019"]
        / annual["total_general_hospital_fixed_asset_rmb_2019"],
        np.nan,
    )
    total_modeled = float(event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"].sum())
    total_freq = float(event_df["general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019"].sum())
    max_annual = annual.sort_values("general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019", ascending=False).iloc[0]
    max_event = event_df.sort_values("general_hospital_fixed_asset_modeled_direct_loss_rmb_2019", ascending=False).iloc[0]
    max_city = (
        city_year.groupby(["city_code", "city_name", "province"], as_index=False)
        .agg(
            cumulative_loss=("general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019", "sum"),
            frequency_weighted_loss=("general_hospital_fixed_asset_frequency_weighted_loss_rmb_2019", "sum"),
        )
        .sort_values("cumulative_loss", ascending=False)
        .iloc[0]
    )
    overall = pd.DataFrame(
        [
            {
                "period": "2015-2024",
                "n_years": 10,
                "n_events": int(len(event_df)),
                "total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2019": total_modeled,
                "ten_year_mean_annual_loss_rmb_2019": total_modeled / 10.0,
                "total_frequency_weighted_loss_rmb_2019": total_freq,
                "max_annual_loss_rmb_2019": float(max_annual["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019"]),
                "max_annual_loss_year": int(max_annual["year"]),
                "max_event_loss_rmb_2019": float(max_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"]),
                "max_event_sid": str(max_event["sid"]),
                "max_event_name": str(max_event["name"]),
                "max_cumulative_loss_city_code": str(max_city["city_code"]),
                "max_cumulative_loss_city_name": str(max_city["city_name"]),
                "max_cumulative_loss_city_province": str(max_city["province"]),
                "max_cumulative_loss_city_rmb_2019": float(max_city["cumulative_loss"]),
                "impact_function_id": impf_id,
                "impact_function_name": impf_name,
                "hazard_file": str(H08_HAZARD.relative_to(ROOT)),
                "exposure_source": str(GH_ASSET_GRID_2019_OUT.relative_to(ROOT)),
                "price_basis": "2019 constant RMB",
                "loss_interpretation": "general_hospital_fixed_asset_potential_direct_loss_proxy",
            }
        ]
    )
    return city_year, annual, overall


def build_impact_qa(
    sample: pd.DataFrame,
    grid19: pd.DataFrame,
    city19: pd.DataFrame,
    event_meta: pd.DataFrame,
    event_df: pd.DataFrame,
    city_event: pd.DataFrame,
    city_year: pd.DataFrame,
    annual: pd.DataFrame,
    overall: pd.DataFrame,
) -> pd.DataFrame:
    rows: dict[str, object] = {
        "h08_event_count": len(event_df),
        "h08_event_count_is_284": len(event_df) == 284,
        "health_asset_exposure_year_min": int(grid19["year"].min()),
        "health_asset_exposure_year_max": int(grid19["year"].max()),
        "health_asset_exposure_years_are_2015_2024": sorted(grid19["year"].unique().tolist()) == YEARS,
        "event_level_rows": len(event_df),
        "event_level_rows_is_284": len(event_df) == 284,
        "city_event_rows": len(city_event),
        "city_event_rows_is_14768": len(city_event) == 284 * 52,
        "city_year_rows": len(city_year),
        "city_year_rows_is_520": len(city_year) == 520,
        "city_period_rows": city_year["city_code"].nunique(),
        "city_period_rows_is_52": city_year["city_code"].nunique() == 52,
        "city_code_set_matches_city_sample_52": set(city_year["city_code"]) == set(sample["city_code"]),
        "no_missing_city_code_year_centroid_id": not grid19[["city_code", "year", "centroid_id"]].isna().any().any(),
        "price_basis": "2019 constant RMB",
        "price_basis_is_2019_constant_rmb": bool(event_df["price_basis"].eq("2019 constant RMB").all()),
        "impact_loss_non_negative": bool(
            (event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"] >= -TOL).all()
            and (city_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"] >= -TOL).all()
        ),
    }
    zero_sids = set(event_meta.loc[event_meta["max_wind_mps_max"].fillna(0).eq(0), "sid"].astype(str))
    zero_loss = float(
        event_df.loc[
            event_df["sid"].astype(str).isin(zero_sids),
            "general_hospital_fixed_asset_modeled_direct_loss_rmb_2019",
        ]
        .abs()
        .max()
    )
    rows["all_zero_events_zero_loss"] = zero_loss <= MONEY_TOL
    rows["all_zero_event_count"] = len(zero_sids)
    rows["all_zero_events_max_abs_loss"] = zero_loss
    city_event_sum = city_event.groupby("sid")["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"].sum()
    event_sum = event_df.set_index("sid")["general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"]
    ce_err = float((city_event_sum - event_sum).abs().max())
    rows["city_event_aggregation_equals_event_level"] = ce_err <= MONEY_TOL
    rows["city_event_to_event_max_abs_error"] = ce_err
    cy_sum = city_year.groupby("year")["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019"].sum()
    annual_sum = annual.set_index("year")["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019"]
    cy_err = float((cy_sum - annual_sum).abs().max())
    rows["city_year_event_sum_equals_city_event"] = cy_err <= MONEY_TOL
    rows["city_year_to_annual_max_abs_error"] = cy_err
    grid_sum = grid19.groupby(["year", "city_code"])["general_hospital_fixed_asset_rmb_2019_grid"].sum()
    city_sum = city19.set_index(["year", "city_code"])["general_hospital_fixed_asset_rmb_2019"]
    conservation_err = float((grid_sum - city_sum).abs().max())
    rows["fixed_asset_conservation_pass"] = conservation_err <= MONEY_TOL
    rows["fixed_asset_conservation_max_abs_error"] = conservation_err
    overall_err = abs(
        float(annual["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2019"].sum())
        - float(overall["total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"].iloc[0])
    )
    rows["annual_summary_sums_equal_overall"] = overall_err <= MONEY_TOL
    rows["annual_to_overall_max_abs_error"] = overall_err
    pass_cols = [
        "h08_event_count_is_284",
        "health_asset_exposure_years_are_2015_2024",
        "event_level_rows_is_284",
        "city_event_rows_is_14768",
        "city_year_rows_is_520",
        "city_period_rows_is_52",
        "city_code_set_matches_city_sample_52",
        "no_missing_city_code_year_centroid_id",
        "price_basis_is_2019_constant_rmb",
        "impact_loss_non_negative",
        "all_zero_events_zero_loss",
        "city_event_aggregation_equals_event_level",
        "city_year_event_sum_equals_city_event",
        "fixed_asset_conservation_pass",
        "annual_summary_sums_equal_overall",
    ]
    rows["no_negative"] = rows["impact_loss_non_negative"]
    rows["threshold_monotonicity_pass"] = "not_applicable_for_impact_loss"
    rows["qa_flag"] = "pass" if all(bool(rows[col]) for col in pass_cols) else "fail"
    return pd.DataFrame([rows])


def main() -> None:
    check_outputs_do_not_exist()
    sample = read_city_sample()
    factors = read_macro_factors()
    price_audit = build_price_audit(factors)
    if price_audit.loc[price_audit["item"].eq("loss_calculation_gate"), "status"].iloc[0] != "pass":
        write_csv(price_audit, PRICE_AUDIT_OUT)
        raise RuntimeError("Price conversion gate failed; stopping before exposure/impact.")

    city_nominal = read_general_hospital_city(sample)
    grid_nominal = read_general_hospital_grid(sample)
    city19, asset_grid19 = build_constant_price_tables(city_nominal, grid_nominal, factors)

    hazard, event_meta = load_hazard_and_events()
    supply_grid, _, wind = attach_centroid_positions(grid_nominal, hazard)
    asset_grid19_for_calc, _, wind_asset = attach_centroid_positions(asset_grid19, hazard)
    if wind.shape != wind_asset.shape or not np.array_equal(wind, wind_asset):
        raise RuntimeError("Supply and asset centroid wind slices differ unexpectedly.")

    supply_event, supply_city_event, supply_city_year, supply_city_period = build_threshold_tables(
        sample,
        supply_grid,
        event_meta,
        wind,
        metrics={
            "general_hospital_beds": "general_hospital_beds_grid",
            "general_hospital_physicians": "general_hospital_physicians_grid",
        },
        total_names={
            "general_hospital_beds": "total_general_hospital_beds",
            "general_hospital_physicians": "total_general_hospital_physicians",
        },
    )
    asset_event, asset_city_event, asset_city_year, asset_city_period = build_threshold_tables(
        sample,
        asset_grid19_for_calc,
        event_meta,
        wind_asset,
        metrics={
            "general_hospital_fixed_asset": "general_hospital_fixed_asset_rmb_2019_grid",
        },
        total_names={
            "general_hospital_fixed_asset": "total_general_hospital_fixed_asset_rmb_2019",
        },
    )
    asset_event["price_basis"] = "2019 constant RMB"
    asset_city_event["price_basis"] = "2019 constant RMB"
    asset_city_year["price_basis"] = "2019 constant RMB"
    asset_city_period["price_basis"] = "2019 constant RMB"

    supply_qa = build_threshold_qa(
        sample,
        supply_grid,
        event_meta,
        supply_event,
        supply_city_event,
        supply_city_year,
        supply_city_period,
        ["general_hospital_beds", "general_hospital_physicians"],
        is_asset=False,
    )
    asset_exposure_qa = build_threshold_qa(
        sample,
        asset_grid19_for_calc,
        event_meta,
        asset_event,
        asset_city_event,
        asset_city_year,
        asset_city_period,
        ["general_hospital_fixed_asset"],
        is_asset=True,
        city19=city19,
    )

    impf_set, impf_id, impf_name = load_wp3_impact_function()
    impact_event_parts: list[pd.DataFrame] = []
    impact_city_event_parts: list[pd.DataFrame] = []
    for year in YEARS:
        event_y, city_event_y = process_impact_year(
            year, hazard, event_meta, asset_grid19, city19, impf_set, impf_id, impf_name
        )
        impact_event_parts.append(event_y)
        impact_city_event_parts.append(city_event_y)
    impact_event = pd.concat(impact_event_parts, ignore_index=True)
    impact_city_event = pd.concat(impact_city_event_parts, ignore_index=True)
    impact_city_year, impact_annual, impact_overall = build_impact_summaries(
        impact_event, impact_city_event, impf_id, impf_name
    )
    impact_qa = build_impact_qa(
        sample,
        asset_grid19,
        city19,
        event_meta,
        impact_event,
        impact_city_event,
        impact_city_year,
        impact_annual,
        impact_overall,
    )

    if not (
        supply_qa["qa_flag"].iloc[0] == "pass"
        and asset_exposure_qa["qa_flag"].iloc[0] == "pass"
        and impact_qa["qa_flag"].iloc[0] == "pass"
    ):
        raise RuntimeError("QA failed before writing formal outputs.")

    write_csv(price_audit, PRICE_AUDIT_OUT)
    write_csv(city19, GH_CITY_2019_OUT)
    GH_ASSET_GRID_2019_OUT.parent.mkdir(parents=True, exist_ok=True)
    asset_grid19.to_parquet(GH_ASSET_GRID_2019_OUT, index=False)

    SUPPLY_H08_DIR.mkdir(parents=True, exist_ok=True)
    supply_event.to_parquet(SUPPLY_EVENT_OUT, index=False)
    supply_city_event.to_parquet(SUPPLY_CITY_EVENT_OUT, index=False)
    write_csv(supply_city_year, SUPPLY_CITY_YEAR_OUT)
    write_csv(supply_city_period, SUPPLY_CITY_PERIOD_OUT)

    ASSET_EXPOSURE_H08_DIR.mkdir(parents=True, exist_ok=True)
    asset_event.to_parquet(ASSET_EXPOSURE_EVENT_OUT, index=False)
    asset_city_event.to_parquet(ASSET_EXPOSURE_CITY_EVENT_OUT, index=False)
    write_csv(asset_city_year, ASSET_EXPOSURE_CITY_YEAR_OUT)
    write_csv(asset_city_period, ASSET_EXPOSURE_CITY_PERIOD_OUT)

    IMPACT_H08_DIR.mkdir(parents=True, exist_ok=True)
    impact_event.to_parquet(IMPACT_EVENT_OUT, index=False)
    impact_city_event.to_parquet(IMPACT_CITY_EVENT_OUT, index=False)
    write_csv(impact_city_year, IMPACT_CITY_YEAR_OUT)
    write_csv(impact_annual, IMPACT_ANNUAL_OUT)
    write_csv(impact_overall, IMPACT_OVERALL_OUT)

    write_csv(supply_qa, SUPPLY_QA_OUT)
    write_csv(asset_exposure_qa, ASSET_EXPOSURE_QA_OUT)
    write_csv(impact_qa, IMPACT_QA_OUT)

    summary = {
        "supply_event_rows": len(supply_event),
        "supply_city_event_rows": len(supply_city_event),
        "supply_city_year_rows": len(supply_city_year),
        "supply_city_period_rows": len(supply_city_period),
        "asset_exposure_event_rows": len(asset_event),
        "impact_event_rows": len(impact_event),
        "impact_city_event_rows": len(impact_city_event),
        "impact_city_year_rows": len(impact_city_year),
        "total_loss_rmb_2019": float(
            impact_overall["total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2019"].iloc[0]
        ),
        "mean_annual_loss_rmb_2019": float(impact_overall["ten_year_mean_annual_loss_rmb_2019"].iloc[0]),
        "qa": "pass",
    }
    print(pd.Series(summary).to_json(force_ascii=False, indent=2))


if __name__ == "__main__":
    main()
