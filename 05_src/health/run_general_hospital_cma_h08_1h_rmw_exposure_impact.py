#!/usr/bin/env python3
"""Run general-hospital exposure and fixed-asset impact with CMA 1h H08 hazard and 2020 prices."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = ROOT / "05_src/paper_pipeline"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))
from common.impact_curve import (  # noqa: E402
    WP3_CURVE_SHA256,
    WP3_IMPACT_FUNCTION_ID,
    validate_wp3_impact_function,
)

CLIMADA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_CLIMADA_ROOT",
        ROOT / "external_code/China_TC_Risk",
    )
)
sys.path.insert(0, str(CLIMADA_ROOT / "climada_python"))
sys.path.insert(0, str(CLIMADA_ROOT / "climada_petals"))
sys.path.insert(0, str(ROOT / "05_src/hazard"))
import climada_hdf5_compat  # noqa  读旧 .h5 兼容补丁(geometry.x/y 重建 centroids)
BASE_SCRIPT = ROOT / "05_src/health/run_general_hospital_h08_exposure_impact.py"
SCALE_2019_TO_2020 = 1.0053000081660461

H08_HAZARD = (
    ROOT
    / "04_model/hazard/cma_best_track_h08_1h_maxwind_rmw/climada_hazard/"
    "tc_cma_best_track_h08_1h_rmw_2015_2024_wp_0p01.h5"
)
EVENTS_CSV = ROOT / "03_clean/hazard/tc_events_cma_best_track_1h_2015_2024_wp.csv"

CLEAN_CITY_2020 = ROOT / "03_clean/city_panel/general_hospital_supply_asset_2015_2024_constant2020.csv"
GH_CITY_2020_OUT = ROOT / "04_model/exposure_health_assets_cma_h08_1h_rmw_constant2020/general_hospital_supply_asset_2015_2024_constant2020.csv"
GH_ASSET_GRID_2020_OUT = (
    ROOT
    / "04_model/exposure_health_assets/"
    "general_hospital_fixed_asset_exposure_grid_52cities_2015_2024_constant2020.parquet"
)

SUPPLY_DIR = ROOT / "04_model/exposure_health_general_hospital_cma_h08_1h_rmw"
SUPPLY_EVENT_OUT = SUPPLY_DIR / "general_hospital_supply_exposure_event_2015_2024.parquet"
SUPPLY_CITY_EVENT_OUT = SUPPLY_DIR / "general_hospital_supply_exposure_city_event_2015_2024.parquet"
SUPPLY_CITY_YEAR_OUT = SUPPLY_DIR / "general_hospital_supply_exposure_city_year_2015_2024.csv"
SUPPLY_CITY_PERIOD_OUT = SUPPLY_DIR / "general_hospital_supply_exposure_city_period_2015_2024.csv"

ASSET_EXPOSURE_DIR = ROOT / "04_model/exposure_health_assets_cma_h08_1h_rmw_constant2020"
ASSET_EXPOSURE_EVENT_OUT = ASSET_EXPOSURE_DIR / "general_hospital_fixed_asset_exposure_event_2015_2024_rmb_2020.parquet"
ASSET_EXPOSURE_CITY_EVENT_OUT = ASSET_EXPOSURE_DIR / "general_hospital_fixed_asset_exposure_city_event_2015_2024_rmb_2020.parquet"
ASSET_EXPOSURE_CITY_YEAR_OUT = ASSET_EXPOSURE_DIR / "general_hospital_fixed_asset_exposure_city_year_2015_2024_rmb_2020.csv"
ASSET_EXPOSURE_CITY_PERIOD_OUT = ASSET_EXPOSURE_DIR / "general_hospital_fixed_asset_exposure_city_period_2015_2024_rmb_2020.csv"

IMPACT_DIR = ROOT / "04_model/impact/health_assets_cma_h08_1h_rmw_constant2020"
IMPACT_EVENT_OUT = IMPACT_DIR / "general_hospital_fixed_asset_impact_event_2015_2024_rmb_2020.parquet"
IMPACT_CITY_EVENT_OUT = IMPACT_DIR / "general_hospital_fixed_asset_impact_city_event_2015_2024_rmb_2020.parquet"
IMPACT_CITY_YEAR_OUT = IMPACT_DIR / "general_hospital_fixed_asset_impact_city_year_2015_2024_rmb_2020.csv"
IMPACT_ANNUAL_OUT = IMPACT_DIR / "general_hospital_fixed_asset_impact_annual_summary_2015_2024_rmb_2020.csv"
IMPACT_OVERALL_OUT = IMPACT_DIR / "general_hospital_fixed_asset_impact_overall_summary_2015_2024_rmb_2020.csv"

OUTPUTS = [
    GH_CITY_2020_OUT,
    CLEAN_CITY_2020,
    GH_ASSET_GRID_2020_OUT,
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
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_base_module():
    spec = importlib.util.spec_from_file_location("general_hospital_h08_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_outputs(overwrite: bool) -> None:
    existing = [str(path) for path in OUTPUTS if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Refusing to overwrite existing CMA 1h constant2020 outputs:\n" + "\n".join(existing))


def read_macro_factors_2020(base) -> pd.DataFrame:
    macro = pd.read_csv(base.MACRO_ASSET_INPUTS)
    base.require_columns(
        macro,
        {"year", "gdp_deflator", "fixed_price_base_year", "source_deflator"},
        "macro_asset_inputs_2015_2024.csv",
    )
    macro["year"] = macro["year"].astype(int)
    if sorted(macro["year"].unique().tolist()) != base.YEARS:
        raise ValueError("macro_asset_inputs_2015_2024.csv does not cover 2015-2024")
    if macro["gdp_deflator"].isna().any() or (macro["gdp_deflator"] <= 0).any():
        raise ValueError("GDP deflator is missing or non-positive")
    base_deflator = float(macro.loc[macro["year"].eq(2020), "gdp_deflator"].iloc[0])
    out = macro[["year", "gdp_deflator", "fixed_price_base_year", "source_deflator"]].copy()
    out["price_conversion_factor_to_2020"] = base_deflator / out["gdp_deflator"].astype(float)
    out["price_basis"] = "2020 constant RMB"
    out["price_conversion_source"] = (
        "WDI NY.GDP.DEFL.ZS GDP deflator; factor = gdp_deflator_2020 / gdp_deflator_year; "
        + out["source_deflator"].astype(str)
    )
    return out


def build_constant2020_tables(base, city: pd.DataFrame, grid: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    factor_cols = ["year", "price_conversion_factor_to_2020", "price_basis", "price_conversion_source"]
    city20 = city.merge(factors[factor_cols], on="year", how="left")
    grid20 = grid.merge(factors[factor_cols], on="year", how="left")
    if city20["price_conversion_factor_to_2020"].isna().any() or grid20["price_conversion_factor_to_2020"].isna().any():
        raise ValueError("2020 price conversion factor join failed")

    city20["general_hospital_fixed_asset_rmb_nominal"] = city20["general_hospital_fixed_asset_rmb"]
    city20["general_hospital_fixed_asset_rmb_2020"] = (
        city20["general_hospital_fixed_asset_rmb_nominal"]
        * city20["price_conversion_factor_to_2020"]
    )
    city20["qa_flag"] = np.where(
        city20[
            [
                "general_hospital_beds_est",
                "general_hospital_physicians_est",
                "general_hospital_fixed_asset_rmb_nominal",
                "general_hospital_fixed_asset_rmb_2020",
            ]
        ].ge(-base.TOL).all(axis=1),
        "pass",
        "fail",
    )
    city20_out = city20[
        [
            "year",
            "city_code",
            "province",
            "city_name",
            "general_hospital_beds_est",
            "general_hospital_physicians_est",
            "general_hospital_fixed_asset_rmb_nominal",
            "price_conversion_factor_to_2020",
            "general_hospital_fixed_asset_rmb_2020",
            "price_basis",
            "price_conversion_source",
            "qa_flag",
        ]
    ].copy()

    grid20["general_hospital_fixed_asset_rmb_2020_grid"] = (
        grid20["general_hospital_fixed_asset_rmb_grid"]
        * grid20["price_conversion_factor_to_2020"]
    )
    grid20["price_basis"] = "2020 constant RMB"
    grid20_out = grid20[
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
            "general_hospital_fixed_asset_rmb_2020_grid",
            "asset_scope",
            "price_basis",
            "allocation_method",
        ]
    ].copy()

    city_sum = city20_out.set_index(["year", "city_code"])["general_hospital_fixed_asset_rmb_2020"]
    grid_sum = grid20_out.groupby(["year", "city_code"])["general_hospital_fixed_asset_rmb_2020_grid"].sum()
    max_err = float((city_sum - grid_sum).abs().max())
    if max_err > base.MONEY_TOL:
        raise ValueError(f"2020 constant-price grid-city asset conservation failed: max_err={max_err}")
    if city20_out["qa_flag"].ne("pass").any() or (grid20_out["general_hospital_fixed_asset_rmb_2020_grid"] < -base.TOL).any():
        raise ValueError("2020 constant-price tables contain failing rows or negative grid values")
    return city20_out, grid20_out


def check_2019_to_2020_scaling(base, city20: pd.DataFrame, grid20: pd.DataFrame) -> float:
    city19 = pd.read_csv(ROOT / "03_clean/city_panel/general_hospital_supply_asset_2015_2024_constant2019.csv", dtype={"city_code": str})
    grid19 = pd.read_parquet(
        ROOT / "04_model/exposure_health_assets/general_hospital_fixed_asset_exposure_grid_52cities_2015_2024_constant2019.parquet"
    )
    scale = SCALE_2019_TO_2020
    city_cmp = city20.merge(city19[["year", "city_code", "general_hospital_fixed_asset_rmb_2019"]], on=["year", "city_code"])
    city_abs = (city_cmp["general_hospital_fixed_asset_rmb_2020"] - city_cmp["general_hospital_fixed_asset_rmb_2019"] * scale).abs()
    city_err = float(city_abs.max())
    city_rel = float((city_abs / city_cmp["general_hospital_fixed_asset_rmb_2020"].abs().clip(lower=1.0)).max())
    grid_cmp = grid20.merge(grid19[["year", "city_code", "centroid_id", "general_hospital_fixed_asset_rmb_2019_grid"]], on=["year", "city_code", "centroid_id"])
    grid_abs = (grid_cmp["general_hospital_fixed_asset_rmb_2020_grid"] - grid_cmp["general_hospital_fixed_asset_rmb_2019_grid"] * scale).abs()
    grid_err = float(grid_abs.max())
    grid_rel = float((grid_abs / grid_cmp["general_hospital_fixed_asset_rmb_2020_grid"].abs().clip(lower=1.0)).max())
    if (city_err > 1_000.0 and city_rel > 1e-10) or (grid_err > 1_000.0 and grid_rel > 1e-10):
        raise ValueError(
            "2019-to-2020 scaling cross-check failed: "
            f"city_err={city_err}, city_rel={city_rel}, grid_err={grid_err}, grid_rel={grid_rel}"
        )
    return scale


def exposures_for_impact_2020(base, year: int, grid20: pd.DataFrame, impf_id: int, hazard) -> object:
    exp_df = grid20.loc[grid20["year"].eq(year)].copy().reset_index(drop=True)
    exp_df["value"] = exp_df["general_hospital_fixed_asset_rmb_2020_grid"]
    exp_df["impf_TC"] = impf_id
    exp_df["centr_TC"] = exp_df["centroid_id"].astype("int64") - 1
    exp_df["latitude"] = exp_df["lat"]
    exp_df["longitude"] = exp_df["lon"]
    if exp_df["value"].isna().any() or (exp_df["value"] < -base.TOL).any():
        raise RuntimeError(f"{year}: impact exposure contains missing or negative values")
    if exp_df["centr_TC"].min() < 0 or exp_df["centr_TC"].max() >= hazard.centroids.size:
        raise RuntimeError(f"{year}: exposure centroid index outside hazard range")
    haz_lat = hazard.centroids.lat[exp_df["centr_TC"].to_numpy(dtype="int64")]
    haz_lon = hazard.centroids.lon[exp_df["centr_TC"].to_numpy(dtype="int64")]
    if (
        np.max(np.abs(haz_lat - exp_df["lat"].to_numpy(dtype="float64"))) > base.COORD_TOL
        or np.max(np.abs(haz_lon - exp_df["lon"].to_numpy(dtype="float64"))) > base.COORD_TOL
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
    exp = base.Exposures(exp_df[cols].copy())
    exp.value_unit = "2020 constant RMB yuan"
    exp.ref_year = year
    exp.check()
    return exp


def process_impact_year_2020(base, year: int, hazard, event_meta: pd.DataFrame, grid20: pd.DataFrame, city20: pd.DataFrame, impf_set, impf_id: int, impf_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    exp = exposures_for_impact_2020(base, year, grid20, impf_id, hazard)
    hazard_sub, meta = base.hazard_subset_for_year(year, hazard, event_meta)
    ordered_sids = [str(sid) for sid in hazard_sub.event_name]
    meta = meta.set_index("sid").loc[ordered_sids].reset_index()
    impact = base.ImpactCalc(exp, impf_set, hazard_sub).impact(save_mat=True, assign_centroids=False)
    at_event = np.asarray(impact.at_event, dtype="float64")
    frequency = np.asarray(hazard_sub.frequency, dtype="float64")
    exp_gdf = exp.gdf.copy().reset_index(drop=True)
    exposure_total = float(exp_gdf["value"].sum())
    city_total = float(city20.loc[city20["year"].eq(year), "general_hospital_fixed_asset_rmb_2020"].sum())
    if abs(exposure_total - city_total) > base.MONEY_TOL:
        raise RuntimeError(f"{year}: impact exposure total {exposure_total} != city total {city_total}")
    event_df = pd.DataFrame(
        {
            "sid": ordered_sids,
            "general_hospital_fixed_asset_modeled_direct_loss_rmb_2020": at_event,
            "event_frequency": frequency,
        }
    )
    event_df["general_hospital_fixed_asset_frequency_weighted_loss_rmb_2020"] = (
        event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"] * event_df["event_frequency"]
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
    event_df["total_general_hospital_fixed_asset_rmb_2020"] = exposure_total
    event_df["impact_function_id"] = impf_id
    event_df["impact_function_name"] = impf_name
    event_df["exposure_year"] = year
    event_df["hazard_file"] = str(H08_HAZARD.relative_to(ROOT))
    event_df["exposure_source"] = str(GH_ASSET_GRID_2020_OUT.relative_to(ROOT))
    event_df["loss_interpretation"] = "general_hospital_fixed_asset_potential_direct_loss_proxy"
    event_df["price_basis"] = "2020 constant RMB"

    imp_mat = impact.imp_mat
    if imp_mat is None:
        raise RuntimeError(f"{year}: impact matrix missing")
    city_event_parts: list[pd.DataFrame] = []
    for (yr, city_code, city_name, province), group in exp_gdf.groupby(["year", "city_code", "city_name", "province"], sort=True):
        idx = group.index.to_numpy(dtype="int64")
        city_loss = np.asarray(imp_mat[:, idx].sum(axis=1)).ravel().astype("float64")
        city_hazard = hazard_sub.intensity[:, exp_gdf.loc[idx, "centr_TC"].to_numpy(dtype="int64")]
        row_max = city_hazard.max(axis=1)
        row_max = np.asarray(row_max.toarray()).ravel() if hasattr(row_max, "toarray") else np.asarray(row_max).ravel()
        part = pd.DataFrame(
            {
                "year": int(yr),
                "city_code": city_code,
                "city_name": city_name,
                "province": province,
                "sid": ordered_sids,
                "general_hospital_fixed_asset_modeled_direct_loss_rmb_2020": city_loss,
                "event_frequency": frequency,
                "n_exposure_points": len(group),
                "_city_event_ge17p2": row_max >= 17.2,
            }
        )
        part["general_hospital_fixed_asset_exposure_value_rmb_2020"] = float(group["value"].sum())
        city_event_parts.append(part)
    city_event = pd.concat(city_event_parts, ignore_index=True)
    city_event["general_hospital_fixed_asset_frequency_weighted_loss_rmb_2020"] = (
        city_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"] * city_event["event_frequency"]
    )
    city_event["impact_ratio"] = np.where(
        city_event["general_hospital_fixed_asset_exposure_value_rmb_2020"] > 0,
        city_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"]
        / city_event["general_hospital_fixed_asset_exposure_value_rmb_2020"],
        0.0,
    )
    if event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].min() < -base.TOL:
        raise RuntimeError(f"{year}: negative event loss")
    if city_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].min() < -base.TOL:
        raise RuntimeError(f"{year}: negative city-event loss")
    return event_df, city_event


def build_impact_summaries_2020(base, event_df: pd.DataFrame, city_event: pd.DataFrame, impf_id: int, impf_name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    city_year = (
        city_event.groupby(["year", "city_code", "city_name", "province"], as_index=False)
        .agg(
            general_hospital_fixed_asset_exposure_value_rmb_2020=("general_hospital_fixed_asset_exposure_value_rmb_2020", "first"),
            general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", "sum"),
            general_hospital_fixed_asset_frequency_weighted_loss_rmb_2020=("general_hospital_fixed_asset_frequency_weighted_loss_rmb_2020", "sum"),
            max_event_loss_rmb_2020=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", "max"),
            n_loss_events=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", lambda s: int((s > base.TOL).sum())),
        )
        .sort_values(["year", "city_code"])
    )
    city_year["impact_ratio"] = np.where(
        city_year["general_hospital_fixed_asset_exposure_value_rmb_2020"] > 0,
        city_year["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020"]
        / city_year["general_hospital_fixed_asset_exposure_value_rmb_2020"],
        0.0,
    )

    annual = (
        event_df.groupby("season", as_index=False)
        .agg(
            n_events=("sid", "count"),
            total_general_hospital_fixed_asset_rmb_2020=("total_general_hospital_fixed_asset_rmb_2020", "first"),
            general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", "sum"),
            general_hospital_fixed_asset_frequency_weighted_loss_rmb_2020=("general_hospital_fixed_asset_frequency_weighted_loss_rmb_2020", "sum"),
            max_event_loss_rmb_2020=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", "max"),
            n_loss_events=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", lambda s: int((s > base.TOL).sum())),
            n_zero_loss_events=("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", lambda s: int((s <= base.TOL).sum())),
        )
        .rename(columns={"season": "year"})
        .sort_values("year")
    )
    annual["impact_ratio"] = np.where(
        annual["total_general_hospital_fixed_asset_rmb_2020"] > 0,
        annual["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020"]
        / annual["total_general_hospital_fixed_asset_rmb_2020"],
        0.0,
    )

    total_modeled = float(event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].sum())
    total_freq = float(event_df["general_hospital_fixed_asset_frequency_weighted_loss_rmb_2020"].sum())
    max_annual = annual.sort_values("general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020", ascending=False).iloc[0]
    max_event = event_df.sort_values("general_hospital_fixed_asset_modeled_direct_loss_rmb_2020", ascending=False).iloc[0]
    city_period = (
        city_year.groupby(["city_code", "city_name", "province"], as_index=False)
        .agg(cumulative_loss=("general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020", "sum"))
        .sort_values("cumulative_loss", ascending=False)
    )
    max_city = city_period.iloc[0]
    overall = pd.DataFrame(
        [
            {
                "period": "2015-2024",
                "n_years": 10,
                "n_events": len(event_df),
                "total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2020": total_modeled,
                "ten_year_mean_annual_loss_rmb_2020": total_modeled / 10.0,
                "total_frequency_weighted_loss_rmb_2020": total_freq,
                "max_annual_loss_rmb_2020": float(max_annual["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020"]),
                "max_annual_loss_year": int(max_annual["year"]),
                "max_event_loss_rmb_2020": float(max_event["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"]),
                "max_event_sid": str(max_event["sid"]),
                "max_event_name": str(max_event["name"]),
                "max_cumulative_loss_city_code": str(max_city["city_code"]),
                "max_cumulative_loss_city_name": str(max_city["city_name"]),
                "max_cumulative_loss_city_province": str(max_city["province"]),
                "max_cumulative_loss_city_rmb_2020": float(max_city["cumulative_loss"]),
                "impact_function_id": impf_id,
                "impact_function_name": impf_name,
                "hazard_file": str(H08_HAZARD.relative_to(ROOT)),
                "exposure_source": str(GH_ASSET_GRID_2020_OUT.relative_to(ROOT)),
                "price_basis": "2020 constant RMB",
                "loss_interpretation": "general_hospital_fixed_asset_potential_direct_loss_proxy",
            }
        ]
    )
    return city_year, annual, overall


def check_impact_qa_2020(base, grid20: pd.DataFrame, city20: pd.DataFrame, event_df: pd.DataFrame, city_event: pd.DataFrame, city_year: pd.DataFrame, annual: pd.DataFrame, overall: pd.DataFrame) -> None:
    if event_df["price_basis"].ne("2020 constant RMB").any():
        raise RuntimeError("impact event price basis is not consistently 2020")
    if event_df["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].min() < -base.TOL:
        raise RuntimeError("negative event loss")
    city_event_sum = city_event.groupby("sid")["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].sum()
    event_sum = event_df.set_index("sid")["general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"]
    if float((city_event_sum - event_sum).abs().max()) > base.MONEY_TOL:
        raise RuntimeError("city-event losses do not aggregate to event losses")
    cy_sum = city_year.groupby("year")["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020"].sum()
    annual_sum = annual.set_index("year")["general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020"]
    if float((cy_sum - annual_sum).abs().max()) > base.MONEY_TOL:
        raise RuntimeError("city-year losses do not aggregate to annual losses")
    if abs(float(annual_sum.sum()) - float(overall["total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].iloc[0])) > base.MONEY_TOL:
        raise RuntimeError("annual losses do not aggregate to overall loss")
    grid_sum = grid20.groupby(["year", "city_code"])["general_hospital_fixed_asset_rmb_2020_grid"].sum()
    city_sum = city20.set_index(["year", "city_code"])["general_hospital_fixed_asset_rmb_2020"]
    if float((grid_sum - city_sum).abs().max()) > base.MONEY_TOL:
        raise RuntimeError("grid 2020 assets do not conserve city 2020 assets")


def main() -> None:
    args = parse_args()
    for path in [H08_HAZARD, EVENTS_CSV]:
        if not path.exists():
            raise FileNotFoundError(path)
    check_outputs(args.overwrite)

    base = load_base_module()
    base.H08_HAZARD = H08_HAZARD
    base.EVENTS_CSV = EVENTS_CSV

    # Compatibility path for CLIMADA releases without
    # get_impf_id_regions_per_countries. Fail closed on id, name, unit and the
    # full calibrated curve rather than taking the first name match.
    def _load_wp3_impact_function():
        impf_set = base.ImpfSetTropCyclone.from_calibrated_regional_ImpfSet(calibration_approach="TDR")
        impf_set.check()
        funcs = impf_set.get_func()["TC"]
        if WP3_IMPACT_FUNCTION_ID not in funcs:
            raise RuntimeError(
                "Missing calibrated WP3 id 8 impact function: "
                + str([(i, fn.name) for i, fn in funcs.items()])
            )
        impf_id = WP3_IMPACT_FUNCTION_ID
        func = funcs[impf_id]
        validate_wp3_impact_function(func, impf_id)
        _ = base.ImpfTropCyclone.from_emanuel_usa()
        return impf_set, int(impf_id), func.name
    base.load_wp3_impact_function = _load_wp3_impact_function

    sample = base.read_city_sample()
    factors = read_macro_factors_2020(base)
    city_nominal = base.read_general_hospital_city(sample)
    grid_nominal = base.read_general_hospital_grid(sample)
    city20, asset_grid20 = build_constant2020_tables(base, city_nominal, grid_nominal, factors)
    scale = check_2019_to_2020_scaling(base, city20, asset_grid20)

    hazard, event_meta = base.load_hazard_and_events()
    supply_grid, _, wind = base.attach_centroid_positions(grid_nominal, hazard)
    asset_grid20_for_calc, _, wind_asset = base.attach_centroid_positions(asset_grid20, hazard)
    if wind.shape != wind_asset.shape or not np.array_equal(wind, wind_asset):
        raise RuntimeError("Supply and asset centroid wind slices differ unexpectedly.")

    supply_event, supply_city_event, supply_city_year, supply_city_period = base.build_threshold_tables(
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
    asset_event, asset_city_event, asset_city_year, asset_city_period = base.build_threshold_tables(
        sample,
        asset_grid20_for_calc,
        event_meta,
        wind_asset,
        metrics={"general_hospital_fixed_asset": "general_hospital_fixed_asset_rmb_2020_grid"},
        total_names={"general_hospital_fixed_asset": "total_general_hospital_fixed_asset_rmb_2020"},
    )
    for frame in [asset_event, asset_city_event, asset_city_year, asset_city_period]:
        frame["price_basis"] = "2020 constant RMB"

    supply_qa = base.build_threshold_qa(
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
    if supply_qa["qa_flag"].iloc[0] != "pass":
        raise RuntimeError("Supply exposure QA failed before writing formal outputs.")

    impf_set, impf_id, impf_name = base.load_wp3_impact_function()
    impact_event_parts: list[pd.DataFrame] = []
    impact_city_event_parts: list[pd.DataFrame] = []
    for year in base.YEARS:
        event_y, city_event_y = process_impact_year_2020(
            base, year, hazard, event_meta, asset_grid20, city20, impf_set, impf_id, impf_name
        )
        impact_event_parts.append(event_y)
        impact_city_event_parts.append(city_event_y)
    impact_event = pd.concat(impact_event_parts, ignore_index=True)
    impact_city_event = pd.concat(impact_city_event_parts, ignore_index=True)
    impact_city_year, impact_annual, impact_overall = build_impact_summaries_2020(base, impact_event, impact_city_event, impf_id, impf_name)
    check_impact_qa_2020(base, asset_grid20, city20, impact_event, impact_city_event, impact_city_year, impact_annual, impact_overall)

    GH_CITY_2020_OUT.parent.mkdir(parents=True, exist_ok=True)
    base.write_csv(city20, GH_CITY_2020_OUT)
    base.write_csv(city20, CLEAN_CITY_2020)
    GH_ASSET_GRID_2020_OUT.parent.mkdir(parents=True, exist_ok=True)
    asset_grid20.to_parquet(GH_ASSET_GRID_2020_OUT, index=False)

    SUPPLY_DIR.mkdir(parents=True, exist_ok=True)
    supply_event.to_parquet(SUPPLY_EVENT_OUT, index=False)
    supply_city_event.to_parquet(SUPPLY_CITY_EVENT_OUT, index=False)
    base.write_csv(supply_city_year, SUPPLY_CITY_YEAR_OUT)
    base.write_csv(supply_city_period, SUPPLY_CITY_PERIOD_OUT)

    ASSET_EXPOSURE_DIR.mkdir(parents=True, exist_ok=True)
    asset_event.to_parquet(ASSET_EXPOSURE_EVENT_OUT, index=False)
    asset_city_event.to_parquet(ASSET_EXPOSURE_CITY_EVENT_OUT, index=False)
    base.write_csv(asset_city_year, ASSET_EXPOSURE_CITY_YEAR_OUT)
    base.write_csv(asset_city_period, ASSET_EXPOSURE_CITY_PERIOD_OUT)

    IMPACT_DIR.mkdir(parents=True, exist_ok=True)
    impact_event.to_parquet(IMPACT_EVENT_OUT, index=False)
    impact_city_event.to_parquet(IMPACT_CITY_EVENT_OUT, index=False)
    base.write_csv(impact_city_year, IMPACT_CITY_YEAR_OUT)
    base.write_csv(impact_annual, IMPACT_ANNUAL_OUT)
    base.write_csv(impact_overall, IMPACT_OVERALL_OUT)

    summary = {
        "scale_2019_to_2020": scale,
        "city20_rows": len(city20),
        "asset_grid20_rows": len(asset_grid20),
        "impact_function_id": impf_id,
        "impact_function_curve_sha256": WP3_CURVE_SHA256,
        "impact_total_loss_rmb_2020": float(impact_overall["total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].iloc[0]),
        "impact_total_loss_100m_rmb_2020": float(impact_overall["total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"].iloc[0]) / 1e8,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
