#!/usr/bin/env python3
"""Build the unique paper-facing data package from the audited result chain.

The package deliberately separates empirical 2015--2024 results from STORM
scenario results.  Implementation-stage names and data-author names are retained
only in provenance metadata, never as paper-table names or scenario identifiers.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import os
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from uuid import uuid4

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (  # noqa: E402
    DRIVER_DECOMPOSITION_DIR,
    FUTURE_CLIMATE_MODELS,
    LOCATION_QUOTIENT_REFERENCE_BAND,
    PAPER_DATA_DIR,
    POPULATION_ASSUMPTION_LABELS,
    PRESENT_CATALOGUE,
    PROJECT_ROOT,
    SCENARIO_CHANGE_DIR,
    SCENARIO_QA_ROOT,
    SCENARIO_IMPACT_DIR,
    T9_DATA_ROOT,
    WIND_THRESHOLDS_MPS,
)
from common.regions import city_region_table  # noqa: E402
from release.validate_paper_data import validate  # noqa: E402


PACKAGE_VERSION = "2026.12.12-1"
MAIN_POPULATION_SOURCE_ID = "zhang_f2m3_city_age_chen_within_city_weights"
BUILD_TIME = datetime.now(timezone.utc).isoformat(timespec="seconds")
VARIABLE_SCHEMA = PIPELINE_ROOT / "schema/variable_schema.csv"

DEFAULT_HISTORICAL_ANALYSIS_DIR = (
    PROJECT_ROOT / "04_model/mismatch/historical_analysis"
)
HIST_EXP_YEAR = (
    PROJECT_ROOT
    / "04_model/exposure_population_cma_h08_1h_rmw/"
    "elderly_population_exposure_city_year_2015_2024.csv"
)
HIST_LOSS_OVERALL = (
    PROJECT_ROOT
    / "04_model/impact/health_assets_cma_h08_1h_rmw_constant2020/"
    "general_hospital_fixed_asset_impact_overall_summary_2015_2024_rmb_2020.csv"
)
HIST_LOSS_ANNUAL = (
    PROJECT_ROOT
    / "04_model/impact/health_assets_cma_h08_1h_rmw_constant2020/"
    "general_hospital_fixed_asset_impact_annual_summary_2015_2024_rmb_2020.csv"
)
HIST_LOSS_EVENT = (
    PROJECT_ROOT
    / "04_model/impact/health_assets_cma_h08_1h_rmw_constant2020/"
    "general_hospital_fixed_asset_impact_event_2015_2024_rmb_2020.parquet"
)
HIST_CITY_PERIOD = DEFAULT_HISTORICAL_ANALYSIS_DIR / "city_period_master.csv"
HIST_DIAGNOSTIC = (
    DEFAULT_HISTORICAL_ANALYSIS_DIR
    / "historical_two_stage_diagnostic_main_5pct.csv"
)
HIST_THRESHOLD = (
    DEFAULT_HISTORICAL_ANALYSIS_DIR
    / "historical_lq_threshold_sensitivity_city.csv"
)
HIST_REGION = (
    DEFAULT_HISTORICAL_ANALYSIS_DIR
    / "regional_lq_historical_three_marine_economic_circles.csv"
)
HIST_REGION_YEAR = (
    DEFAULT_HISTORICAL_ANALYSIS_DIR
    / "regional_historical_annual_metrics.csv"
)
HIST_REGION_TREND = (
    DEFAULT_HISTORICAL_ANALYSIS_DIR
    / "regional_historical_kendall_trends.csv"
)

POP_BASELINE = (
    PROJECT_ROOT
    / "04_model/future_population/population_baseline_2020_city_grid_0p1.parquet"
)
POP_MIDCENTURY = (
    PROJECT_ROOT
    / "04_model/future_population/"
    "population_midcentury_city_grid_0p1.parquet"
)
ASSET_DIR = Path(os.environ.get("CHINA_TC_HEALTH_ASSET_DIR", PROJECT_ROOT / "04_model/future_scenario/resources_2020")).expanduser()
CITY_RESOURCES = Path(os.environ.get("CHINA_TC_HEALTH_CITY_RESOURCE_FILE", ASSET_DIR / "city_asset_physicians_2020.csv")).expanduser()
GRID_PROBABILITY = (
    SCENARIO_IMPACT_DIR
    / "city_grid_expected_annual_exposure_by_dataset_population_scheme.parquet"
)
CITY_SAMPLE = PROJECT_ROOT / "03_clean/scope/city_sample_52.csv"
CODE_REGISTRY = PROJECT_ROOT / "05_src/paper_pipeline/code_registry.csv"
ARTIFACT_REGISTRY = PROJECT_ROOT / "00_admin/paper_artifact_registry.csv"

STORM_QA = SCENARIO_QA_ROOT / "storm_catalogue/downstream_qa_checks.csv"
STORM_MANIFEST = SCENARIO_QA_ROOT / "storm_catalogue/storm_50block_manifest_and_integrity.csv"
CHANGE_QA = SCENARIO_QA_ROOT / "scenario_change/qa_checks.csv"
DRIVER_QA = SCENARIO_QA_ROOT / "driver_decomposition/qa_checks.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PAPER_DATA_DIR)
    parser.add_argument(
        "--replace",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replace the configured paper_data directory after a validated staged build.",
    )
    parser.add_argument(
        "--historical-analysis-dir",
        type=Path,
        default=DEFAULT_HISTORICAL_ANALYSIS_DIR,
        help=(
            "Directory produced by historical/build_historical_analysis.py. "
            "Defaults to 04_model/mismatch/historical_analysis."
        ),
    )
    return parser.parse_args()


def configure_historical_analysis_dir(directory: Path) -> None:
    """Point release construction at one complete historical-analysis build."""
    global HIST_CITY_PERIOD
    global HIST_DIAGNOSTIC
    global HIST_THRESHOLD
    global HIST_REGION
    global HIST_REGION_YEAR
    global HIST_REGION_TREND

    root = directory.expanduser().resolve()
    city_period = root / "city_period_master.csv"
    required = {
        "city_period": city_period,
        "diagnostic": root / "historical_two_stage_diagnostic_main_5pct.csv",
        "threshold": root / "historical_lq_threshold_sensitivity_city.csv",
        "region": root
        / "regional_lq_historical_three_marine_economic_circles.csv",
        "region_year": root / "regional_historical_annual_metrics.csv",
        "region_trend": root / "regional_historical_kendall_trends.csv",
    }
    missing = [path for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Historical-analysis build is incomplete:\n"
            + "\n".join(str(path) for path in missing)
        )
    HIST_CITY_PERIOD = required["city_period"]
    HIST_DIAGNOSTIC = required["diagnostic"]
    HIST_THRESHOLD = required["threshold"]
    HIST_REGION = required["region"]
    HIST_REGION_YEAR = required["region_year"]
    HIST_REGION_TREND = required["region_trend"]


def normalize_code(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, **kwargs)


def relative_source(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(SCENARIO_QA_ROOT.resolve()):
        return (Path("06_results/qa/current") / resolved.relative_to(SCENARIO_QA_ROOT.resolve())).as_posix()
    try:
        return str(resolved.relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        try:
            return str(
                Path("CHINA_TC_HEALTH_T9_DATA")
                / resolved.relative_to(T9_DATA_ROOT.resolve())
            )
        except ValueError:
            raise ValueError(
                "Source is outside the registered project and external-data roots: "
                f"{resolved}"
            )


def portable_source_value(value: object) -> object:
    """Replace registered absolute paths with project or external-root tokens."""
    if pd.isna(value):
        return value
    path = Path(str(value))
    if not path.is_absolute():
        return path.as_posix()
    return relative_source(path)


def add_climate_identity(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["climate_state"] = np.where(
        out["dataset"].eq(PRESENT_CATALOGUE), "present_climate", "midcentury_climate"
    )
    out["climate_model"] = out["dataset"].replace(
        {PRESENT_CATALOGUE: "STORM_present_climate"}
    )
    return out.drop(columns=["dataset", "climate_period"], errors="ignore")


METRIC_RENAME = {
    "population_65plus": "older_population_65plus_persons",
    "exposed_65plus_ge17p2": "expected_annual_exposed_65plus_ge17p2_persons",
    "exposed_65plus_ge24p5": "expected_annual_exposed_65plus_ge24p5_persons",
    "exposed_65plus_ge32p7": "expected_annual_exposed_65plus_ge32p7_persons",
    "ead_loss_rmb_2020": "expected_annual_hospital_asset_loss_rmb_2020",
    "asset_rmb_2020": "general_hospital_fixed_asset_rmb_2020",
    "physicians_2020": "general_hospital_physicians_2020",
    "D_ratio": "exposure_location_quotient",
    "R_ratio": "loss_location_quotient",
    "S_ratio": "physician_support_location_quotient",
    "B_physician_population_ratio": "physician_population_location_quotient",
    "D_state": "exposure_location_quotient_state",
    "R_state": "loss_location_quotient_state",
    "S_state": "physician_support_location_quotient_state",
    "tolerance": "location_quotient_tolerance",
}


def rename_metric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    rename = dict(METRIC_RENAME)
    prefixes = {
        "population_65plus_": "older_population_65plus_",
        "exposed_65plus_ge17p2_": "expected_annual_exposed_65plus_ge17p2_",
        "exposed_65plus_ge24p5_": "expected_annual_exposed_65plus_ge24p5_",
        "exposed_65plus_ge32p7_": "expected_annual_exposed_65plus_ge32p7_",
        "ead_loss_rmb_2020_": "expected_annual_hospital_asset_loss_rmb_2020_",
        "D_ratio_": "exposure_location_quotient_",
        "R_ratio_": "loss_location_quotient_",
        "S_ratio_": "physician_support_location_quotient_",
    }
    for column in frame.columns:
        for old, new in prefixes.items():
            if column.startswith(old):
                rename[column] = new + column[len(old) :]
                break
    return frame.rename(columns=rename)


class PackageWriter:
    def __init__(self, root: Path):
        self.root = root
        self.records: list[dict[str, object]] = []
        self.tables: dict[str, pd.DataFrame] = {}

    def write(
        self,
        frame: pd.DataFrame,
        relative_path: str,
        domain: str,
        sources: Iterable[Path],
        status: str = "paper_ready",
    ) -> Path:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=False, encoding="utf-8-sig")
        self.tables[relative_path] = frame
        self.records.append(
            {
                "package_file": relative_path,
                "domain": domain,
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "status": status,
                "source_files": " | ".join(relative_source(path) for path in sources),
                "sha256": sha256(path),
            }
        )
        return path


def build_historical_annual() -> pd.DataFrame:
    exposure = read_csv(HIST_EXP_YEAR, dtype={"city_code": "string"})
    rows = []
    for year, group in exposure.groupby("year", sort=True):
        pop65 = float(group["pop_65plus"].sum())
        exp65 = float(group["pop_65plus_any_event_exposed_ge_17p2"].sum())
        pop80 = float(group["pop_80plus"].sum())
        exp80 = float(group["pop_80plus_any_event_exposed_ge_17p2"].sum())
        rows.append(
            {
                "year": int(year),
                "tc_event_count": int(group["n_events"].iloc[0]),
                "older_population_65plus_persons": pop65,
                "exposed_65plus_ge17p2_persons": exp65,
                "exposure_rate_65plus": exp65 / pop65,
                "older_population_80plus_persons": pop80,
                "exposed_80plus_ge17p2_persons": exp80,
                "exposure_rate_80plus": exp80 / pop80,
                "cities_with_65plus_exposure_ge17p2": int(
                    (group["pop_65plus_any_event_exposed_ge_17p2"] > 0).sum()
                ),
            }
        )
    result = pd.DataFrame(rows)
    loss = read_csv(HIST_LOSS_ANNUAL).rename(
        columns={
            "total_general_hospital_fixed_asset_rmb_2020": "general_hospital_fixed_asset_rmb_2020",
            "general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020": "general_hospital_fixed_asset_potential_direct_loss_rmb_2020",
            "max_event_loss_rmb_2020": "max_single_event_loss_rmb_2020",
        }
    )
    keep = [
        "year",
        "general_hospital_fixed_asset_rmb_2020",
        "general_hospital_fixed_asset_potential_direct_loss_rmb_2020",
        "max_single_event_loss_rmb_2020",
        "n_loss_events",
        "impact_ratio",
    ]
    return result.merge(loss[keep], on="year", validate="one_to_one")


def build_historical_city() -> pd.DataFrame:
    base = read_csv(HIST_CITY_PERIOD, dtype={"city_code": "string"})
    diagnostic = read_csv(HIST_DIAGNOSTIC, dtype={"city_code": "string"})
    base["city_code"] = normalize_code(base["city_code"])
    diagnostic["city_code"] = normalize_code(diagnostic["city_code"])
    base = base.drop(
        columns=[
            "demand_pressure_flag",
            "loss_pressure_flag",
            "supply_constraint_flag",
            "period_mismatch_class",
        ],
        errors="ignore",
    )
    diagnostic_columns = [
        "city_code",
        "D_state",
        "R_state",
        "S_state",
        "pressure_profile",
        "exposure_support_mismatch",
        "asset_support_mismatch",
        "core_compound_mismatch",
        "tolerance",
        "pressure_profile_loo_stability",
        "support_state_loo_stability",
    ]
    result = base.merge(
        diagnostic[diagnostic_columns], on="city_code", validate="one_to_one"
    )
    result = result.rename(
        columns={
            "pop65_period": "older_population_65plus_person_years_2015_2024",
            "exposed65_period": "exposed_65plus_person_years_ge17p2_2015_2024",
            "asset_rmb_2020_period": "general_hospital_fixed_asset_rmb_2020_period_sum",
            "loss_rmb_2020_period": "general_hospital_fixed_asset_potential_direct_loss_rmb_2020",
            "physicians_period": "general_hospital_physician_person_years_2015_2024",
            "D_ratio": "exposure_location_quotient",
            "R_ratio": "loss_location_quotient",
            "S_ratio": "physician_support_location_quotient",
            "D_state": "exposure_location_quotient_state",
            "R_state": "loss_location_quotient_state",
            "S_state": "physician_support_location_quotient_state",
            "tolerance": "location_quotient_tolerance",
        }
    )
    return result


def build_historical_events() -> pd.DataFrame:
    events = pd.read_parquet(HIST_LOSS_EVENT)
    events = events.sort_values(
        "general_hospital_fixed_asset_modeled_direct_loss_rmb_2020",
        ascending=False,
    ).head(20)
    keep = [
        "sid",
        "name",
        "season",
        "start_time",
        "end_time",
        "max_wind_mps",
        "general_hospital_fixed_asset_modeled_direct_loss_rmb_2020",
        "count_city_overlap_ge_17p2",
        "count_city_overlap_ge_32p7",
        "price_basis",
        "loss_interpretation",
    ]
    return events[keep].reset_index(drop=True)


def build_historical_threshold_summary() -> pd.DataFrame:
    detail = read_csv(HIST_THRESHOLD)
    return (
        detail.groupby("tolerance", as_index=False)
        .agg(
            core_compound_city_count=("core_compound_mismatch", "sum"),
            exposure_support_mismatch_city_count=("exposure_support_mismatch", "sum"),
            asset_support_mismatch_city_count=("asset_support_mismatch", "sum"),
        )
        .rename(columns={"tolerance": "location_quotient_tolerance"})
        .sort_values("location_quotient_tolerance")
        .reset_index(drop=True)
    )


def build_input_tables() -> dict[str, pd.DataFrame]:
    baseline = pd.read_parquet(POP_BASELINE).rename(
        columns={
            "centroid_id": "grid_id",
            "lon": "longitude",
            "lat": "latitude",
            "centroid_in_city": "grid_center_in_city",
            "pop_total_2020": "total_population_persons",
            "pop_65plus_2020": "older_population_65plus_persons",
            "pop_80plus_2020": "older_population_80plus_persons",
            "age_share_65_2020": "older_population_share_65plus",
            "age_share_80_2020": "older_population_share_80plus",
        }
    )
    baseline.insert(0, "population_period", "baseline_2020")

    midcentury = pd.read_parquet(POP_MIDCENTURY).rename(
        columns={
            "centroid_id": "grid_id",
            "lon": "longitude",
            "lat": "latitude",
            "centroid_in_city": "grid_center_in_city",
            "chen_within_city_weight": "within_city_population_weight",
            "pop_total_2050": "total_population_persons",
            "pop_65plus_2050": "older_population_65plus_persons",
            "grid_share_65plus_2050": "older_population_share_65plus",
        }
    )
    keep = [
        "study_city_id",
        "city_code",
        "city_name",
        "province",
        "grid_id",
        "longitude",
        "latitude",
        "overlap_fraction",
        "grid_center_in_city",
        "within_city_population_weight",
        "total_population_persons",
        "older_population_65plus_persons",
        "older_population_share_65plus",
    ]
    midcentury = midcentury[keep].copy()
    midcentury.insert(0, "population_period", "midcentury")

    resources = read_csv(CITY_RESOURCES, dtype={"city_code": "string"}).rename(
        columns={
            "general_hospital_physicians_est": "general_hospital_physicians_2020",
            "general_hospital_fixed_asset_rmb_nominal": "general_hospital_fixed_asset_nominal_rmb_2020",
            "general_hospital_fixed_asset_rmb_2020": "general_hospital_fixed_asset_rmb_2020",
        }
    )
    resources["city_code"] = normalize_code(resources["city_code"])

    history = read_csv(HIST_CITY_PERIOD.with_name("city_year_master.csv"),
                       dtype={"city_code": "string"})
    observed = history.loc[history.year.eq(2020)].set_index("city_code", verify_integrity=True)
    projected = resources.set_index("city_code", verify_integrity=True)
    if len(observed) != 52 or set(observed.index) != set(projected.index):
        raise ValueError("The historical and scenario samples must contain the same 52 cities")
    for source, target in [("physicians", "general_hospital_physicians_2020"),
                           ("asset_rmb_2020", "general_hospital_fixed_asset_rmb_2020")]:
        if not np.allclose(observed[source], projected.loc[observed.index, target],
                           atol=1e-7, rtol=1e-12):
            raise ValueError(f"Scenario {target} does not match the historical 2020 panel")

    probability = pd.read_parquet(GRID_PROBABILITY)
    probability = probability.loc[
        probability["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID),
        [
            "study_city_id",
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
            "dataset",
            "climate_period",
            "annual_probability_ge17p2",
            "annual_probability_ge24p5",
            "annual_probability_ge32p7",
        ],
    ].copy()
    probability = add_climate_identity(probability).rename(
        columns={
            "centroid_id": "grid_id",
            "lon": "longitude",
            "lat": "latitude",
            "annual_probability_ge17p2": "annual_exceedance_probability_ge17p2",
            "annual_probability_ge24p5": "annual_exceedance_probability_ge24p5",
            "annual_probability_ge32p7": "annual_exceedance_probability_ge32p7",
        }
    )
    return {
        "baseline": baseline,
        "midcentury": midcentury,
        "resources": resources,
        "probability": probability,
    }


def load_main_metrics(path: Path, future_only: bool = True) -> pd.DataFrame:
    data = read_csv(path, dtype={"city_code": "string"})
    data = data.loc[data["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID)].copy()
    if future_only:
        data = data.loc[data["dataset"].isin(FUTURE_CLIMATE_MODELS)].copy()
    data = data.drop(columns="population_scheme")
    if "city_code" in data:
        data["city_code"] = normalize_code(data["city_code"])
    return rename_metric_columns(add_climate_identity(data))


def build_midcentury_tables() -> dict[str, pd.DataFrame]:
    study_area = load_main_metrics(
        SCENARIO_IMPACT_DIR / "national_metrics_by_dataset_population_scheme.csv"
    )
    city_raw = load_main_metrics(
        SCENARIO_IMPACT_DIR / "city_metrics_by_dataset_population_scheme.csv"
    )
    city_diagnostic = read_csv(
        SCENARIO_IMPACT_DIR / "city_lq_two_stage_threshold_sensitivity.csv",
        dtype={"city_code": "string"},
    )
    diagnostic_keep = [
        "dataset",
        "city_code",
        "D_state",
        "R_state",
        "S_state",
        "pressure_profile",
        "exposure_support_mismatch",
        "asset_support_mismatch",
        "core_compound_mismatch",
        "tolerance",
    ]
    city_diagnostic = city_diagnostic.loc[
        city_diagnostic["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID)
        & city_diagnostic["dataset"].isin(FUTURE_CLIMATE_MODELS)
        & np.isclose(city_diagnostic["tolerance"], 0.05),
        diagnostic_keep,
    ].copy()
    city_diagnostic["city_code"] = normalize_code(city_diagnostic["city_code"])
    city_raw = city_raw.merge(
        city_diagnostic,
        left_on=["climate_model", "city_code"],
        right_on=["dataset", "city_code"],
        validate="one_to_one",
    ).drop(columns="dataset")
    city_raw = rename_metric_columns(city_raw)

    region_raw = load_main_metrics(
        SCENARIO_IMPACT_DIR
        / "three_marine_circle_metrics_by_dataset_population_scheme.csv"
    )
    region_diagnostic = read_csv(
        SCENARIO_IMPACT_DIR / "three_marine_circle_lq_two_stage_threshold_sensitivity.csv"
    )
    region_diagnostic = region_diagnostic.loc[
        region_diagnostic["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID)
        & region_diagnostic["dataset"].isin(FUTURE_CLIMATE_MODELS)
        & np.isclose(region_diagnostic["tolerance"], 0.05),
        [
            "dataset",
            "macro_region",
            "D_state",
            "R_state",
            "S_state",
            "pressure_profile",
            "exposure_support_mismatch",
            "asset_support_mismatch",
            "core_compound_mismatch",
            "tolerance",
        ],
    ].copy()
    region_raw = region_raw.merge(
        region_diagnostic,
        left_on=["climate_model", "macro_region"],
        right_on=["dataset", "macro_region"],
        validate="one_to_one",
    ).drop(columns="dataset")
    region_raw = rename_metric_columns(region_raw)

    study_ensemble = read_csv(
        SCENARIO_IMPACT_DIR / "future_four_gcm_national_median_range.csv"
    )
    study_ensemble = study_ensemble.loc[
        study_ensemble["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID)
    ].drop(columns="population_scheme")
    study_ensemble = rename_metric_columns(study_ensemble)

    city_ensemble = read_csv(
        SCENARIO_IMPACT_DIR / "future_four_gcm_city_median_range.csv",
        dtype={"city_code": "string"},
    )
    city_ensemble = city_ensemble.loc[
        city_ensemble["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID)
    ].drop(columns="population_scheme")
    city_ensemble["city_code"] = normalize_code(city_ensemble["city_code"])
    city_ensemble = rename_metric_columns(city_ensemble)

    region_ensemble = read_csv(
        SCENARIO_IMPACT_DIR / "future_four_gcm_three_marine_circle_median_range.csv"
    )
    region_ensemble = region_ensemble.loc[
        region_ensemble["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID)
    ].drop(columns="population_scheme")
    region_ensemble = rename_metric_columns(region_ensemble)

    return_by_catalogue = read_csv(
        SCENARIO_IMPACT_DIR
        / "convergence_return_levels_1000_to_10000_main_population.csv"
    )
    return_by_catalogue = return_by_catalogue.loc[
        return_by_catalogue["cumulative_blocks"].eq(10)
    ].copy()
    return_by_catalogue = add_climate_identity(return_by_catalogue).rename(
        columns={
            "synthetic_years": "catalogue_years",
            "return_level": "return_level_value",
        }
    )
    return_by_catalogue = return_by_catalogue.drop(
        columns=["population_scheme", "cumulative_blocks"], errors="ignore"
    )
    return_ensemble = read_csv(
        SCENARIO_IMPACT_DIR / "future_four_gcm_return_level_median_range.csv"
    ).rename(
        columns={
            "median": "return_level_median",
            "min": "return_level_min",
            "max": "return_level_max",
            "mean": "return_level_mean",
        }
    )
    return {
        "study_area": study_area,
        "study_ensemble": study_ensemble,
        "city": city_raw,
        "city_ensemble": city_ensemble,
        "region": region_raw,
        "region_ensemble": region_ensemble,
        "return_by_catalogue": return_by_catalogue,
        "return_ensemble": return_ensemble,
    }


def build_comparison_tables() -> dict[str, pd.DataFrame]:
    study = load_main_metrics(
        SCENARIO_IMPACT_DIR
        / "same_2050_population_present_vs_future_climate_national_by_gcm.csv"
    )
    city = load_main_metrics(
        SCENARIO_IMPACT_DIR
        / "same_2050_population_present_vs_future_climate_city_by_gcm.csv"
    )
    transitions = read_csv(
        SCENARIO_CHANGE_DIR / "baseline2020_to_future2050_city_transition_by_gcm.csv",
        dtype={"city_code": "string"},
    )
    transitions["city_code"] = normalize_code(transitions["city_code"])
    transitions = transitions.rename(
        columns={
            "gcm": "climate_model",
            "baseline_D_ratio": "baseline_exposure_location_quotient",
            "baseline_R_ratio": "baseline_loss_location_quotient",
            "baseline_S_ratio": "baseline_physician_support_location_quotient",
            "future_D_ratio": "midcentury_exposure_location_quotient",
            "future_R_ratio": "midcentury_loss_location_quotient",
            "future_S_ratio": "midcentury_physician_support_location_quotient",
        }
    )
    transitions["baseline_population_assumption"] = "baseline_2020_observed_age_grid"
    transitions = transitions.drop(columns="baseline_population_scenario")

    transition_stability = read_csv(
        SCENARIO_CHANGE_DIR / "baseline2020_to_future2050_city_transition_stability.csv",
        dtype={"city_code": "string"},
    )
    transition_stability["city_code"] = normalize_code(transition_stability["city_code"])
    transition_stability["baseline_population_assumption"] = (
        "baseline_2020_observed_age_grid"
    )
    transition_stability = transition_stability.drop(columns="baseline_population_scenario")
    transition_stability = transition_stability.rename(
        columns={
            "future_D_min": "midcentury_exposure_location_quotient_min",
            "future_D_median": "midcentury_exposure_location_quotient_median",
            "future_D_max": "midcentury_exposure_location_quotient_max",
            "future_R_min": "midcentury_loss_location_quotient_min",
            "future_R_median": "midcentury_loss_location_quotient_median",
            "future_R_max": "midcentury_loss_location_quotient_max",
            "future_S_min": "midcentury_physician_support_location_quotient_min",
            "future_S_median": "midcentury_physician_support_location_quotient_median",
            "future_S_max": "midcentury_physician_support_location_quotient_max",
        }
    )
    return {
        "study_area": study,
        "city": city,
        "transitions": transitions,
        "transition_stability": transition_stability,
    }


def clean_driver_frame(frame: pd.DataFrame) -> pd.DataFrame:
    identifiers = [
        column
        for column in ["city_code", "city_name", "province", "macro_region"]
        if column in frame.columns
    ]
    keep = [
        *identifiers,
        "gcm",
        "threshold",
        "y0000",
        "y1111",
        "combined_change",
        "climate_effect_at_N1W1A1",
        "population_scale_effect_at_H1W1A1",
        "population_distribution_effect_at_H1N1A1",
        "age_rate_effect_at_H1N1W1",
        "climate_age_interaction_at_N1W1",
        "shapley_H",
        "shapley_N",
        "shapley_W",
        "shapley_A",
        "finite_difference_closure_error",
        "shapley_closure_error",
    ]
    out = frame[keep].rename(
        columns={
            "gcm": "climate_model",
            "y0000": "baseline_exposure_persons",
            "y1111": "midcentury_exposure_persons",
            "combined_change": "combined_change_persons",
            "climate_effect_at_N1W1A1": "climate_state_effect_persons",
            "population_scale_effect_at_H1W1A1": "population_scale_effect_persons",
            "population_distribution_effect_at_H1N1A1": "population_distribution_effect_persons",
            "age_rate_effect_at_H1N1W1": "age_structure_effect_persons",
            "climate_age_interaction_at_N1W1": "climate_age_interaction_persons",
            "shapley_H": "shapley_climate_state_persons",
            "shapley_N": "shapley_population_scale_persons",
            "shapley_W": "shapley_population_distribution_persons",
            "shapley_A": "shapley_age_structure_persons",
        }
    )
    if "city_code" in out:
        out["city_code"] = normalize_code(out["city_code"])
    return out


def build_driver_tables() -> dict[str, pd.DataFrame]:
    study_raw = read_csv(DRIVER_DECOMPOSITION_DIR / "factorial_4way_national.csv")
    study = clean_driver_frame(study_raw)
    region = clean_driver_frame(
        read_csv(DRIVER_DECOMPOSITION_DIR / "factorial_4way_three_marine_circle.csv")
    )
    city = clean_driver_frame(
        pd.read_parquet(DRIVER_DECOMPOSITION_DIR / "factorial_4way_city.parquet")
    )
    summary = read_csv(
        DRIVER_DECOMPOSITION_DIR / "factorial_4way_national_four_gcm_summary.csv"
    )
    summary = summary.rename(
        columns=lambda name: name.replace("age_rate_effect", "age_structure_effect")
        .replace("finite_difference_HxA", "baseline_climate_age_interaction")
        .replace("finite_difference_H", "baseline_climate_state_effect")
        .replace("finite_difference_N", "baseline_population_scale_effect")
        .replace("finite_difference_W", "baseline_population_distribution_effect")
        .replace("finite_difference_A", "baseline_age_structure_effect")
        .replace("shapley_H", "shapley_climate_state")
        .replace("shapley_N", "shapley_population_scale")
        .replace("shapley_W", "shapley_population_distribution")
        .replace("shapley_A", "shapley_age_structure")
    )

    long_rows = []
    for row in study_raw.itertuples(index=False):
        for h, n, w, a in (
            (h, n, w, a)
            for h in (0, 1)
            for n in (0, 1)
            for w in (0, 1)
            for a in (0, 1)
        ):
            long_rows.append(
                {
                    "climate_model": row.gcm,
                    "threshold": row.threshold,
                    "climate_state_level": h,
                    "population_scale_level": n,
                    "population_distribution_level": w,
                    "age_structure_level": a,
                    "expected_annual_exposed_65plus_persons": getattr(
                        row, f"y{h}{n}{w}{a}"
                    ),
                }
            )
    return {
        "study_area": study,
        "region": region,
        "city": city,
        "summary": summary,
        "full_scenarios": pd.DataFrame(long_rows),
    }


def build_robustness_tables() -> dict[str, pd.DataFrame]:
    historical_thresholds = build_historical_threshold_summary()

    midcentury_thresholds = read_csv(
        SCENARIO_IMPACT_DIR / "city_lq_two_stage_threshold_sensitivity.csv",
        dtype={"city_code": "string"},
    )
    midcentury_thresholds = midcentury_thresholds.loc[
        midcentury_thresholds["population_scheme"].eq(MAIN_POPULATION_SOURCE_ID)
        & midcentury_thresholds["dataset"].isin(FUTURE_CLIMATE_MODELS)
    ].drop(columns="population_scheme")
    midcentury_thresholds["city_code"] = normalize_code(
        midcentury_thresholds["city_code"]
    )
    midcentury_thresholds = rename_metric_columns(
        add_climate_identity(midcentury_thresholds)
    )

    population_study = read_csv(
        SCENARIO_IMPACT_DIR / "national_metrics_by_dataset_population_scheme.csv"
    )
    population_study["population_assumption"] = population_study[
        "population_scheme"
    ].map(POPULATION_ASSUMPTION_LABELS)
    if population_study["population_assumption"].isna().any():
        raise ValueError("Unmapped population assumption in study-area sensitivity")
    population_study = population_study.drop(columns="population_scheme")
    population_study = rename_metric_columns(add_climate_identity(population_study))

    population_city = read_csv(
        SCENARIO_IMPACT_DIR / "future_four_gcm_city_classification_stability.csv",
        dtype={"city_code": "string"},
    )
    population_city["population_assumption"] = population_city[
        "population_scheme"
    ].map(POPULATION_ASSUMPTION_LABELS)
    population_city = population_city.drop(columns="population_scheme")
    population_city["city_code"] = normalize_code(population_city["city_code"])
    population_city = rename_metric_columns(population_city)

    uniform_city = read_csv(
        SCENARIO_CHANGE_DIR / "city_uniform_age_sensitivity_city.csv",
        dtype={"city_code": "string"},
    )
    uniform_city["city_code"] = normalize_code(uniform_city["city_code"])
    uniform_city = uniform_city.rename(
        columns={
            "dataset": "climate_model",
            "worldpop_actual_age_grid": "observed_within_city_age_pattern_exposure_persons",
            "worldpop_city_uniform_age": "city_uniform_age_exposure_persons",
            "absolute_difference_uniform_minus_actual": "absolute_difference_persons",
            "relative_difference_uniform_minus_actual": "relative_difference",
        }
    )
    uniform_city["climate_model"] = uniform_city["climate_model"].replace(
        {PRESENT_CATALOGUE: "STORM_present_climate"}
    )

    convergence_study = read_csv(
        SCENARIO_IMPACT_DIR / "convergence_national_1000_to_10000_main_population.csv"
    ).rename(columns={"dataset": "climate_model"})
    convergence_study["climate_model"] = convergence_study["climate_model"].replace(
        {PRESENT_CATALOGUE: "STORM_present_climate"}
    )
    convergence_study = convergence_study.drop(
        columns=["population_scheme", "climate_period"], errors="ignore"
    )
    convergence_city = read_csv(
        SCENARIO_IMPACT_DIR
        / "convergence_city_classification_1000_to_10000_main_population.csv"
    ).rename(columns={"dataset": "climate_model"})
    convergence_city["climate_model"] = convergence_city["climate_model"].replace(
        {PRESENT_CATALOGUE: "STORM_present_climate"}
    )
    convergence_return = read_csv(
        SCENARIO_IMPACT_DIR
        / "convergence_return_levels_1000_to_10000_main_population.csv"
    ).rename(columns={"dataset": "climate_model"})
    convergence_return["climate_model"] = convergence_return[
        "climate_model"
    ].replace({PRESENT_CATALOGUE: "STORM_present_climate"})
    convergence_return = convergence_return.drop(
        columns=["population_scheme", "climate_period"], errors="ignore"
    )

    resolution = read_csv(
        PROJECT_ROOT
        / "04_model/mismatch/resolution/"
        "cma_resolution_lq_classification_0p01_vs_0p1.csv",
        dtype={"city_code": "string"},
    )
    resolution["city_code"] = normalize_code(resolution["city_code"])
    resolution = resolution.rename(
        columns={
            "p01_D": "grid_0p01_exposure_location_quotient",
            "p01_R": "grid_0p01_loss_location_quotient",
            "p01_S": "grid_0p01_physician_support_location_quotient",
            "p1_D": "grid_0p1_exposure_location_quotient",
            "p1_R": "grid_0p1_loss_location_quotient",
            "p1_S": "grid_0p1_physician_support_location_quotient",
        }
    )
    return {
        "historical_thresholds": historical_thresholds,
        "midcentury_thresholds": midcentury_thresholds,
        "population_study": population_study,
        "population_city": population_city,
        "uniform_city": uniform_city,
        "convergence_study": convergence_study,
        "convergence_city": convergence_city,
        "convergence_return": convergence_return,
        "resolution": resolution,
    }


def build_metadata_tables() -> dict[str, pd.DataFrame]:
    sample = read_csv(CITY_SAMPLE, dtype={"city_code": "string"})
    cities = city_region_table(sample)
    study_ids = sample.loc[
        sample["sample_included"].eq(1), ["city_code", "study_city_id"]
    ].copy()
    study_ids["city_code"] = normalize_code(study_ids["city_code"])
    cities = study_ids.merge(cities, on="city_code", validate="one_to_one")

    scenarios = pd.DataFrame(
        [
            {
                "scenario_id": "empirical_2015_2024",
                "climate_state": "observed_2015_2024",
                "population_state": "annual_2015_2024",
                "hospital_resource_state": "annual_2015_2024",
                "role": "historical_empirical",
                "definition": "CMA best tracks and annual empirical exposure/loss for 2015-2024.",
            },
            {
                "scenario_id": "baseline_2020",
                "climate_state": "present_climate",
                "population_state": "baseline_2020",
                "hospital_resource_state": "2020_constant_configuration",
                "role": "scenario_baseline",
                "definition": "STORM present-climate catalogue combined with the 2020 population grid.",
            },
            {
                "scenario_id": "midcentury_main",
                "climate_state": "midcentury_climate",
                "population_state": "midcentury_city_projection_spatially_downscaled",
                "hospital_resource_state": "2020_constant_configuration",
                "role": "main_scenario",
                "definition": "Four STORM future-climate catalogues combined with city-level mid-century population projections and within-city spatial weights.",
            },
            {
                "scenario_id": "midcentury_age_rate_sensitivity",
                "climate_state": "midcentury_climate",
                "population_state": "midcentury_provincial_age_rate_sensitivity",
                "hospital_resource_state": "2020_constant_configuration",
                "role": "population_sensitivity",
                "definition": "City totals and spatial weights retained; provincial future age rates substituted.",
            },
            {
                "scenario_id": "midcentury_population_source_sensitivity",
                "climate_state": "midcentury_climate",
                "population_state": "midcentury_gridded_population_source_sensitivity",
                "hospital_resource_state": "2020_constant_configuration",
                "role": "population_sensitivity",
                "definition": "Alternative gridded total and older-population source used throughout.",
            },
        ]
    )
    methods = pd.DataFrame(
        [
            ("study_period", "2015-2024", "year", "historical empirical analysis"),
            ("study_city_count", 52, "city", "fixed study sample"),
            ("hazard_type", "tropical_cyclone_wind_disaster", "text", "only wind disaster is modelled"),
            ("storm_catalogue_years", 10000, "synthetic years per catalogue", "five catalogues retained separately"),
            ("storm_catalogue_count", 5, "catalogues", "one present-climate and four future-climate catalogues"),
            ("storm_track_timestep", 1, "hour", "3-hour STORM tracks resampled to 1 hour"),
            ("wind_field_model", "Holland 2008", "text", "parametric wind-field model"),
            ("maximum_eye_distance", 1000, "km", "wind calculation distance"),
            ("storm_grid_resolution", 0.1, "degree", "city-intersecting grid"),
            ("storm_grid_unique_cells", 5228, "grid cells", "unique wind-field cells"),
            ("city_grid_relations", 5904, "relations", "city and grid-cell intersections"),
            ("wind_threshold_low", WIND_THRESHOLDS_MPS[0], "m/s", "annual exposure threshold"),
            ("wind_threshold_mid", WIND_THRESHOLDS_MPS[1], "m/s", "annual exposure threshold"),
            ("wind_threshold_high", WIND_THRESHOLDS_MPS[2], "m/s", "annual exposure threshold"),
            ("loss_price_basis", "2020 constant RMB", "text", "hospital fixed-asset loss"),
            ("location_quotient_reference_lower", LOCATION_QUOTIENT_REFERENCE_BAND[0], "ratio", "main classification band"),
            ("location_quotient_reference_upper", LOCATION_QUOTIENT_REFERENCE_BAND[1], "ratio", "main classification band"),
            ("medical_support_indicator", "general_hospital_physicians", "text", "beds excluded to avoid duplication with the asset construction"),
        ],
        columns=["parameter", "value", "unit", "note"],
    )
    sources = pd.DataFrame(
        [
            {
                "source_id": "city_population_projection",
                "source_name": "Zhang et al. (2023) city-level population projection, Figshare v2",
                "role": "Controls each city's total population, 65+ population and age share for 2020 and mid-century.",
                "citation_or_url": "https://doi.org/10.6084/m9.figshare.24229933.v2",
                "scenario_note": "F2-M3 regular-development pathway; not a standard SSP5 population scenario.",
            },
            {
                "source_id": "within_city_population_weights",
                "source_name": "Chen et al. (2020) provincial and gridded population projection for China",
                "role": "Provides only the within-city relative total-population distribution in the main mid-century population grid.",
                "citation_or_url": "https://doi.org/10.1038/s41597-020-0421-y",
                "scenario_note": "SSP5-RCP8.5 gridded total population; does not control main-scenario city totals or city age shares.",
            },
            {
                "source_id": "baseline_population",
                "source_name": "WorldPop R2025A China 2020 total and age-structured population",
                "role": "Provides the boundary-aware 2020 population baseline.",
                "citation_or_url": "https://data.worldpop.org/",
                "scenario_note": "Modelled gridded population baseline.",
            },
            {
                "source_id": "storm_catalogues",
                "source_name": "STORM present and STORM-Climate catalogues",
                "role": "Provides 10,000 synthetic years for present climate and each of four future climate models.",
                "citation_or_url": "STORM data provenance is recorded in the 50-block manifest.",
                "scenario_note": "Future catalogues represent a future/mid-century climate statistical state, not an exact single-year 2050 forecast.",
            },
            {
                "source_id": "hospital_resources",
                "source_name": "General-hospital fixed assets and physicians, 2020",
                "role": "Provides the common hospital asset and physician configuration for STORM comparisons.",
                "citation_or_url": "Project yearbook-derived clean table; detailed lineage in 00_admin/data_catalog.csv.",
                "scenario_note": "Held at the 2020 spatial configuration to assess pressure if resources do not adjust synchronously.",
            },
        ]
    )
    return {"cities": cities, "scenarios": scenarios, "methods": methods, "sources": sources}


def build_fact_register(
    historical_annual: pd.DataFrame,
    historical_city: pd.DataFrame,
    midcentury: dict[str, pd.DataFrame],
    comparisons: dict[str, pd.DataFrame],
    drivers: dict[str, pd.DataFrame],
    robustness: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    overall = read_csv(HIST_LOSS_OVERALL).iloc[0]
    core_hist = (
        historical_city.loc[
            historical_city["core_compound_mismatch"],
            ["city_code", "city_name"],
        ]
        .sort_values("city_code")["city_name"]
        .tolist()
    )
    future_study = midcentury["study_area"]
    exposure = future_study["expected_annual_exposed_65plus_ge17p2_persons"]
    loss = future_study["expected_annual_hospital_asset_loss_rmb_2020"]
    transition = comparisons["transition_stability"]
    future_core = transition.loc[
        transition["future_core_all_four_gcms"], "city_name"
    ].tolist()
    transition_counts = transition["transition_all_four_gcms"].value_counts()
    driver17 = drivers["study_area"].loc[drivers["study_area"]["threshold"].eq("ge17p2")]
    population_stability = (
        robustness["population_city"]
        .groupby(["city_code", "city_name"], as_index=False)[
            "core_compound_all_four_gcms"
        ]
        .all()
    )
    stable_cities = population_stability.loc[
        population_stability["core_compound_all_four_gcms"], "city_name"
    ].tolist()

    rows: list[dict[str, object]] = []

    def add(
        fact_id: str,
        section: str,
        statement: str,
        value: object,
        unit: str,
        source_table: str,
        note: str = "",
    ) -> None:
        rows.append(
            {
                "fact_id": fact_id,
                "paper_section": section,
                "statement_zh": statement,
                "value": value,
                "unit": unit,
                "status": "paper_ready",
                "source_table": source_table,
                "interpretation_note": note,
            }
        )

    add(
        "H01",
        "历史影响",
        "65岁及以上人口年均风灾暴露人数",
        float(historical_annual["exposed_65plus_ge17p2_persons"].mean()),
        "人/年",
        "historical/study_area_annual_impacts.csv",
    )
    add(
        "H02",
        "历史影响",
        "65岁及以上人口十年合并风灾暴露率",
        float(
            historical_annual["exposed_65plus_ge17p2_persons"].sum()
            / historical_annual["older_population_65plus_persons"].sum()
        ),
        "比例",
        "historical/study_area_annual_impacts.csv",
    )
    add(
        "H03",
        "历史影响",
        "综合医院固定资产潜在直接损失累计值",
        float(overall["total_general_hospital_fixed_asset_modeled_direct_loss_rmb_2020"]),
        "2020年不变价人民币元",
        "historical/study_area_annual_impacts.csv",
        "潜在直接损失代理估计，不是实际灾情损失或服务中断损失。",
    )
    add(
        "H04",
        "城市格局",
        f"历史核心复合错配城市共{len(core_hist)}个：{'、'.join(core_hist)}",
        len(core_hist),
        "城市",
        "historical/city_period_impacts_and_diagnostics.csv",
    )
    add(
        "F01",
        "本世纪中叶情景",
        "四个气候模式下年均65岁及以上人口风灾暴露范围",
        f"{exposure.min():.6f}--{exposure.max():.6f}",
        "人/年",
        "midcentury/study_area_metrics_by_climate_model.csv",
    )
    add(
        "F02",
        "本世纪中叶情景",
        "四个气候模式下综合医院固定资产期望年损失范围",
        f"{loss.min():.6f}--{loss.max():.6f}",
        "2020年不变价人民币元/年",
        "midcentury/study_area_metrics_by_climate_model.csv",
    )
    add(
        "F03",
        "城市格局",
        f"四个未来气候模式共同识别{len(future_core)}个核心复合错配城市：{'、'.join(future_core)}",
        len(future_core),
        "城市",
        "comparison/city_transition_stability.csv",
    )
    for label, fact_id, statement in [
        ("persistent_core", "F04", "持续为核心复合错配的城市数"),
        ("new_core", "F05", "本世纪中叶新进入核心复合错配的城市数"),
        ("no_longer_core_in_all_four", "F06", "本世纪中叶不再满足核心复合错配判据的城市数"),
        ("climate_model_dependent", "F07", "类型对气候模式敏感的城市数"),
    ]:
        add(
            fact_id,
            "城市演变",
            statement,
            int(transition_counts.get(label, 0)),
            "城市",
            "comparison/city_transition_stability.csv",
        )
    add(
        "F08",
        "城市格局",
        f"在三种人口假定和四个气候模式下均满足核心复合错配判据的城市共{len(stable_cities)}个：{'、'.join(stable_cities)}",
        len(stable_cities),
        "城市",
        "robustness/population_assumption_city_stability.csv",
        "高稳定性子集，不等同于未来核心城市总数。",
    )
    oep100 = midcentury["return_ensemble"].loc[
        midcentury["return_ensemble"]["variable"].eq(
            "single_event_hospital_asset_loss"
        )
        & midcentury["return_ensemble"]["return_period_year"].eq(100)
    ].iloc[0]
    add(
        "F09",
        "重现水平",
        "综合医院固定资产单次事件损失100年重现水平的四模式中位数",
        float(oep100["return_level_median"]),
        "2020年不变价人民币元",
        "midcentury/return_period_metrics_ensemble.csv",
        "严格OEP：每个合成年内最大单次事件损失。",
    )
    add(
        "M01",
        "作用机制",
        "气候状态与城市老龄率变化的交互作用范围",
        f"{driver17['climate_age_interaction_persons'].min():.6f}--{driver17['climate_age_interaction_persons'].max():.6f}",
        "人/年",
        "drivers/exposure_driver_effects_study_area.csv",
        "在本世纪中叶人口规模和空间分布下计算。",
    )
    return pd.DataFrame(rows)


def load_variable_schema(path: Path = VARIABLE_SCHEMA) -> pd.DataFrame:
    required = [
        "variable",
        "description",
        "semantic_type",
        "unit_or_scale",
        "logical_dtype",
        "unit_source",
        "notes",
    ]
    schema = read_csv(path, keep_default_na=False)
    if list(schema.columns) != required:
        raise ValueError(
            f"Variable schema columns must be exactly {required}; "
            f"got {list(schema.columns)}"
        )
    if schema["variable"].duplicated().any():
        duplicates = sorted(
            schema.loc[schema["variable"].duplicated(False), "variable"].unique()
        )
        raise ValueError(f"Duplicate variable-schema entries: {duplicates}")

    required_text = required[:-1]
    blank = schema[required_text].apply(
        lambda column: column.astype(str).str.strip().eq("")
    )
    if blank.any().any():
        locations = [
            f"{schema.iloc[row]['variable']}:{blank.columns[column]}"
            for row, column in zip(*np.where(blank.to_numpy()))
        ]
        raise ValueError(f"Blank required variable-schema values: {locations}")

    forbidden = re.compile(
        r"\b(?:varies|unknown|tbd)\b|see (?:the )?(?:table|field)",
        flags=re.IGNORECASE,
    )
    if not schema.empty:
        combined = schema[["description", "unit_or_scale"]].agg(" ".join, axis=1)
        invalid = combined.str.contains(forbidden)
        if invalid.any():
            variables = schema.loc[invalid, "variable"].tolist()
            raise ValueError(
                f"Placeholder variable definitions are forbidden: {variables}"
            )
    return schema


def build_variable_dictionary(
    writer: PackageWriter,
    schema_path: Path = VARIABLE_SCHEMA,
) -> pd.DataFrame:
    uses: dict[str, dict[str, object]] = {}
    for table, frame in writer.tables.items():
        for column in frame.columns:
            entry = uses.setdefault(
                column,
                {
                    "observed_storage_types": set(),
                    "tables": [],
                },
            )
            entry["observed_storage_types"].add(str(frame[column].dtype))
            entry["tables"].append(table)

    schema = load_variable_schema(schema_path)
    defined = set(schema["variable"])
    observed = set(uses)
    if unknown := sorted(observed - defined):
        raise ValueError(
            "Release contains variables without reviewed schema definitions: "
            f"{unknown}"
        )
    if unused := sorted(defined - observed):
        raise ValueError(
            "Variable schema contains definitions not used by this release: "
            f"{unused}"
        )

    rows = []
    for row in schema.sort_values("variable").itertuples(index=False):
        entry = uses[row.variable]
        rows.append(
            {
                "variable": row.variable,
                "description": row.description,
                "semantic_type": row.semantic_type,
                "unit_or_scale": row.unit_or_scale,
                "logical_dtype": row.logical_dtype,
                "unit_source": row.unit_source,
                "observed_storage_types": " | ".join(
                    sorted(entry["observed_storage_types"])
                ),
                "tables": " | ".join(sorted(entry["tables"])),
                "notes": row.notes,
            }
        )
    return pd.DataFrame(rows)


def _remove_staging(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def prepare_output(path: Path, replace: bool) -> Path:
    """Create a same-filesystem staging directory without touching ``path``."""
    if path.exists():
        if not replace:
            raise FileExistsError(f"Output exists; rerun with --replace: {path}")
        resolved = path.resolve()
        allowed_targets = {
            PAPER_DATA_DIR.resolve(),
            (PROJECT_ROOT / "release/paper_data").resolve(),
        }
        if resolved not in allowed_targets:
            raise ValueError(
                "Automatic replacement is limited to the configured and tracked "
                "paper_data directories"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{path.name}.build-", dir=path.parent)
    )
    atexit.register(_remove_staging, staging)
    return staging


def publish_output(
    staging: Path,
    target: Path,
    replace: bool,
) -> dict[str, object]:
    """Commit a validated staged package and restore the old package on failure."""
    pre_swap_report = validate(staging)
    if not pre_swap_report["all_pass"]:
        raise RuntimeError("Staged paper-data validation failed")

    backup: Path | None = None
    if target.exists():
        if not replace:
            raise FileExistsError(f"Output exists; rerun with --replace: {target}")
        backup = target.with_name(f".{target.name}.backup-{uuid4().hex}")
        target.rename(backup)

    try:
        staging.rename(target)
    except Exception:
        if backup is not None and backup.exists() and not target.exists():
            backup.rename(target)
        raise

    try:
        post_swap_report = validate(target)
        if not post_swap_report["all_pass"]:
            raise RuntimeError("Published paper-data validation failed")
    except Exception:
        failed = target.with_name(f".{target.name}.failed-{uuid4().hex}")
        target.rename(failed)
        if backup is not None and backup.exists():
            backup.rename(target)
        _remove_staging(failed)
        raise

    if backup is not None and backup.exists():
        try:
            shutil.rmtree(backup)
        except OSError as error:
            print(
                f"warning: published package is valid, but backup cleanup failed: {error}",
                file=sys.stderr,
            )
    return post_swap_report


def main() -> None:
    args = parse_args()
    configure_historical_analysis_dir(args.historical_analysis_dir)
    target_output = args.output.expanduser().resolve()
    output = prepare_output(target_output, args.replace)
    writer = PackageWriter(output)

    historical_annual = build_historical_annual()
    historical_city = build_historical_city()
    historical_events = build_historical_events()
    historical_region = rename_metric_columns(read_csv(HIST_REGION))
    historical_region_year = read_csv(HIST_REGION_YEAR)
    historical_region_trend = read_csv(HIST_REGION_TREND)

    writer.write(
        historical_annual,
        "historical/study_area_annual_impacts.csv",
        "historical_empirical",
        [HIST_EXP_YEAR, HIST_LOSS_ANNUAL],
    )
    writer.write(
        historical_city,
        "historical/city_period_impacts_and_diagnostics.csv",
        "historical_empirical",
        [HIST_CITY_PERIOD, HIST_DIAGNOSTIC],
    )
    writer.write(
        historical_events,
        "historical/event_loss_ranking.csv",
        "historical_empirical",
        [HIST_LOSS_EVENT],
    )
    writer.write(
        historical_region,
        "historical/marine_circle_period_metrics.csv",
        "historical_empirical",
        [HIST_REGION],
    )
    writer.write(
        historical_region_year,
        "historical/marine_circle_annual_metrics.csv",
        "historical_empirical",
        [HIST_REGION_YEAR],
    )
    writer.write(
        historical_region_trend,
        "historical/marine_circle_trend_tests.csv",
        "historical_empirical",
        [HIST_REGION_TREND],
    )

    inputs = build_input_tables()
    writer.write(
        inputs["baseline"],
        "inputs/population_baseline_2020_city_grid.parquet",
        "analysis_input",
        [POP_BASELINE],
    )
    writer.write(
        inputs["midcentury"],
        "inputs/population_midcentury_city_grid.parquet",
        "analysis_input",
        [POP_MIDCENTURY],
    )
    writer.write(
        inputs["resources"],
        "inputs/hospital_resources_2020_city.csv",
        "analysis_input",
        [CITY_RESOURCES],
    )
    writer.write(
        inputs["probability"],
        "inputs/wind_exceedance_probability_city_grid.parquet",
        "analysis_input",
        [GRID_PROBABILITY],
    )

    midcentury = build_midcentury_tables()
    mid_sources = {
        "study_area": "national_metrics_by_dataset_population_scheme.csv",
        "study_ensemble": "future_four_gcm_national_median_range.csv",
        "city": "city_metrics_by_dataset_population_scheme.csv",
        "city_ensemble": "future_four_gcm_city_median_range.csv",
        "region": "three_marine_circle_metrics_by_dataset_population_scheme.csv",
        "region_ensemble": "future_four_gcm_three_marine_circle_median_range.csv",
        "return_by_catalogue": "convergence_return_levels_1000_to_10000_main_population.csv",
        "return_ensemble": "future_four_gcm_return_level_median_range.csv",
    }
    mid_paths = {
        "study_area": "midcentury/study_area_metrics_by_climate_model.csv",
        "study_ensemble": "midcentury/study_area_metrics_ensemble.csv",
        "city": "midcentury/city_metrics_by_climate_model.csv",
        "city_ensemble": "midcentury/city_metrics_ensemble.csv",
        "region": "midcentury/marine_circle_metrics_by_climate_model.csv",
        "region_ensemble": "midcentury/marine_circle_metrics_ensemble.csv",
        "return_by_catalogue": "midcentury/return_period_metrics_by_catalogue.csv",
        "return_ensemble": "midcentury/return_period_metrics_ensemble.csv",
    }
    for key, frame in midcentury.items():
        extra = []
        if key == "city":
            extra.append(SCENARIO_IMPACT_DIR / "city_lq_two_stage_threshold_sensitivity.csv")
        if key == "region":
            extra.append(
                SCENARIO_IMPACT_DIR
                / "three_marine_circle_lq_two_stage_threshold_sensitivity.csv"
            )
        writer.write(
            frame,
            mid_paths[key],
            "midcentury_scenario",
            [SCENARIO_IMPACT_DIR / mid_sources[key], *extra],
        )

    comparisons = build_comparison_tables()
    comparison_specs = {
        "study_area": (
            "comparison/climate_state_effect_study_area.csv",
            SCENARIO_IMPACT_DIR
            / "same_2050_population_present_vs_future_climate_national_by_gcm.csv",
        ),
        "city": (
            "comparison/climate_state_effect_city.csv",
            SCENARIO_IMPACT_DIR
            / "same_2050_population_present_vs_future_climate_city_by_gcm.csv",
        ),
        "transitions": (
            "comparison/city_transition_by_climate_model.csv",
            SCENARIO_CHANGE_DIR / "baseline2020_to_future2050_city_transition_by_gcm.csv",
        ),
        "transition_stability": (
            "comparison/city_transition_stability.csv",
            SCENARIO_CHANGE_DIR
            / "baseline2020_to_future2050_city_transition_stability.csv",
        ),
    }
    for key, (package_path, source) in comparison_specs.items():
        writer.write(
            comparisons[key], package_path, "scenario_comparison", [source]
        )

    drivers = build_driver_tables()
    driver_specs = {
        "study_area": (
            "drivers/exposure_driver_effects_study_area.csv",
            DRIVER_DECOMPOSITION_DIR / "factorial_4way_national.csv",
        ),
        "summary": (
            "drivers/exposure_driver_effects_ensemble.csv",
            DRIVER_DECOMPOSITION_DIR
            / "factorial_4way_national_four_gcm_summary.csv",
        ),
        "region": (
            "drivers/exposure_driver_effects_marine_circle.csv",
            DRIVER_DECOMPOSITION_DIR / "factorial_4way_three_marine_circle.csv",
        ),
        "city": (
            "drivers/exposure_driver_effects_city.parquet",
            DRIVER_DECOMPOSITION_DIR / "factorial_4way_city.parquet",
        ),
        "full_scenarios": (
            "robustness/exposure_driver_full_scenarios_study_area.csv",
            DRIVER_DECOMPOSITION_DIR / "factorial_4way_national.csv",
        ),
    }
    for key, (package_path, source) in driver_specs.items():
        writer.write(drivers[key], package_path, "driver_decomposition", [source])

    robustness = build_robustness_tables()
    robustness_specs = {
        "historical_thresholds": (
            "robustness/historical_location_quotient_thresholds.csv",
            [HIST_THRESHOLD],
        ),
        "midcentury_thresholds": (
            "robustness/midcentury_location_quotient_thresholds.csv",
            [SCENARIO_IMPACT_DIR / "city_lq_two_stage_threshold_sensitivity.csv"],
        ),
        "population_study": (
            "robustness/population_assumption_study_area.csv",
            [SCENARIO_IMPACT_DIR / "national_metrics_by_dataset_population_scheme.csv"],
        ),
        "population_city": (
            "robustness/population_assumption_city_stability.csv",
            [SCENARIO_IMPACT_DIR / "future_four_gcm_city_classification_stability.csv"],
        ),
        "uniform_city": (
            "robustness/within_city_age_assumption_sensitivity.csv",
            [SCENARIO_CHANGE_DIR / "city_uniform_age_sensitivity_city.csv"],
        ),
        "convergence_study": (
            "robustness/storm_convergence_study_area.csv",
            [SCENARIO_IMPACT_DIR / "convergence_national_1000_to_10000_main_population.csv"],
        ),
        "convergence_city": (
            "robustness/storm_convergence_city_classification.csv",
            [SCENARIO_IMPACT_DIR / "convergence_city_classification_1000_to_10000_main_population.csv"],
        ),
        "convergence_return": (
            "robustness/storm_convergence_return_periods.csv",
            [SCENARIO_IMPACT_DIR / "convergence_return_levels_1000_to_10000_main_population.csv"],
        ),
        "resolution": (
            "robustness/historical_grid_resolution_sensitivity.csv",
            [
                PROJECT_ROOT
                / "04_model/mismatch/resolution/"
                "cma_resolution_lq_classification_0p01_vs_0p1.csv"
            ],
        ),
    }
    for key, (package_path, sources) in robustness_specs.items():
        writer.write(robustness[key], package_path, "robustness", sources)

    metadata = build_metadata_tables()
    writer.write(
        metadata["cities"], "metadata/study_cities.csv", "metadata", [CITY_SAMPLE]
    )
    writer.write(
        metadata["cities"][["city_code", "city_name", "province", "macro_region"]],
        "metadata/city_regions.csv",
        "metadata",
        [CITY_SAMPLE],
    )
    writer.write(
        metadata["scenarios"],
        "metadata/scenario_definitions.csv",
        "metadata",
        [POP_BASELINE, POP_MIDCENTURY, STORM_MANIFEST],
    )
    writer.write(
        metadata["methods"],
        "metadata/method_parameters.csv",
        "metadata",
        [STORM_MANIFEST, HIST_DIAGNOSTIC],
    )
    writer.write(
        metadata["sources"],
        "metadata/data_sources.csv",
        "metadata",
        [PROJECT_ROOT / "00_admin/data_catalog.csv"],
    )
    writer.write(
        read_csv(CODE_REGISTRY),
        "metadata/code_registry.csv",
        "metadata",
        [CODE_REGISTRY],
    )
    writer.write(
        read_csv(ARTIFACT_REGISTRY),
        "metadata/artifact_status.csv",
        "metadata",
        [ARTIFACT_REGISTRY],
    )

    facts = build_fact_register(
        historical_annual,
        historical_city,
        midcentury,
        comparisons,
        drivers,
        robustness,
    )
    writer.write(
        facts,
        "fact_register.csv",
        "paper_fact_register",
        [HIST_LOSS_OVERALL, HIST_DIAGNOSTIC, SCENARIO_IMPACT_DIR, SCENARIO_CHANGE_DIR],
    )

    qa_sources = {
        "storm_catalogue": STORM_QA,
        "scenario_change": CHANGE_QA,
        "driver_decomposition": DRIVER_QA,
    }
    qa_parts = []
    for stage, source in qa_sources.items():
        part = read_csv(source)
        part.insert(0, "stage", stage)
        qa_parts.append(part)
    source_qa = pd.concat(qa_parts, ignore_index=True)
    writer.write(
        source_qa,
        "qa/source_analysis_checks.csv",
        "quality_assurance",
        list(qa_sources.values()),
    )
    storm_integrity = read_csv(STORM_MANIFEST)
    for column in ("hdf_path", "source_file"):
        if column in storm_integrity:
            storm_integrity[column] = storm_integrity[column].map(
                portable_source_value
            )
    writer.write(
        storm_integrity,
        "qa/storm_catalogue_integrity.csv",
        "quality_assurance",
        [STORM_MANIFEST],
    )

    variable_dictionary = build_variable_dictionary(writer)
    writer.write(
        variable_dictionary,
        "metadata/variable_dictionary.csv",
        "metadata",
        [VARIABLE_SCHEMA],
    )

    checks = {
        "historical_years_10": len(historical_annual) == 10,
        "historical_cities_52": len(historical_city) == 52,
        "historical_core_cities_10": int(historical_city["core_compound_mismatch"].sum()) == 10,
        "baseline_grid_relations_5904": len(inputs["baseline"]) == 5904,
        "midcentury_grid_relations_5904": len(inputs["midcentury"]) == 5904,
        "wind_probability_rows_29520": len(inputs["probability"]) == 29520,
        "midcentury_models_4": midcentury["study_area"]["climate_model"].nunique() == 4,
        "midcentury_city_rows_208": len(midcentury["city"]) == 208,
        "midcentury_region_rows_12": len(midcentury["region"]) == 12,
        "future_common_core_cities_17": int(
            comparisons["transition_stability"]["future_core_all_four_gcms"].sum()
        )
        == 17,
        "no_longer_core_cities_2": int(
            comparisons["transition_stability"]["transition_all_four_gcms"]
            .eq("no_longer_core_in_all_four")
            .sum()
        )
        == 2,
        "cross_population_model_stable_cities_12": int(
            robustness["population_city"]
            .groupby("city_code")["core_compound_all_four_gcms"]
            .all()
            .sum()
        )
        == 12,
        "transition_rows_52": len(comparisons["transition_stability"]) == 52,
        "driver_study_rows_12": len(drivers["study_area"]) == 12,
        "driver_city_rows_624": len(drivers["city"]) == 624,
        "source_qa_all_pass": bool(source_qa["passed"].all()),
        "facts_unique": bool(facts["fact_id"].is_unique),
        "historical_loss_2020_constant_rmb": read_csv(HIST_LOSS_OVERALL).iloc[0][
            "price_basis"
        ]
        == "2020 constant RMB",
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Paper-data QA failed: {failed}")

    manifest = pd.DataFrame(writer.records).sort_values("package_file")
    manifest_path = output / "metadata/table_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    source_map = manifest[
        ["package_file", "domain", "status", "source_files"]
    ].rename(columns={"source_files": "direct_source_files"})
    source_map.to_csv(
        output / "metadata/source_to_table_map.csv",
        index=False,
        encoding="utf-8-sig",
    )

    package_qa = {
        "package_version": PACKAGE_VERSION,
        "built_at_utc": BUILD_TIME,
        "checks": checks,
        "checks_passed": int(sum(checks.values())),
        "checks_total": len(checks),
        "all_pass": bool(all(checks.values())),
    }
    (output / "qa/package_qa.json").write_text(
        json.dumps(package_qa, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [{"check": name, "passed": passed} for name, passed in checks.items()]
    ).to_csv(output / "qa/package_qa.csv", index=False, encoding="utf-8-sig")

    version = {
        "package_id": "china_tc_health_paper_data",
        "version": PACKAGE_VERSION,
        "metadata_schema_version": 2,
        "built_at_utc": BUILD_TIME,
        "paper_scope": "2015-2024 empirical analysis and mid-century conditional scenarios",
        "portable_root": ".",
        "external_data_root_token": "CHINA_TC_HEALTH_T9_DATA",
        "source_analysis_qa": {"storm": "23/23", "scenario_change": "24/24", "drivers": "19/19"},
    }
    (output / "metadata/package_version.json").write_text(
        json.dumps(version, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    readme = f"""# 论文分析数据

本目录汇集论文历史评估、本世纪中叶情景、变化归因和稳健性分析所用的数据。
各表的字段、数据来源、情景设定和来源文件见`metadata/`。
来源路径中的`CHINA_TC_HEALTH_T9_DATA/`是外置数据根的逻辑标记，不是本机绝对路径。

- 发布版本：`{PACKAGE_VERSION}`
- 表格数量：47
- 完整性清单：`metadata/SHA256SUMS.txt`
- 构建时包内 QA：`qa/package_qa.json`

## 数据内容

- `historical/`：2015—2024年52个沿海城市的老年人口暴露、综合医院固定资产损失和医疗资源支撑状况。
- `midcentury/`：本世纪中叶STORM情景下城市、海洋经济圈和整个研究区的风灾影响，以及不同重现期结果。
- `comparison/`：不同情景下的风灾影响变化、气候状态效应和城市类型转换。
- `drivers/`：风灾气候状态、人口规模、人口空间分布和城市老龄率对暴露变化的贡献。
- `robustness/`：区位熵判定范围、人口假设、格网分辨率和STORM样本长度的敏感性分析。
- `inputs/`：分析直接使用的医院资源、人口和风灾概率数据。
- `metadata/`：变量说明、数据来源、情景设定、方法参数和表格来源。
- `qa/`：数据完整性与结果一致性检查。

## 主要口径

历史评估采用2015—2024年中国气象局最佳路径资料，用于刻画近期实际发生的风灾影响；
本世纪中叶分析采用STORM合成路径，用于评估未来气候和人口变化情景下的风灾影响。

综合医院医师数按各市当年医师数乘以全国综合医院执业（助理）医师占全部医疗卫生机构同类医师的比例估算。2015—2016 年的医生数按全市口径处理。历史供给份额按十年医师人年之和计算。

综合医院固定资产损失统一按2020年不变价表示。本世纪中叶人口先确定各城市的总人口和
65岁及以上人口，再按照格网人口分布将城市人口分配到城市内部，同一城市内部采用统一的
老龄率。情景分析将综合医院固定资产和医师配置保持在2020年水平，用于衡量医疗资源未随
风灾和人口变化同步调整时的保障压力。

区位熵分类将0.95—1.05视为接近沿海52城总体水平的范围，同时保留连续区位熵数值。

## 校验边界

在代码仓库根目录运行：

```bash
make validate-release PAPER_DATA=release/paper_data
```

校验通过表示本包文件完整、登记表哈希一致，且城市样本、加总关系、区位熵、
情景转换、稳健性和变化分解等包内关系闭合。它不等于已经从全部原始数据独立重算。
完整复现范围和仍缺的输入见仓库根目录`REPRODUCIBILITY.md`。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    checksum_files = [
        path
        for path in output.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS.txt"
    ]
    checksum_path = output / "metadata/SHA256SUMS.txt"
    checksum_path.write_text(
        "\n".join(
            f"{sha256(path)}  {path.relative_to(output)}"
            for path in sorted(checksum_files)
        )
        + "\n",
        encoding="utf-8",
    )

    validation_report = publish_output(output, target_output, args.replace)
    output = target_output

    run_stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    log_dir = PROJECT_ROOT / "08_logs/runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"run_{run_stamp}_build_paper_data.md"
    log.write_text(
        "# Build paper data package\n\n"
        f"- Version: {PACKAGE_VERSION}\n"
        f"- Output: `{output}`\n"
        f"- Data tables before manifest: {len(writer.records)}\n"
        f"- Package QA: {sum(checks.values())}/{len(checks)} passed\n"
        f"- Independent release validation: {validation_report['checks_passed']}/{validation_report['checks_total']} passed\n"
        "- STORM wind fields rerun: no\n"
        "- Old 20260711 future package reused: no\n",
        encoding="utf-8",
    )
    print(json.dumps(package_qa, ensure_ascii=False, indent=2))
    print(f"paper data -> {output}")


if __name__ == "__main__":
    main()
