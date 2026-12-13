#!/usr/bin/env python3
"""Build the 2020-to-mid-century population/climate counterfactual analysis.

Two complementary designs are produced:

1. A direct 2 x 2 comparison using the observed WorldPop 2020 elderly field
   and the Zhang-2050/Chen-within-city elderly field.  This quantifies the
   change in the *whole elderly population field* without calling that change
   pure ageing.
2. A harmonised 2 x 2 x 2 factorial design separating STORM climate state,
   total-population scale/spatial pattern, and city-level 65+ share.  Zhang
   F2-M3 supplies the internally consistent 2020/2050 city totals and age
   shares; WorldPop 2020 and Chen 2050 supply within-city total-population
   weights.  City age shares are uniform within cities in all four population
   combinations, so the age-rate term is not mixed with an age-grid method
   change.

All results retain the same 2020 hospital assets and physician supply.  Beds
are not used in the support indicator.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from compute_scenario_impacts import (
    DATASETS,
    FUTURE_GCMS,
    MAIN_POPULATION_SCHEME,
    MAIN_TOLERANCE,
    REGION_ORDER,
    THRESHOLDS,
    add_lq,
    add_two_stage_diagnostic,
    safe_divide,
)


ROOT = Path(__file__).resolve().parents[2]
FUTURE_POP = (
    ROOT
    / "04_model/future_population/"
    "population_midcentury_city_grid_0p1.parquet"
)
WORLDPOP_2020 = (
    ROOT
    / "04_model/future_population/"
    "population_baseline_2020_city_grid_0p1.parquet"
)
ZHANG_CITY = (
    ROOT
    / "03_clean/future_population/"
    "zhang_f2m3_city_population_age_2020_2050_52cities.csv"
)
STORM_RESULTS = (
    ROOT / "04_model/future_scenario/scenario_impacts_midcentury"
)
GRID_PROBABILITY = (
    STORM_RESULTS
    / "city_grid_expected_annual_exposure_by_dataset_population_scheme.parquet"
)
STORM_CITY = STORM_RESULTS / "city_metrics_by_dataset_population_scheme.csv"
OUT = ROOT / "04_model/future_scenario/scenario_change_2020_midcentury"
QA_DIR = ROOT / "06_results/qa/current/scenario_change"
RUN_STAMP = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
LOG = ROOT / "08_logs/runs" / f"run_{RUN_STAMP}_population_climate_factorial.md"

ACTUAL_2020 = "worldpop_actual_2020_age_grid"
UNIFORM_WORLDPOP_2020 = "worldpop2020_total_city_uniform_worldpop_age"
T0A0 = "zhang2020_total_worldpop_weights_zhang2020_age"
T1A0 = "zhang2050_total_chen_weights_zhang2020_age"
T0A1 = "zhang2020_total_worldpop_weights_zhang2050_age"
T1A1 = "zhang2050_total_chen_weights_zhang2050_age"
SCENARIOS = [ACTUAL_2020, UNIFORM_WORLDPOP_2020, T0A0, T1A0, T0A1, T1A1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_code(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def build_population_scenarios() -> tuple[pd.DataFrame, pd.DataFrame]:
    future = pd.read_parquet(FUTURE_POP)
    future["city_code"] = normalize_code(future["city_code"])
    worldpop = pd.read_parquet(WORLDPOP_2020)
    worldpop["city_code"] = normalize_code(worldpop["city_code"])
    zhang = pd.read_csv(ZHANG_CITY, dtype={"city_code": "string"})
    zhang["city_code"] = normalize_code(zhang["city_code"])

    key = ["city_code", "centroid_id"]
    base = future[
        [
            "study_city_id",
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
            "pop_total_2050",
            "pop_65plus_2050",
        ]
    ].merge(
        worldpop[key + ["pop_total_2020", "pop_65plus_2020"]],
        on=key,
        how="left",
        validate="one_to_one",
    )
    if base[["pop_total_2020", "pop_65plus_2020"]].isna().any().any():
        raise ValueError("WorldPop 2020 does not cover the formal 5,904 keys")

    zhang_columns = [
        "city_code",
        "population_2020",
        "population_65plus_2020",
        "share_65plus_2020",
        "population_2050",
        "population_65plus_2050",
        "share_65plus_2050",
    ]
    base = base.merge(
        zhang[zhang_columns], on="city_code", how="left", validate="many_to_one"
    )
    if base[zhang_columns[1:]].isna().any().any():
        raise ValueError("Zhang city controls failed to align")

    base["worldpop_city_total_2020"] = base.groupby("city_code")[
        "pop_total_2020"
    ].transform("sum")
    base["worldpop_city_65plus_2020"] = base.groupby("city_code")[
        "pop_65plus_2020"
    ].transform("sum")
    base["worldpop_city_share_65plus_2020"] = (
        base["worldpop_city_65plus_2020"] / base["worldpop_city_total_2020"]
    )
    base["worldpop_within_city_total_weight"] = (
        base["pop_total_2020"] / base["worldpop_city_total_2020"]
    )
    base["zhang_total_2020_grid"] = (
        base["worldpop_within_city_total_weight"] * base["population_2020"]
    )

    values = {
        ACTUAL_2020: base["pop_65plus_2020"].to_numpy(float),
        UNIFORM_WORLDPOP_2020: (
            base["pop_total_2020"] * base["worldpop_city_share_65plus_2020"]
        ).to_numpy(float),
        T0A0: (
            base["zhang_total_2020_grid"] * base["share_65plus_2020"]
        ).to_numpy(float),
        T1A0: (base["pop_total_2050"] * base["share_65plus_2020"]).to_numpy(float),
        T0A1: (
            base["zhang_total_2020_grid"] * base["share_65plus_2050"]
        ).to_numpy(float),
        T1A1: (base["pop_total_2050"] * base["share_65plus_2050"]).to_numpy(float),
    }
    meta = base[
        [
            "study_city_id",
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
        ]
    ]
    parts = []
    for scenario, population in values.items():
        part = meta.copy()
        part["population_scenario"] = scenario
        part["population_65plus"] = population
        parts.append(part)
    scenarios = pd.concat(parts, ignore_index=True)
    return scenarios, base


def calculate_metrics(
    scenario_grid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    probability = pd.read_parquet(GRID_PROBABILITY)
    probability["city_code"] = normalize_code(probability["city_code"])
    probability = probability.loc[
        probability["population_scheme"].eq(MAIN_POPULATION_SCHEME),
        [
            "dataset",
            "climate_period",
            "city_code",
            "centroid_id",
            *[f"annual_probability_{name}" for name in THRESHOLDS],
        ],
    ].copy()
    if len(probability) != len(DATASETS) * 5_904:
        raise ValueError("Unexpected STORM grid-probability rows")
    if probability.duplicated(["dataset", "city_code", "centroid_id"]).any():
        raise ValueError("Duplicate STORM probability key")
    if scenario_grid.duplicated(
        ["population_scenario", "city_code", "centroid_id"]
    ).any():
        raise ValueError("Duplicate population-scenario grid key")
    grid = probability.merge(
        scenario_grid,
        on=["city_code", "centroid_id"],
        how="left",
        validate="many_to_many",
    )
    if len(grid) != len(DATASETS) * len(SCENARIOS) * 5_904:
        raise ValueError("Scenario grid expansion failed")
    for threshold_name in THRESHOLDS:
        grid[f"expected_annual_exposed_65plus_{threshold_name}"] = (
            grid["population_65plus"] * grid[f"annual_probability_{threshold_name}"]
        )

    exposure_columns = [
        f"expected_annual_exposed_65plus_{name}" for name in THRESHOLDS
    ]
    city = (
        grid.groupby(
            [
                "dataset",
                "climate_period",
                "population_scenario",
                "city_code",
                "city_name",
                "province",
            ],
            as_index=False,
        )[["population_65plus", *exposure_columns]]
        .sum()
        .rename(
            columns={
                f"expected_annual_exposed_65plus_{name}": f"exposed_65plus_{name}"
                for name in THRESHOLDS
            }
        )
    )
    base_city = pd.read_csv(STORM_CITY, dtype={"city_code": "string"})
    base_city["city_code"] = normalize_code(base_city["city_code"])
    base_city = base_city.loc[
        base_city["population_scheme"].eq(MAIN_POPULATION_SCHEME),
        [
            "dataset",
            "city_code",
            "macro_region",
            "ead_loss_rmb_2020",
            "asset_rmb_2020",
            "physicians_2020",
        ],
    ]
    city = city.merge(
        base_city, on=["dataset", "city_code"], how="left", validate="many_to_one"
    )
    if city[
        ["ead_loss_rmb_2020", "asset_rmb_2020", "physicians_2020"]
    ].isna().any().any():
        raise ValueError("STORM losses/supply failed to align")

    city_parts = []
    for (_, _), frame in city.groupby(["dataset", "population_scenario"], sort=False):
        frame = frame.copy()
        for threshold_name in THRESHOLDS:
            frame[f"exposure_rate_{threshold_name}"] = safe_divide(
                frame[f"exposed_65plus_{threshold_name}"], frame["population_65plus"]
            )
        frame["loss_rate_asset"] = safe_divide(
            frame["ead_loss_rmb_2020"], frame["asset_rmb_2020"]
        )
        frame = add_lq(frame)
        frame = add_two_stage_diagnostic(frame, MAIN_TOLERANCE)
        city_parts.append(frame)
    city = pd.concat(city_parts, ignore_index=True)

    raw_columns = [
        "population_65plus",
        *[f"exposed_65plus_{name}" for name in THRESHOLDS],
        "ead_loss_rmb_2020",
        "asset_rmb_2020",
        "physicians_2020",
    ]
    region_parts = []
    national_rows = []
    for (dataset, scenario), frame in city.groupby(
        ["dataset", "population_scenario"], sort=False
    ):
        region = (
            frame.groupby("macro_region", as_index=False)[raw_columns]
            .sum()
            .set_index("macro_region")
            .reindex(REGION_ORDER)
            .reset_index()
        )
        region["dataset"] = dataset
        region["climate_period"] = frame["climate_period"].iloc[0]
        region["population_scenario"] = scenario
        for threshold_name in THRESHOLDS:
            region[f"exposure_rate_{threshold_name}"] = safe_divide(
                region[f"exposed_65plus_{threshold_name}"], region["population_65plus"]
            )
        region["loss_rate_asset"] = safe_divide(
            region["ead_loss_rmb_2020"], region["asset_rmb_2020"]
        )
        region = add_lq(region)
        region = add_two_stage_diagnostic(region, MAIN_TOLERANCE)
        region_parts.append(region)

        row = {
            "dataset": dataset,
            "climate_period": frame["climate_period"].iloc[0],
            "population_scenario": scenario,
            **{column: float(frame[column].sum()) for column in raw_columns},
        }
        for threshold_name in THRESHOLDS:
            row[f"exposure_rate_{threshold_name}"] = (
                row[f"exposed_65plus_{threshold_name}"] / row["population_65plus"]
            )
        row["loss_rate_asset"] = row["ead_loss_rmb_2020"] / row["asset_rmb_2020"]
        national_rows.append(row)
    region = pd.concat(region_parts, ignore_index=True)
    national = pd.DataFrame(national_rows)
    return grid, city, region, national


def merge_values(
    frame: pd.DataFrame,
    id_columns: list[str],
    combinations: dict[str, tuple[str, str]],
    value_column: str,
) -> pd.DataFrame:
    merged = None
    for label, (dataset, scenario) in combinations.items():
        piece = frame.loc[
            frame["dataset"].eq(dataset)
            & frame["population_scenario"].eq(scenario),
            [*id_columns, value_column],
        ].rename(columns={value_column: label})
        if merged is None:
            merged = piece
        else:
            merged = merged.merge(piece, on=id_columns, how="inner", validate="one_to_one")
    if merged is None:
        raise ValueError("No counterfactual values to merge")
    return merged


def three_factor_decomposition(
    frame: pd.DataFrame,
    id_columns: list[str],
) -> pd.DataFrame:
    work = frame.copy()
    local_ids = list(id_columns)
    if not local_ids:
        work["scope_id"] = "52_cities_total"
        local_ids = ["scope_id"]
    rows = []
    for gcm in FUTURE_GCMS:
        combinations = {
            "y000_present_climate_total2020_age2020": ("IBTRACS", T0A0),
            "y100_future_climate_total2020_age2020": (gcm, T0A0),
            "y010_present_climate_total2050_age2020": ("IBTRACS", T1A0),
            "y001_present_climate_total2020_age2050": ("IBTRACS", T0A1),
            "y110_future_climate_total2050_age2020": (gcm, T1A0),
            "y101_future_climate_total2020_age2050": (gcm, T0A1),
            "y011_present_climate_total2050_age2050": ("IBTRACS", T1A1),
            "y111_future_climate_total2050_age2050": (gcm, T1A1),
        }
        for threshold_name in THRESHOLDS:
            metric = f"exposed_65plus_{threshold_name}"
            out = merge_values(work, local_ids, combinations, metric)
            y000 = out["y000_present_climate_total2020_age2020"]
            y100 = out["y100_future_climate_total2020_age2020"]
            y010 = out["y010_present_climate_total2050_age2020"]
            y001 = out["y001_present_climate_total2020_age2050"]
            y110 = out["y110_future_climate_total2050_age2020"]
            y101 = out["y101_future_climate_total2020_age2050"]
            y011 = out["y011_present_climate_total2050_age2050"]
            y111 = out["y111_future_climate_total2050_age2050"]
            out["gcm"] = gcm
            out["threshold"] = threshold_name
            out["main_effect_climate_at_total2020_age2020"] = y100 - y000
            out["main_effect_total_field_at_present_climate_age2020"] = y010 - y000
            out["main_effect_age_rate_at_present_climate_total2020"] = y001 - y000
            out["interaction_climate_total_at_age2020"] = y110 - y100 - y010 + y000
            out["interaction_climate_age_at_total2020"] = y101 - y100 - y001 + y000
            out["interaction_total_age_at_present_climate"] = y011 - y010 - y001 + y000
            out["interaction_climate_total_age"] = (
                y111 - y110 - y101 - y011 + y100 + y010 + y001 - y000
            )
            out["combined_change"] = y111 - y000
            component_columns = [
                "main_effect_climate_at_total2020_age2020",
                "main_effect_total_field_at_present_climate_age2020",
                "main_effect_age_rate_at_present_climate_total2020",
                "interaction_climate_total_at_age2020",
                "interaction_climate_age_at_total2020",
                "interaction_total_age_at_present_climate",
                "interaction_climate_total_age",
            ]
            out["component_sum_error"] = out[component_columns].sum(axis=1) - out[
                "combined_change"
            ]
            out["climate_effect_at_total2050_age2050"] = y111 - y011
            out["total_field_effect_at_future_climate_age2050"] = y111 - y101
            out["age_rate_effect_at_future_climate_total2050"] = y111 - y110
            out["climate_age_interaction_at_total2050"] = (
                (y111 - y110) - (y011 - y010)
            )
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def two_factor_elderly_field_decomposition(
    frame: pd.DataFrame,
    id_columns: list[str],
) -> pd.DataFrame:
    work = frame.copy()
    local_ids = list(id_columns)
    if not local_ids:
        work["scope_id"] = "52_cities_total"
        local_ids = ["scope_id"]
    rows = []
    for gcm in FUTURE_GCMS:
        combinations = {
            "y00_present_climate_worldpop2020_elderly": ("IBTRACS", ACTUAL_2020),
            "y10_future_climate_worldpop2020_elderly": (gcm, ACTUAL_2020),
            "y01_present_climate_zhangchen2050_elderly": ("IBTRACS", T1A1),
            "y11_future_climate_zhangchen2050_elderly": (gcm, T1A1),
        }
        for threshold_name in THRESHOLDS:
            metric = f"exposed_65plus_{threshold_name}"
            out = merge_values(work, local_ids, combinations, metric)
            y00 = out["y00_present_climate_worldpop2020_elderly"]
            y10 = out["y10_future_climate_worldpop2020_elderly"]
            y01 = out["y01_present_climate_zhangchen2050_elderly"]
            y11 = out["y11_future_climate_zhangchen2050_elderly"]
            out["gcm"] = gcm
            out["threshold"] = threshold_name
            out["climate_effect_at_worldpop2020_elderly_field"] = y10 - y00
            out["elderly_field_change_at_present_climate"] = y01 - y00
            out["climate_elderly_field_interaction"] = y11 - y10 - y01 + y00
            out["combined_change"] = y11 - y00
            out["component_sum_error"] = (
                out["climate_effect_at_worldpop2020_elderly_field"]
                + out["elderly_field_change_at_present_climate"]
                + out["climate_elderly_field_interaction"]
                - out["combined_change"]
            )
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def uniform_age_sensitivity(
    frame: pd.DataFrame,
    id_columns: list[str],
) -> pd.DataFrame:
    work = frame.copy()
    local_ids = list(id_columns)
    if not local_ids:
        work["scope_id"] = "52_cities_total"
        local_ids = ["scope_id"]
    rows = []
    for dataset in DATASETS:
        combinations = {
            "worldpop_actual_age_grid": (dataset, ACTUAL_2020),
            "worldpop_city_uniform_age": (dataset, UNIFORM_WORLDPOP_2020),
        }
        for threshold_name in THRESHOLDS:
            metric = f"exposed_65plus_{threshold_name}"
            out = merge_values(work, local_ids, combinations, metric)
            out["dataset"] = dataset
            out["threshold"] = threshold_name
            out["absolute_difference_uniform_minus_actual"] = (
                out["worldpop_city_uniform_age"] - out["worldpop_actual_age_grid"]
            )
            out["relative_difference_uniform_minus_actual"] = safe_divide(
                out["absolute_difference_uniform_minus_actual"],
                out["worldpop_actual_age_grid"],
            )
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def classification_transition(
    city: pd.DataFrame,
    baseline_scenario: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = city.loc[
        city["dataset"].eq("IBTRACS")
        & city["population_scenario"].eq(baseline_scenario),
        [
            "city_code",
            "city_name",
            "province",
            "macro_region",
            "D_ratio",
            "R_ratio",
            "S_ratio",
            "pressure_profile",
            "S_state",
            "core_compound_mismatch",
        ],
    ].rename(columns=lambda column: f"baseline_{column}" if column not in {
        "city_code", "city_name", "province", "macro_region"
    } else column)
    rows = []
    for gcm in FUTURE_GCMS:
        future = city.loc[
            city["dataset"].eq(gcm) & city["population_scenario"].eq(T1A1),
            [
                "city_code",
                "D_ratio",
                "R_ratio",
                "S_ratio",
                "pressure_profile",
                "S_state",
                "core_compound_mismatch",
            ],
        ].rename(
            columns={
                column: f"future_{column}"
                for column in [
                    "D_ratio",
                    "R_ratio",
                    "S_ratio",
                    "pressure_profile",
                    "S_state",
                    "core_compound_mismatch",
                ]
            }
        )
        out = baseline.merge(future, on="city_code", validate="one_to_one")
        out["gcm"] = gcm
        before = out["baseline_core_compound_mismatch"].astype(bool)
        after = out["future_core_compound_mismatch"].astype(bool)
        out["transition"] = np.select(
            [before & after, ~before & after, before & ~after],
            ["persistent_core", "new_core", "no_longer_core"],
            default="non_core_in_both",
        )
        rows.append(out)
    detail = pd.concat(rows, ignore_index=True)
    detail["baseline_population_scenario"] = baseline_scenario
    stability = (
        detail.groupby(
            [
                "city_code",
                "city_name",
                "province",
                "macro_region",
                "baseline_core_compound_mismatch",
            ],
            as_index=False,
        )
        .agg(
            future_core_gcm_count=("future_core_compound_mismatch", "sum"),
            future_pressure_profile_nunique=("future_pressure_profile", "nunique"),
            future_support_state_nunique=("future_S_state", "nunique"),
            future_D_min=("future_D_ratio", "min"),
            future_D_median=("future_D_ratio", "median"),
            future_D_max=("future_D_ratio", "max"),
            future_R_min=("future_R_ratio", "min"),
            future_R_median=("future_R_ratio", "median"),
            future_R_max=("future_R_ratio", "max"),
            future_S_min=("future_S_ratio", "min"),
            future_S_median=("future_S_ratio", "median"),
            future_S_max=("future_S_ratio", "max"),
        )
    )
    stability["future_core_all_four_gcms"] = stability["future_core_gcm_count"].eq(4)
    baseline_core = stability["baseline_core_compound_mismatch"].astype(bool)
    future_all = stability["future_core_all_four_gcms"]
    future_none = stability["future_core_gcm_count"].eq(0)
    stability["transition_all_four_gcms"] = np.select(
        [
            baseline_core & future_all,
            ~baseline_core & future_all,
            baseline_core & future_none,
            ~baseline_core & future_none,
        ],
        ["persistent_core", "new_core", "no_longer_core_in_all_four", "stable_non_core"],
        default="climate_model_dependent",
    )
    stability["baseline_population_scenario"] = baseline_scenario
    return detail, stability


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    scenario_grid, scenario_base = build_population_scenarios()
    grid, city, region, national = calculate_metrics(scenario_grid)

    factorial_city = three_factor_decomposition(
        city, ["city_code", "city_name", "province", "macro_region"]
    )
    factorial_region = three_factor_decomposition(region, ["macro_region"])
    factorial_national = three_factor_decomposition(national, [])
    field_city = two_factor_elderly_field_decomposition(
        city, ["city_code", "city_name", "province", "macro_region"]
    )
    field_region = two_factor_elderly_field_decomposition(region, ["macro_region"])
    field_national = two_factor_elderly_field_decomposition(national, [])
    uniform_city = uniform_age_sensitivity(
        city, ["city_code", "city_name", "province", "macro_region"]
    )
    uniform_region = uniform_age_sensitivity(region, ["macro_region"])
    uniform_national = uniform_age_sensitivity(national, [])
    transition_detail, transition_stability = classification_transition(city, ACTUAL_2020)
    harmonised_transition_detail, harmonised_transition_stability = (
        classification_transition(city, T0A0)
    )
    transition_matrix_parts = []
    for comparison_name, detail in [
        ("worldpop2020_to_zhangchen2050", transition_detail),
        ("harmonised_zhang2020_to_zhang2050", harmonised_transition_detail),
    ]:
        matrix = detail.copy()
        matrix["baseline_two_stage_state"] = (
            matrix["baseline_pressure_profile"] + " | " + matrix["baseline_S_state"]
        )
        matrix["future_two_stage_state"] = (
            matrix["future_pressure_profile"] + " | " + matrix["future_S_state"]
        )
        matrix = (
            matrix.groupby(
                ["gcm", "baseline_two_stage_state", "future_two_stage_state"],
                as_index=False,
            )
            .size()
            .rename(columns={"size": "city_count"})
        )
        matrix["comparison"] = comparison_name
        transition_matrix_parts.append(matrix)
    two_stage_transition_matrix = pd.concat(transition_matrix_parts, ignore_index=True)

    checks = []
    def check(name: str, observed, expected, passed: bool) -> None:
        checks.append(
            {
                "check": name,
                "observed": observed,
                "expected_or_tolerance": expected,
                "passed": bool(passed),
            }
        )

    check("scenario_grid_rows", len(scenario_grid), 6 * 5_904, len(scenario_grid) == 6 * 5_904)
    scenario_key_duplicates = int(
        scenario_grid.duplicated(
            ["population_scenario", "city_code", "centroid_id"]
        ).sum()
    )
    check(
        "population_scenario_key_duplicates",
        scenario_key_duplicates,
        0,
        scenario_key_duplicates == 0,
    )
    check("expanded_grid_rows", len(grid), 5 * 6 * 5_904, len(grid) == 5 * 6 * 5_904)
    check("city_metric_rows", len(city), 5 * 6 * 52, len(city) == 5 * 6 * 52)
    check("region_metric_rows", len(region), 5 * 6 * 3, len(region) == 5 * 6 * 3)
    check("national_metric_rows", len(national), 5 * 6, len(national) == 5 * 6)
    check(
        "negative_population_count",
        int((scenario_grid["population_65plus"] < 0).sum()),
        0,
        not (scenario_grid["population_65plus"] < 0).any(),
    )
    future_main_difference = float(
        np.max(
            np.abs(
                scenario_grid.loc[
                    scenario_grid["population_scenario"].eq(T1A1), "population_65plus"
                ].to_numpy(float)
                - scenario_base["pop_65plus_2050"].to_numpy(float)
            )
        )
    )
    check("T1A1_matches_formal_future_population_max_abs", future_main_difference, 1e-8, future_main_difference < 1e-8)
    probability_columns = [f"annual_probability_{name}" for name in THRESHOLDS]
    probability_valid = bool(
        ((grid[probability_columns] >= 0) & (grid[probability_columns] <= 1)).all().all()
    )
    check("annual_probabilities_in_0_1", probability_valid, True, probability_valid)
    wp_actual = scenario_grid.loc[
        scenario_grid["population_scenario"].eq(ACTUAL_2020), "population_65plus"
    ].sum()
    wp_uniform = scenario_grid.loc[
        scenario_grid["population_scenario"].eq(UNIFORM_WORLDPOP_2020), "population_65plus"
    ].sum()
    check("worldpop_actual_uniform_total_abs_difference", abs(wp_actual - wp_uniform), 1e-6, abs(wp_actual - wp_uniform) < 1e-6)

    scenario_city = scenario_grid.groupby(
        ["population_scenario", "city_code"], as_index=False
    )["population_65plus"].sum()
    controls = scenario_base.drop_duplicates("city_code").copy()
    controls[ACTUAL_2020] = controls["worldpop_city_65plus_2020"]
    controls[UNIFORM_WORLDPOP_2020] = controls["worldpop_city_65plus_2020"]
    controls[T0A0] = controls["population_65plus_2020"]
    controls[T1A0] = controls["population_2050"] * controls["share_65plus_2020"]
    controls[T0A1] = controls["population_2020"] * controls["share_65plus_2050"]
    controls[T1A1] = controls["population_65plus_2050"]
    control_long = controls.melt(
        id_vars="city_code",
        value_vars=SCENARIOS,
        var_name="population_scenario",
        value_name="expected_population_65plus",
    )
    control_check = scenario_city.merge(
        control_long,
        on=["population_scenario", "city_code"],
        validate="one_to_one",
    )
    population_control_error = float(
        np.max(
            np.abs(
                control_check["population_65plus"]
                - control_check["expected_population_65plus"]
            )
            / np.maximum(np.abs(control_check["expected_population_65plus"]), 1.0)
        )
    )
    check(
        "six_scenario_city_population_control_max_relative_error",
        population_control_error,
        1e-12,
        population_control_error < 1e-12,
    )

    formal = pd.read_csv(STORM_CITY, dtype={"city_code": "string"})
    formal["city_code"] = normalize_code(formal["city_code"])
    formal = formal.loc[formal["population_scheme"].eq(MAIN_POPULATION_SCHEME)]
    rebuilt = city.loc[city["population_scenario"].eq(T1A1)]
    comparison = rebuilt.merge(
        formal[
            [
                "dataset",
                "city_code",
                "population_65plus",
                *[f"exposed_65plus_{name}" for name in THRESHOLDS],
            ]
        ],
        on=["dataset", "city_code"],
        suffixes=("_rebuilt", "_formal"),
        validate="one_to_one",
    )
    compare_columns = ["population_65plus", *[f"exposed_65plus_{name}" for name in THRESHOLDS]]
    max_formal_relative_error = 0.0
    for column in compare_columns:
        error = (
            comparison[f"{column}_rebuilt"] - comparison[f"{column}_formal"]
        ).abs() / np.maximum(comparison[f"{column}_formal"].abs(), 1.0)
        max_formal_relative_error = max(max_formal_relative_error, float(error.max()))
    check("T1A1_metrics_match_formal_max_relative_error", max_formal_relative_error, 1e-12, max_formal_relative_error < 1e-12)

    region_counts = city[["city_code", "macro_region"]].drop_duplicates()[
        "macro_region"
    ].value_counts().to_dict()
    expected_region_counts = {"北部海洋经济圈": 17, "东部海洋经济圈": 9, "南部海洋经济圈": 26}
    check(
        "three_marine_circle_city_counts",
        str(region_counts),
        str(expected_region_counts),
        region_counts == expected_region_counts,
    )
    share_columns = [
        "population_65plus_share",
        "exposed_65plus_share",
        "ead_loss_share",
        "asset_share",
        "physicians_share",
    ]
    city_share_error = float(
        np.max(
            np.abs(
                city.groupby(["dataset", "population_scenario"])[share_columns]
                .sum()
                .to_numpy()
                - 1.0
            )
        )
    )
    region_share_error = float(
        np.max(
            np.abs(
                region.groupby(["dataset", "population_scenario"])[share_columns]
                .sum()
                .to_numpy()
                - 1.0
            )
        )
    )
    check("city_LQ_share_max_abs_error", city_share_error, 1e-12, city_share_error < 1e-12)
    check("region_LQ_share_max_abs_error", region_share_error, 1e-12, region_share_error < 1e-12)
    identity_error = float(
        max(city["S_identity_error"].abs().max(), region["S_identity_error"].abs().max())
    )
    check("S_equals_B_over_D_max_abs_error", identity_error, 1e-12, identity_error < 1e-12)
    lq_finite = bool(
        np.isfinite(city[["D_ratio", "R_ratio", "S_ratio"]]).all().all()
        and np.isfinite(region[["D_ratio", "R_ratio", "S_ratio"]]).all().all()
    )
    check("all_LQ_values_finite", lq_finite, True, lq_finite)

    factorial_frames = [factorial_city, factorial_region, factorial_national]
    factorial_error = max(float(frame["component_sum_error"].abs().max()) for frame in factorial_frames)
    factorial_scale = max(float(frame["combined_change"].abs().max()) for frame in factorial_frames)
    check("three_factor_component_closure_relative", factorial_error / max(factorial_scale, 1.0), 1e-12, factorial_error / max(factorial_scale, 1.0) < 1e-12)
    field_frames = [field_city, field_region, field_national]
    field_error = max(float(frame["component_sum_error"].abs().max()) for frame in field_frames)
    field_scale = max(float(frame["combined_change"].abs().max()) for frame in field_frames)
    check("two_factor_component_closure_relative", field_error / max(field_scale, 1.0), 1e-12, field_error / max(field_scale, 1.0) < 1e-12)
    check("classification_transition_rows", len(transition_detail), 4 * 52, len(transition_detail) == 4 * 52)
    check("classification_stability_rows", len(transition_stability), 52, len(transition_stability) == 52)
    check(
        "harmonised_classification_transition_rows",
        len(harmonised_transition_detail),
        4 * 52,
        len(harmonised_transition_detail) == 4 * 52,
    )
    check(
        "harmonised_classification_stability_rows",
        len(harmonised_transition_stability),
        52,
        len(harmonised_transition_stability) == 52,
    )
    check(
        "two_stage_transition_matrix_city_count",
        int(two_stage_transition_matrix["city_count"].sum()),
        2 * 4 * 52,
        int(two_stage_transition_matrix["city_count"].sum()) == 2 * 4 * 52,
    )

    qa = pd.DataFrame(checks)
    if not qa["passed"].all():
        raise RuntimeError(f"QA failed:\n{qa.loc[~qa.passed].to_string(index=False)}")

    scenario_grid.to_parquet(OUT / "population_scenario_grid_5904.parquet", index=False)
    city.to_csv(OUT / "city_metrics_six_population_scenarios.csv", index=False, encoding="utf-8-sig")
    region.to_csv(OUT / "three_marine_circle_metrics_six_population_scenarios.csv", index=False, encoding="utf-8-sig")
    national.to_csv(OUT / "national_metrics_six_population_scenarios.csv", index=False, encoding="utf-8-sig")
    factorial_city.to_csv(OUT / "factorial_3way_city.csv", index=False, encoding="utf-8-sig")
    factorial_region.to_csv(OUT / "factorial_3way_three_marine_circle.csv", index=False, encoding="utf-8-sig")
    factorial_national.to_csv(OUT / "factorial_3way_national.csv", index=False, encoding="utf-8-sig")
    field_city.to_csv(OUT / "elderly_field_2way_city.csv", index=False, encoding="utf-8-sig")
    field_region.to_csv(OUT / "elderly_field_2way_three_marine_circle.csv", index=False, encoding="utf-8-sig")
    field_national.to_csv(OUT / "elderly_field_2way_national.csv", index=False, encoding="utf-8-sig")
    uniform_city.to_csv(OUT / "city_uniform_age_sensitivity_city.csv", index=False, encoding="utf-8-sig")
    uniform_region.to_csv(OUT / "city_uniform_age_sensitivity_three_marine_circle.csv", index=False, encoding="utf-8-sig")
    uniform_national.to_csv(OUT / "city_uniform_age_sensitivity_national.csv", index=False, encoding="utf-8-sig")
    transition_detail.to_csv(OUT / "baseline2020_to_future2050_city_transition_by_gcm.csv", index=False, encoding="utf-8-sig")
    transition_stability.to_csv(OUT / "baseline2020_to_future2050_city_transition_stability.csv", index=False, encoding="utf-8-sig")
    harmonised_transition_detail.to_csv(
        OUT / "harmonised_zhang2020_to_2050_city_transition_by_gcm.csv",
        index=False,
        encoding="utf-8-sig",
    )
    harmonised_transition_stability.to_csv(
        OUT / "harmonised_zhang2020_to_2050_city_transition_stability.csv",
        index=False,
        encoding="utf-8-sig",
    )
    two_stage_transition_matrix.to_csv(
        OUT / "two_stage_state_transition_counts_by_gcm.csv",
        index=False,
        encoding="utf-8-sig",
    )
    qa.to_csv(QA_DIR / "qa_checks.csv", index=False, encoding="utf-8-sig")

    output_hashes = {
        path.name: sha256(path)
        for path in sorted(OUT.iterdir())
        if path.is_file()
    }

    summary = {
        "qa_pass": True,
        "checks_passed": int(qa["passed"].sum()),
        "checks_total": int(len(qa)),
        "inputs": {
            "worldpop_2020": str(WORLDPOP_2020),
            "worldpop_2020_sha256": sha256(WORLDPOP_2020),
            "future_population": str(FUTURE_POP),
            "future_population_sha256": sha256(FUTURE_POP),
            "zhang_city": str(ZHANG_CITY),
            "zhang_city_sha256": sha256(ZHANG_CITY),
            "grid_probability": str(GRID_PROBABILITY),
            "grid_probability_sha256": sha256(GRID_PROBABILITY),
        },
        "population_scenarios": SCENARIOS,
        "baseline_core_city_count": int(
            transition_stability["baseline_core_compound_mismatch"].sum()
        ),
        "future_core_all_four_gcm_count": int(
            transition_stability["future_core_all_four_gcms"].sum()
        ),
        "harmonised_baseline_core_city_count": int(
            harmonised_transition_stability["baseline_core_compound_mismatch"].sum()
        ),
        "output_hashes": output_hashes,
    }
    with (QA_DIR / "qa_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    national_main = national.loc[
        national["population_scenario"].isin([ACTUAL_2020, T1A1])
        & national["dataset"].isin(["IBTRACS", *FUTURE_GCMS])
    ]
    baseline = national_main.loc[
        national_main["dataset"].eq("IBTRACS")
        & national_main["population_scenario"].eq(ACTUAL_2020)
    ].iloc[0]
    future = national_main.loc[
        national_main["dataset"].isin(FUTURE_GCMS)
        & national_main["population_scenario"].eq(T1A1)
    ]
    stable_new = transition_stability.loc[
        transition_stability["transition_all_four_gcms"].eq("new_core"), "city_name"
    ].tolist()
    LOG.write_text(
        "# STORM人口—气候反事实与三因素分解（2026-07-12）\n\n"
        f"- WorldPop 2020实际老年人口场 × STORM现状气候：≥17.2 m/s年均暴露"
        f"{baseline['exposed_65plus_ge17p2']/1e4:,.2f}万人。\n"
        f"- Zhang—Chen约2050年老年人口场 × 四个未来气候模式：≥17.2 m/s年均暴露范围"
        f"{future['exposed_65plus_ge17p2'].min()/1e4:,.2f}—"
        f"{future['exposed_65plus_ge17p2'].max()/1e4:,.2f}万人。\n"
        f"- 2020基线核心城市：{int(transition_stability['baseline_core_compound_mismatch'].sum())}个；"
        f"未来四模式共同核心城市：{int(transition_stability['future_core_all_four_gcms'].sum())}个。\n"
        f"- 四模式共同新增核心城市：{'、'.join(stable_new) if stable_new else '无'}。\n"
        "- 三因素设计：气候统计态、总人口规模与空间格局、城市65岁及以上人口比例。"
        "人口变化项和老龄率变化项分开计算，不把65岁及以上人口总量变化直接称为人口老龄化贡献。\n"
        f"- 质量检查：{int(qa['passed'].sum())}/{len(qa)}通过。\n",
        encoding="utf-8",
    )
    print(f"QA {int(qa['passed'].sum())}/{len(qa)} passed", flush=True)
    print(f"outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
