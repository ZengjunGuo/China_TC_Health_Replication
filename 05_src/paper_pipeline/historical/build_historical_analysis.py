#!/usr/bin/env python3
"""Build the historical paper-analysis tables from current formal model outputs.

This entry point replaces the former dependency on the frozen ``handoff_v2``
``city_year_master.csv`` and ``city_period_master.csv`` files.  It reads the
formal 2015--2024 population-exposure, hospital-impact and hospital-resource
city-year tables, reconstructs their joined analysis table, recomputes the
continuous location quotients, applies the registered tolerance rules, and
builds the three marine-economic-circle summaries used by the paper release.

The command is deliberately non-destructive.  Its default target is below
``build/`` and it refuses to replace an existing output unless ``--overwrite``
is supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PIPELINE_ROOT = PROJECT_ROOT / "05_src/paper_pipeline"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.lq import add_two_stage_diagnostic, lq_states  # noqa: E402

DEFAULT_EXPOSURE = (
    PROJECT_ROOT
    / "04_model/exposure_population_cma_h08_1h_rmw/"
    "elderly_population_exposure_city_year_2015_2024.csv"
)
DEFAULT_IMPACT = (
    PROJECT_ROOT
    / "04_model/impact/health_assets_cma_h08_1h_rmw_constant2020/"
    "general_hospital_fixed_asset_impact_city_year_2015_2024_rmb_2020.csv"
)
DEFAULT_SUPPLY = (
    PROJECT_ROOT
    / "04_model/exposure_health_general_hospital_cma_h08_1h_rmw/"
    "general_hospital_supply_exposure_city_year_2015_2024.csv"
)
DEFAULT_MISMATCH_REFERENCE = (
    PROJECT_ROOT
    / "04_model/mismatch/"
    "city_period_mismatch_diagnostic_cma_h08_1h_rmw_constant2020.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "build/historical_analysis"
DEFAULT_REFERENCE = PROJECT_ROOT / "04_model/mismatch/historical_analysis"

YEARS = tuple(range(2015, 2025))
TOLERANCES = (0.00, 0.01, 0.05, 0.10)
MAIN_TOLERANCE = 0.05
BOOTSTRAP_REPS = 20_000
RANDOM_SEED = 20_260_710
NUMERIC_ABS_TOLERANCE = 1e-10
NUMERIC_REL_TOLERANCE = 1e-12
CITY_KEY = ["city_code", "city_name", "province"]
CITY_YEAR_KEY = ["year", *CITY_KEY]

OUTPUT_FILES = (
    "city_year_master.csv",
    "city_period_master.csv",
    "historical_lq_threshold_sensitivity_city.csv",
    "historical_lq_threshold_sensitivity_summary.csv",
    "historical_lq_leave_one_year_out.csv",
    "historical_lq_year_cluster_bootstrap.csv",
    "historical_two_stage_diagnostic_main_5pct.csv",
    "regional_lq_historical_three_marine_economic_circles.csv",
    "regional_historical_annual_metrics.csv",
    "regional_historical_kendall_trends.csv",
    "historical_analysis_source_manifest.csv",
    "historical_analysis_qa.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exposure-city-year", type=Path, default=DEFAULT_EXPOSURE)
    parser.add_argument("--impact-city-year", type=Path, default=DEFAULT_IMPACT)
    parser.add_argument("--supply-city-year", type=Path, default=DEFAULT_SUPPLY)
    parser.add_argument(
        "--mismatch-reference",
        type=Path,
        default=DEFAULT_MISMATCH_REFERENCE,
        help="Optional current mismatch table used only for an independent QA comparison.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REFERENCE,
        help="Optional registered historical-analysis directory for semantic comparison.",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPS)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def normalize_city_code(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["city_code"] = out["city_code"].astype("string").str.zfill(6)
    return out


def read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label}: {path}")
    return normalize_city_code(
        pd.read_csv(path, encoding="utf-8-sig", dtype={"city_code": "string"})
    )


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    left = pd.to_numeric(numerator, errors="coerce").to_numpy(dtype=float)
    right = pd.to_numeric(denominator, errors="coerce").to_numpy(dtype=float)
    result = np.full(len(left), np.nan, dtype=float)
    np.divide(left, right, out=result, where=right != 0)
    return pd.Series(result, index=numerator.index)


def validate_city_year_keys(frame: pd.DataFrame, label: str) -> None:
    if frame[CITY_YEAR_KEY].isna().any().any():
        raise ValueError(f"{label} contains missing city-year keys")
    duplicates = int(frame.duplicated(CITY_YEAR_KEY).sum())
    if duplicates:
        raise ValueError(f"{label} contains {duplicates} duplicate city-year keys")
    years = tuple(sorted(frame["year"].astype(int).unique()))
    if years != YEARS:
        raise ValueError(f"{label} years are {years}, expected {YEARS}")
    city_counts = frame.groupby("year")["city_code"].nunique()
    if len(city_counts) != len(YEARS) or not city_counts.eq(52).all():
        raise ValueError(
            f"{label} must contain 52 unique cities in every year: "
            f"{city_counts.to_dict()}"
        )


def classify_legacy_four_type(
    demand: float, supply: float, loss: float, tolerance: float = 0.01
) -> str:
    """Return the registered four-type diagnostic used by the continuous table."""
    lower, upper = 1.0 - tolerance, 1.0 + tolerance
    if not demand > upper:
        return "non_prominent"
    if not np.isfinite(supply) or supply >= lower:
        return "pressure_supported"
    return (
        "compound_mismatch"
        if loss > upper
        else "single_pressure_supply_constraint"
    )


def add_lq_by_group(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    out = frame.copy()
    components = {
        "pop_65plus": "pop65_share",
        "exposed_65plus_ge17p2": "exposed65_share",
        "asset_rmb_2020": "asset_share",
        "loss_rmb_2020": "loss_share",
        "physicians": "physician_share",
    }
    for source, target in components.items():
        totals = out.groupby(group)[source].transform("sum")
        out[target] = safe_divide(out[source], totals)
    out["D_ratio"] = safe_divide(out["exposed65_share"], out["pop65_share"])
    out["R_ratio"] = safe_divide(out["loss_share"], out["asset_share"])
    out["S_ratio"] = safe_divide(out["physician_share"], out["exposed65_share"])
    return out


def build_city_year(
    exposure_path: Path, impact_path: Path, supply_path: Path
) -> pd.DataFrame:
    exposure = read_csv(exposure_path, "population exposure")
    impact = read_csv(impact_path, "hospital impact")
    supply = read_csv(supply_path, "hospital supply")
    validate_city_year_keys(exposure, "population exposure")
    validate_city_year_keys(impact, "hospital impact")
    validate_city_year_keys(supply, "hospital supply")

    require_columns(
        exposure,
        {
            *CITY_YEAR_KEY,
            "pop_total",
            "pop_65plus",
            "pop_80plus",
            "pop_65plus_any_event_exposed_ge_17p2",
            "pop_65plus_any_event_exposed_ge_32p7",
            "pop_80plus_any_event_exposed_ge_17p2",
        },
        "population exposure",
    )
    require_columns(
        impact,
        {
            *CITY_YEAR_KEY,
            "general_hospital_fixed_asset_exposure_value_rmb_2020",
            "general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020",
            "max_event_loss_rmb_2020",
            "n_loss_events",
            "impact_ratio",
        },
        "hospital impact",
    )
    require_columns(
        supply,
        {
            *CITY_YEAR_KEY,
            "total_general_hospital_beds",
            "total_general_hospital_physicians",
        },
        "hospital supply",
    )

    out = exposure[
        CITY_YEAR_KEY
        + [
            "pop_total",
            "pop_65plus",
            "pop_80plus",
            "pop_65plus_any_event_exposed_ge_17p2",
            "pop_65plus_any_event_exposed_ge_32p7",
            "pop_80plus_any_event_exposed_ge_17p2",
        ]
    ].rename(
        columns={
            "pop_65plus_any_event_exposed_ge_17p2": "exposed_65plus_ge17p2",
            "pop_65plus_any_event_exposed_ge_32p7": "exposed_65plus_ge32p7",
            "pop_80plus_any_event_exposed_ge_17p2": "exposed_80plus_ge17p2",
        }
    )
    out = out.merge(
        impact[
            CITY_YEAR_KEY
            + [
                "general_hospital_fixed_asset_exposure_value_rmb_2020",
                "general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020",
                "max_event_loss_rmb_2020",
                "n_loss_events",
                "impact_ratio",
            ]
        ],
        on=CITY_YEAR_KEY,
        how="inner",
        validate="one_to_one",
    ).rename(
        columns={
            "general_hospital_fixed_asset_modeled_annual_event_loss_rmb_2020": (
                "loss_rmb_2020"
            )
        }
    )
    out = out.merge(
        supply[
            CITY_YEAR_KEY
            + [
                "total_general_hospital_beds",
                "total_general_hospital_physicians",
            ]
        ],
        on=CITY_YEAR_KEY,
        how="inner",
        validate="one_to_one",
    ).rename(
        columns={
            "total_general_hospital_beds": "beds",
            "total_general_hospital_physicians": "physicians",
        }
    )
    if len(out) != len(YEARS) * 52:
        raise ValueError(f"joined historical city-year rows={len(out)}, expected 520")

    out["asset_rmb_2020"] = out[
        "general_hospital_fixed_asset_exposure_value_rmb_2020"
    ]
    out["loss_rate"] = safe_divide(out["loss_rmb_2020"], out["asset_rmb_2020"])
    out["exposure_rate_65plus"] = safe_divide(
        out["exposed_65plus_ge17p2"], out["pop_65plus"]
    )
    out = add_lq_by_group(out, "year")
    out["mismatch_class"] = [
        classify_legacy_four_type(row.D_ratio, row.S_ratio, row.R_ratio)
        for row in out.itertuples()
    ]

    final_columns = [
        *CITY_YEAR_KEY,
        "pop_total",
        "pop_65plus",
        "pop_80plus",
        "exposed_65plus_ge17p2",
        "exposed_65plus_ge32p7",
        "exposed_80plus_ge17p2",
        "loss_rmb_2020",
        "general_hospital_fixed_asset_exposure_value_rmb_2020",
        "max_event_loss_rmb_2020",
        "n_loss_events",
        "impact_ratio",
        "beds",
        "physicians",
        "asset_rmb_2020",
        "loss_rate",
        "exposure_rate_65plus",
        "D_ratio",
        "R_ratio",
        "S_ratio",
        "mismatch_class",
    ]
    return out[final_columns].sort_values(CITY_YEAR_KEY).reset_index(drop=True)


def build_city_period(city_year: pd.DataFrame) -> pd.DataFrame:
    period = city_year.groupby(CITY_KEY, as_index=False).agg(
        pop65_period=("pop_65plus", "sum"),
        asset_rmb_2020_period=("asset_rmb_2020", "sum"),
        physicians_period=("physicians", "sum"),
        exposed65_period=("exposed_65plus_ge17p2", "sum"),
        loss_rmb_2020_period=("loss_rmb_2020", "sum"),
    )
    share_columns = (
        ("pop65_period", "pop65_share"),
        ("exposed65_period", "exposed65_share"),
        ("asset_rmb_2020_period", "asset_share"),
        ("loss_rmb_2020_period", "loss_share"),
        ("physicians_period", "physician_share"),
    )
    for source, target in share_columns:
        period[target] = period[source] / period[source].sum()
    period["D_ratio"] = safe_divide(period["exposed65_share"], period["pop65_share"])
    period["R_ratio"] = safe_divide(period["loss_share"], period["asset_share"])
    period["S_ratio"] = safe_divide(
        period["physician_share"], period["exposed65_share"]
    )
    period["loss_rate_period"] = safe_divide(
        period["loss_rmb_2020_period"], period["asset_rmb_2020_period"]
    )
    period["demand_pressure_flag"] = period["D_ratio"] > 1.01
    period["loss_pressure_flag"] = period["R_ratio"] > 1.01
    period["supply_constraint_flag"] = period["S_ratio"] < 0.99
    period["period_mismatch_class"] = [
        classify_legacy_four_type(row.D_ratio, row.S_ratio, row.R_ratio)
        for row in period.itertuples()
    ]
    return period.sort_values("city_code").reset_index(drop=True)


def aggregate_lq(city_year: pd.DataFrame) -> pd.DataFrame:
    aggregate = city_year.groupby(CITY_KEY, as_index=False).agg(
        pop65=("pop_65plus", "sum"),
        exposed65=("exposed_65plus_ge17p2", "sum"),
        asset=("asset_rmb_2020", "sum"),
        loss=("loss_rmb_2020", "sum"),
        physicians=("physicians", "sum"),
    )
    shares: dict[str, pd.Series] = {}
    for column in ("pop65", "exposed65", "asset", "loss", "physicians"):
        shares[column] = aggregate[column] / aggregate[column].sum()
    aggregate["D_ratio"] = safe_divide(shares["exposed65"], shares["pop65"])
    aggregate["R_ratio"] = safe_divide(shares["loss"], shares["asset"])
    aggregate["S_ratio"] = safe_divide(
        shares["physicians"], shares["exposed65"]
    )
    return aggregate


def build_lq_diagnostics(
    city_year: pd.DataFrame,
    city_period: pd.DataFrame,
    *,
    bootstrap_reps: int,
    random_seed: int,
) -> dict[str, pd.DataFrame]:
    base_columns = [*CITY_KEY, "D_ratio", "R_ratio", "S_ratio"]
    sensitivity_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for tolerance in TOLERANCES:
        diagnosed = add_two_stage_diagnostic(
            city_period[base_columns], tolerance
        )
        sensitivity_parts.append(diagnosed)
        for field in ("pressure_profile", "S_state"):
            for category, count in diagnosed[field].value_counts(
                dropna=False
            ).items():
                summary_rows.append(
                    {
                        "tolerance": tolerance,
                        "dimension": field,
                        "category": category,
                        "n_cities": int(count),
                    }
                )
        summary_rows.append(
            {
                "tolerance": tolerance,
                "dimension": "core_compound_mismatch",
                "category": "true",
                "n_cities": int(diagnosed["core_compound_mismatch"].sum()),
            }
        )
    sensitivity = pd.concat(sensitivity_parts, ignore_index=True)
    sensitivity_summary = pd.DataFrame(summary_rows)
    main = add_two_stage_diagnostic(
        city_period[base_columns], MAIN_TOLERANCE
    )

    leave_one_out_parts: list[pd.DataFrame] = []
    for omitted_year in YEARS:
        rebuilt = aggregate_lq(city_year.loc[city_year["year"] != omitted_year])
        rebuilt = add_two_stage_diagnostic(rebuilt, MAIN_TOLERANCE)
        rebuilt["omitted_year"] = omitted_year
        leave_one_out_parts.append(rebuilt)
    leave_one_out = pd.concat(leave_one_out_parts, ignore_index=True)
    comparison = leave_one_out.merge(
        main[["city_code", "pressure_profile", "S_state"]].rename(
            columns={
                "pressure_profile": "pressure_profile_full",
                "S_state": "S_state_full",
            }
        ),
        on="city_code",
        how="left",
        validate="many_to_one",
    )
    stability = (
        comparison.assign(
            pressure_same=lambda frame: frame["pressure_profile"].eq(
                frame["pressure_profile_full"]
            ),
            support_same=lambda frame: frame["S_state"].eq(frame["S_state_full"]),
        )
        .groupby("city_code", as_index=False)
        .agg(
            pressure_profile_loo_stability=("pressure_same", "mean"),
            support_state_loo_stability=("support_same", "mean"),
        )
    )

    city_order = city_period["city_code"].tolist()
    source_columns = {
        "pop": "pop_65plus",
        "exposure": "exposed_65plus_ge17p2",
        "asset": "asset_rmb_2020",
        "loss": "loss_rmb_2020",
        "physicians": "physicians",
    }
    arrays = {
        name: city_year.pivot(
            index="year", columns="city_code", values=column
        )
        .reindex(index=YEARS, columns=city_order)
        .to_numpy(dtype=float)
        for name, column in source_columns.items()
    }
    if any(np.isnan(values).any() for values in arrays.values()):
        raise ValueError("historical city-year matrix contains missing values")
    if bootstrap_reps < 1:
        raise ValueError("--bootstrap-reps must be positive")
    rng = np.random.default_rng(random_seed)
    bootstrap = {
        key: np.empty((bootstrap_reps, len(city_order)), dtype=float)
        for key in ("D", "R", "S")
    }
    chunk_size = min(1_000, bootstrap_reps)
    for start in range(0, bootstrap_reps, chunk_size):
        size = min(chunk_size, bootstrap_reps - start)
        sampled_years = rng.integers(0, len(YEARS), size=(size, len(YEARS)))
        sums = {
            name: values[sampled_years].sum(axis=1)
            for name, values in arrays.items()
        }
        pop_share = sums["pop"] / sums["pop"].sum(axis=1, keepdims=True)
        exposure_share = sums["exposure"] / sums["exposure"].sum(
            axis=1, keepdims=True
        )
        asset_share = sums["asset"] / sums["asset"].sum(axis=1, keepdims=True)
        loss_share = sums["loss"] / sums["loss"].sum(axis=1, keepdims=True)
        physician_share = sums["physicians"] / sums["physicians"].sum(
            axis=1, keepdims=True
        )
        bootstrap["D"][start : start + size] = np.divide(
            exposure_share,
            pop_share,
            out=np.full_like(exposure_share, np.nan),
            where=pop_share != 0,
        )
        bootstrap["R"][start : start + size] = np.divide(
            loss_share,
            asset_share,
            out=np.full_like(loss_share, np.nan),
            where=asset_share != 0,
        )
        bootstrap["S"][start : start + size] = np.divide(
            physician_share,
            exposure_share,
            out=np.full_like(physician_share, np.nan),
            where=exposure_share != 0,
        )

    indexed_period = city_period.set_index("city_code").loc[city_order]
    uncertainty_rows: list[dict[str, object]] = []
    for column_index, city_code in enumerate(city_order):
        row: dict[str, object] = {
            "city_code": city_code,
            "city_name": indexed_period.loc[city_code, "city_name"],
            "province": indexed_period.loc[city_code, "province"],
        }
        for metric, source in (
            ("D", "D_ratio"),
            ("R", "R_ratio"),
            ("S", "S_ratio"),
        ):
            values = bootstrap[metric][:, column_index]
            valid = values[np.isfinite(values)]
            row[f"{metric}_ratio"] = indexed_period.loc[city_code, source]
            row[f"{metric}_bootstrap_valid_reps"] = len(valid)
            row[f"{metric}_p025"] = (
                float(np.quantile(valid, 0.025)) if len(valid) else np.nan
            )
            row[f"{metric}_p975"] = (
                float(np.quantile(valid, 0.975)) if len(valid) else np.nan
            )
        uncertainty_rows.append(row)
    uncertainty = pd.DataFrame(uncertainty_rows)
    for metric, supply in (("D", False), ("R", False), ("S", True)):
        point_state = lq_states(
            uncertainty[f"{metric}_ratio"], MAIN_TOLERANCE, supply=supply
        )
        lower = uncertainty[f"{metric}_p025"]
        upper = uncertainty[f"{metric}_p975"]
        if supply:
            evidence = np.where(
                point_state.eq("受限") & (upper < 1),
                "同侧且超出5%带",
                np.where(
                    point_state.eq("相对充足") & (lower > 1),
                    "同侧且超出5%带",
                    "区间跨1或接近总体",
                ),
            )
        else:
            evidence = np.where(
                point_state.eq("偏高") & (lower > 1),
                "同侧且超出5%带",
                np.where(
                    point_state.eq("偏低") & (upper < 1),
                    "同侧且超出5%带",
                    "区间跨1或接近总体",
                ),
            )
        uncertainty[f"{metric}_bootstrap_evidence"] = evidence

    main = main.merge(stability, on="city_code", how="left").merge(
        uncertainty.drop(columns=["D_ratio", "R_ratio", "S_ratio"]),
        on=CITY_KEY,
        how="left",
        validate="one_to_one",
    )
    return {
        "historical_lq_threshold_sensitivity_city.csv": sensitivity,
        "historical_lq_threshold_sensitivity_summary.csv": sensitivity_summary,
        "historical_lq_leave_one_year_out.csv": leave_one_out,
        "historical_lq_year_cluster_bootstrap.csv": uncertainty,
        "historical_two_stage_diagnostic_main_5pct.csv": main,
    }


def macro_region(province: str) -> str:
    if province in {"辽宁省", "河北省", "天津市", "山东省"}:
        return "北部海洋经济圈"
    if province in {"江苏省", "上海市", "浙江省"}:
        return "东部海洋经济圈"
    if province in {"福建省", "广东省", "广西壮族自治区", "海南省"}:
        return "南部海洋经济圈"
    raise ValueError(f"no marine-economic-circle mapping for {province}")


def aggregate_region_lq(city_period: pd.DataFrame) -> pd.DataFrame:
    renamed = city_period.rename(
        columns={
            "pop65_period": "pop65",
            "exposed65_period": "exposed65",
            "loss_rmb_2020_period": "loss",
            "asset_rmb_2020_period": "asset",
            "physicians_period": "phys",
        }
    ).copy()
    renamed["macro_region"] = renamed["province"].map(macro_region)
    raw_columns = ["pop65", "exposed65", "loss", "asset", "phys"]
    regional = renamed.groupby("macro_region", as_index=False)[raw_columns].sum()
    for raw, share in (
        ("pop65", "pop65_share"),
        ("exposed65", "exposed65_share"),
        ("loss", "loss_share"),
        ("asset", "asset_share"),
        ("phys", "phys_share"),
    ):
        regional[share] = regional[raw] / regional[raw].sum()
    regional["D_ratio"] = safe_divide(
        regional["exposed65_share"], regional["pop65_share"]
    )
    regional["R_ratio"] = safe_divide(
        regional["loss_share"], regional["asset_share"]
    )
    regional["S_ratio"] = safe_divide(
        regional["phys_share"], regional["exposed65_share"]
    )
    regional = add_two_stage_diagnostic(regional, MAIN_TOLERANCE)
    regional["period"] = "2015-2024实证"
    return regional


def build_regional_outputs(
    city_year: pd.DataFrame, city_period: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    period = aggregate_region_lq(city_period)
    annual = city_year.copy()
    annual["macro_region"] = annual["province"].map(macro_region)
    annual = annual.groupby(["year", "macro_region"], as_index=False).agg(
        pop65=("pop_65plus", "sum"),
        exposed65=("exposed_65plus_ge17p2", "sum"),
        asset=("asset_rmb_2020", "sum"),
        loss=("loss_rmb_2020", "sum"),
    )
    annual["exposure_rate"] = safe_divide(annual["exposed65"], annual["pop65"])
    annual["loss_rate"] = safe_divide(annual["loss"], annual["asset"])
    annual["exposure_share"] = annual.groupby("year")["exposed65"].transform(
        lambda values: values / values.sum() if values.sum() else np.nan
    )
    annual["loss_share"] = annual.groupby("year")["loss"].transform(
        lambda values: values / values.sum() if values.sum() else np.nan
    )

    trend_rows: list[dict[str, object]] = []
    for region, group in annual.groupby("macro_region"):
        for metric in (
            "exposed65",
            "exposure_rate",
            "exposure_share",
            "loss",
            "loss_rate",
            "loss_share",
        ):
            usable = group[["year", metric]].dropna()
            tau, p_value = kendalltau(usable["year"], usable[metric])
            trend_rows.append(
                {
                    "macro_region": region,
                    "metric": metric,
                    "kendall_tau": tau,
                    "p_value": p_value,
                    "n_years": len(usable),
                }
            )
    return {
        "regional_lq_historical_three_marine_economic_circles.csv": period,
        "regional_historical_annual_metrics.csv": annual,
        "regional_historical_kendall_trends.csv": pd.DataFrame(trend_rows),
    }


def compare_numeric_columns(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    keys: list[str],
) -> dict[str, object]:
    common_numeric = sorted(
        column
        for column in set(candidate.columns).intersection(reference.columns)
        if column not in keys
        and (
            pd.api.types.is_numeric_dtype(candidate[column])
            or pd.api.types.is_numeric_dtype(reference[column])
        )
    )
    merged = candidate.merge(
        reference,
        on=keys,
        how="outer",
        suffixes=("_candidate", "_reference"),
        indicator=True,
        validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        missing = merged.loc[merged["_merge"].ne("both"), keys + ["_merge"]]
        raise ValueError(f"comparison key mismatch:\n{missing.head().to_string(index=False)}")
    maximum_absolute = 0.0
    maximum_relative = 0.0
    within_tolerance = True
    compared: list[str] = []
    for column in common_numeric:
        left = pd.to_numeric(
            merged[f"{column}_candidate"], errors="coerce"
        ).to_numpy(dtype=float)
        right = pd.to_numeric(
            merged[f"{column}_reference"], errors="coerce"
        ).to_numpy(dtype=float)
        finite = np.isfinite(left) & np.isfinite(right)
        if np.any(np.isfinite(left) != np.isfinite(right)):
            raise ValueError(f"finite/missing mismatch in {column}")
        if finite.any():
            absolute = np.abs(left[finite] - right[finite])
            scale = np.maximum(np.abs(right[finite]), NUMERIC_ABS_TOLERANCE)
            maximum_absolute = max(maximum_absolute, float(np.max(absolute)))
            maximum_relative = max(
                maximum_relative, float(np.max(absolute / scale))
            )
            within_tolerance = within_tolerance and bool(
                np.allclose(
                    left[finite],
                    right[finite],
                    rtol=NUMERIC_REL_TOLERANCE,
                    atol=NUMERIC_ABS_TOLERANCE,
                )
            )
        compared.append(column)
    return {
        "numeric_columns_compared": compared,
        "max_abs_difference": maximum_absolute,
        "max_relative_difference": maximum_relative,
        "absolute_tolerance": NUMERIC_ABS_TOLERANCE,
        "relative_tolerance": NUMERIC_REL_TOLERANCE,
        "within_tolerance": within_tolerance,
    }


def logical_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return "PROJECT_ROOT/" + resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return f"EXTERNAL_INPUT/{path.name}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_output(output_dir: Path, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [output_dir / name for name in OUTPUT_FILES if (output_dir / name).exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"output files already exist ({names}); use --overwrite to replace registered outputs"
        )


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    prepare_output(output_dir, args.overwrite)

    city_year = build_city_year(
        args.exposure_city_year,
        args.impact_city_year,
        args.supply_city_year,
    )
    city_period = build_city_period(city_year)
    outputs: dict[str, pd.DataFrame] = {
        "city_year_master.csv": city_year,
        "city_period_master.csv": city_period,
    }
    outputs.update(
        build_lq_diagnostics(
            city_year,
            city_period,
            bootstrap_reps=args.bootstrap_reps,
            random_seed=args.random_seed,
        )
    )
    outputs.update(build_regional_outputs(city_year, city_period))

    input_paths = [
        args.exposure_city_year,
        args.impact_city_year,
        args.supply_city_year,
    ]
    manifest = pd.DataFrame(
        [
            {
                "role": role,
                "logical_path": logical_path(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for role, path in zip(
                ("population_exposure", "hospital_impact", "hospital_supply"),
                input_paths,
            )
        ]
    )

    qa: dict[str, object] = {
        "city_year_rows": len(city_year),
        "city_period_rows": len(city_period),
        "years": list(YEARS),
        "cities": int(city_period["city_code"].nunique()),
        "city_year_key_duplicates": int(city_year.duplicated(CITY_YEAR_KEY).sum()),
        "negative_population_or_resource_values": int(
            (
                city_year[
                    [
                        "pop_total",
                        "pop_65plus",
                        "pop_80plus",
                        "beds",
                        "physicians",
                        "asset_rmb_2020",
                    ]
                ]
                < 0
            )
            .sum()
            .sum()
        ),
        "negative_exposure_or_loss_values": int(
            (
                city_year[
                    [
                        "exposed_65plus_ge17p2",
                        "exposed_65plus_ge32p7",
                        "exposed_80plus_ge17p2",
                        "loss_rmb_2020",
                    ]
                ]
                < 0
            )
            .sum()
            .sum()
        ),
        "exposure_not_above_population": bool(
            (
                city_year["exposed_65plus_ge17p2"]
                <= city_year["pop_65plus"] + NUMERIC_ABS_TOLERANCE
            ).all()
        ),
        "threshold_monotonicity": bool(
            (
                city_year["exposed_65plus_ge32p7"]
                <= city_year["exposed_65plus_ge17p2"] + NUMERIC_ABS_TOLERANCE
            ).all()
        ),
        "period_D_share_identity_max_abs_error": float(
            np.nanmax(
                np.abs(
                    city_period["D_ratio"]
                    - city_period["exposed65_share"] / city_period["pop65_share"]
                )
            )
        ),
        "period_R_share_identity_max_abs_error": float(
            np.nanmax(
                np.abs(
                    city_period["R_ratio"]
                    - city_period["loss_share"] / city_period["asset_share"]
                )
            )
        ),
        "period_S_share_identity_max_abs_error": float(
            np.nanmax(
                np.abs(
                    city_period["S_ratio"]
                    - city_period["physician_share"]
                    / city_period["exposed65_share"]
                )
            )
        ),
        "main_5pct_core_compound_city_count": int(
            outputs["historical_two_stage_diagnostic_main_5pct.csv"][
                "core_compound_mismatch"
            ].sum()
        ),
        "bootstrap_reps": args.bootstrap_reps,
        "random_seed": args.random_seed,
        "comparisons": {},
    }

    if args.mismatch_reference and args.mismatch_reference.is_file():
        mismatch_reference = read_csv(
            args.mismatch_reference, "mismatch reference"
        )
        comparison = compare_numeric_columns(
            city_period, mismatch_reference, CITY_KEY
        )
        qa["comparisons"]["formal_mismatch"] = comparison | {
            "logical_path": logical_path(args.mismatch_reference),
        }

    reference_specs = {
        "historical_lq_threshold_sensitivity_city.csv": [
            "tolerance",
            "city_code",
        ],
        "historical_two_stage_diagnostic_main_5pct.csv": ["city_code"],
        "regional_lq_historical_three_marine_economic_circles.csv": [
            "macro_region"
        ],
        "regional_historical_annual_metrics.csv": ["year", "macro_region"],
        "regional_historical_kendall_trends.csv": ["macro_region", "metric"],
    }
    if args.reference_dir and args.reference_dir.is_dir():
        if args.reference_dir.resolve() == output_dir.resolve():
            raise ValueError("Output must be separate from the regression reference")
        for name, keys in reference_specs.items():
            reference_path = args.reference_dir / name
            if not reference_path.is_file():
                raise FileNotFoundError(f"Incomplete regression reference: {reference_path}")
            reference = pd.read_csv(
                reference_path,
                encoding="utf-8-sig",
                dtype={"city_code": "string"},
            )
            candidate = outputs[name]
            comparison = compare_numeric_columns(
                candidate, reference, keys
            )
            qa["comparisons"][name] = comparison

    qa["all_pass"] = bool(
        qa["city_year_rows"] == 520
        and qa["city_period_rows"] == 52
        and qa["cities"] == 52
        and qa["city_year_key_duplicates"] == 0
        and qa["negative_population_or_resource_values"] == 0
        and qa["negative_exposure_or_loss_values"] == 0
        and qa["exposure_not_above_population"]
        and qa["threshold_monotonicity"]
        and qa["period_D_share_identity_max_abs_error"]
        <= NUMERIC_ABS_TOLERANCE
        and qa["period_R_share_identity_max_abs_error"]
        <= NUMERIC_ABS_TOLERANCE
        and qa["period_S_share_identity_max_abs_error"]
        <= NUMERIC_ABS_TOLERANCE
        and qa["main_5pct_core_compound_city_count"] == 10
        and all(
            comparison["within_tolerance"]
            for comparison in qa["comparisons"].values()
        )
    )
    if not qa["all_pass"]:
        raise RuntimeError(
            "historical analysis QA failed:\n"
            + json.dumps(qa, ensure_ascii=False, indent=2)
        )

    for name, frame in outputs.items():
        write_csv(frame, output_dir / name)
    write_csv(manifest, output_dir / "historical_analysis_source_manifest.csv")
    (output_dir / "historical_analysis_qa.json").write_text(
        json.dumps(qa, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(qa, ensure_ascii=False, indent=2))
    print(f"outputs={output_dir}")


if __name__ == "__main__":
    main()
