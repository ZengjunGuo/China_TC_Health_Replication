#!/usr/bin/env python
"""Compute TC wind-threshold exposure for gridded elderly population."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from climada.hazard import TropCyclone


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = ROOT / "05_src/paper_pipeline"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.event_wind import event_wind
from common.exposure import annual_max_wind  # noqa: E402

CITY_SAMPLE = ROOT / "03_clean/scope/city_sample_52.csv"
POP_GRID = (
    ROOT
    / "04_model/exposure_population/elderly_population_exposure_grid_52cities_2015_2024.parquet"
)
POP_CITY_YEAR = ROOT / "04_model/exposure_population/elderly_population_city_year_2015_2024.csv"
HAZARD_H5 = (
    ROOT
    / "04_model/archive/historical/er11_results/hazard/er11_maxwind"
    / "climada_hazard/tc_er11_2015_2024_wp_0p01.h5"
)
EVENTS_CSV = (
    ROOT
    / "03_clean/archive/superseded/hazard_pre_1h_rmw"
    / "tc_events_2015_2024_wp.csv"
)

OUT_DIR = ROOT / "04_model/archive/historical/er11_results/exposure_population"
EVENT_OUT = OUT_DIR / "elderly_population_exposure_event_2015_2024.parquet"
CITY_EVENT_OUT = OUT_DIR / "elderly_population_exposure_city_event_2015_2024.parquet"
CITY_YEAR_OUT = OUT_DIR / "elderly_population_exposure_city_year_2015_2024.csv"
CITY_PERIOD_OUT = OUT_DIR / "elderly_population_exposure_city_period_2015_2024.csv"

QA_DIR = ROOT / "06_results/qa/exposure_population/tables"
QA_OUT = QA_DIR / "elderly_population_exposure_wind_qa_2015_2024.csv"
DIAG_OUT = QA_DIR / "elderly_population_exposure_wind_diagnostics_2015_2024.csv"

YEARS = list(range(2015, 2025))
THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("17p2", 17.2),
    ("24p5", 24.5),
    ("32p7", 32.7),
    ("41p5", 41.5),
    ("51p0", 51.0),
)
POP_TYPES = ("pop_total", "pop_65plus", "pop_80plus")
TOL = 1e-6
COORD_TOL = 1e-8


@dataclass
class BuildContext:
    sample: pd.DataFrame
    pop_grid: pd.DataFrame
    pop_city_year_source: pd.DataFrame
    hazard: TropCyclone
    event_meta: pd.DataFrame
    pop_centroid_index: pd.DataFrame
    unmatched_population_centroid_count: int
    duplicate_population_centroid_match_count: int
    max_hazard_lat_diff: float
    max_hazard_lon_diff: float


def normalize_city_code(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def bool_from_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).eq(1)
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})


def read_city_sample() -> pd.DataFrame:
    sample = pd.read_csv(CITY_SAMPLE, dtype={"city_code": str})
    require_columns(sample, {"city_code", "city_name", "province"}, "city_sample_52.csv")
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
    if sample[["city_code", "city_name", "province"]].isna().any().any():
        failures.append("missing_required_identity")
    if failures:
        raise ValueError("city_sample_52.csv preflight failed: " + ";".join(failures))
    return sample[["city_code", "city_name", "province"]].copy()


def read_population_city_year(sample: pd.DataFrame) -> pd.DataFrame:
    city_year = pd.read_csv(POP_CITY_YEAR, dtype={"city_code": str})
    require_columns(
        city_year,
        {"year", "city_code", "city_name", "province", "pop_total", "pop_65plus", "pop_80plus"},
        "elderly_population_city_year_2015_2024.csv",
    )
    city_year["city_code"] = normalize_city_code(city_year["city_code"])
    city_year["year"] = city_year["year"].astype(int)
    failures: list[str] = []
    if len(city_year) != 520:
        failures.append(f"row_count={len(city_year)}")
    if sorted(city_year["year"].unique().tolist()) != YEARS:
        failures.append("year_set_not_2015_2024")
    if city_year.duplicated(["city_code", "year"]).any():
        failures.append("duplicate_city_year")
    if set(city_year["city_code"]) != set(sample["city_code"]):
        failures.append("city_set_mismatch")
    if city_year[["pop_total", "pop_65plus", "pop_80plus"]].isna().any().any():
        failures.append("missing_population_totals")
    if (city_year[["pop_total", "pop_65plus", "pop_80plus"]] < -TOL).any().any():
        failures.append("negative_population_totals")
    if (city_year["pop_80plus"] > city_year["pop_65plus"] + TOL).any():
        failures.append("pop_80plus_gt_65plus")
    if (city_year["pop_65plus"] > city_year["pop_total"] + TOL).any():
        failures.append("pop_65plus_gt_total")
    if failures:
        raise ValueError("elderly population city-year preflight failed: " + ";".join(failures))
    return city_year[
        ["year", "city_code", "city_name", "province", "pop_total", "pop_65plus", "pop_80plus"]
    ].copy()


def read_population_grid(sample: pd.DataFrame) -> pd.DataFrame:
    pop = ds.dataset(POP_GRID, format="parquet").to_table().to_pandas()
    require_columns(
        pop,
        {
            "year",
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
            "pop_total_grid",
            "pop_65plus_grid",
            "pop_80plus_grid",
        },
        "elderly_population_exposure_grid_52cities_2015_2024.parquet",
    )
    pop["city_code"] = normalize_city_code(pop["city_code"])
    pop["year"] = pop["year"].astype(int)
    pop["centroid_id"] = pop["centroid_id"].astype("int64")
    failures: list[str] = []
    if len(pop) != 4_234_450:
        failures.append(f"row_count={len(pop)}")
    if sorted(pop["year"].unique().tolist()) != YEARS:
        failures.append("year_set_not_2015_2024")
    if pop["city_code"].nunique() != 52 or set(pop["city_code"]) != set(sample["city_code"]):
        failures.append("city_set_mismatch")
    if pop[["city_code", "year", "centroid_id", "lon", "lat"]].isna().any().any():
        failures.append("missing_required_fields")
    if pop.duplicated(["year", "city_code", "centroid_id"]).any():
        failures.append("duplicate_year_city_centroid")
    if (pop[["pop_total_grid", "pop_65plus_grid", "pop_80plus_grid"]] < -TOL).any().any():
        failures.append("negative_population_grid")
    if (pop["pop_80plus_grid"] > pop["pop_65plus_grid"] + TOL).any():
        failures.append("pop_80plus_gt_65plus_grid")
    if (pop["pop_65plus_grid"] > pop["pop_total_grid"] + TOL).any():
        failures.append("pop_65plus_gt_total_grid")
    if pop["centroid_id"].nunique() != 415_969:
        failures.append(f"unique_centroids={pop['centroid_id'].nunique()}")
    city_grid_units = pop[["city_code", "centroid_id"]].drop_duplicates()
    if len(city_grid_units) != 423_445:
        failures.append(f"n_city_grid_units={len(city_grid_units)}")
    if failures:
        raise ValueError("elderly population grid exposure preflight failed: " + ";".join(failures))
    return pop.sort_values(["year", "city_code", "centroid_id"]).reset_index(drop=True)


def load_event_metadata(hazard: TropCyclone) -> pd.DataFrame:
    events = pd.read_csv(EVENTS_CSV, parse_dates=["start_time", "end_time"], dtype={"sid": str})
    meta = event_wind(hazard, events)
    if sorted(meta["season"].unique().tolist()) != YEARS:
        raise ValueError(f"formal hdf5 event season set is not 2015-2024: {sorted(meta['season'].unique())}")
    meta["event_frequency"] = np.asarray(hazard.frequency, dtype="float64")
    meta["event_order"] = np.arange(len(meta), dtype=np.int64)
    meta["exposure_year"] = meta["season"].astype(int)
    return meta[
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
        ]
    ].copy()


def build_centroid_index(pop_grid: pd.DataFrame, hazard: TropCyclone) -> tuple[pd.DataFrame, int, int, float, float]:
    centroid_index = (
        pop_grid[["centroid_id", "lon", "lat"]]
        .drop_duplicates()
        .sort_values("centroid_id")
        .reset_index(drop=True)
    )
    if centroid_index["centroid_id"].duplicated().any():
        raise ValueError("population grid contains duplicated centroid_id with inconsistent coordinates")
    centroid_index["hazard_col"] = centroid_index["centroid_id"].astype("int64") - 1
    out_of_range = (
        centroid_index["hazard_col"].lt(0)
        | centroid_index["hazard_col"].ge(hazard.centroids.size)
    )
    unmatched = int(out_of_range.sum())
    duplicate_matches = int(centroid_index["hazard_col"].duplicated().sum())
    if unmatched or duplicate_matches:
        raise ValueError(
            "population centroid to hazard mapping failed: "
            f"unmatched={unmatched}, duplicate={duplicate_matches}"
        )
    haz_idx = centroid_index["hazard_col"].to_numpy(dtype="int64")
    haz_lat = hazard.centroids.lat[haz_idx]
    haz_lon = hazard.centroids.lon[haz_idx]
    max_lat_diff = float(np.max(np.abs(haz_lat - centroid_index["lat"].to_numpy(dtype="float64"))))
    max_lon_diff = float(np.max(np.abs(haz_lon - centroid_index["lon"].to_numpy(dtype="float64"))))
    if max_lat_diff > COORD_TOL or max_lon_diff > COORD_TOL:
        raise ValueError(
            "population centroid_id does not match hazard centroid coordinates: "
            f"max_lat_diff={max_lat_diff}, max_lon_diff={max_lon_diff}"
        )
    centroid_index["population_centroid_pos"] = np.arange(len(centroid_index), dtype=np.int64)
    return centroid_index, unmatched, duplicate_matches, max_lat_diff, max_lon_diff


def load_context() -> BuildContext:
    sample = read_city_sample()
    pop_city_year_source = read_population_city_year(sample)
    pop_grid = read_population_grid(sample)

    hazard = TropCyclone.from_hdf5(HAZARD_H5)
    hazard.check()
    if hazard.size != 284:
        raise ValueError(f"formal hazard event count is {hazard.size}, expected 284")
    if hazard.haz_type != "TC" or hazard.units != "m/s":
        raise ValueError(f"unexpected hazard metadata: haz_type={hazard.haz_type}, units={hazard.units}")
    event_meta = load_event_metadata(hazard)

    centroid_index, unmatched, duplicates, max_lat_diff, max_lon_diff = build_centroid_index(
        pop_grid, hazard
    )
    pop_grid = pop_grid.merge(
        centroid_index[["centroid_id", "population_centroid_pos"]],
        on="centroid_id",
        how="left",
    )
    if pop_grid["population_centroid_pos"].isna().any():
        raise ValueError("population grid rows failed centroid position join")
    pop_grid["population_centroid_pos"] = pop_grid["population_centroid_pos"].astype("int64")

    return BuildContext(
        sample=sample,
        pop_grid=pop_grid,
        pop_city_year_source=pop_city_year_source,
        hazard=hazard,
        event_meta=event_meta,
        pop_centroid_index=centroid_index,
        unmatched_population_centroid_count=unmatched,
        duplicate_population_centroid_match_count=duplicates,
        max_hazard_lat_diff=max_lat_diff,
        max_hazard_lon_diff=max_lon_diff,
    )


def group_max(codes: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.zeros(n_groups, dtype="float64")
    np.maximum.at(out, codes, values)
    return out


def wind_for_events(ctx: BuildContext, event_orders: np.ndarray) -> np.ndarray:
    hazard_cols = ctx.pop_centroid_index["hazard_col"].to_numpy(dtype="int64")
    wind = ctx.hazard.intensity[event_orders, :][:, hazard_cols].toarray()
    wind = np.asarray(wind, dtype="float32")
    if wind.shape != (len(event_orders), len(hazard_cols)) or not np.isfinite(wind).all():
        raise ValueError(f"invalid hazard wind slice shape or values: shape={wind.shape}")
    return wind


def build_event_tables(ctx: BuildContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    city_order = ctx.sample.reset_index(drop=True).copy()
    city_order["city_group"] = np.arange(len(city_order), dtype=np.int64)
    city_info = city_order[["city_group", "city_code", "city_name", "province"]].copy()
    event_rows: list[dict[str, object]] = []
    city_event_parts: list[pd.DataFrame] = []

    for year in YEARS:
        pop_y = ctx.pop_grid.loc[ctx.pop_grid["year"].eq(year)].copy()
        pop_y = pop_y.merge(city_order[["city_code", "city_group"]], on="city_code", how="left")
        if pop_y["city_group"].isna().any():
            raise ValueError(f"{year}: population grid contains city outside sample")
        pop_y["city_group"] = pop_y["city_group"].astype("int64")
        codes = pop_y["city_group"].to_numpy(dtype="int64")
        pos = pop_y["population_centroid_pos"].to_numpy(dtype="int64")
        pop_total = pop_y["pop_total_grid"].to_numpy(dtype="float64")
        pop_65plus = pop_y["pop_65plus_grid"].to_numpy(dtype="float64")
        pop_80plus = pop_y["pop_80plus_grid"].to_numpy(dtype="float64")
        totals = {
            "pop_total": np.bincount(codes, weights=pop_total, minlength=52),
            "pop_65plus": np.bincount(codes, weights=pop_65plus, minlength=52),
            "pop_80plus": np.bincount(codes, weights=pop_80plus, minlength=52),
        }
        n_city_grid_units = np.bincount(codes, minlength=52).astype("int64")

        events_y = ctx.event_meta.loc[ctx.event_meta["season"].eq(year)].copy()
        event_orders = events_y["event_order"].to_numpy(dtype="int64")
        wind_y = wind_for_events(ctx, event_orders)
        for wind_row, event in zip(wind_y, events_y.itertuples(index=False), strict=True):
            wind = wind_row[pos].astype("float64", copy=False)
            max_wind_city = group_max(codes, wind, 52)
            part = city_info.copy()
            part["year"] = int(year)
            part["sid"] = str(event.sid)
            part["name"] = str(event.name)
            part["season"] = int(event.season)
            part["pop_total"] = totals["pop_total"]
            part["pop_65plus"] = totals["pop_65plus"]
            part["pop_80plus"] = totals["pop_80plus"]
            part["max_wind_city_population_centroids_mps"] = max_wind_city
            part["n_city_grid_units"] = n_city_grid_units

            event_record: dict[str, object] = {
                "sid": str(event.sid),
                "name": str(event.name),
                "season": int(event.season),
                "start_time": event.start_time,
                "end_time": event.end_time,
                "event_frequency": float(event.event_frequency),
                "exposure_year": int(event.exposure_year),
                "max_wind_population_centroids_mps": float(np.max(wind_row)) if len(wind_row) else 0.0,
            }

            for suffix, threshold in THRESHOLDS:
                mask = wind >= threshold
                exposed = {
                    "pop_total": np.bincount(codes, weights=pop_total * mask, minlength=52),
                    "pop_65plus": np.bincount(codes, weights=pop_65plus * mask, minlength=52),
                    "pop_80plus": np.bincount(codes, weights=pop_80plus * mask, minlength=52),
                }
                n_units_exp = np.bincount(codes, weights=mask.astype("int64"), minlength=52).astype("int64")
                for pop_type in POP_TYPES:
                    part[f"{pop_type}_exposed_ge_{suffix}"] = exposed[pop_type]
                    part[f"{pop_type}_exposure_ratio_ge_{suffix}"] = np.divide(
                        exposed[pop_type],
                        totals[pop_type],
                        out=np.zeros_like(exposed[pop_type], dtype="float64"),
                        where=totals[pop_type] > 0,
                    )
                    event_record[f"{pop_type}_exposed_ge_{suffix}"] = float(exposed[pop_type].sum())
                part[f"n_city_grid_units_exposed_ge_{suffix}"] = n_units_exp
                event_record[f"n_cities_with_65plus_exposure_ge_{suffix}"] = int(
                    (exposed["pop_65plus"] > TOL).sum()
                )
                event_record[f"n_cities_with_80plus_exposure_ge_{suffix}"] = int(
                    (exposed["pop_80plus"] > TOL).sum()
                )

            city_event_cols = [
                "year",
                "city_code",
                "city_name",
                "province",
                "sid",
                "name",
                "season",
                "pop_total",
                "pop_65plus",
                "pop_80plus",
            ]
            for pop_type in POP_TYPES:
                for suffix, _ in THRESHOLDS:
                    city_event_cols.append(f"{pop_type}_exposed_ge_{suffix}")
            for pop_type in POP_TYPES:
                for suffix, _ in THRESHOLDS:
                    city_event_cols.append(f"{pop_type}_exposure_ratio_ge_{suffix}")
            city_event_cols.append("max_wind_city_population_centroids_mps")
            for suffix, _ in THRESHOLDS:
                city_event_cols.append(f"n_city_grid_units_exposed_ge_{suffix}")
            city_event_parts.append(part[city_event_cols])
            event_rows.append(event_record)

    event_df = pd.DataFrame(event_rows)
    event_cols = [
        "sid",
        "name",
        "season",
        "start_time",
        "end_time",
        "event_frequency",
        "exposure_year",
    ]
    for pop_age in ("65plus", "80plus"):
        for suffix, _ in THRESHOLDS:
            event_cols.append(f"n_cities_with_{pop_age}_exposure_ge_{suffix}")
    for pop_type in POP_TYPES:
        for suffix, _ in THRESHOLDS:
            event_cols.append(f"{pop_type}_exposed_ge_{suffix}")
    event_cols.append("max_wind_population_centroids_mps")
    event_df = event_df[event_cols]
    city_event = pd.concat(city_event_parts, ignore_index=True)
    return event_df, city_event


def build_city_year(ctx: BuildContext, city_event: pd.DataFrame) -> pd.DataFrame:
    base = (
        ctx.pop_grid.groupby(["year", "city_code", "city_name", "province"], as_index=False)
        .agg(
            pop_total=("pop_total_grid", "sum"),
            pop_65plus=("pop_65plus_grid", "sum"),
            pop_80plus=("pop_80plus_grid", "sum"),
        )
        .sort_values(["year", "city_code"])
    )
    agg_map: dict[str, tuple[str, object]] = {"n_events": ("sid", "count")}
    for suffix, _ in THRESHOLDS:
        agg_map[f"n_events_with_65plus_exposure_ge_{suffix}"] = (
            f"pop_65plus_exposed_ge_{suffix}",
            lambda s: int((s > TOL).sum()),
        )
        agg_map[f"n_events_with_80plus_exposure_ge_{suffix}"] = (
            f"pop_80plus_exposed_ge_{suffix}",
            lambda s: int((s > TOL).sum()),
        )
        for pop_type in POP_TYPES:
            agg_map[f"{pop_type}_event_sum_exposed_ge_{suffix}"] = (
                f"{pop_type}_exposed_ge_{suffix}",
                "sum",
            )
            agg_map[f"{pop_type}_annual_max_exposed_ge_{suffix}"] = (
                f"{pop_type}_exposed_ge_{suffix}",
                "max",
            )
    event_sum = city_event.groupby(["year", "city_code"], as_index=False).agg(**agg_map)

    any_parts = []
    for year in YEARS:
        pop_y = ctx.pop_grid.loc[ctx.pop_grid["year"].eq(year)].copy()
        events_y = ctx.event_meta.loc[ctx.event_meta["season"].eq(year), "event_order"].to_numpy(dtype="int64")
        max_wind_by_centroid = annual_max_wind(
            wind_for_events(ctx, events_y)
        )
        winds = max_wind_by_centroid[pop_y["population_centroid_pos"].to_numpy(dtype="int64")]
        for suffix, threshold in THRESHOLDS:
            mask = winds >= threshold
            for pop_type in POP_TYPES:
                pop_y[f"{pop_type}_any_event_exposed_ge_{suffix}"] = (
                    pop_y[f"{pop_type}_grid"] * mask
                )
        any_cols = {}
        for suffix, _ in THRESHOLDS:
            for pop_type in POP_TYPES:
                any_cols[f"{pop_type}_any_event_exposed_ge_{suffix}"] = (
                    f"{pop_type}_any_event_exposed_ge_{suffix}",
                    "sum",
                )
        any_parts.append(pop_y.groupby(["year", "city_code"], as_index=False).agg(**any_cols))
    any_event = pd.concat(any_parts, ignore_index=True)
    out = base.merge(event_sum, on=["year", "city_code"], how="left").merge(
        any_event, on=["year", "city_code"], how="left"
    )
    ordered_cols = [
        "year",
        "city_code",
        "city_name",
        "province",
        "pop_total",
        "pop_65plus",
        "pop_80plus",
        "n_events",
    ]
    for pop_age in ("65plus", "80plus"):
        for suffix, _ in THRESHOLDS:
            ordered_cols.append(f"n_events_with_{pop_age}_exposure_ge_{suffix}")
    for family in ("event_sum", "annual_max", "any_event"):
        for pop_type in POP_TYPES:
            for suffix, _ in THRESHOLDS:
                ordered_cols.append(f"{pop_type}_{family}_exposed_ge_{suffix}")
    return out[ordered_cols].sort_values(["year", "city_code"])


def build_city_period(city_event: pd.DataFrame) -> pd.DataFrame:
    agg_map: dict[str, tuple[str, object]] = {}
    for suffix, _ in THRESHOLDS:
        for pop_type in POP_TYPES:
            agg_map[f"{pop_type}_event_sum_exposed_ge_{suffix}"] = (
                f"{pop_type}_exposed_ge_{suffix}",
                "sum",
            )
            agg_map[f"{pop_type}_period_max_exposed_ge_{suffix}"] = (
                f"{pop_type}_exposed_ge_{suffix}",
                "max",
            )
        agg_map[f"n_events_with_65plus_exposure_ge_{suffix}"] = (
            f"pop_65plus_exposed_ge_{suffix}",
            lambda s: int((s > TOL).sum()),
        )
        agg_map[f"n_events_with_80plus_exposure_ge_{suffix}"] = (
            f"pop_80plus_exposed_ge_{suffix}",
            lambda s: int((s > TOL).sum()),
        )
    period = city_event.groupby(["city_code", "city_name", "province"], as_index=False).agg(**agg_map)
    ordered_cols = ["city_code", "city_name", "province"]
    for family in ("event_sum", "period_max"):
        for pop_type in POP_TYPES:
            for suffix, _ in THRESHOLDS:
                ordered_cols.append(f"{pop_type}_{family}_exposed_ge_{suffix}")
    for pop_age in ("65plus", "80plus"):
        for suffix, _ in THRESHOLDS:
            ordered_cols.append(f"n_events_with_{pop_age}_exposure_ge_{suffix}")
    return period[ordered_cols].sort_values("city_code")


def monotonic_cols(df: pd.DataFrame, prefix: str) -> bool:
    cols = [f"{prefix}{suffix}" for suffix, _ in THRESHOLDS]
    return bool(
        all((df[left] + TOL >= df[right]).all() for left, right in zip(cols, cols[1:]))
    )


def build_qa(
    ctx: BuildContext,
    event_df: pd.DataFrame,
    city_event: pd.DataFrame,
    city_year: pd.DataFrame,
    city_period: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    diagnostics: list[dict[str, object]] = []

    def add_diag(
        issue_type: str,
        actual: object,
        expected: object,
        detail: str = "",
        year: object = np.nan,
        sid: str = "",
        city_code: str = "",
        threshold: str = "",
        difference: object = np.nan,
    ) -> None:
        diagnostics.append(
            {
                "issue_type": issue_type,
                "year": year,
                "sid": sid,
                "city_code": city_code,
                "threshold": threshold,
                "expected_value": expected,
                "actual_value": actual,
                "difference": difference,
                "possible_reason": detail,
            }
        )

    event_agg_map: dict[str, tuple[str, object]] = {}
    for suffix, _ in THRESHOLDS:
        for pop_type in POP_TYPES:
            event_agg_map[f"{pop_type}_exposed_ge_{suffix}"] = (
                f"{pop_type}_exposed_ge_{suffix}",
                "sum",
            )
        event_agg_map[f"n_cities_with_65plus_exposure_ge_{suffix}"] = (
            f"pop_65plus_exposed_ge_{suffix}",
            lambda s: int((s > TOL).sum()),
        )
        event_agg_map[f"n_cities_with_80plus_exposure_ge_{suffix}"] = (
            f"pop_80plus_exposed_ge_{suffix}",
            lambda s: int((s > TOL).sum()),
        )
    event_agg = city_event.groupby("sid", as_index=False).agg(**event_agg_map)
    event_cmp = event_df.merge(event_agg, on="sid", suffixes=("_event", "_city"))
    city_event_aggregation_equals_event_level_pass = True
    for suffix, _ in THRESHOLDS:
        metrics = [f"{pop_type}_exposed" for pop_type in POP_TYPES] + [
            "n_cities_with_65plus_exposure",
            "n_cities_with_80plus_exposure",
        ]
        for metric in metrics:
            diff = (
                event_cmp[f"{metric}_ge_{suffix}_event"]
                - event_cmp[f"{metric}_ge_{suffix}_city"]
            ).abs()
            if bool((diff > TOL).any()):
                city_event_aggregation_equals_event_level_pass = False
                bad = event_cmp.loc[
                    diff > TOL,
                    ["sid", f"{metric}_ge_{suffix}_event", f"{metric}_ge_{suffix}_city"],
                ].head(5)
                for row in bad.itertuples(index=False):
                    expected = getattr(row, f"{metric}_ge_{suffix}_event")
                    actual = getattr(row, f"{metric}_ge_{suffix}_city")
                    add_diag(
                        "city_event_aggregation_mismatch",
                        actual=actual,
                        expected=expected,
                        sid=row.sid,
                        threshold=suffix,
                        difference=abs(expected - actual),
                        detail=metric,
                    )

    cy_agg_map: dict[str, tuple[str, object]] = {}
    for suffix, _ in THRESHOLDS:
        for pop_type in POP_TYPES:
            cy_agg_map[f"{pop_type}_event_sum_exposed_ge_{suffix}"] = (
                f"{pop_type}_exposed_ge_{suffix}",
                "sum",
            )
    cy_from_ce = city_event.groupby(["year", "city_code"], as_index=False).agg(**cy_agg_map)
    cy_cmp = city_year.merge(cy_from_ce, on=["year", "city_code"], suffixes=("_city_year", "_city_event"))
    city_year_event_sum_equals_city_event_pass = True
    for suffix, _ in THRESHOLDS:
        for pop_type in POP_TYPES:
            metric = f"{pop_type}_event_sum_exposed_ge_{suffix}"
            diff = (cy_cmp[f"{metric}_city_year"] - cy_cmp[f"{metric}_city_event"]).abs()
            if bool((diff > TOL).any()):
                city_year_event_sum_equals_city_event_pass = False
                bad = cy_cmp.loc[diff > TOL, ["year", "city_code", f"{metric}_city_year", f"{metric}_city_event"]].head(5)
                for row in bad.itertuples(index=False):
                    expected = getattr(row, f"{metric}_city_event")
                    actual = getattr(row, f"{metric}_city_year")
                    add_diag(
                        "city_year_event_sum_mismatch",
                        actual=actual,
                        expected=expected,
                        year=row.year,
                        city_code=row.city_code,
                        threshold=suffix,
                        difference=abs(actual - expected),
                        detail=metric,
                    )

    total_cmp = ctx.pop_city_year_source.merge(
        city_year[["year", "city_code", "pop_total", "pop_65plus", "pop_80plus"]],
        on=["year", "city_code"],
        how="left",
        suffixes=("_source", "_wind"),
    )
    city_year_totals_match_population_city_year_pass = bool(
        (total_cmp["pop_total_source"] - total_cmp["pop_total_wind"]).abs().le(TOL).all()
        and (total_cmp["pop_65plus_source"] - total_cmp["pop_65plus_wind"]).abs().le(TOL).all()
        and (total_cmp["pop_80plus_source"] - total_cmp["pop_80plus_wind"]).abs().le(TOL).all()
    )

    ratio_cols = [c for c in city_event.columns if "exposure_ratio_ge_" in c]
    exposure_ratios_within_0_1_pass = bool(
        ((city_event[ratio_cols] >= -TOL) & (city_event[ratio_cols] <= 1 + TOL)).all().all()
    )
    max_exceed = False
    for suffix, _ in THRESHOLDS:
        for pop_type in POP_TYPES:
            max_exceed |= bool(
                (city_event[f"{pop_type}_exposed_ge_{suffix}"] > city_event[pop_type] + TOL).any()
                or (
                    city_year[f"{pop_type}_annual_max_exposed_ge_{suffix}"]
                    > city_year[pop_type] + TOL
                ).any()
                or (
                    city_year[f"{pop_type}_any_event_exposed_ge_{suffix}"]
                    > city_year[pop_type] + TOL
                ).any()
            )
    exposure_ratios_within_0_1_pass = exposure_ratios_within_0_1_pass and not max_exceed

    all_zero_sids = set(
        ctx.event_meta.loc[ctx.event_meta["max_wind_mps_max"].fillna(0).le(TOL), "sid"].astype(str)
    )
    if all_zero_sids:
        zero_rows = event_df.loc[event_df["sid"].isin(all_zero_sids)]
        zero_cols = [
            c
            for c in event_df.columns
            if c.startswith("pop_")
            or c.startswith("n_cities_with_")
            or c == "max_wind_population_centroids_mps"
        ]
        all_zero_events_have_zero_exposure_pass = bool(zero_rows[zero_cols].abs().le(TOL).all().all())
    else:
        all_zero_events_have_zero_exposure_pass = True

    numeric_exposure_frames = [event_df, city_event, city_year, city_period]
    no_negative_exposure_pass = True
    for frame in numeric_exposure_frames:
        cols = [
            c
            for c in frame.columns
            if (
                c.startswith("pop_")
                or "exposure_ratio" in c
                or c.startswith("n_cities_")
                or c.startswith("n_city_grid_units_")
                or c.startswith("n_events_")
            )
        ]
        if cols and bool((frame[cols] < -TOL).any().any()):
            no_negative_exposure_pass = False

    threshold_monotonicity_pop_total_pass = all(
        [
            monotonic_cols(event_df, "pop_total_exposed_ge_"),
            monotonic_cols(city_event, "pop_total_exposed_ge_"),
            monotonic_cols(city_event, "pop_total_exposure_ratio_ge_"),
            monotonic_cols(city_year, "pop_total_event_sum_exposed_ge_"),
            monotonic_cols(city_year, "pop_total_annual_max_exposed_ge_"),
            monotonic_cols(city_year, "pop_total_any_event_exposed_ge_"),
            monotonic_cols(city_period, "pop_total_event_sum_exposed_ge_"),
            monotonic_cols(city_period, "pop_total_period_max_exposed_ge_"),
        ]
    )
    threshold_monotonicity_pop_65plus_pass = all(
        [
            monotonic_cols(event_df, "pop_65plus_exposed_ge_"),
            monotonic_cols(city_event, "pop_65plus_exposed_ge_"),
            monotonic_cols(city_event, "pop_65plus_exposure_ratio_ge_"),
            monotonic_cols(city_year, "pop_65plus_event_sum_exposed_ge_"),
            monotonic_cols(city_year, "pop_65plus_annual_max_exposed_ge_"),
            monotonic_cols(city_year, "pop_65plus_any_event_exposed_ge_"),
            monotonic_cols(city_year, "n_events_with_65plus_exposure_ge_"),
            monotonic_cols(city_period, "pop_65plus_event_sum_exposed_ge_"),
            monotonic_cols(city_period, "pop_65plus_period_max_exposed_ge_"),
            monotonic_cols(city_period, "n_events_with_65plus_exposure_ge_"),
        ]
    )
    threshold_monotonicity_pop_80plus_pass = all(
        [
            monotonic_cols(event_df, "pop_80plus_exposed_ge_"),
            monotonic_cols(city_event, "pop_80plus_exposed_ge_"),
            monotonic_cols(city_event, "pop_80plus_exposure_ratio_ge_"),
            monotonic_cols(city_year, "pop_80plus_event_sum_exposed_ge_"),
            monotonic_cols(city_year, "pop_80plus_annual_max_exposed_ge_"),
            monotonic_cols(city_year, "pop_80plus_any_event_exposed_ge_"),
            monotonic_cols(city_year, "n_events_with_80plus_exposure_ge_"),
            monotonic_cols(city_period, "pop_80plus_event_sum_exposed_ge_"),
            monotonic_cols(city_period, "pop_80plus_period_max_exposed_ge_"),
            monotonic_cols(city_period, "n_events_with_80plus_exposure_ge_"),
        ]
    )

    pop_80plus_le_65plus_pass = bool(
        (ctx.pop_grid["pop_80plus_grid"] <= ctx.pop_grid["pop_65plus_grid"] + TOL).all()
        and (city_event["pop_80plus"] <= city_event["pop_65plus"] + TOL).all()
        and (city_year["pop_80plus"] <= city_year["pop_65plus"] + TOL).all()
    )
    pop_65plus_le_total_pass = bool(
        (ctx.pop_grid["pop_65plus_grid"] <= ctx.pop_grid["pop_total_grid"] + TOL).all()
        and (city_event["pop_65plus"] <= city_event["pop_total"] + TOL).all()
        and (city_year["pop_65plus"] <= city_year["pop_total"] + TOL).all()
    )

    qa = pd.DataFrame(
        [
            {
                "hdf5_event_count": int(ctx.hazard.size),
                "hdf5_event_count_is_284": bool(ctx.hazard.size == 284),
                "population_exposure_year_min": int(ctx.pop_grid["year"].min()),
                "population_exposure_year_max": int(ctx.pop_grid["year"].max()),
                "population_exposure_n_years": int(ctx.pop_grid["year"].nunique()),
                "population_exposure_n_cities": int(ctx.pop_grid["city_code"].nunique()),
                "population_exposure_n_city_grid_units": int(
                    len(ctx.pop_grid[["city_code", "centroid_id"]].drop_duplicates())
                ),
                "population_exposure_n_unique_centroids": int(ctx.pop_grid["centroid_id"].nunique()),
                "population_exposure_rows": int(len(ctx.pop_grid)),
                "event_table_rows": int(len(event_df)),
                "event_table_rows_is_284": bool(len(event_df) == 284),
                "city_event_table_rows": int(len(city_event)),
                "city_event_table_rows_is_14768": bool(len(city_event) == 14_768),
                "city_year_table_rows": int(len(city_year)),
                "city_year_table_rows_is_520": bool(len(city_year) == 520),
                "city_period_table_rows": int(len(city_period)),
                "city_period_table_rows_is_52": bool(len(city_period) == 52),
                "all_population_centroids_matched_to_hazard": bool(
                    ctx.unmatched_population_centroid_count == 0
                    and ctx.duplicate_population_centroid_match_count == 0
                    and ctx.max_hazard_lat_diff <= COORD_TOL
                    and ctx.max_hazard_lon_diff <= COORD_TOL
                ),
                "unmatched_population_centroid_count": int(ctx.unmatched_population_centroid_count),
                "duplicate_population_centroid_match_count": int(
                    ctx.duplicate_population_centroid_match_count
                ),
                "threshold_monotonicity_pop_total_pass": threshold_monotonicity_pop_total_pass,
                "threshold_monotonicity_pop_65plus_pass": threshold_monotonicity_pop_65plus_pass,
                "threshold_monotonicity_pop_80plus_pass": threshold_monotonicity_pop_80plus_pass,
                "exposure_ratios_within_0_1_pass": exposure_ratios_within_0_1_pass,
                "all_zero_events_have_zero_exposure_pass": all_zero_events_have_zero_exposure_pass,
                "no_negative_exposure_pass": no_negative_exposure_pass,
                "no_missing_city_code_pass": bool(
                    not city_event["city_code"].isna().any()
                    and not city_year["city_code"].isna().any()
                    and not city_period["city_code"].isna().any()
                ),
                "no_missing_year_pass": bool(
                    not city_event["year"].isna().any()
                    and not city_year["year"].isna().any()
                    and city_event["year"].eq(city_event["season"]).all()
                ),
                "pop_80plus_le_65plus_pass": pop_80plus_le_65plus_pass,
                "pop_65plus_le_total_pass": pop_65plus_le_total_pass,
                "city_event_aggregation_equals_event_level_pass": city_event_aggregation_equals_event_level_pass,
                "city_year_event_sum_equals_city_event_pass": city_year_event_sum_equals_city_event_pass,
                "city_year_totals_match_population_city_year_pass": city_year_totals_match_population_city_year_pass,
                "city_code_set_matches_city_sample_52": bool(
                    set(city_period["city_code"]) == set(ctx.sample["city_code"])
                    and set(city_year["city_code"]) == set(ctx.sample["city_code"])
                    and set(city_event["city_code"]) == set(ctx.sample["city_code"])
                ),
                "max_hazard_lat_diff": ctx.max_hazard_lat_diff,
                "max_hazard_lon_diff": ctx.max_hazard_lon_diff,
                "all_zero_event_count": int(len(all_zero_sids)),
            }
        ]
    )
    bool_cols = [
        "hdf5_event_count_is_284",
        "event_table_rows_is_284",
        "city_event_table_rows_is_14768",
        "city_year_table_rows_is_520",
        "city_period_table_rows_is_52",
        "all_population_centroids_matched_to_hazard",
        "threshold_monotonicity_pop_total_pass",
        "threshold_monotonicity_pop_65plus_pass",
        "threshold_monotonicity_pop_80plus_pass",
        "exposure_ratios_within_0_1_pass",
        "all_zero_events_have_zero_exposure_pass",
        "no_negative_exposure_pass",
        "no_missing_city_code_pass",
        "no_missing_year_pass",
        "pop_80plus_le_65plus_pass",
        "pop_65plus_le_total_pass",
        "city_event_aggregation_equals_event_level_pass",
        "city_year_event_sum_equals_city_event_pass",
        "city_year_totals_match_population_city_year_pass",
        "city_code_set_matches_city_sample_52",
    ]
    qa["qa_flag"] = "ok" if bool(qa[bool_cols].iloc[0].all()) else "fail"
    if qa["qa_flag"].iloc[0] != "ok" and not diagnostics:
        failed = [c for c in bool_cols if not bool(qa[c].iloc[0])]
        add_diag("qa_failed", actual=";".join(failed), expected="all_checks_true")
    return qa, pd.DataFrame(diagnostics)


def write_outputs(
    event_df: pd.DataFrame,
    city_event: pd.DataFrame,
    city_year: pd.DataFrame,
    city_period: pd.DataFrame,
    qa: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    event_df.to_parquet(EVENT_OUT, index=False)
    city_event.to_parquet(CITY_EVENT_OUT, index=False)
    city_year.to_csv(CITY_YEAR_OUT, index=False, encoding="utf-8-sig")
    city_period.to_csv(CITY_PERIOD_OUT, index=False, encoding="utf-8-sig")
    qa.to_csv(QA_OUT, index=False, encoding="utf-8-sig")
    if qa["qa_flag"].iloc[0] != "ok":
        diagnostics.to_csv(DIAG_OUT, index=False, encoding="utf-8-sig")


def main() -> None:
    ctx = load_context()
    event_df, city_event = build_event_tables(ctx)
    city_year = build_city_year(ctx, city_event)
    city_period = build_city_period(city_event)
    qa, diagnostics = build_qa(ctx, event_df, city_event, city_year, city_period)
    write_outputs(event_df, city_event, city_year, city_period, qa, diagnostics)
    if qa["qa_flag"].iloc[0] != "ok":
        raise RuntimeError(f"Elderly population wind exposure QA failed. See {QA_OUT} and {DIAG_OUT}")

    top_city_65 = city_period.sort_values("pop_65plus_event_sum_exposed_ge_17p2", ascending=False).iloc[0]
    top_city_80 = city_period.sort_values("pop_80plus_event_sum_exposed_ge_17p2", ascending=False).iloc[0]
    top_city_event_65 = city_event.sort_values("pop_65plus_exposed_ge_17p2", ascending=False).iloc[0]
    top_city_event_80 = city_event.sort_values("pop_80plus_exposed_ge_17p2", ascending=False).iloc[0]
    print("qa_flag=ok")
    print(f"hdf5_event_count={ctx.hazard.size}")
    print(f"population_centroids_matched={ctx.pop_grid['centroid_id'].nunique()}")
    print(f"event_rows={len(event_df)}")
    print(f"city_event_rows={len(city_event)}")
    print(f"city_year_rows={len(city_year)}")
    print(f"city_period_rows={len(city_period)}")
    print(
        "top_city_pop_65plus_event_sum_ge_17p2="
        f"{top_city_65['city_name']}:{top_city_65['pop_65plus_event_sum_exposed_ge_17p2']:.6f}"
    )
    print(
        "top_city_pop_80plus_event_sum_ge_17p2="
        f"{top_city_80['city_name']}:{top_city_80['pop_80plus_event_sum_exposed_ge_17p2']:.6f}"
    )
    print(
        "top_city_event_pop_65plus_ge_17p2="
        f"{top_city_event_65['sid']} {top_city_event_65['name']} "
        f"{top_city_event_65['city_name']}:{top_city_event_65['pop_65plus_exposed_ge_17p2']:.6f}"
    )
    print(
        "top_city_event_pop_80plus_ge_17p2="
        f"{top_city_event_80['sid']} {top_city_event_80['name']} "
        f"{top_city_event_80['city_name']}:{top_city_event_80['pop_80plus_exposed_ge_17p2']:.6f}"
    )


if __name__ == "__main__":
    main()
