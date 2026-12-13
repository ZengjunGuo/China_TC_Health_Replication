#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate the completed 5 x 10,000-year STORM catalogue.

This is the first downstream entry point for the city-grid-v2 STORM files.
It deliberately does not read any legacy one-block CLIMADA hazard or legacy
future-result table.  Every result is rebuilt from the 50 formal HDF5 blocks,
the canonical 5,904-row mid-century population grid, and the fixed 2020
general-hospital asset/physician table.

Main population scheme
----------------------
Zhang F2-M3 controls each city's 2050 total and 65+ population.  Chen's
approximately 1-km future total-population grid only supplies within-city
spatial weights.  The within-city 65+ share is therefore spatially uniform.

Two population sensitivities are retained without changing the wind or loss:

* ``chen_province_age_rate_on_zhang_population`` keeps Zhang city total
  population and Chen within-city weights, but replaces the city 65+ rate by
  the Chen provincial rate.  This is a controlled age-rate-source check.
* ``chen_ssp5_full_population_source`` uses the full canonical Chen population
  and 65+ fields.  It changes totals, city allocation, and age rates and is
  explicitly labelled as a full population-source/scenario sensitivity.

The 0.95--1.05 location-quotient band and two-stage diagnosis are used for the
main classification.  Continuous D/R/S values are always retained.  Bed counts
are not used in the physician-support indicator.

Outputs are non-destructive and live under:

* ``04_model/future_scenario/scenario_impacts_midcentury``
* ``06_results/qa/current/storm_catalogue``

Run with the project Python environment::

    python 05_src/future_scenario/compute_scenario_impacts.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = ROOT / "05_src/paper_pipeline"
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from common.lq import add_two_stage_diagnostic  # noqa: E402
from common.statistics import empirical_return_level  # noqa: E402

T9_DATA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_T9_DATA",
        ROOT / "external_data/China_TC_Health_data",
    )
).expanduser()
STORM_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_STORM_ROOT",
        T9_DATA_ROOT
        / "04_model_future/storm_10000_h08_1h_1000km_citygrid",
    )
).expanduser()
POPULATION_FILE = (
    ROOT
    / "04_model/future_population/"
    "population_midcentury_city_grid_0p1.parquet"
)
SUPPLY_FILE = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_CITY_RESOURCE_FILE",
        Path(os.environ.get("CHINA_TC_HEALTH_ASSET_DIR", ROOT / "04_model/future_scenario/resources_2020")) / "city_asset_physicians_2020.csv",
    )
).expanduser()
MODEL_OUT = ROOT / "04_model/future_scenario/scenario_impacts_midcentury"
QA_OUT = ROOT / "06_results/qa/current/storm_catalogue"
RUN_STAMP = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
LOG_FILE = ROOT / "08_logs/runs" / f"run_{RUN_STAMP}_storm_10000_downstream.md"

DATASETS = [
    "IBTRACS",
    "EC-Earth3P-HR",
    "CMCC-CM2-VHR4",
    "HadGEM3-GC31-HM",
    "CNRM-CM6-1-HR",
]
FUTURE_GCMS = DATASETS[1:]
THRESHOLDS = {
    "ge17p2": 17.2,
    "ge24p5": 24.5,
    "ge32p7": 32.7,
}
RETURN_PERIODS = [5, 10, 20, 50, 100]
TOLERANCES = [0.0, 0.01, 0.05, 0.10]
MAIN_TOLERANCE = 0.05
N_BLOCKS = 10
YEARS_PER_BLOCK = 1000
YEARS_PER_DATASET = N_BLOCKS * YEARS_PER_BLOCK
EXPECTED_CENTROIDS = 5228
EXPECTED_CITY_GRID_ROWS = 5904
EXPECTED_CITIES = 52
SCHEMA_VERSION = "storm-10k-stream-citygrid-v2"
MAIN_POPULATION_SCHEME = "zhang_f2m3_city_age_chen_within_city_weights"
CONTROLLED_AGE_SCHEME = "chen_province_age_rate_on_zhang_population"
FULL_CHEN_SCHEME = "chen_ssp5_full_population_source"
POPULATION_SCHEMES = [MAIN_POPULATION_SCHEME, CONTROLLED_AGE_SCHEME, FULL_CHEN_SCHEME]

REGION_ORDER = ["北部海洋经济圈", "东部海洋经济圈", "南部海洋经济圈"]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def digest_records(records: Iterable[dict], fields: list[str]) -> str:
    payload = "\n".join(
        "|".join(str(row[field]) for field in fields)
        for row in sorted(records, key=lambda x: tuple(str(x[f]) for f in fields))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def decode_text_array(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values],
        dtype=object,
    )


def safe_divide(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan, dtype=float)
    return np.divide(num, den, out=out, where=den != 0)


def climate_period(dataset: str) -> str:
    if dataset == "IBTRACS":
        return "STORM_present"
    return "STORM_future_SSP5-8.5_2015-2050_mean_state"


def macro_region(city_name: str, province: str) -> str:
    if province in {"辽宁省", "河北省", "天津市", "山东省"}:
        return "北部海洋经济圈"
    if province in {"江苏省", "上海市", "浙江省"}:
        return "东部海洋经济圈"
    if province in {"福建省", "广东省", "广西壮族自治区", "海南省"}:
        return "南部海洋经济圈"
    raise ValueError(f"No three-marine-circle mapping for {province} {city_name}")


def add_lq(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate LQs from raw components within the rows in ``frame``."""
    out = frame.copy()
    component_columns = {
        "population_65plus": "population_65plus_share",
        "exposed_65plus_ge17p2": "exposed_65plus_share",
        "ead_loss_rmb_2020": "ead_loss_share",
        "asset_rmb_2020": "asset_share",
        "physicians_2020": "physicians_share",
    }
    for raw, share in component_columns.items():
        total = float(out[raw].sum())
        out[share] = out[raw] / total if total else np.nan
    out["D_ratio"] = safe_divide(
        out["exposed_65plus_share"], out["population_65plus_share"]
    )
    out["R_ratio"] = safe_divide(out["ead_loss_share"], out["asset_share"])
    out["S_ratio"] = safe_divide(out["physicians_share"], out["exposed_65plus_share"])
    # B is an explanatory identity, not a classification dimension.
    out["B_physician_population_ratio"] = safe_divide(
        out["physicians_share"], out["population_65plus_share"]
    )
    out["S_identity_error"] = out["S_ratio"] - safe_divide(
        out["B_physician_population_ratio"], out["D_ratio"]
    )
    return out


@dataclass
class AxisContext:
    centroid_ids: np.ndarray
    hazard_cols: np.ndarray
    longitude: np.ndarray
    latitude: np.ndarray
    global_grid_keys: np.ndarray
    city_codes: np.ndarray
    city_names: np.ndarray
    provinces: np.ndarray


@dataclass
class InputContext:
    axis: AxisContext
    population: pd.DataFrame
    supply: pd.DataFrame
    city_meta: pd.DataFrame
    population_matrices: dict[str, sparse.csr_matrix]
    population_city_totals: dict[str, np.ndarray]
    population_row_values: dict[str, np.ndarray]
    population_row_hazard_col: np.ndarray
    population_row_city_col: np.ndarray


def block_path(dataset: str, block_index: int) -> Path:
    return (
        STORM_ROOT
        / dataset
        / "blocks"
        / f"storm_{dataset}_block_{block_index:02d}_formal.h5"
    )


def summary_path(dataset: str, block_index: int) -> Path:
    return (
        STORM_ROOT
        / dataset
        / "summaries"
        / f"storm_{dataset}_block_{block_index:02d}_formal.json"
    )


def read_reference_axis() -> AxisContext:
    path = block_path(DATASETS[0], 0)
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as h5:
        return AxisContext(
            centroid_ids=h5["grid/centroid_id"][:].astype(np.int64),
            hazard_cols=h5["grid/hazard_col"][:].astype(np.int64),
            longitude=h5["grid/longitude"][:].astype(float),
            latitude=h5["grid/latitude"][:].astype(float),
            global_grid_keys=decode_text_array(h5["grid/global_grid_key"][:]),
            city_codes=np.asarray(
                [str(x).zfill(6) for x in decode_text_array(h5["cities/city_code"][:])],
                dtype=object,
            ),
            city_names=decode_text_array(h5["cities/city_name"][:]),
            provinces=decode_text_array(h5["cities/province"][:]),
        )


def load_inputs() -> InputContext:
    axis = read_reference_axis()
    if len(axis.centroid_ids) != EXPECTED_CENTROIDS:
        raise ValueError(f"Reference axis has {len(axis.centroid_ids)} centroids")
    if not np.array_equal(axis.hazard_cols, np.arange(EXPECTED_CENTROIDS)):
        raise ValueError("Reference hazard_col is not contiguous 0..5227")
    if len(np.unique(axis.centroid_ids)) != EXPECTED_CENTROIDS:
        raise ValueError("Reference centroid IDs are not unique")
    if len(axis.city_codes) != EXPECTED_CITIES or len(set(axis.city_codes)) != EXPECTED_CITIES:
        raise ValueError("Reference city axis is not 52 unique cities")

    population = pd.read_parquet(POPULATION_FILE)
    population["city_code"] = population["city_code"].astype(str).str.zfill(6)
    if len(population) != EXPECTED_CITY_GRID_ROWS:
        raise ValueError(f"Population grid has {len(population)} rows")
    if population.duplicated(["city_code", "centroid_id"]).any():
        raise ValueError("Population grid has duplicate city-centroid keys")
    if population["city_code"].nunique() != EXPECTED_CITIES:
        raise ValueError("Population grid does not contain 52 cities")
    if population["centroid_id"].nunique() != EXPECTED_CENTROIDS:
        raise ValueError("Population grid does not contain 5228 unique hazard cells")

    supply = pd.read_csv(SUPPLY_FILE, dtype={"city_code": str})
    supply["city_code"] = supply["city_code"].str.zfill(6)
    supply = supply.set_index("city_code").reindex(axis.city_codes).reset_index()
    if supply["city_name"].isna().any() or len(supply) != EXPECTED_CITIES:
        raise ValueError("Supply table failed to align with the HDF city axis")
    if not np.array_equal(supply["city_name"].to_numpy(object), axis.city_names):
        raise ValueError("Supply city names differ from the HDF city axis")
    if not np.array_equal(supply["province"].to_numpy(object), axis.provinces):
        raise ValueError("Supply provinces differ from the HDF city axis")

    centroid_to_col = dict(zip(axis.centroid_ids.tolist(), axis.hazard_cols.tolist()))
    city_to_col = {code: idx for idx, code in enumerate(axis.city_codes)}
    population_row_hazard_col = population["centroid_id"].map(centroid_to_col)
    population_row_city_col = population["city_code"].map(city_to_col)
    if population_row_hazard_col.isna().any() or population_row_city_col.isna().any():
        raise ValueError("Population grid contains a key outside the HDF axes")
    population_row_hazard_col = population_row_hazard_col.to_numpy(np.int64)
    population_row_city_col = population_row_city_col.to_numpy(np.int64)

    population_values = {
        MAIN_POPULATION_SCHEME: population["pop_65plus_2050"].to_numpy(float),
        CONTROLLED_AGE_SCHEME: (
            population["pop_total_2050"].to_numpy(float)
            * population["chen_source_age_share_65_2050"].to_numpy(float)
        ),
        FULL_CHEN_SCHEME: population["chen_source_pop_65plus_2050"].to_numpy(float),
    }
    total_population_values = {
        MAIN_POPULATION_SCHEME: population["pop_total_2050"].to_numpy(float),
        CONTROLLED_AGE_SCHEME: population["pop_total_2050"].to_numpy(float),
        FULL_CHEN_SCHEME: population["chen_source_pop_total_2050"].to_numpy(float),
    }
    matrices: dict[str, sparse.csr_matrix] = {}
    city_totals: dict[str, np.ndarray] = {}
    for scheme, values in population_values.items():
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{scheme}: population contains non-finite or negative values")
        if np.any(values > total_population_values[scheme] + 1e-8):
            raise ValueError(f"{scheme}: 65+ population exceeds total population")
        matrix = sparse.coo_matrix(
            (values, (population_row_hazard_col, population_row_city_col)),
            shape=(EXPECTED_CENTROIDS, EXPECTED_CITIES),
            dtype=np.float64,
        ).tocsr()
        matrices[scheme] = matrix
        city_totals[scheme] = np.asarray(matrix.sum(axis=0)).ravel()

    city_meta = supply[
        [
            "city_code",
            "city_name",
            "province",
            "general_hospital_physicians_est",
            "general_hospital_fixed_asset_rmb_2020",
        ]
    ].copy()
    city_meta = city_meta.rename(
        columns={
            "general_hospital_physicians_est": "physicians_2020",
            "general_hospital_fixed_asset_rmb_2020": "asset_rmb_2020",
        }
    )
    city_meta["macro_region"] = [
        macro_region(city, province)
        for city, province in zip(city_meta["city_name"], city_meta["province"])
    ]
    region_counts = city_meta["macro_region"].value_counts().to_dict()
    if region_counts != {"南部海洋经济圈": 26, "北部海洋经济圈": 17, "东部海洋经济圈": 9}:
        raise ValueError(f"Unexpected three-circle city counts: {region_counts}")

    return InputContext(
        axis=axis,
        population=population,
        supply=supply,
        city_meta=city_meta,
        population_matrices=matrices,
        population_city_totals=city_totals,
        population_row_values=population_values,
        population_row_hazard_col=population_row_hazard_col,
        population_row_city_col=population_row_city_col,
    )


def assert_axis_equal(h5: h5py.File, context: AxisContext) -> None:
    checks = {
        "centroid_id": np.array_equal(h5["grid/centroid_id"][:], context.centroid_ids),
        "hazard_col": np.array_equal(h5["grid/hazard_col"][:], context.hazard_cols),
        "longitude": np.array_equal(h5["grid/longitude"][:], context.longitude),
        "latitude": np.array_equal(h5["grid/latitude"][:], context.latitude),
        "global_grid_key": np.array_equal(
            decode_text_array(h5["grid/global_grid_key"][:]), context.global_grid_keys
        ),
        "city_code": np.array_equal(
            np.asarray(
                [str(x).zfill(6) for x in decode_text_array(h5["cities/city_code"][:])],
                dtype=object,
            ),
            context.city_codes,
        ),
        "city_name": np.array_equal(decode_text_array(h5["cities/city_name"][:]), context.city_names),
        "province": np.array_equal(decode_text_array(h5["cities/province"][:]), context.provinces),
    }
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise ValueError(f"HDF axis mismatch: {failures}")


def city_metrics_from_arrays(
    context: InputContext,
    dataset: str,
    scheme: str,
    exposure_arrays: dict[str, np.ndarray],
    annual_city_loss: np.ndarray,
    n_years: int,
) -> pd.DataFrame:
    out = context.city_meta.copy()
    out["dataset"] = dataset
    out["climate_period"] = climate_period(dataset)
    out["population_scheme"] = scheme
    out["synthetic_years"] = n_years
    out["population_65plus"] = context.population_city_totals[scheme]
    for threshold_name, values in exposure_arrays.items():
        mean = values[:n_years].mean(axis=0)
        out[f"exposed_65plus_{threshold_name}"] = mean
        out[f"exposure_rate_{threshold_name}"] = safe_divide(
            mean, out["population_65plus"]
        )
    out["ead_loss_rmb_2020"] = annual_city_loss[:n_years].mean(axis=0)
    out["loss_rate_asset"] = safe_divide(out["ead_loss_rmb_2020"], out["asset_rmb_2020"])
    out = add_lq(out)
    return out


def region_metrics_from_city(city: pd.DataFrame) -> pd.DataFrame:
    raw = [
        "population_65plus",
        "exposed_65plus_ge17p2",
        "exposed_65plus_ge24p5",
        "exposed_65plus_ge32p7",
        "ead_loss_rmb_2020",
        "asset_rmb_2020",
        "physicians_2020",
    ]
    group = (
        city.groupby("macro_region", as_index=False)[raw]
        .sum()
        .set_index("macro_region")
        .reindex(REGION_ORDER)
        .reset_index()
    )
    for col in ["dataset", "climate_period", "population_scheme", "synthetic_years"]:
        group[col] = city[col].iloc[0]
    for threshold_name in THRESHOLDS:
        group[f"exposure_rate_{threshold_name}"] = safe_divide(
            group[f"exposed_65plus_{threshold_name}"], group["population_65plus"]
        )
    group["loss_rate_asset"] = safe_divide(
        group["ead_loss_rmb_2020"], group["asset_rmb_2020"]
    )
    group = add_lq(group)
    return group


def national_metrics_from_city(city: pd.DataFrame) -> dict:
    row = {
        "dataset": city["dataset"].iloc[0],
        "climate_period": city["climate_period"].iloc[0],
        "population_scheme": city["population_scheme"].iloc[0],
        "synthetic_years": int(city["synthetic_years"].iloc[0]),
        "population_65plus": float(city["population_65plus"].sum()),
        "ead_loss_rmb_2020": float(city["ead_loss_rmb_2020"].sum()),
        "asset_rmb_2020": float(city["asset_rmb_2020"].sum()),
        "physicians_2020": float(city["physicians_2020"].sum()),
    }
    for threshold_name in THRESHOLDS:
        exposed = float(city[f"exposed_65plus_{threshold_name}"].sum())
        row[f"exposed_65plus_{threshold_name}"] = exposed
        row[f"exposure_rate_{threshold_name}"] = exposed / row["population_65plus"]
    row["loss_rate_asset"] = row["ead_loss_rmb_2020"] / row["asset_rmb_2020"]
    return row


def classify_with_sensitivities(city_raw: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for tolerance in TOLERANCES:
        frames.append(add_two_stage_diagnostic(city_raw, tolerance))
    return pd.concat(frames, ignore_index=True)


def annual_city_frame(
    context: InputContext,
    dataset: str,
    exposure: dict[str, np.ndarray],
    annual_loss: np.ndarray,
) -> pd.DataFrame:
    years = np.repeat(np.arange(YEARS_PER_DATASET, dtype=np.int32), EXPECTED_CITIES)
    city_index = np.tile(np.arange(EXPECTED_CITIES, dtype=np.int16), YEARS_PER_DATASET)
    frame = pd.DataFrame(
        {
            "dataset": dataset,
            "climate_period": climate_period(dataset),
            "population_scheme": MAIN_POPULATION_SCHEME,
            "synthetic_year": years,
            "city_code": context.axis.city_codes[city_index],
            "city_name": context.axis.city_names[city_index],
            "province": context.axis.provinces[city_index],
            "macro_region": context.city_meta["macro_region"].to_numpy(object)[city_index],
            "exposed_65plus_ge17p2": exposure["ge17p2"].reshape(-1),
            "exposed_65plus_ge24p5": exposure["ge24p5"].reshape(-1),
            "exposed_65plus_ge32p7": exposure["ge32p7"].reshape(-1),
            "annual_loss_rmb_2020": annual_loss.reshape(-1),
        }
    )
    return frame


def return_level_rows(
    dataset: str,
    cumulative_years: int,
    main_exposure: dict[str, np.ndarray],
    annual_city_loss: np.ndarray,
    event_global_year: np.ndarray,
    event_total_loss: np.ndarray,
) -> list[dict]:
    rows: list[dict] = []
    annual_loss = annual_city_loss[:cumulative_years].sum(axis=1)
    event_mask = event_global_year < cumulative_years
    event_year = event_global_year[event_mask]
    event_loss = event_total_loss[event_mask]
    # OEP is the exceedance curve of the largest single event in each year,
    # not a direct ranking of all catalogue events (the latter is EEF).
    annual_max_event_loss = np.zeros(cumulative_years, dtype=np.float64)
    np.maximum.at(annual_max_event_loss, event_year, event_loss)
    for rp in RETURN_PERIODS:
        for threshold_name, values in main_exposure.items():
            annual_exposure = values[:cumulative_years].sum(axis=1)
            rows.append(
                {
                    "dataset": dataset,
                    "climate_period": climate_period(dataset),
                    "population_scheme": MAIN_POPULATION_SCHEME,
                    "cumulative_blocks": cumulative_years // YEARS_PER_BLOCK,
                    "synthetic_years": cumulative_years,
                    "variable": f"annual_elderly_exposure_{threshold_name}",
                    "return_period_year": rp,
                    "return_level": empirical_return_level(
                        annual_exposure, cumulative_years, rp
                    ),
                    "unit": "persons",
                    "curve_type": "annual_exceedance_exposure",
                }
            )
        rows.append(
            {
                "dataset": dataset,
                "climate_period": climate_period(dataset),
                "population_scheme": MAIN_POPULATION_SCHEME,
                "cumulative_blocks": cumulative_years // YEARS_PER_BLOCK,
                "synthetic_years": cumulative_years,
                "variable": "annual_aggregate_hospital_asset_loss",
                "return_period_year": rp,
                "return_level": empirical_return_level(annual_loss, cumulative_years, rp),
                "unit": "RMB_2020",
                "curve_type": "AEP_annual_aggregate_loss",
            }
        )
        rows.append(
            {
                "dataset": dataset,
                "climate_period": climate_period(dataset),
                "population_scheme": MAIN_POPULATION_SCHEME,
                "cumulative_blocks": cumulative_years // YEARS_PER_BLOCK,
                "synthetic_years": cumulative_years,
                "variable": "single_event_hospital_asset_loss",
                "return_period_year": rp,
                    "return_level": empirical_return_level(
                        annual_max_event_loss, cumulative_years, rp
                    ),
                "unit": "RMB_2020",
                    "curve_type": "OEP_annual_max_single_event_loss",
                }
            )
    return rows


def process_dataset(
    dataset: str,
    context: InputContext,
    compute_hdf_hashes: bool,
) -> dict[str, object]:
    print(f"[{dataset}] reading 10 formal blocks", flush=True)
    annual_exposure = {
        scheme: {
            threshold_name: np.zeros((YEARS_PER_DATASET, EXPECTED_CITIES), dtype=np.float64)
            for threshold_name in THRESHOLDS
        }
        for scheme in POPULATION_SCHEMES
    }
    annual_city_loss = np.zeros((YEARS_PER_DATASET, EXPECTED_CITIES), dtype=np.float64)
    grid_hit_count = {
        threshold_name: np.zeros(EXPECTED_CENTROIDS, dtype=np.int32)
        for threshold_name in THRESHOLDS
    }
    event_year_parts: list[np.ndarray] = []
    event_loss_parts: list[np.ndarray] = []
    event_id_parts: list[np.ndarray] = []
    event_block_parts: list[np.ndarray] = []
    audit_rows: list[dict] = []

    for block_index in range(N_BLOCKS):
        path = block_path(dataset, block_index)
        summary_file = summary_path(dataset, block_index)
        if not path.exists() or not summary_file.exists():
            raise FileNotFoundError(f"Missing block or summary: {path} {summary_file}")
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        with h5py.File(path, "r") as h5:
            attrs = dict(h5.attrs)
            required_attrs = {
                "schema_version": SCHEMA_VERSION,
                "status": "complete",
                "dataset": dataset,
                "block_index": block_index,
                "basin": "WP",
                "resample_hours": 1.0,
                "wind_model": "H08",
                "max_dist_eye_km": 1000.0,
                "asset_price_basis": "2020 constant RMB",
                "n_centroids": EXPECTED_CENTROIDS,
                "n_cities": EXPECTED_CITIES,
                "n_city_grid_relations": EXPECTED_CITY_GRID_ROWS,
                "full_catalog_years": YEARS_PER_DATASET,
            }
            attr_failures = {
                key: (attrs.get(key), expected)
                for key, expected in required_attrs.items()
                if attrs.get(key) != expected
            }
            if attr_failures:
                raise ValueError(f"{dataset} block {block_index}: attr failures {attr_failures}")
            if attrs.get("track_selection") != "all WP tracks; no geographic prefilter":
                raise ValueError(f"{dataset} block {block_index}: wrong track selection")
            if "WP3" not in str(attrs.get("impact_function", "")):
                raise ValueError(f"{dataset} block {block_index}: wrong impact function")
            assert_axis_equal(h5, context.axis)

            local_year = h5["years/local_year"][:].astype(np.int32)
            global_year = h5["years/global_year"][:].astype(np.int32)
            expected_local = np.arange(YEARS_PER_BLOCK, dtype=np.int32)
            expected_global = expected_local + block_index * YEARS_PER_BLOCK
            if not np.array_equal(local_year, expected_local):
                raise ValueError(f"{dataset} block {block_index}: local-year axis mismatch")
            if not np.array_equal(global_year, expected_global):
                raise ValueError(f"{dataset} block {block_index}: global-year axis mismatch")

            wind = h5["years/annual_max_wind_mps"][:]
            if wind.shape != (YEARS_PER_BLOCK, EXPECTED_CENTROIDS):
                raise ValueError(f"{dataset} block {block_index}: wind shape {wind.shape}")
            if not np.isfinite(wind).all() or np.any(wind < 0):
                raise ValueError(f"{dataset} block {block_index}: invalid annual wind")
            year_slice = slice(block_index * YEARS_PER_BLOCK, (block_index + 1) * YEARS_PER_BLOCK)
            for threshold_name, threshold in THRESHOLDS.items():
                hit = wind >= threshold
                grid_hit_count[threshold_name] += hit.sum(axis=0, dtype=np.int32)
                hit_t = hit.T.astype(np.float64, copy=False)
                for scheme, matrix in context.population_matrices.items():
                    # Sparse city-grid populations times the unique-cell hit mask.
                    annual_exposure[scheme][threshold_name][year_slice] = (
                        matrix.T @ hit_t
                    ).T

            event_local_year = h5["events/local_year"][:].astype(np.int32)
            event_global_year = h5["events/global_year"][:].astype(np.int32)
            event_block = h5["events/block_index"][:].astype(np.int16)
            event_city_loss = h5["events/city_loss_rmb_2020"][:]
            event_total_loss = h5["events/total_loss_rmb_2020"][:]
            event_ids = decode_text_array(h5["events/event_id"][:])
            n_events = len(event_total_loss)
            if event_city_loss.shape != (n_events, EXPECTED_CITIES):
                raise ValueError(f"{dataset} block {block_index}: event-city loss shape mismatch")
            if not (
                np.isfinite(event_city_loss).all()
                and np.isfinite(event_total_loss).all()
                and np.all(event_city_loss >= 0)
                and np.all(event_total_loss >= 0)
            ):
                raise ValueError(f"{dataset} block {block_index}: invalid event losses")
            if not np.all(event_block == block_index):
                raise ValueError(f"{dataset} block {block_index}: event block mismatch")
            if not np.array_equal(
                event_global_year,
                event_local_year + block_index * YEARS_PER_BLOCK,
            ):
                raise ValueError(f"{dataset} block {block_index}: event year mismatch")
            closure = event_city_loss.sum(axis=1, dtype=np.float64) - event_total_loss
            closure_max = float(np.max(np.abs(closure))) if len(closure) else 0.0
            if closure_max != 0.0:
                raise ValueError(
                    f"{dataset} block {block_index}: loss closure {closure_max}"
                )
            np.add.at(annual_city_loss, event_global_year, event_city_loss)
            event_year_parts.append(event_global_year)
            event_loss_parts.append(event_total_loss)
            event_id_parts.append(event_ids)
            event_block_parts.append(event_block)

            summary_loss_difference = abs(
                float(summary["event_loss_sum_rmb"])
                - float(event_total_loss.sum(dtype=np.float64))
            )
            if summary.get("status") != "complete" or summary_loss_difference > 1e-6:
                raise ValueError(f"{dataset} block {block_index}: summary mismatch")
            audit_rows.append(
                {
                    "dataset": dataset,
                    "block_index": block_index,
                    "hdf_path": str(path),
                    "hdf_size_bytes": path.stat().st_size,
                    "hdf_sha256": sha256_file(path) if compute_hdf_hashes else "not_computed",
                    "source_file": attrs["source_file"],
                    "source_file_sha256": attrs["source_file_sha256"],
                    "config_hash": attrs["config_hash"],
                    "schema_version": attrs["schema_version"],
                    "climate_state": attrs["climate_state"],
                    "n_years": len(local_year),
                    "n_events": n_events,
                    "wind_max_mps": float(wind.max()),
                    "wind_missing_or_nonfinite": int((~np.isfinite(wind)).sum()),
                    "negative_wind_count": int((wind < 0).sum()),
                    "loss_nonfinite_count": int((~np.isfinite(event_city_loss)).sum()),
                    "negative_loss_count": int((event_city_loss < 0).sum()),
                    "loss_closure_max_abs_rmb": closure_max,
                    "event_loss_sum_rmb": float(event_total_loss.sum(dtype=np.float64)),
                    "summary_loss_difference_abs_rmb": summary_loss_difference,
                    "axis_pass": True,
                    "method_attributes_pass": True,
                    "block_pass": True,
                }
            )

    event_global_year = np.concatenate(event_year_parts).astype(np.int32)
    event_total_loss = np.concatenate(event_loss_parts).astype(np.float64)
    event_ids = np.concatenate(event_id_parts)
    event_blocks = np.concatenate(event_block_parts).astype(np.int8)
    if len(np.unique(event_ids)) != len(event_ids):
        raise ValueError(f"{dataset}: event IDs are not unique")
    if not np.array_equal(np.unique(event_global_year), np.arange(YEARS_PER_DATASET)):
        raise ValueError(f"{dataset}: event years do not cover 0..9999")
    if not np.array_equal(np.unique(event_blocks), np.arange(N_BLOCKS)):
        raise ValueError(f"{dataset}: event block coverage is incomplete")
    annual_loss_total = annual_city_loss.sum(dtype=np.float64)
    event_loss_total = event_total_loss.sum(dtype=np.float64)
    # The two totals contain the same values but add them in different orders
    # (event -> year -> city versus event -> catalogue).  At the trillion-yuan
    # catalogue scale, IEEE-754 summation can therefore differ by a fraction of
    # one cent.  Keep a strict relative machine-precision check rather than an
    # unrealistically small absolute-only tolerance.
    if not np.isclose(annual_loss_total, event_loss_total, rtol=1e-14, atol=1e-3):
        raise ValueError(
            f"{dataset}: annual/event loss total mismatch "
            f"({annual_loss_total - event_loss_total:.12g} RMB)"
        )

    annual_dir = MODEL_OUT / "annual_city"
    event_dir = MODEL_OUT / "event_total_loss"
    annual_dir.mkdir(parents=True, exist_ok=True)
    event_dir.mkdir(parents=True, exist_ok=True)
    annual_main = annual_city_frame(
        context,
        dataset,
        annual_exposure[MAIN_POPULATION_SCHEME],
        annual_city_loss,
    )
    annual_main.to_parquet(
        annual_dir / f"annual_city_{dataset}_main_population.parquet", index=False
    )
    pd.DataFrame(
        {
            "dataset": dataset,
            "block_index": event_blocks,
            "global_year": event_global_year,
            "event_id": event_ids,
            "total_loss_rmb_2020": event_total_loss,
        }
    ).to_parquet(event_dir / f"event_total_loss_{dataset}.parquet", index=False)

    city_raw_parts = []
    city_class_parts = []
    region_raw_parts = []
    region_class_parts = []
    national_rows = []
    grid_rows = []
    for scheme in POPULATION_SCHEMES:
        city = city_metrics_from_arrays(
            context,
            dataset,
            scheme,
            annual_exposure[scheme],
            annual_city_loss,
            YEARS_PER_DATASET,
        )
        city_raw_parts.append(city)
        city_class_parts.append(classify_with_sensitivities(city))
        region = region_metrics_from_city(city)
        region_raw_parts.append(region)
        region_class_parts.append(classify_with_sensitivities(region))
        national_rows.append(national_metrics_from_city(city))

        population_values = context.population_row_values[scheme]
        base = context.population[
            ["study_city_id", "city_code", "city_name", "province", "centroid_id", "lon", "lat"]
        ].copy()
        base["dataset"] = dataset
        base["climate_period"] = climate_period(dataset)
        base["population_scheme"] = scheme
        base["population_65plus"] = population_values
        for threshold_name in THRESHOLDS:
            probability = grid_hit_count[threshold_name] / YEARS_PER_DATASET
            row_probability = probability[context.population_row_hazard_col]
            base[f"annual_probability_{threshold_name}"] = row_probability
            base[f"expected_annual_exposed_65plus_{threshold_name}"] = (
                population_values * row_probability
            )
        grid_rows.append(base)

    city_raw = pd.concat(city_raw_parts, ignore_index=True)
    city_class = pd.concat(city_class_parts, ignore_index=True)
    region_raw = pd.concat(region_raw_parts, ignore_index=True)
    region_class = pd.concat(region_class_parts, ignore_index=True)
    national = pd.DataFrame(national_rows)
    grid = pd.concat(grid_rows, ignore_index=True)

    convergence_city_parts = []
    convergence_national_rows = []
    convergence_return_rows = []
    convergence_class_rows = []
    main_exposure = annual_exposure[MAIN_POPULATION_SCHEME]
    prefix_city_metrics: dict[int, pd.DataFrame] = {}
    previous_estimates: dict[str, float] = {}
    for cumulative_blocks in range(1, N_BLOCKS + 1):
        n_years = cumulative_blocks * YEARS_PER_BLOCK
        city_prefix = city_metrics_from_arrays(
            context,
            dataset,
            MAIN_POPULATION_SCHEME,
            main_exposure,
            annual_city_loss,
            n_years,
        )
        city_prefix = add_two_stage_diagnostic(city_prefix, MAIN_TOLERANCE)
        city_prefix["cumulative_blocks"] = cumulative_blocks
        prefix_city_metrics[cumulative_blocks] = city_prefix
        convergence_city_parts.append(city_prefix)

        metric_sequences = {
            **{
                f"annual_elderly_exposure_{name}": values[:n_years].sum(axis=1)
                for name, values in main_exposure.items()
            },
            "annual_aggregate_hospital_asset_loss": annual_city_loss[:n_years].sum(axis=1),
        }
        for metric, values in metric_sequences.items():
            estimate = float(values.mean())
            standard_error = float(values.std(ddof=1) / math.sqrt(n_years))
            key = metric
            convergence_national_rows.append(
                {
                    "dataset": dataset,
                    "climate_period": climate_period(dataset),
                    "population_scheme": MAIN_POPULATION_SCHEME,
                    "cumulative_blocks": cumulative_blocks,
                    "synthetic_years": n_years,
                    "metric": metric,
                    "estimate": estimate,
                    "standard_error": standard_error,
                    "relative_standard_error": standard_error / estimate if estimate else np.nan,
                    "relative_change_from_previous_prefix": (
                        (estimate - previous_estimates[key]) / previous_estimates[key]
                        if key in previous_estimates and previous_estimates[key]
                        else np.nan
                    ),
                }
            )
            previous_estimates[key] = estimate
        convergence_return_rows.extend(
            return_level_rows(
                dataset,
                n_years,
                main_exposure,
                annual_city_loss,
                event_global_year,
                event_total_loss,
            )
        )

    final_city = prefix_city_metrics[N_BLOCKS].set_index("city_code")
    final_core = set(
        final_city.index[final_city["core_compound_mismatch"].astype(bool)].tolist()
    )
    for cumulative_blocks, city_prefix in prefix_city_metrics.items():
        indexed = city_prefix.set_index("city_code").loc[final_city.index]
        current_core = set(indexed.index[indexed["core_compound_mismatch"].astype(bool)].tolist())
        union = final_core | current_core
        jaccard = len(final_core & current_core) / len(union) if union else 1.0
        convergence_class_rows.append(
            {
                "dataset": dataset,
                "cumulative_blocks": cumulative_blocks,
                "synthetic_years": cumulative_blocks * YEARS_PER_BLOCK,
                "core_city_count": len(current_core),
                "core_jaccard_vs_10000": jaccard,
                "pressure_profile_match_rate_vs_10000": float(
                    indexed["pressure_profile"].eq(final_city["pressure_profile"]).mean()
                ),
                "support_state_match_rate_vs_10000": float(
                    indexed["S_state"].eq(final_city["S_state"]).mean()
                ),
                "D_max_abs_difference_vs_10000": float(
                    np.nanmax(np.abs(indexed["D_ratio"] - final_city["D_ratio"]))
                ),
                "R_max_abs_difference_vs_10000": float(
                    np.nanmax(np.abs(indexed["R_ratio"] - final_city["R_ratio"]))
                ),
                "S_max_abs_difference_vs_10000": float(
                    np.nanmax(np.abs(indexed["S_ratio"] - final_city["S_ratio"]))
                ),
            }
        )

    convergence_national = pd.DataFrame(convergence_national_rows)
    for metric, group in convergence_national.groupby("metric"):
        final_value = float(group.loc[group["cumulative_blocks"].eq(N_BLOCKS), "estimate"].iloc[0])
        mask = convergence_national["metric"].eq(metric)
        convergence_national.loc[mask, "relative_difference_vs_10000"] = (
            convergence_national.loc[mask, "estimate"] - final_value
        ) / final_value
    convergence_return = pd.DataFrame(convergence_return_rows)
    for key, group in convergence_return.groupby(["variable", "return_period_year"]):
        final_value = float(
            group.loc[group["cumulative_blocks"].eq(N_BLOCKS), "return_level"].iloc[0]
        )
        mask = convergence_return["variable"].eq(key[0]) & convergence_return[
            "return_period_year"
        ].eq(key[1])
        convergence_return.loc[mask, "relative_difference_vs_10000"] = (
            convergence_return.loc[mask, "return_level"] - final_value
        ) / final_value

    event_frame = pd.DataFrame(
        {
            "dataset": dataset,
            "block_index": event_blocks,
            "global_year": event_global_year,
            "event_id": event_ids,
            "total_loss_rmb_2020": event_total_loss,
        }
    )
    return {
        "audit": pd.DataFrame(audit_rows),
        "city_raw": city_raw,
        "city_class": city_class,
        "region_raw": region_raw,
        "region_class": region_class,
        "national": national,
        "grid": grid,
        "annual_city_main": annual_main,
        "event_total_loss": event_frame,
        "convergence_city": pd.concat(convergence_city_parts, ignore_index=True),
        "convergence_national": convergence_national,
        "convergence_return": convergence_return,
        "convergence_class": pd.DataFrame(convergence_class_rows),
    }


def four_gcm_numeric_summary(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    future = frame.loc[frame["dataset"].isin(FUTURE_GCMS)].copy()
    metrics = [
        "population_65plus",
        "exposed_65plus_ge17p2",
        "exposed_65plus_ge24p5",
        "exposed_65plus_ge32p7",
        "exposure_rate_ge17p2",
        "exposure_rate_ge24p5",
        "exposure_rate_ge32p7",
        "ead_loss_rmb_2020",
        "loss_rate_asset",
        "D_ratio",
        "R_ratio",
        "S_ratio",
        "B_physician_population_ratio",
    ]
    # National totals do not have a within-table LQ denominator, whereas city
    # and marine-circle tables do.  Summarise every metric that is meaningful
    # at the supplied spatial level.
    metrics = [metric for metric in metrics if metric in future.columns]
    out = future.groupby(group_columns, as_index=False)[metrics].agg(
        ["median", "min", "max", "mean"]
    )
    out.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in out.columns
    ]
    return out


def future_classification_stability(
    classified: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    future = classified.loc[
        classified["dataset"].isin(FUTURE_GCMS)
        & np.isclose(classified["tolerance"], MAIN_TOLERANCE)
    ].copy()
    out = (
        future.groupby(group_columns, as_index=False)
        .agg(
            core_compound_gcm_count=("core_compound_mismatch", "sum"),
            exposure_support_gcm_count=("exposure_support_mismatch", "sum"),
            asset_support_gcm_count=("asset_support_mismatch", "sum"),
            pressure_profile_nunique=("pressure_profile", "nunique"),
            support_state_nunique=("S_state", "nunique"),
            D_min=("D_ratio", "min"),
            D_median=("D_ratio", "median"),
            D_max=("D_ratio", "max"),
            R_min=("R_ratio", "min"),
            R_median=("R_ratio", "median"),
            R_max=("R_ratio", "max"),
            S_min=("S_ratio", "min"),
            S_median=("S_ratio", "median"),
            S_max=("S_ratio", "max"),
        )
    )
    out["core_compound_all_four_gcms"] = out["core_compound_gcm_count"].eq(4)
    out["classification_climate_model_sensitive"] = (
        out["pressure_profile_nunique"].gt(1) | out["support_state_nunique"].gt(1)
    )
    return out


def four_gcm_mean_scenario(
    raw: pd.DataFrame,
    id_columns: list[str],
) -> pd.DataFrame:
    future = raw.loc[raw["dataset"].isin(FUTURE_GCMS)].copy()
    components = [
        "population_65plus",
        "exposed_65plus_ge17p2",
        "exposed_65plus_ge24p5",
        "exposed_65plus_ge32p7",
        "ead_loss_rmb_2020",
        "asset_rmb_2020",
        "physicians_2020",
    ]
    out = future.groupby(id_columns, as_index=False)[components].mean()
    out["dataset"] = "4-GCM_component_mean_supplement"
    out["climate_period"] = "STORM_future_SSP5-8.5_2015-2050_mean_state"
    out["synthetic_years"] = YEARS_PER_DATASET
    for threshold_name in THRESHOLDS:
        out[f"exposure_rate_{threshold_name}"] = safe_divide(
            out[f"exposed_65plus_{threshold_name}"], out["population_65plus"]
        )
    out["loss_rate_asset"] = safe_divide(out["ead_loss_rmb_2020"], out["asset_rmb_2020"])
    # Every population scheme is a separate 52-city (or three-region)
    # composition.  Its LQ denominators must never be pooled with another
    # population scheme.
    parts = []
    for _, scheme_frame in out.groupby("population_scheme", sort=False):
        scheme_frame = add_lq(scheme_frame)
        scheme_frame = add_two_stage_diagnostic(scheme_frame, MAIN_TOLERANCE)
        parts.append(scheme_frame)
    return pd.concat(parts, ignore_index=True)


def four_gcm_return_summary(convergence_return: pd.DataFrame) -> pd.DataFrame:
    final = convergence_return.loc[
        convergence_return["dataset"].isin(FUTURE_GCMS)
        & convergence_return["synthetic_years"].eq(YEARS_PER_DATASET)
    ].copy()
    group_columns = ["variable", "return_period_year", "unit", "curve_type"]
    out = final.groupby(group_columns, as_index=False)["return_level"].agg(
        ["median", "min", "max", "mean"]
    )
    out.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in out.columns
    ]
    return out


def climate_comparison(
    raw: pd.DataFrame,
    id_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    present = raw.loc[raw["dataset"].eq("IBTRACS")].copy()
    future = raw.loc[raw["dataset"].isin(FUTURE_GCMS)].copy()
    join_columns = id_columns
    metrics = [
        "exposed_65plus_ge17p2",
        "exposed_65plus_ge24p5",
        "exposed_65plus_ge32p7",
        "ead_loss_rmb_2020",
        "D_ratio",
        "R_ratio",
        "S_ratio",
    ]
    metrics = [metric for metric in metrics if metric in raw.columns]
    base = present[join_columns + metrics].rename(
        columns={metric: f"present_{metric}" for metric in metrics}
    )
    comp = future.merge(base, on=join_columns, validate="many_to_one")
    for metric in metrics:
        comp[f"absolute_change_{metric}"] = comp[metric] - comp[f"present_{metric}"]
        comp[f"relative_change_{metric}"] = safe_divide(
            comp[f"absolute_change_{metric}"], comp[f"present_{metric}"]
        )
    change_columns = [
        col for col in comp.columns if col.startswith("absolute_change_") or col.startswith("relative_change_")
    ]
    summary = comp.groupby(join_columns, as_index=False)[change_columns].agg(
        ["median", "min", "max", "mean"]
    )
    summary.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    return comp, summary


def build_qa(
    context: InputContext,
    audit: pd.DataFrame,
    city_raw: pd.DataFrame,
    city_class: pd.DataFrame,
    region_raw: pd.DataFrame,
    national: pd.DataFrame,
    grid: pd.DataFrame,
    convergence_national: pd.DataFrame,
    convergence_return: pd.DataFrame,
    city_mean_scenario: pd.DataFrame,
    region_mean_scenario: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    checks: list[dict] = []

    def add(check: str, observed, expected, passed: bool) -> None:
        checks.append(
            {
                "check": check,
                "observed": observed,
                "expected_or_tolerance": expected,
                "passed": bool(passed),
            }
        )

    add("formal_block_count", len(audit), 50, len(audit) == 50)
    add("all_blocks_pass", int(audit["block_pass"].sum()), 50, audit["block_pass"].all())
    add("dataset_count", audit["dataset"].nunique(), 5, audit["dataset"].nunique() == 5)
    add(
        "blocks_per_dataset",
        int(audit.groupby("dataset")["block_index"].nunique().min()),
        10,
        (audit.groupby("dataset")["block_index"].nunique() == 10).all(),
    )
    add("city_raw_rows", len(city_raw), 5 * 3 * 52, len(city_raw) == 5 * 3 * 52)
    add(
        "city_classification_rows",
        len(city_class),
        5 * 3 * 52 * len(TOLERANCES),
        len(city_class) == 5 * 3 * 52 * len(TOLERANCES),
    )
    add("region_raw_rows", len(region_raw), 5 * 3 * 3, len(region_raw) == 5 * 3 * 3)
    add("national_rows", len(national), 5 * 3, len(national) == 5 * 3)
    add(
        "grid_rows",
        len(grid),
        5 * 3 * EXPECTED_CITY_GRID_ROWS,
        len(grid) == 5 * 3 * EXPECTED_CITY_GRID_ROWS,
    )
    raw_columns = [
        "population_65plus",
        "exposed_65plus_ge17p2",
        "exposed_65plus_ge24p5",
        "exposed_65plus_ge32p7",
        "ead_loss_rmb_2020",
        "asset_rmb_2020",
        "physicians_2020",
    ]
    add(
        "city_raw_nonfinite_count",
        int((~np.isfinite(city_raw[raw_columns])).sum().sum()),
        0,
        np.isfinite(city_raw[raw_columns]).all().all(),
    )
    add(
        "city_raw_negative_count",
        int((city_raw[raw_columns] < 0).sum().sum()),
        0,
        not (city_raw[raw_columns] < 0).any().any(),
    )
    share_columns = [
        "population_65plus_share",
        "exposed_65plus_share",
        "ead_loss_share",
        "asset_share",
        "physicians_share",
    ]
    share_error = (
        city_raw.groupby(["dataset", "population_scheme"])[share_columns].sum() - 1.0
    ).abs().to_numpy().max()
    add("city_share_sum_max_abs_error", share_error, 1e-12, share_error < 1e-12)
    identity_error = float(np.nanmax(np.abs(city_raw["S_identity_error"])))
    add("S_equals_B_over_D_max_abs_error", identity_error, 1e-12, identity_error < 1e-12)

    # Region and national raw totals must close to the city totals.
    city_totals = city_raw.groupby(["dataset", "population_scheme"])[raw_columns].sum()
    region_totals = region_raw.groupby(["dataset", "population_scheme"])[raw_columns].sum()
    region_error = float(
        np.nanmax(
            np.abs(region_totals.to_numpy() - city_totals.loc[region_totals.index].to_numpy())
            / np.maximum(np.abs(city_totals.loc[region_totals.index].to_numpy()), 1.0)
        )
    )
    add("region_to_city_total_max_relative_error", region_error, 1e-12, region_error < 1e-12)
    national_indexed = national.set_index(["dataset", "population_scheme"])
    national_error = float(
        np.nanmax(
            np.abs(national_indexed[raw_columns].to_numpy() - city_totals.loc[national_indexed.index].to_numpy())
            / np.maximum(np.abs(city_totals.loc[national_indexed.index].to_numpy()), 1.0)
        )
    )
    add("national_to_city_total_max_relative_error", national_error, 1e-12, national_error < 1e-12)

    # Grid expected exposure must close to final city expected exposure.
    grid_columns = [f"expected_annual_exposed_65plus_{name}" for name in THRESHOLDS]
    grid_totals = grid.groupby(["dataset", "population_scheme"])[grid_columns].sum()
    city_exposure_columns = [f"exposed_65plus_{name}" for name in THRESHOLDS]
    city_exposure_totals = city_raw.groupby(["dataset", "population_scheme"])[
        city_exposure_columns
    ].sum()
    grid_error = float(
        np.nanmax(
            np.abs(grid_totals.to_numpy() - city_exposure_totals.loc[grid_totals.index].to_numpy())
            / np.maximum(np.abs(city_exposure_totals.loc[grid_totals.index].to_numpy()), 1.0)
        )
    )
    add("grid_to_city_exposure_max_relative_error", grid_error, 1e-12, grid_error < 1e-12)

    # The last convergence prefix must equal the final main-scheme national metrics.
    main_national = national.loc[national["population_scheme"].eq(MAIN_POPULATION_SCHEME)].set_index(
        "dataset"
    )
    metric_map = {
        "annual_elderly_exposure_ge17p2": "exposed_65plus_ge17p2",
        "annual_elderly_exposure_ge24p5": "exposed_65plus_ge24p5",
        "annual_elderly_exposure_ge32p7": "exposed_65plus_ge32p7",
        "annual_aggregate_hospital_asset_loss": "ead_loss_rmb_2020",
    }
    convergence_errors = []
    for metric, target_column in metric_map.items():
        source = convergence_national.loc[
            convergence_national["metric"].eq(metric)
            & convergence_national["cumulative_blocks"].eq(N_BLOCKS)
        ].set_index("dataset")["estimate"]
        target = main_national.loc[source.index, target_column]
        convergence_errors.extend(
            (source - target).abs().to_numpy() / np.maximum(target.abs().to_numpy(), 1.0)
        )
    convergence_error = float(max(convergence_errors))
    add("convergence_10000_to_final_max_relative_error", convergence_error, 1e-12, convergence_error < 1e-12)
    add(
        "return_convergence_rows",
        len(convergence_return),
        5 * 10 * (len(THRESHOLDS) + 2) * len(RETURN_PERIODS),
        len(convergence_return) == 5 * 10 * (len(THRESHOLDS) + 2) * len(RETURN_PERIODS),
    )
    return_monotonic = (
        convergence_return.sort_values("return_period_year")
        .groupby(["dataset", "synthetic_years", "variable"])["return_level"]
        .apply(lambda values: bool((values.diff().dropna() >= -1e-9).all()))
        .all()
    )
    add("return_levels_monotonic", bool(return_monotonic), True, bool(return_monotonic))
    oep = convergence_return.loc[
        convergence_return["variable"].eq("single_event_hospital_asset_loss")
    ]
    add(
        "single_event_curve_is_annual_max_OEP",
        ",".join(sorted(oep["curve_type"].unique())),
        "OEP_annual_max_single_event_loss",
        set(oep["curve_type"].unique()) == {"OEP_annual_max_single_event_loss"},
    )
    loss_curves = convergence_return.loc[
        convergence_return["variable"].isin(
            [
                "annual_aggregate_hospital_asset_loss",
                "single_event_hospital_asset_loss",
            ]
        )
    ].pivot(
        index=["dataset", "synthetic_years", "return_period_year"],
        columns="variable",
        values="return_level",
    )
    oep_not_above_aep = bool(
        (
            loss_curves["single_event_hospital_asset_loss"]
            <= loss_curves["annual_aggregate_hospital_asset_loss"] + 1e-6
        ).all()
    )
    add("OEP_not_above_AEP", oep_not_above_aep, True, oep_not_above_aep)

    for label, mean_frame in [
        ("city", city_mean_scenario),
        ("region", region_mean_scenario),
    ]:
        mean_share_error = float(
            np.nanmax(
                np.abs(
                    mean_frame.groupby("population_scheme")[share_columns].sum().to_numpy()
                    - 1.0
                )
            )
        )
        add(
            f"four_gcm_component_mean_{label}_share_max_abs_error",
            mean_share_error,
            1e-12,
            mean_share_error < 1e-12,
        )

    qa_table = pd.DataFrame(checks)
    qa = {
        "qa_pass": bool(qa_table["passed"].all()),
        "checks_passed": int(qa_table["passed"].sum()),
        "checks_total": int(len(qa_table)),
        "population_file": str(POPULATION_FILE),
        "population_file_sha256": sha256_file(POPULATION_FILE),
        "supply_file": str(SUPPLY_FILE),
        "supply_file_sha256": sha256_file(SUPPLY_FILE),
        "storm_root": str(STORM_ROOT),
        "formal_block_count": int(len(audit)),
        "hdf_manifest_digest": digest_records(
            audit.to_dict("records"), ["dataset", "block_index", "hdf_sha256"]
        ),
        "source_manifest_digest": digest_records(
            audit.to_dict("records"), ["dataset", "block_index", "source_file_sha256"]
        ),
        "event_count": int(audit["n_events"].sum()),
        "population_schemes": POPULATION_SCHEMES,
        "main_population_scheme": MAIN_POPULATION_SCHEME,
        "thresholds_mps": THRESHOLDS,
        "main_lq_reference_band": [0.95, 1.05],
        "datasets": DATASETS,
    }
    if not qa["qa_pass"]:
        failed = qa_table.loc[~qa_table["passed"]]
        raise RuntimeError(f"Downstream QA failed:\n{failed.to_string(index=False)}")
    return qa_table, qa


def write_log(qa: dict, national: pd.DataFrame, stability: pd.DataFrame) -> None:
    main = national.loc[national["population_scheme"].eq(MAIN_POPULATION_SCHEME)].copy()
    future = main.loc[main["dataset"].isin(FUTURE_GCMS)]
    ib = main.loc[main["dataset"].eq("IBTRACS")].iloc[0]
    stable_main = stability.loc[
        stability["population_scheme"].eq(MAIN_POPULATION_SCHEME)
        & stability["core_compound_all_four_gcms"]
    ]
    text = f"""# STORM 10000年正式下游汇总（2026-07-12）

## 范围与口径

- 输入：5套STORM资料各10000个合成年，共50个正式HDF分块。
- 风灾：全部WP轨迹、1小时重采样、Holland 2008、1000 km最大计算距离。
- 人口主方案：Zhang F2-M3城市总人口与65岁及以上人口，Chen约2050年格点总人口仅作城市内部空间权重；同一城市内部老龄率一致。
- 损失：2020年不变价综合医院固定资产潜在直接损失，CLIMADA WP3 TDR id8。
- 分类：连续D/R/S；0.95—1.05为接近52城总体范围；先识别老年暴露和医院资产损失影响压力，再叠加医师相对支撑。
- 四个未来气候模式分别计算；中位数和范围用于汇总，不将四套事件合并成40000年目录。

## 完整性

- 正式分块：{qa['formal_block_count']}/50。
- 事件总数：{qa['event_count']:,}。
- HDF manifest digest：`{qa['hdf_manifest_digest']}`。
- 原始轨迹manifest digest：`{qa['source_manifest_digest']}`。
- QA：{qa['checks_passed']}/{qa['checks_total']}项通过。

## 主方案全国结果

- STORM现状气候、约2050年人口：年均65岁及以上人口风灾暴露（≥17.2 m/s）{ib['exposed_65plus_ge17p2']/1e4:,.2f}万人；期望年损失{ib['ead_loss_rmb_2020']/1e8:,.4f}亿元。
- 四个未来模式年均65岁及以上人口风灾暴露范围：{future['exposed_65plus_ge17p2'].min()/1e4:,.2f}—{future['exposed_65plus_ge17p2'].max()/1e4:,.2f}万人，中位数{future['exposed_65plus_ge17p2'].median()/1e4:,.2f}万人。
- 四个未来模式期望年损失范围：{future['ead_loss_rmb_2020'].min()/1e8:,.4f}—{future['ead_loss_rmb_2020'].max()/1e8:,.4f}亿元，中位数{future['ead_loss_rmb_2020'].median()/1e8:,.4f}亿元。
- 在四个未来模式中均满足核心复合关系的主方案城市数：{len(stable_main)}。

## 解释边界

1. 约2050年人口为条件情景，不是观测数据，也不是完整SSP5人口—气候耦合情景。
2. 同一城市内部老龄率一致，结果用于城市、区域和52城总体分析，不识别街道或社区尺度老年人口热点。
3. 新HDF没有逐事件格点损失，因此本轮不生成格点EAD；城市、区域和全国损失可以正式汇总。
4. STORM现状与未来均叠加同一约2050年人口时，差异解释为风灾气候状态变化；完整2020人口—2050人口演变需另行重建canonical WorldPop 2020格网。
"""
    LOG_FILE.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-hdf-sha256",
        action="store_true",
        help="Skip new HDF SHA-256 calculation (formal default computes all 50)",
    )
    args = parser.parse_args()
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    QA_OUT.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    context = load_inputs()
    outputs = []
    for dataset in DATASETS:
        outputs.append(process_dataset(dataset, context, not args.skip_hdf_sha256))

    keys = [
        "audit",
        "city_raw",
        "city_class",
        "region_raw",
        "region_class",
        "national",
        "grid",
        "convergence_city",
        "convergence_national",
        "convergence_return",
        "convergence_class",
    ]
    combined = {key: pd.concat([out[key] for out in outputs], ignore_index=True) for key in keys}

    city_numeric_summary = four_gcm_numeric_summary(
        combined["city_raw"],
        ["population_scheme", "city_code", "city_name", "province", "macro_region"],
    )
    region_numeric_summary = four_gcm_numeric_summary(
        combined["region_raw"], ["population_scheme", "macro_region"]
    )
    national_numeric_summary = four_gcm_numeric_summary(
        combined["national"], ["population_scheme"]
    )
    city_stability = future_classification_stability(
        combined["city_class"],
        ["population_scheme", "city_code", "city_name", "province", "macro_region"],
    )
    region_stability = future_classification_stability(
        combined["region_class"], ["population_scheme", "macro_region"]
    )
    city_mean_scenario = four_gcm_mean_scenario(
        combined["city_raw"],
        ["population_scheme", "city_code", "city_name", "province", "macro_region"],
    )
    region_mean_scenario = four_gcm_mean_scenario(
        combined["region_raw"], ["population_scheme", "macro_region"]
    )
    return_level_summary = four_gcm_return_summary(combined["convergence_return"])
    city_climate_comparison, city_climate_summary = climate_comparison(
        combined["city_raw"],
        ["population_scheme", "city_code", "city_name", "province", "macro_region"],
    )
    region_climate_comparison, region_climate_summary = climate_comparison(
        combined["region_raw"], ["population_scheme", "macro_region"]
    )
    national_climate_comparison, national_climate_summary = climate_comparison(
        combined["national"], ["population_scheme"]
    )

    qa_table, qa = build_qa(
        context,
        combined["audit"],
        combined["city_raw"],
        combined["city_class"],
        combined["region_raw"],
        combined["national"],
        combined["grid"],
        combined["convergence_national"],
        combined["convergence_return"],
        city_mean_scenario,
        region_mean_scenario,
    )

    # Formal model products.
    combined["city_raw"].to_csv(
        MODEL_OUT / "city_metrics_by_dataset_population_scheme.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined["city_class"].to_csv(
        MODEL_OUT / "city_lq_two_stage_threshold_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined["region_raw"].to_csv(
        MODEL_OUT / "three_marine_circle_metrics_by_dataset_population_scheme.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined["region_class"].to_csv(
        MODEL_OUT / "three_marine_circle_lq_two_stage_threshold_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined["national"].to_csv(
        MODEL_OUT / "national_metrics_by_dataset_population_scheme.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined["grid"].to_parquet(
        MODEL_OUT / "city_grid_expected_annual_exposure_by_dataset_population_scheme.parquet",
        index=False,
    )
    combined["convergence_city"].to_parquet(
        MODEL_OUT / "convergence_city_1000_to_10000_main_population.parquet",
        index=False,
    )
    combined["convergence_national"].to_csv(
        MODEL_OUT / "convergence_national_1000_to_10000_main_population.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined["convergence_return"].to_csv(
        MODEL_OUT / "convergence_return_levels_1000_to_10000_main_population.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return_level_summary.to_csv(
        MODEL_OUT / "future_four_gcm_return_level_median_range.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined["convergence_class"].to_csv(
        MODEL_OUT / "convergence_city_classification_1000_to_10000_main_population.csv",
        index=False,
        encoding="utf-8-sig",
    )
    city_numeric_summary.to_csv(
        MODEL_OUT / "future_four_gcm_city_median_range.csv", index=False, encoding="utf-8-sig"
    )
    region_numeric_summary.to_csv(
        MODEL_OUT / "future_four_gcm_three_marine_circle_median_range.csv",
        index=False,
        encoding="utf-8-sig",
    )
    national_numeric_summary.to_csv(
        MODEL_OUT / "future_four_gcm_national_median_range.csv", index=False, encoding="utf-8-sig"
    )
    city_stability.to_csv(
        MODEL_OUT / "future_four_gcm_city_classification_stability.csv",
        index=False,
        encoding="utf-8-sig",
    )
    region_stability.to_csv(
        MODEL_OUT / "future_four_gcm_three_marine_circle_classification_stability.csv",
        index=False,
        encoding="utf-8-sig",
    )
    city_mean_scenario.to_csv(
        MODEL_OUT / "future_four_gcm_component_mean_city_supplement.csv",
        index=False,
        encoding="utf-8-sig",
    )
    region_mean_scenario.to_csv(
        MODEL_OUT / "future_four_gcm_component_mean_three_marine_circle_supplement.csv",
        index=False,
        encoding="utf-8-sig",
    )
    city_climate_comparison.to_csv(
        MODEL_OUT / "same_2050_population_present_vs_future_climate_city_by_gcm.csv",
        index=False,
        encoding="utf-8-sig",
    )
    city_climate_summary.to_csv(
        MODEL_OUT / "same_2050_population_present_vs_future_climate_city_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    region_climate_comparison.to_csv(
        MODEL_OUT / "same_2050_population_present_vs_future_climate_three_marine_circle_by_gcm.csv",
        index=False,
        encoding="utf-8-sig",
    )
    region_climate_summary.to_csv(
        MODEL_OUT / "same_2050_population_present_vs_future_climate_three_marine_circle_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    national_climate_comparison.to_csv(
        MODEL_OUT / "same_2050_population_present_vs_future_climate_national_by_gcm.csv",
        index=False,
        encoding="utf-8-sig",
    )
    national_climate_summary.to_csv(
        MODEL_OUT / "same_2050_population_present_vs_future_climate_national_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # QA and manifests.
    combined["audit"].to_csv(
        QA_OUT / "storm_50block_manifest_and_integrity.csv", index=False, encoding="utf-8-sig"
    )
    qa_table.to_csv(QA_OUT / "downstream_qa_checks.csv", index=False, encoding="utf-8-sig")
    with (QA_OUT / "downstream_qa_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(qa, handle, ensure_ascii=False, indent=2)
    write_log(qa, combined["national"], city_stability)

    print(f"QA {qa['checks_passed']}/{qa['checks_total']} passed", flush=True)
    print(f"model outputs: {MODEL_OUT}", flush=True)
    print(f"QA outputs: {QA_OUT}", flush=True)


if __name__ == "__main__":
    main()
