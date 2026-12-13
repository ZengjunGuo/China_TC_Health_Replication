#!/usr/bin/env python3
"""Build a candidate 2050 population grid from Zhang city totals and Chen weights.

Method
------
* Zhang F2-M3 controls each city's 2050 total population and 65+ population.
* Chen SSP5 2050 population supplies only within-city relative spatial weights.
* The 65+ share is constant within each city.
* The canonical 0.1-degree city-grid overlay supplies the output key domain.

The Chen input is first rebuilt on the canonical key domain by
``f32a_rebuild_chen_weights_to_canonical.py``. That rebuild uses reusable
0.01-to-0.1 geometry-intersection weights and therefore contains the complete
5,904-row canonical city-grid relation without nearest-cell boundary bias.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
T9_DATA_ROOT = Path(
    os.environ.get(
        "CHINA_TC_HEALTH_T9_DATA",
        ROOT / "external_data/China_TC_Health_data",
    )
).expanduser()
DEFAULT_ZHANG = (
    ROOT
    / "03_clean/future_population/"
    "zhang_f2m3_city_population_age_2020_2050_52cities.csv"
)
DEFAULT_CHEN = (
    ROOT
    / "04_model/future_population/"
    "population_midcentury_source_sensitivity_grid_0p1.parquet"
)
DEFAULT_OVERLAY = (
    T9_DATA_ROOT
    / "04_model_future/grid/city_grid_cell_overlay_52cities_0p1.csv"
)
DEFAULT_OUTPUT = (
    ROOT
    / "04_model/future_population/"
    "population_midcentury_city_grid_0p1.parquet"
)
DEFAULT_CITY_OUTPUT = (
    ROOT
    / "04_model/future_population/"
    "zhang_f2m3_chen_weights_2050_population_city.csv"
)
DEFAULT_QA_DIR = (
    ROOT / "06_results/qa/current/population_midcentury_grid"
)

EXPECTED_ROWS = 5_904
EXPECTED_CITIES = 52
EXPECTED_CENTROIDS = 5_228
MASS_TOLERANCE_PERSONS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zhang-city", type=Path, default=DEFAULT_ZHANG)
    parser.add_argument("--chen-grid", type=Path, default=DEFAULT_CHEN)
    parser.add_argument("--canonical-overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--city-output", type=Path, default=DEFAULT_CITY_OUTPUT)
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


def require_columns(data: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(data.columns)
    if missing:
        raise ValueError(f"{label} missing required columns: {sorted(missing)}")


def load_inputs(
    zhang_path: Path,
    chen_path: Path,
    overlay_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    zhang = pd.read_csv(
        zhang_path,
        encoding="utf-8-sig",
        dtype={"city_code": "string"},
    )
    require_columns(
        zhang,
        {
            "study_city_id",
            "city_code",
            "city_name",
            "province",
            "population_2050",
            "population_65plus_2050",
            "share_65plus_2050",
        },
        "Zhang city table",
    )
    zhang["city_code"] = normalize_code(zhang["city_code"])
    if len(zhang) != EXPECTED_CITIES or zhang["city_code"].nunique() != EXPECTED_CITIES:
        raise ValueError("Zhang table must contain 52 unique cities")
    if zhang["city_code"].duplicated().any():
        raise ValueError("Zhang table has duplicate city codes")
    if (zhang[["population_2050", "population_65plus_2050"]] < 0).any().any():
        raise ValueError("Zhang table contains negative 2050 population")
    if (zhang["population_65plus_2050"] > zhang["population_2050"]).any():
        raise ValueError("Zhang 65+ population exceeds total population")

    chen = pd.read_parquet(chen_path)
    require_columns(
        chen,
        {
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
            "pop_total_2050",
            "pop_65plus_2050",
            "age_share_65_2050",
        },
        "Chen grid table",
    )
    chen["city_code"] = normalize_code(chen["city_code"])
    chen["centroid_id"] = chen["centroid_id"].astype("int64")
    if chen.duplicated(["city_code", "centroid_id"]).any():
        raise ValueError("Chen table has duplicate city-centroid keys")
    if (~np.isfinite(chen[["lon", "lat", "pop_total_2050", "pop_65plus_2050"]])).any().any():
        raise ValueError("Chen table contains non-finite values")
    if (chen[["pop_total_2050", "pop_65plus_2050"]] < 0).any().any():
        raise ValueError("Chen table contains negative values")
    if (chen["pop_65plus_2050"] > chen["pop_total_2050"] + 1e-9).any():
        raise ValueError("Chen 65+ population exceeds total population")

    overlay = pd.read_csv(overlay_path, dtype={"city_code": "string"})
    require_columns(
        overlay,
        {
            "city_code",
            "city_name",
            "province",
            "centroid_id",
            "lon",
            "lat",
            "overlap_fraction",
            "centroid_in_city",
        },
        "Canonical city-grid overlay",
    )
    overlay["city_code"] = normalize_code(overlay["city_code"])
    overlay["centroid_id"] = overlay["centroid_id"].astype("int64")
    if overlay.duplicated(["city_code", "centroid_id"]).any():
        raise ValueError("Canonical overlay has duplicate city-centroid keys")
    if (
        len(overlay) != EXPECTED_ROWS
        or overlay["city_code"].nunique() != EXPECTED_CITIES
        or overlay["centroid_id"].nunique() != EXPECTED_CENTROIDS
    ):
        raise ValueError(
            "Canonical overlay does not match the required 5904 rows, "
            "52 cities and 5228 centroids"
        )
    if set(overlay["city_code"]) != set(zhang["city_code"]):
        raise ValueError("Zhang and canonical overlay city sets differ")
    return zhang, chen, overlay


def align_rebuilt_chen(
    overlay: pd.DataFrame,
    chen: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    audit = overlay[
        ["city_code", "city_name", "province", "centroid_id", "lon", "lat"]
    ].merge(
        chen[
            ["city_code", "city_name", "province", "centroid_id", "lon", "lat"]
        ],
        on=["city_code", "centroid_id"],
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_overlay", "_chen"),
    )
    if not audit["_merge"].eq("both").all():
        raise ValueError(
            "Rebuilt Chen grid and canonical overlay do not have identical keys"
        )
    coordinate_difference = np.maximum(
        (audit["lon_overlay"] - audit["lon_chen"]).abs(),
        (audit["lat_overlay"] - audit["lat_chen"]).abs(),
    )
    if not (coordinate_difference <= 1e-9).all():
        raise ValueError("Rebuilt Chen and overlay coordinates differ")
    name_mismatch_count = int(
        (
            audit["city_name_overlay"].ne(audit["city_name_chen"])
            | audit["province_overlay"].ne(audit["province_chen"])
        ).sum()
    )
    if name_mismatch_count:
        raise ValueError("Rebuilt Chen and overlay city/province names differ")

    compatible = overlay.merge(
        chen[
            [
                "city_code",
                "centroid_id",
                "pop_total_2050",
                "pop_65plus_2050",
                "age_share_65_2050",
            ]
        ],
        on=["city_code", "centroid_id"],
        how="inner",
        validate="one_to_one",
    )
    compatible.rename(
        columns={
            "pop_total_2050": "chen_source_pop_total_2050",
            "pop_65plus_2050": "chen_source_pop_65plus_2050",
            "age_share_65_2050": "chen_source_age_share_65_2050",
        },
        inplace=True,
    )
    alignment_summary = pd.DataFrame(
        [
            {
                "canonical_overlay_rows": len(overlay),
                "rebuilt_chen_rows": len(chen),
                "matched_city_centroid_keys": len(compatible),
                "overlay_only_keys": int((audit["_merge"] == "left_only").sum()),
                "chen_only_keys": int((audit["_merge"] == "right_only").sum()),
                "maximum_coordinate_difference_degrees": float(
                    coordinate_difference.max()
                ),
                "city_or_province_name_mismatch_count": name_mismatch_count,
                "alignment_passed": True,
            }
        ]
    )
    return compatible, alignment_summary


def allocate_exact(values: pd.Series, target: float) -> np.ndarray:
    weights = values.to_numpy(dtype=float)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("A city has no positive compatible Chen population weight")
    allocation = weights / total * float(target)
    # Place the floating-point residual on the largest cell. This does not
    # change the spatial pattern and makes the city total exactly reproducible.
    allocation[int(np.argmax(weights))] += float(target) - allocation.sum()
    return allocation


def build_candidate(
    compatible: pd.DataFrame,
    zhang: pd.DataFrame,
) -> pd.DataFrame:
    city_fields = zhang[
        [
            "study_city_id",
            "city_code",
            "population_2050",
            "population_65plus_2050",
            "share_65plus_2050",
        ]
    ].rename(
        columns={
            "population_2050": "zhang_city_population_2050",
            "population_65plus_2050": "zhang_city_population_65plus_2050",
            "share_65plus_2050": "zhang_city_share_65plus_2050",
        }
    )
    candidate = compatible.merge(
        city_fields,
        on="city_code",
        how="left",
        validate="many_to_one",
    )
    source_city_total = candidate.groupby("city_code")[
        "chen_source_pop_total_2050"
    ].transform("sum")
    if (source_city_total <= 0).any():
        failed = candidate.loc[source_city_total <= 0, "city_code"].unique()
        raise ValueError(f"Cities without compatible Chen weights: {failed.tolist()}")
    candidate["chen_within_city_weight"] = (
        candidate["chen_source_pop_total_2050"] / source_city_total
    )
    candidate["pop_total_2050"] = 0.0
    candidate["pop_65plus_2050"] = 0.0
    for city_code, index in candidate.groupby("city_code", sort=False).groups.items():
        idx = list(index)
        target_total = float(candidate.loc[idx, "zhang_city_population_2050"].iloc[0])
        target_old = float(
            candidate.loc[idx, "zhang_city_population_65plus_2050"].iloc[0]
        )
        source_values = candidate.loc[idx, "chen_source_pop_total_2050"]
        candidate.loc[idx, "pop_total_2050"] = allocate_exact(
            source_values, target_total
        )
        candidate.loc[idx, "pop_65plus_2050"] = allocate_exact(
            source_values, target_old
        )

    # The modelling assumption applies to the complete city-grid relation,
    # including structural zero-population cells. The population counts remain
    # zero there, while the assigned city-level age share stays explicit.
    candidate["grid_share_65plus_2050"] = candidate[
        "zhang_city_share_65plus_2050"
    ].to_numpy(float)
    keep = [
        "study_city_id",
        "city_code",
        "city_name",
        "province",
        "centroid_id",
        "lon",
        "lat",
        "overlap_fraction",
        "centroid_in_city",
        "chen_source_pop_total_2050",
        "chen_source_pop_65plus_2050",
        "chen_source_age_share_65_2050",
        "chen_within_city_weight",
        "zhang_city_population_2050",
        "zhang_city_population_65plus_2050",
        "zhang_city_share_65plus_2050",
        "pop_total_2050",
        "pop_65plus_2050",
        "grid_share_65plus_2050",
    ]
    return candidate[keep].sort_values(["city_code", "centroid_id"]).reset_index(
        drop=True
    )


def build_city_qa(candidate: pd.DataFrame) -> pd.DataFrame:
    city = (
        candidate.groupby(
            [
                "study_city_id",
                "city_code",
                "city_name",
                "province",
                "zhang_city_population_2050",
                "zhang_city_population_65plus_2050",
                "zhang_city_share_65plus_2050",
            ],
            as_index=False,
        )
        .agg(
            n_city_grid_rows=("centroid_id", "size"),
            n_positive_weight_rows=(
                "chen_source_pop_total_2050",
                lambda x: int((x > 0).sum()),
            ),
            chen_rebuilt_population_2050=("chen_source_pop_total_2050", "sum"),
            chen_weight_sum=("chen_within_city_weight", "sum"),
            allocated_population_2050=("pop_total_2050", "sum"),
            allocated_population_65plus_2050=("pop_65plus_2050", "sum"),
        )
        .sort_values("study_city_id")
    )
    city["total_population_mass_difference"] = (
        city["allocated_population_2050"] - city["zhang_city_population_2050"]
    )
    city["population_65plus_mass_difference"] = (
        city["allocated_population_65plus_2050"]
        - city["zhang_city_population_65plus_2050"]
    )
    city["weight_sum_difference"] = city["chen_weight_sum"] - 1.0
    city["allocated_share_65plus_2050"] = (
        city["allocated_population_65plus_2050"]
        / city["allocated_population_2050"]
    )
    city["share_65plus_difference"] = (
        city["allocated_share_65plus_2050"]
        - city["zhang_city_share_65plus_2050"]
    )
    return city


def build_shared_centroid_qa(candidate: pd.DataFrame) -> pd.DataFrame:
    shared_ids = (
        candidate.groupby("centroid_id").size().loc[lambda x: x > 1].index
    )
    shared = candidate.loc[candidate["centroid_id"].isin(shared_ids)].copy()
    qa = (
        shared.groupby("centroid_id", as_index=False)
        .agg(
            lon=("lon", "first"),
            lat=("lat", "first"),
            longitude_unique_count=("lon", "nunique"),
            latitude_unique_count=("lat", "nunique"),
            n_city_members=("city_code", "nunique"),
            city_codes=("city_code", lambda x: "|".join(sorted(x))),
            city_names=("city_name", lambda x: "|".join(sorted(x))),
            shared_pop_total_2050=("pop_total_2050", "sum"),
            shared_pop_65plus_2050=("pop_65plus_2050", "sum"),
        )
        .sort_values("centroid_id")
    )
    qa["coordinate_consistent"] = (
        qa["longitude_unique_count"].eq(1)
        & qa["latitude_unique_count"].eq(1)
    )
    return qa


def build_comparison(
    candidate_city: pd.DataFrame,
    chen: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    chen_city = (
        chen.groupby(["city_code", "city_name", "province"], as_index=False)
        .agg(
            chen_full_population_2050=("pop_total_2050", "sum"),
            chen_full_population_65plus_2050=("pop_65plus_2050", "sum"),
        )
        .sort_values("city_code")
    )
    chen_city["chen_full_share_65plus_2050"] = (
        chen_city["chen_full_population_65plus_2050"]
        / chen_city["chen_full_population_2050"]
    )
    comparison = candidate_city.merge(
        chen_city,
        on=["city_code", "city_name", "province"],
        how="left",
        validate="one_to_one",
    )
    comparison["population_difference_zhang_minus_chen"] = (
        comparison["zhang_city_population_2050"]
        - comparison["chen_full_population_2050"]
    )
    comparison["population_percentage_difference_zhang_vs_chen"] = (
        comparison["population_difference_zhang_minus_chen"]
        / comparison["chen_full_population_2050"]
    )
    comparison["population_65plus_difference_zhang_minus_chen"] = (
        comparison["zhang_city_population_65plus_2050"]
        - comparison["chen_full_population_65plus_2050"]
    )
    comparison["share_65plus_difference_percentage_points"] = 100.0 * (
        comparison["zhang_city_share_65plus_2050"]
        - comparison["chen_full_share_65plus_2050"]
    )

    z_total = float(comparison["zhang_city_population_2050"].sum())
    z_old = float(comparison["zhang_city_population_65plus_2050"].sum())
    c_total = float(comparison["chen_full_population_2050"].sum())
    c_old = float(comparison["chen_full_population_65plus_2050"].sum())
    metrics: list[tuple[str, float, str]] = [
        ("number_of_cities", float(len(comparison)), "cities"),
        ("zhang_total_population_2050", z_total, "persons"),
        ("chen_total_population_2050", c_total, "persons"),
        ("zhang_population_65plus_2050", z_old, "persons"),
        ("chen_population_65plus_2050", c_old, "persons"),
        ("zhang_aggregate_share_65plus_2050", z_old / z_total, "proportion"),
        ("chen_aggregate_share_65plus_2050", c_old / c_total, "proportion"),
        ("zhang_minus_chen_total_population", z_total - c_total, "persons"),
        (
            "zhang_minus_chen_total_population_percentage",
            z_total / c_total - 1.0,
            "proportion",
        ),
        ("zhang_minus_chen_population_65plus", z_old - c_old, "persons"),
        (
            "zhang_minus_chen_share_65plus",
            z_old / z_total - c_old / c_total,
            "proportion",
        ),
        (
            "city_total_population_spearman",
            float(
                comparison[
                    ["zhang_city_population_2050", "chen_full_population_2050"]
                ]
                .corr(method="spearman")
                .iloc[0, 1]
            ),
            "coefficient",
        ),
        (
            "city_population_65plus_spearman",
            float(
                comparison[
                    [
                        "zhang_city_population_65plus_2050",
                        "chen_full_population_65plus_2050",
                    ]
                ]
                .corr(method="spearman")
                .iloc[0, 1]
            ),
            "coefficient",
        ),
        (
            "city_share_65plus_spearman",
            float(
                comparison[
                    [
                        "zhang_city_share_65plus_2050",
                        "chen_full_share_65plus_2050",
                    ]
                ]
                .corr(method="spearman")
                .iloc[0, 1]
            ),
            "coefficient",
        ),
        (
            "city_share_65plus_mean_absolute_difference",
            float(
                comparison["share_65plus_difference_percentage_points"]
                .abs()
                .mean()
                / 100.0
            ),
            "proportion",
        ),
    ]
    return comparison, pd.DataFrame(metrics, columns=["metric", "value", "unit"])


def build_integrity_summary(
    candidate: pd.DataFrame,
    city_qa: pd.DataFrame,
    shared_qa: pd.DataFrame,
) -> pd.DataFrame:
    centroid_coordinates = candidate.groupby("centroid_id")[["lon", "lat"]].nunique()
    grid_share_error = (
        candidate["grid_share_65plus_2050"]
        - candidate["zhang_city_share_65plus_2050"]
    ).abs()
    checks: list[tuple[str, float, float, bool]] = [
        ("row_count", float(len(candidate)), float(EXPECTED_ROWS), len(candidate) == EXPECTED_ROWS),
        (
            "unique_city_count",
            float(candidate["city_code"].nunique()),
            float(EXPECTED_CITIES),
            candidate["city_code"].nunique() == EXPECTED_CITIES,
        ),
        (
            "unique_centroid_count",
            float(candidate["centroid_id"].nunique()),
            float(EXPECTED_CENTROIDS),
            candidate["centroid_id"].nunique() == EXPECTED_CENTROIDS,
        ),
        (
            "duplicate_city_centroid_key_count",
            float(candidate.duplicated(["city_code", "centroid_id"]).sum()),
            0.0,
            not candidate.duplicated(["city_code", "centroid_id"]).any(),
        ),
        (
            "non_finite_numeric_value_count",
            float(
                (~np.isfinite(candidate[["lon", "lat", "pop_total_2050", "pop_65plus_2050"]]))
                .sum()
                .sum()
            ),
            0.0,
            np.isfinite(
                candidate[["lon", "lat", "pop_total_2050", "pop_65plus_2050"]]
            ).all().all(),
        ),
        (
            "negative_total_population_row_count",
            float((candidate["pop_total_2050"] < -1e-9).sum()),
            0.0,
            not (candidate["pop_total_2050"] < -1e-9).any(),
        ),
        (
            "negative_population_65plus_row_count",
            float((candidate["pop_65plus_2050"] < -1e-9).sum()),
            0.0,
            not (candidate["pop_65plus_2050"] < -1e-9).any(),
        ),
        (
            "population_65plus_exceeds_total_row_count",
            float(
                (
                    candidate["pop_65plus_2050"]
                    > candidate["pop_total_2050"] + 1e-9
                ).sum()
            ),
            0.0,
            not (
                candidate["pop_65plus_2050"]
                > candidate["pop_total_2050"] + 1e-9
            ).any(),
        ),
        (
            "maximum_city_total_mass_difference_abs",
            float(city_qa["total_population_mass_difference"].abs().max()),
            MASS_TOLERANCE_PERSONS,
            bool(
                city_qa["total_population_mass_difference"].abs().max()
                <= MASS_TOLERANCE_PERSONS
            ),
        ),
        (
            "maximum_city_population_65plus_mass_difference_abs",
            float(city_qa["population_65plus_mass_difference"].abs().max()),
            MASS_TOLERANCE_PERSONS,
            bool(
                city_qa["population_65plus_mass_difference"].abs().max()
                <= MASS_TOLERANCE_PERSONS
            ),
        ),
        (
            "maximum_city_weight_sum_difference_abs",
            float(city_qa["weight_sum_difference"].abs().max()),
            1e-12,
            bool(city_qa["weight_sum_difference"].abs().max() <= 1e-12),
        ),
        (
            "maximum_grid_share_difference_abs",
            float(grid_share_error.max()),
            1e-12,
            bool(grid_share_error.max() <= 1e-12),
        ),
        (
            "centroids_with_inconsistent_coordinates",
            float(((centroid_coordinates["lon"] > 1) | (centroid_coordinates["lat"] > 1)).sum()),
            0.0,
            bool(((centroid_coordinates["lon"] <= 1) & (centroid_coordinates["lat"] <= 1)).all()),
        ),
        (
            "shared_centroid_count",
            float(len(shared_qa)),
            665.0,
            len(shared_qa) == 665,
        ),
        (
            "shared_centroid_max_city_members",
            float(shared_qa["n_city_members"].max()),
            3.0,
            int(shared_qa["n_city_members"].max()) == 3,
        ),
        (
            "shared_centroid_coordinate_failure_count",
            float((~shared_qa["coordinate_consistent"]).sum()),
            0.0,
            bool(shared_qa["coordinate_consistent"].all()),
        ),
    ]
    return pd.DataFrame(checks, columns=["check", "observed", "expected_or_tolerance", "passed"])


def main() -> None:
    args = parse_args()
    for path in (args.zhang_city, args.chen_grid, args.canonical_overlay):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.city_output.parent.mkdir(parents=True, exist_ok=True)
    args.qa_dir.mkdir(parents=True, exist_ok=True)

    zhang, chen, overlay = load_inputs(
        args.zhang_city, args.chen_grid, args.canonical_overlay
    )
    compatible, alignment_summary = align_rebuilt_chen(overlay, chen)
    candidate = build_candidate(compatible, zhang)
    city_qa = build_city_qa(candidate)
    shared_qa = build_shared_centroid_qa(candidate)
    comparison, comparison_summary = build_comparison(city_qa, chen)
    integrity = build_integrity_summary(candidate, city_qa, shared_qa)
    if not integrity["passed"].all():
        failed = integrity.loc[~integrity["passed"]]
        raise ValueError(f"Candidate grid QA failed:\n{failed.to_string(index=False)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    candidate.to_parquet(args.output, index=False)
    city_qa.to_csv(args.city_output, index=False, encoding="utf-8-sig")
    integrity.to_csv(
        args.qa_dir / "grid_integrity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    city_qa.to_csv(
        args.qa_dir / "city_mass_balance_52.csv",
        index=False,
        encoding="utf-8-sig",
    )
    shared_qa.to_csv(
        args.qa_dir / "shared_centroid_membership_665.csv",
        index=False,
        encoding="utf-8-sig",
    )
    alignment_summary.to_csv(
        args.qa_dir / "chen_rebuilt_canonical_key_alignment_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison.to_csv(
        args.qa_dir / "zhang_vs_chen_uniform_city_comparison_52.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparison_summary.to_csv(
        args.qa_dir / "zhang_vs_chen_uniform_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    result = {
        "candidate_grid": str(args.output.resolve()),
        "candidate_grid_sha256": file_hash(args.output),
        "city_summary": str(args.city_output.resolve()),
        "rows": int(len(candidate)),
        "cities": int(candidate["city_code"].nunique()),
        "unique_centroids": int(candidate["centroid_id"].nunique()),
        "shared_centroids": int(len(shared_qa)),
        "chen_canonical_key_alignment_passed": bool(
            alignment_summary["alignment_passed"].all()
        ),
        "all_integrity_checks_passed": bool(integrity["passed"].all()),
        "input_sha256": {
            "zhang_city": file_hash(args.zhang_city),
            "chen_grid": file_hash(args.chen_grid),
            "canonical_overlay": file_hash(args.canonical_overlay),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
