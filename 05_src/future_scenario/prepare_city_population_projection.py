#!/usr/bin/env python3
"""Extract and QA Zhang et al. city projections for the 52-city study sample.

The script reads the Figshare v2 ZIP in place. It does not unpack or modify the
raw archive. The authoritative city total is row 0 of each age file; rows
1--101 represent ages 0--99 and 100+, so 65+ is the sum of rows 66--101.

Outputs
-------
1. A cleaned 52-city F2-M3 table for 2020 and 2050.
2. City-code matching and source-file integrity QA tables.
3. When explicitly requested, a 2020 comparison against the project's
   WorldPop city aggregation.

The WorldPop comparison is a consistency check, not an independent census
validation: both products are modelled, and their administrative boundary
vintages are not identical. It is deliberately optional so extraction of the
city projection does not depend on the later WorldPop-baseline stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZIP = (
    PROJECT_ROOT
    / "01_raw/05_population/zhang2023_city_projection_v2/"
    "Revised_Population_Projection.zip"
)
DEFAULT_SAMPLE = PROJECT_ROOT / "03_clean/scope/city_sample_52.csv"
DEFAULT_WORLDPOP = (
    PROJECT_ROOT
    / "04_model/future_population/population_baseline_2020_city_totals.csv"
)
DEFAULT_CLEAN = (
    PROJECT_ROOT
    / "03_clean/future_population/"
    "zhang_f2m3_city_population_age_2020_2050_52cities.csv"
)
DEFAULT_QA_DIR = (
    PROJECT_ROOT / "06_results/qa/current/city_population_projection_intake"
)

CITY_MAP_MEMBER = "Revised_Pop/city_name.csv"
SCENARIO_SUFFIX = "SSPFer2_SSPMigr3"
SCENARIO_LABEL = "F2-M3"
EXPECTED_SIZE = 394_949_436
EXPECTED_MD5 = "2e46f9da2d466643d9c686eb75702ed9"
EXPECTED_SHA256 = (
    "8c3ee696193fb2881c2424d29fe79b22d747e4d06fde2e154beae57a4f721a1a"
)
EXPECTED_COLUMNS = [
    f"{sex}_{year}"
    for sex in ("M", "F", "T")
    for year in range(2010, 2101)
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--city-sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument(
        "--worldpop-city-2020",
        type=Path,
        default=None,
        help=(
            "Optional WorldPop city-total table for the post-baseline backcast "
            f"QA (usual path: {DEFAULT_WORLDPOP})"
        ),
    )
    parser.add_argument("--clean-output", type=Path, default=DEFAULT_CLEAN)
    parser.add_argument("--qa-dir", type=Path, default=DEFAULT_QA_DIR)
    return parser.parse_args()


def file_hash(path: Path, algorithm: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_code(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def read_csv_member(archive: ZipFile, member: str, **kwargs: object) -> pd.DataFrame:
    with archive.open(member) as stream:
        # BytesIO makes the stream independent of ZipExtFile lifetime and keeps
        # pandas' parser behaviour reproducible across engines.
        return pd.read_csv(BytesIO(stream.read()), **kwargs)


def build_city_match(archive: ZipFile, city_sample_path: Path) -> pd.DataFrame:
    sample = pd.read_csv(
        city_sample_path,
        encoding="utf-8-sig",
        dtype={"city_code": "string", "prefecture_code": "string"},
    )
    sample = sample.loc[sample["sample_included"].eq(1)].copy()
    sample["city_code"] = normalize_code(sample["city_code"])
    if len(sample) != 52 or sample["city_code"].nunique() != 52:
        raise ValueError("Study sample must contain 52 unique included city codes")

    city_map = read_csv_member(
        archive,
        CITY_MAP_MEMBER,
        usecols=range(6),
        dtype={"city_code": "string", "province_code": "string"},
    )
    city_map = city_map.loc[city_map["city_code"].notna()].copy()
    city_map["city_code"] = normalize_code(city_map["city_code"])
    if city_map["city_code"].duplicated().any():
        duplicated = city_map.loc[city_map["city_code"].duplicated(), "city_code"]
        raise ValueError(f"Duplicate Zhang city codes: {duplicated.tolist()}")

    merged = sample.merge(
        city_map,
        on="city_code",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    merged["code_match_status"] = merged["_merge"].map(
        {"both": "matched", "left_only": "unmatched", "right_only": "unexpected"}
    )
    merged.drop(columns="_merge", inplace=True)
    merged["name_match"] = merged["standard_city_name_cn"].eq(
        merged["City_Chinese"]
    )
    merged["province_name_match"] = merged["province_name_cn"].eq(
        merged["Province_Chinese"]
    )
    merged["source_member"] = merged["City_English"].map(
        lambda name: (
            f"Revised_Pop/City/{name}/"
            f"Pop_TOTAL_{name}_{SCENARIO_SUFFIX}.csv"
        )
        if pd.notna(name)
        else pd.NA
    )
    archive_members = set(archive.namelist())
    merged["source_member_exists"] = merged["source_member"].isin(archive_members)

    failed = merged.loc[
        merged["code_match_status"].ne("matched")
        | ~merged["name_match"]
        | ~merged["province_name_match"]
        | ~merged["source_member_exists"]
    ]
    if not failed.empty:
        fields = [
            "city_code",
            "standard_city_name_cn",
            "City_Chinese",
            "code_match_status",
            "name_match",
            "province_name_match",
            "source_member_exists",
        ]
        raise ValueError(f"City matching failed:\n{failed[fields].to_string(index=False)}")
    return merged


def validate_age_file(data: pd.DataFrame) -> dict[str, float | int | bool]:
    shape_ok = data.shape == (102, 273)
    columns_ok = list(data.columns) == EXPECTED_COLUMNS
    numeric = data.apply(pd.to_numeric, errors="coerce")
    missing_count = int(numeric.isna().sum().sum())
    values = numeric.to_numpy(dtype=float)
    negative_count = int(np.count_nonzero(values < 0))

    if shape_ok and columns_ok and missing_count == 0:
        male = numeric[[f"M_{year}" for year in range(2010, 2101)]].to_numpy()
        female = numeric[[f"F_{year}" for year in range(2010, 2101)]].to_numpy()
        total = numeric[[f"T_{year}" for year in range(2010, 2101)]].to_numpy()
        max_sex_diff = float(np.abs(male + female - total).max())
        age_sum_diff = numeric.iloc[1:102].sum(axis=0) - numeric.iloc[0]
        max_age_sum_diff = float(age_sum_diff.abs().max())
        denominator = numeric.iloc[0].abs().clip(lower=1.0)
        max_age_sum_relative_diff = float((age_sum_diff.abs() / denominator).max())

        selected_columns = [
            f"{sex}_{year}" for sex in ("M", "F", "T") for year in (2020, 2050)
        ]
        selected = numeric[selected_columns]
        selected_missing_count = int(selected.isna().sum().sum())
        selected_negative_count = int(np.count_nonzero(selected.to_numpy() < 0))
        selected_sex_differences = []
        selected_age_sum_differences = []
        for year in (2020, 2050):
            selected_sex_differences.append(
                (
                    numeric[f"M_{year}"]
                    + numeric[f"F_{year}"]
                    - numeric[f"T_{year}"]
                ).abs()
            )
            selected_age_sum_differences.extend(
                [
                    abs(
                        float(
                            numeric.loc[1:101, f"{sex}_{year}"].sum()
                            - numeric.loc[0, f"{sex}_{year}"]
                        )
                    )
                    for sex in ("M", "F", "T")
                ]
            )
        selected_max_sex_diff = float(
            pd.concat(selected_sex_differences, axis=0).max()
        )
        selected_max_age_sum_diff = float(max(selected_age_sum_differences))
    else:
        max_sex_diff = np.nan
        max_age_sum_diff = np.nan
        max_age_sum_relative_diff = np.nan

        selected_missing_count = -1
        selected_negative_count = -1
        selected_max_sex_diff = np.nan
        selected_max_age_sum_diff = np.nan

    # The selected-year tolerance is tied to integer rounding: M+F and T may
    # differ by one person per cell, and summing 101 integer age groups may
    # differ from row 0 by at most roughly one person per age group.
    selected_years_qa_pass = bool(
        shape_ok
        and columns_ok
        and selected_missing_count == 0
        and selected_negative_count == 0
        and selected_max_sex_diff <= 1.0
        and selected_max_age_sum_diff <= 101.0
    )
    full_horizon_exact_integer_consistency_pass = bool(
        shape_ok
        and columns_ok
        and missing_count == 0
        and negative_count == 0
        and max_sex_diff <= 1.0
        and max_age_sum_diff <= 101.0
    )
    return {
        "n_rows": int(data.shape[0]),
        "n_columns": int(data.shape[1]),
        "shape_ok": shape_ok,
        "column_schema_ok": columns_ok,
        "missing_value_count": missing_count,
        "negative_value_count": negative_count,
        "minimum_value": float(np.nanmin(values)),
        "maximum_m_plus_f_minus_t_abs_difference": max_sex_diff,
        "maximum_age_sum_minus_total_abs_difference": max_age_sum_diff,
        "maximum_age_sum_minus_total_relative_difference": max_age_sum_relative_diff,
        "selected_years_missing_value_count": selected_missing_count,
        "selected_years_negative_value_count": selected_negative_count,
        "selected_years_maximum_m_plus_f_minus_t_abs_difference": selected_max_sex_diff,
        "selected_years_maximum_age_sum_minus_total_abs_difference": selected_max_age_sum_diff,
        "selected_years_qa_pass": selected_years_qa_pass,
        "full_horizon_exact_integer_consistency_pass": full_horizon_exact_integer_consistency_pass,
        "full_horizon_material_age_total_residual_flag": bool(
            max_age_sum_relative_diff > 0.001
        ),
    }


def extract_city_values(
    archive: ZipFile, city_match: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_rows: list[dict[str, object]] = []
    integrity_rows: list[dict[str, object]] = []

    for row in city_match.itertuples(index=False):
        member = str(row.source_member)
        data = read_csv_member(archive, member)
        integrity = validate_age_file(data)
        numeric = data.apply(pd.to_numeric, errors="raise")

        clean_row: dict[str, object] = {
            "study_city_id": row.study_city_id,
            "city_code": row.city_code,
            "province": row.province_name_cn,
            "city_name": row.standard_city_name_cn,
            "zhang_city_english": row.City_English,
            "scenario": SCENARIO_LABEL,
            "source_version": "Figshare v2",
            "source_member": member,
        }
        for year in (2020, 2050):
            total = int(round(float(numeric.loc[0, f"T_{year}"])))
            population_65plus = int(
                round(float(numeric.loc[66:101, f"T_{year}"].sum()))
            )
            male_65plus = int(
                round(float(numeric.loc[66:101, f"M_{year}"].sum()))
            )
            female_65plus = int(
                round(float(numeric.loc[66:101, f"F_{year}"].sum()))
            )
            clean_row[f"population_{year}"] = total
            clean_row[f"population_65plus_{year}"] = population_65plus
            clean_row[f"share_65plus_{year}"] = population_65plus / total
            integrity[f"age_sum_minus_total_{year}"] = int(
                round(float(numeric.loc[1:101, f"T_{year}"].sum() - total))
            )
            integrity[f"population_65plus_sex_sum_difference_{year}"] = (
                male_65plus + female_65plus - population_65plus
            )

        clean_rows.append(clean_row)
        integrity_rows.append(
            {
                "study_city_id": row.study_city_id,
                "city_code": row.city_code,
                "province": row.province_name_cn,
                "city_name": row.standard_city_name_cn,
                "source_member": member,
                **integrity,
            }
        )

    clean = pd.DataFrame(clean_rows).sort_values("study_city_id")
    integrity = pd.DataFrame(integrity_rows).sort_values("study_city_id")
    if not integrity["selected_years_qa_pass"].all():
        failed = integrity.loc[~integrity["selected_years_qa_pass"]]
        raise ValueError(
            "Source age-file QA failed for 2020/2050:\n"
            f"{failed.to_string(index=False)}"
        )
    return clean, integrity


def build_backcast(
    clean: pd.DataFrame, worldpop_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    worldpop = pd.read_csv(worldpop_path, dtype={"city_code": "string"})
    worldpop["city_code"] = normalize_code(worldpop["city_code"])
    required = {
        "city_code",
        "pop_total_2020",
        "pop_65plus_2020",
    }
    missing = required.difference(worldpop.columns)
    if missing:
        raise ValueError(f"WorldPop city table missing columns: {sorted(missing)}")
    if worldpop["city_code"].duplicated().any():
        raise ValueError("WorldPop city table has duplicate city codes")

    detail = clean.merge(
        worldpop[["city_code", "pop_total_2020", "pop_65plus_2020"]],
        on="city_code",
        how="left",
        validate="one_to_one",
    )
    if detail[["pop_total_2020", "pop_65plus_2020"]].isna().any().any():
        raise ValueError("WorldPop comparison is incomplete for the 52-city sample")
    detail.rename(
        columns={
            "population_2020": "zhang_population_2020",
            "population_65plus_2020": "zhang_population_65plus_2020",
            "share_65plus_2020": "zhang_share_65plus_2020",
            "pop_total_2020": "worldpop_population_2020",
            "pop_65plus_2020": "worldpop_population_65plus_2020",
        },
        inplace=True,
    )
    detail["worldpop_share_65plus_2020"] = (
        detail["worldpop_population_65plus_2020"]
        / detail["worldpop_population_2020"]
    )
    detail["population_difference"] = (
        detail["zhang_population_2020"] - detail["worldpop_population_2020"]
    )
    detail["population_percentage_difference"] = (
        detail["population_difference"] / detail["worldpop_population_2020"]
    )
    detail["population_absolute_percentage_difference"] = detail[
        "population_percentage_difference"
    ].abs()
    detail["population_65plus_difference"] = (
        detail["zhang_population_65plus_2020"]
        - detail["worldpop_population_65plus_2020"]
    )
    detail["share_65plus_difference_percentage_points"] = 100.0 * (
        detail["zhang_share_65plus_2020"]
        - detail["worldpop_share_65plus_2020"]
    )
    detail["share_65plus_absolute_difference_percentage_points"] = detail[
        "share_65plus_difference_percentage_points"
    ].abs()

    zhang_total_2020 = float(detail["zhang_population_2020"].sum())
    worldpop_total_2020 = float(detail["worldpop_population_2020"].sum())
    zhang_old_2020 = float(detail["zhang_population_65plus_2020"].sum())
    worldpop_old_2020 = float(detail["worldpop_population_65plus_2020"].sum())
    zhang_total_2050 = float(detail["population_2050"].sum())
    zhang_old_2050 = float(detail["population_65plus_2050"].sum())

    metrics: list[tuple[str, float, str]] = [
        ("number_of_cities", float(len(detail)), "cities"),
        ("zhang_total_population_2020", zhang_total_2020, "persons"),
        ("worldpop_total_population_2020", worldpop_total_2020, "persons"),
        (
            "aggregate_population_difference_zhang_minus_worldpop_2020",
            zhang_total_2020 - worldpop_total_2020,
            "persons",
        ),
        (
            "aggregate_population_percentage_difference_2020",
            zhang_total_2020 / worldpop_total_2020 - 1.0,
            "proportion",
        ),
        (
            "city_population_mape_2020",
            float(detail["population_absolute_percentage_difference"].mean()),
            "proportion",
        ),
        (
            "city_population_median_ape_2020",
            float(detail["population_absolute_percentage_difference"].median()),
            "proportion",
        ),
        (
            "cities_population_ape_le_10pct_2020",
            float((detail["population_absolute_percentage_difference"] <= 0.10).sum()),
            "cities",
        ),
        (
            "cities_population_ape_le_20pct_2020",
            float((detail["population_absolute_percentage_difference"] <= 0.20).sum()),
            "cities",
        ),
        (
            "city_population_spearman_2020",
            float(
                detail[["zhang_population_2020", "worldpop_population_2020"]]
                .corr(method="spearman")
                .iloc[0, 1]
            ),
            "coefficient",
        ),
        ("zhang_population_65plus_2020", zhang_old_2020, "persons"),
        ("worldpop_population_65plus_2020", worldpop_old_2020, "persons"),
        (
            "aggregate_share_65plus_zhang_2020",
            zhang_old_2020 / zhang_total_2020,
            "proportion",
        ),
        (
            "aggregate_share_65plus_worldpop_2020",
            worldpop_old_2020 / worldpop_total_2020,
            "proportion",
        ),
        (
            "aggregate_share_65plus_difference_2020",
            zhang_old_2020 / zhang_total_2020
            - worldpop_old_2020 / worldpop_total_2020,
            "proportion",
        ),
        (
            "city_share_65plus_mae_2020",
            float(
                detail["share_65plus_absolute_difference_percentage_points"].mean()
                / 100.0
            ),
            "proportion",
        ),
        (
            "city_share_65plus_median_ae_2020",
            float(
                detail[
                    "share_65plus_absolute_difference_percentage_points"
                ].median()
                / 100.0
            ),
            "proportion",
        ),
        (
            "city_share_65plus_spearman_2020",
            float(
                detail[
                    ["zhang_share_65plus_2020", "worldpop_share_65plus_2020"]
                ]
                .corr(method="spearman")
                .iloc[0, 1]
            ),
            "coefficient",
        ),
        ("zhang_total_population_2050", zhang_total_2050, "persons"),
        ("zhang_population_65plus_2050", zhang_old_2050, "persons"),
        (
            "aggregate_share_65plus_zhang_2050",
            zhang_old_2050 / zhang_total_2050,
            "proportion",
        ),
        (
            "zhang_total_population_change_2020_to_2050",
            zhang_total_2050 / zhang_total_2020 - 1.0,
            "proportion",
        ),
        (
            "zhang_population_65plus_change_2020_to_2050",
            zhang_old_2050 / zhang_old_2020 - 1.0,
            "proportion",
        ),
    ]
    summary = pd.DataFrame(metrics, columns=["metric", "value", "unit"])
    return detail, summary


def main() -> None:
    args = parse_args()
    zip_path = args.zip_path.resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    worldpop_path = None
    if args.worldpop_city_2020 is not None:
        worldpop_path = args.worldpop_city_2020.expanduser().resolve()
        if not worldpop_path.is_file():
            raise FileNotFoundError(worldpop_path)
    source_size = zip_path.stat().st_size
    source_md5 = file_hash(zip_path, "md5")
    source_sha256 = file_hash(zip_path, "sha256")
    if source_size != EXPECTED_SIZE:
        raise ValueError(f"Unexpected ZIP size: {source_size} != {EXPECTED_SIZE}")
    if source_md5 != EXPECTED_MD5:
        raise ValueError(f"Unexpected ZIP MD5: {source_md5}")
    if source_sha256 != EXPECTED_SHA256:
        raise ValueError(f"Unexpected ZIP SHA-256: {source_sha256}")

    args.clean_output.parent.mkdir(parents=True, exist_ok=True)
    args.qa_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt ZIP member: {bad_member}")
        city_match = build_city_match(archive, args.city_sample)
        clean, integrity = extract_city_values(archive, city_match)

    city_match_output = args.qa_dir / "zhang_v2_city_match_52.csv"
    integrity_output = args.qa_dir / "zhang_v2_f2m3_source_file_integrity_52.csv"

    clean.to_csv(args.clean_output, index=False, encoding="utf-8-sig")
    city_match.to_csv(city_match_output, index=False, encoding="utf-8-sig")
    integrity.to_csv(integrity_output, index=False, encoding="utf-8-sig")
    qa_outputs = [city_match_output, integrity_output]
    backcast_status = "skipped_not_requested"
    if worldpop_path is not None:
        backcast, summary = build_backcast(clean, worldpop_path)
        backcast_output = (
            args.qa_dir / "zhang_v2_f2m3_worldpop_2020_backcast_city.csv"
        )
        summary_output = (
            args.qa_dir / "zhang_v2_f2m3_worldpop_2020_backcast_summary.csv"
        )
        backcast.to_csv(
            backcast_output, index=False, encoding="utf-8-sig"
        )
        summary.to_csv(
            summary_output, index=False, encoding="utf-8-sig"
        )
        qa_outputs.extend([backcast_output, summary_output])
        backcast_status = "completed"

    result = {
        "source_zip": str(zip_path),
        "source_size_bytes": source_size,
        "source_md5": source_md5,
        "source_sha256": source_sha256,
        "n_cities": int(len(clean)),
        "clean_output": str(args.clean_output.resolve()),
        "worldpop_backcast_status": backcast_status,
        "qa_outputs": [str(path.resolve()) for path in qa_outputs],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
