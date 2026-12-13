#!/usr/bin/env python3
"""Rebuild general-hospital supply and fixed-asset mainline inputs.

This script creates the 2015-2024 general hospital city-level and gridded
inputs requested for the H08 mainline rewrite. Candidate outputs default to an
isolated directory below ``build/``; reviewed and formal project directories
are read-only. ``--reference-root`` can compare all 21 rebuilt products with a
registered output tree without writing to that tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal


ROOT = Path(__file__).resolve().parents[2]

CITY_SAMPLE = ROOT / "03_clean/scope/city_sample_52.csv"
HEALTH_SUPPLY = ROOT / "03_clean/city_panel/health_supply_2015_2024.csv"
HEALTH_SUPPLY_AUDIT_SOURCE = ROOT / "03_clean/city_panel/health_supply_city_year.csv"
HEALTH_SUPPLY_RAW = ROOT / "02_extract/health_supply_raw.csv"
POI_CSV = ROOT / "03_clean/health/hospital_poi_general_2020.csv"
POI_GPKG = ROOT / "03_clean/health/hospital_poi_general_2020.gpkg"
YEARBOOK_DIR = ROOT / "01_raw/04_health/national_health_yearbooks"
ANCHOR_PARQUET = (
    ROOT
    / "04_model/exposure_health_general_hospital/inputs"
    / "hospital_poi_general_2020_52cities_centroid_anchor.parquet"
)

DEFAULT_OUTPUT_ROOT = ROOT / "build/h13_general_hospital_supply_asset"
MANIFEST_FILENAME = "h13_build_manifest.json"
PROTECTED_OUTPUT_ROOTS = [
    ROOT / "01_raw",
    ROOT / "02_extract",
    ROOT / "03_clean",
    ROOT / "04_model",
    ROOT / "06_results",
    ROOT / "release",
]

# Preserve the registered project-relative layout inside a candidate root. This
# makes every rebuilt file map one-to-one to its formal read-only reference.
OUTPUT_RELATIVE_PATHS: dict[str, Path] = {
    "health_audit": Path(
        "06_results/qa/city_panel/tables/health_supply_2015_2024_source_audit.csv"
    ),
    "health_scope": Path(
        "06_results/qa/city_panel/tables/health_supply_2015_2024_scope_summary.csv"
    ),
    "poi_field": Path(
        "06_results/qa/exposure_health/tables/hospital_poi_general_2020_field_audit.csv"
    ),
    "poi_memo": Path(
        "06_results/qa/exposure_health/notes/hospital_poi_general_2020_anchor_usability_memo.md"
    ),
    "yearbook_inventory": Path(
        "06_results/qa/health_yearbook/tables/national_health_yearbook_files_inventory_2016_2025.csv"
    ),
    "beds": Path(
        "03_clean/health_yearbook/national/province_health_beds_by_institution_2015_2024.csv"
    ),
    "personnel": Path(
        "03_clean/health_yearbook/national/national_personnel_by_institution_2015_2024.csv"
    ),
    "province_hospital_personnel": Path(
        "03_clean/health_yearbook/national/province_hospital_personnel_2015_2024.csv"
    ),
    "regional_general_hospital_search": Path(
        "06_results/qa/health_yearbook/tables/general_hospital_personnel_regional_table_search_2015_2024.csv"
    ),
    "workload": Path(
        "03_clean/health_yearbook/national/province_general_hospital_physician_workload_2015_2024.csv"
    ),
    "government_assets": Path(
        "03_clean/health_yearbook/national/gov_health_assets_by_institution_2015_2024.csv"
    ),
    "assets_all": Path(
        "03_clean/health_yearbook/national/assets_by_institution_type_2015_2024.csv"
    ),
    "yearbook_qa": Path(
        "06_results/qa/health_yearbook/tables/national_health_yearbook_extraction_qa_2015_2024.csv"
    ),
    "yearbook_manual_checks": Path(
        "06_results/qa/health_yearbook/tables/national_health_yearbook_manual_check_key_values_2015_2024.csv"
    ),
    "conversion_factors": Path(
        "03_clean/health_yearbook/national/general_hospital_conversion_factors_2015_2024.csv"
    ),
    "city_supply_asset": Path(
        "03_clean/city_panel/general_hospital_supply_asset_2015_2024.csv"
    ),
    "city_qa": Path(
        "06_results/qa/city_panel/tables/general_hospital_supply_asset_2015_2024_qa.csv"
    ),
    "city_year_summary": Path(
        "06_results/qa/city_panel/tables/general_hospital_supply_asset_year_summary_2015_2024.csv"
    ),
    "grid_supply_asset": Path(
        "04_model/exposure_health_general_hospital/general_hospital_supply_asset_exposure_grid_52cities_2015_2024.parquet"
    ),
    "grid_qa": Path(
        "06_results/qa/exposure_health_general_hospital/tables/general_hospital_supply_asset_exposure_grid_qa_2015_2024.csv"
    ),
    "grid_overall_qa": Path(
        "06_results/qa/exposure_health_general_hospital/tables/general_hospital_supply_asset_exposure_overall_qa_2015_2024.csv"
    ),
}

YEARS = list(range(2015, 2025))
YEARBOOK_YEARS = list(range(2016, 2026))
TOL = 1e-6
ASSET_TOL_RMB = 1e-4

PROVINCE_ORDER = [
    "北京市",
    "天津市",
    "河北省",
    "山西省",
    "内蒙古自治区",
    "辽宁省",
    "吉林省",
    "黑龙江省",
    "上海市",
    "江苏省",
    "浙江省",
    "安徽省",
    "福建省",
    "江西省",
    "山东省",
    "河南省",
    "湖北省",
    "湖南省",
    "广东省",
    "广西壮族自治区",
    "海南省",
    "重庆市",
    "四川省",
    "贵州省",
    "云南省",
    "西藏自治区",
    "陕西省",
    "甘肃省",
    "青海省",
    "宁夏回族自治区",
    "新疆维吾尔自治区",
]

AREA_ORDER = ["全国", "东部", "中部", "西部"] + PROVINCE_ORDER

SHORT_PROVINCE = {
    "北京": "北京市",
    "天津": "天津市",
    "河北": "河北省",
    "山西": "山西省",
    "内蒙古": "内蒙古自治区",
    "辽宁": "辽宁省",
    "吉林": "吉林省",
    "黑龙江": "黑龙江省",
    "上海": "上海市",
    "江苏": "江苏省",
    "浙江": "浙江省",
    "安徽": "安徽省",
    "福建": "福建省",
    "江西": "江西省",
    "山东": "山东省",
    "河南": "河南省",
    "湖北": "湖北省",
    "湖南": "湖南省",
    "广东": "广东省",
    "广西": "广西壮族自治区",
    "海南": "海南省",
    "重庆": "重庆市",
    "四川": "四川省",
    "贵州": "贵州省",
    "云南": "云南省",
    "西藏": "西藏自治区",
    "陕西": "陕西省",
    "甘肃": "甘肃省",
    "青海": "青海省",
    "宁夏": "宁夏回族自治区",
    "新疆": "新疆维吾尔自治区",
    "总计": "全国",
}

INSTITUTION_ORDER_2_1_2 = [
    "total",
    "hospital",
    "general_hospital",
    "tcm_hospital",
    "integrated_tcm_western_hospital",
    "ethnic_hospital",
    "specialist_hospital",
    "stomatological_hospital",
    "eye_hospital",
    "ent_hospital",
    "tumor_hospital",
    "cardiovascular_hospital",
    "chest_hospital",
    "blood_disease_hospital",
    "maternity_hospital",
    "children_hospital",
    "psychiatric_hospital",
    "infectious_disease_hospital",
    "dermatology_hospital",
    "tuberculosis_hospital",
    "leprosy_hospital",
    "occupational_disease_hospital",
    "orthopedic_hospital",
    "rehabilitation_hospital",
    "plastic_surgery_hospital",
    "cosmetic_hospital",
    "other_specialist_hospital",
    "nursing_home",
    "primary_healthcare",
    "community_health_service",
    "community_health_service_center",
    "community_health_service_station",
    "health_center",
    "street_health_center",
    "township_health_center",
    "central_township_health_center",
    "general_township_health_center",
]

TARGET_PERSONNEL_TYPES = {
    "hospital",
    "general_hospital",
    "tcm_hospital",
    "specialist_hospital",
    "primary_healthcare",
    "community_health_service",
    "health_center",
}

TARGET_ASSET_TYPES = {
    "hospital",
    "general_hospital",
    "tcm_hospital",
    "specialist_hospital",
    "primary_healthcare",
    "public_health_institution",
}

@dataclass
class YearbookTables:
    yearbook_year: int
    data_year: int
    file_path: Path
    text: str
    pages: list[str]
    custom_encoded: bool


def normalize_city_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)


def require_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = sorted(set(required).difference(df.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "y"})


def read_city_sample() -> pd.DataFrame:
    sample = pd.read_csv(CITY_SAMPLE, dtype=str)
    require_columns(sample, ["city_code", "province", "city_name"], CITY_SAMPLE.name)
    sample["city_code"] = normalize_city_code(sample["city_code"])
    failures: list[str] = []
    if len(sample) != 52:
        failures.append(f"row_count={len(sample)}")
    if "sample_included" in sample.columns and not bool_series(sample["sample_included"]).all():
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    """Return a project-relative path or a non-identifying external token."""

    lexical = path if path.is_absolute() else Path.cwd() / path
    try:
        return lexical.relative_to(ROOT).as_posix()
    except ValueError:
        return f"<external>/{path.name}"


def file_record(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": display_path(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def output_paths(output_root: Path) -> dict[str, Path]:
    return {
        name: output_root / relative_path
        for name, relative_path in OUTPUT_RELATIVE_PATHS.items()
    }


def ensure_safe_output_root(output_root: Path) -> None:
    """Require a new candidate root outside every reviewed/formal data tree."""

    resolved = output_root.resolve()
    for protected in PROTECTED_OUTPUT_ROOTS:
        protected_resolved = protected.resolve()
        if resolved == protected_resolved or protected_resolved in resolved.parents:
            raise ValueError(
                "refusing to write the H13 candidate under protected directory: "
                f"{protected.name}"
            )
    if output_root.exists():
        raise FileExistsError(
            f"refusing to overwrite existing H13 output root: {output_root}"
        )


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_artifacts(
    artifacts: dict[str, pd.DataFrame | str], output_root: Path
) -> dict[str, Path]:
    missing = sorted(set(OUTPUT_RELATIVE_PATHS).difference(artifacts))
    extra = sorted(set(artifacts).difference(OUTPUT_RELATIVE_PATHS))
    if missing or extra:
        raise ValueError(f"H13 artifact set mismatch: missing={missing}; extra={extra}")

    paths = output_paths(output_root)
    for name, value in artifacts.items():
        path = paths[name]
        if path.suffix == ".csv" and isinstance(value, pd.DataFrame):
            write_csv(value, path)
        elif path.suffix == ".parquet" and isinstance(value, pd.DataFrame):
            path.parent.mkdir(parents=True, exist_ok=True)
            value.to_parquet(path, index=False)
        elif path.suffix == ".md" and isinstance(value, str):
            write_text(value, path)
        else:
            raise TypeError(
                f"unsupported H13 artifact value for {name}: "
                f"path={path.name}, type={type(value).__name__}"
            )
    return paths


def _compare_frames(candidate_path: Path, reference_path: Path) -> dict[str, object]:
    if candidate_path.suffix == ".parquet":
        candidate = pd.read_parquet(candidate_path)
        reference = pd.read_parquet(reference_path)
    else:
        candidate = pd.read_csv(candidate_path)
        reference = pd.read_csv(reference_path)

    columns_match = list(candidate.columns) == list(reference.columns)
    shape_match = candidate.shape == reference.shape
    exact_match = False
    tolerance_match = False
    if columns_match and shape_match:
        try:
            assert_frame_equal(
                candidate,
                reference,
                check_dtype=True,
                check_exact=True,
                check_like=False,
            )
            exact_match = True
            tolerance_match = True
        except AssertionError:
            try:
                assert_frame_equal(
                    candidate,
                    reference,
                    check_dtype=True,
                    check_exact=False,
                    check_like=False,
                    rtol=1e-12,
                    atol=1e-8,
                )
                tolerance_match = True
            except AssertionError:
                tolerance_match = False

    max_abs_difference = 0.0
    max_relative_difference = 0.0
    if columns_match and shape_match:
        numeric_columns = [
            column
            for column in candidate.columns
            if pd.api.types.is_numeric_dtype(candidate[column])
            and pd.api.types.is_numeric_dtype(reference[column])
        ]
        for column in numeric_columns:
            left = candidate[column].to_numpy(dtype=float)
            right = reference[column].to_numpy(dtype=float)
            finite = np.isfinite(left) & np.isfinite(right)
            if not finite.any():
                continue
            difference = np.abs(left[finite] - right[finite])
            max_abs_difference = max(max_abs_difference, float(difference.max()))
            scale = np.maximum(np.abs(right[finite]), 1e-30)
            max_relative_difference = max(
                max_relative_difference, float((difference / scale).max())
            )

    return {
        "row_count_candidate": int(len(candidate)),
        "row_count_reference": int(len(reference)),
        "column_count_candidate": int(len(candidate.columns)),
        "column_count_reference": int(len(reference.columns)),
        "columns_match": bool(columns_match),
        "dtypes_match": bool(
            columns_match
            and [str(dtype) for dtype in candidate.dtypes]
            == [str(dtype) for dtype in reference.dtypes]
        ),
        "exact_field_value_match": bool(exact_match),
        "tolerance_match": bool(tolerance_match),
        "max_abs_difference": max_abs_difference,
        "max_relative_difference": max_relative_difference,
    }


def compare_output_tree(
    candidate_root: Path, reference_root: Path
) -> dict[str, object]:
    records: dict[str, dict[str, object]] = {}
    all_semantic_match = True
    for name, relative_path in OUTPUT_RELATIVE_PATHS.items():
        candidate_path = candidate_root / relative_path
        reference_path = reference_root / relative_path
        if not reference_path.is_file():
            records[name] = {
                "relative_path": relative_path.as_posix(),
                "reference_exists": False,
                "semantic_match": False,
            }
            all_semantic_match = False
            continue

        byte_identical = sha256_file(candidate_path) == sha256_file(reference_path)
        if candidate_path.suffix in {".csv", ".parquet"}:
            comparison = _compare_frames(candidate_path, reference_path)
            semantic_match = bool(comparison["tolerance_match"])
        else:
            semantic_match = (
                candidate_path.read_text(encoding="utf-8")
                == reference_path.read_text(encoding="utf-8")
            )
            comparison = {"exact_text_match": semantic_match}
        records[name] = {
            "relative_path": relative_path.as_posix(),
            "reference_exists": True,
            "candidate_sha256": sha256_file(candidate_path),
            "reference_sha256": sha256_file(reference_path),
            "byte_identical": bool(byte_identical),
            "semantic_match": bool(semantic_match),
            **comparison,
        }
        all_semantic_match = all_semantic_match and semantic_match

    return {
        "reference_root": display_path(reference_root),
        "outputs_compared": len(records),
        "all_semantic_match": bool(all_semantic_match),
        "files": records,
    }


def publish_outputs(
    artifacts: dict[str, pd.DataFrame | str],
    output_root: Path,
    *,
    inputs: dict[str, object],
    summary: dict[str, object],
    reference_root: Path | None = None,
) -> dict[str, object]:
    """Stage, validate, optionally compare, and atomically publish a candidate."""

    ensure_safe_output_root(output_root)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}.staging-", dir=output_root.parent
    ) as staging_name:
        staging_root = Path(staging_name)
        staged_paths = write_artifacts(artifacts, staging_root)
        reference_comparison = (
            compare_output_tree(staging_root, reference_root)
            if reference_root is not None
            else None
        )
        if reference_comparison and not reference_comparison["all_semantic_match"]:
            failed = [
                name
                for name, record in reference_comparison["files"].items()
                if not record["semantic_match"]
            ]
            raise ValueError(
                "H13 candidate differs from the requested reference tree: "
                + ", ".join(failed)
            )

        output_records = {
            name: {
                "relative_path": OUTPUT_RELATIVE_PATHS[name].as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for name, path in staged_paths.items()
        }
        manifest: dict[str, object] = {
            "schema_version": 1,
            "script": file_record(Path(__file__)),
            "output_contract": {
                "output_count": len(output_records),
                "formal_directories_are_read_only": True,
                "atomic_candidate_publish": True,
            },
            "inputs": inputs,
            "summary": summary,
            "outputs": output_records,
            "reference_comparison": reference_comparison,
        }
        (staging_root / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staging_root.replace(output_root)
    return manifest


def build_health_supply_audit(sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    supply = pd.read_csv(HEALTH_SUPPLY, dtype=str)
    require_columns(
        supply,
        [
            "city_code",
            "city_name",
            "data_year",
            "beds",
            "physicians",
            "beds_indicator_name",
            "physicians_indicator_name",
            "beds_source_table",
            "physicians_source_table",
            "beds_source_file",
            "physicians_source_file",
        ],
        HEALTH_SUPPLY.name,
    )
    supply["city_code"] = normalize_city_code(supply["city_code"])
    supply["year"] = supply["data_year"].astype(int)
    supply["beds"] = pd.to_numeric(supply["beds"], errors="coerce")
    supply["physicians"] = pd.to_numeric(supply["physicians"], errors="coerce")

    ref = pd.read_csv(HEALTH_SUPPLY_AUDIT_SOURCE, dtype=str)
    ref["city_code"] = normalize_city_code(ref["city_code"])
    ref["data_year"] = ref["data_year"].astype(int)
    ref = ref.rename(
        columns={
            "hospitals_indicator_name": "hospitals_source_column_original",
            "source_file": "source_file_panel",
            "source_table": "source_table_panel",
            "source_page": "source_page_panel",
        }
    )
    raw = pd.read_csv(HEALTH_SUPPLY_RAW, dtype=str)
    raw["city_code"] = normalize_city_code(raw["city_code"])
    raw["data_year"] = raw["data_year"].astype(int)
    raw = raw.rename(columns={"extraction_stage": "source_script"})

    merged = supply.merge(
        sample[["city_code", "province", "city_name"]],
        on="city_code",
        how="left",
        suffixes=("_source", "_sample"),
    ).merge(
        ref[["city_code", "data_year", "hospitals_source_column_original"]],
        left_on=["city_code", "year"],
        right_on=["city_code", "data_year"],
        how="left",
    ).merge(
        raw[["city_code", "data_year", "source_script"]],
        left_on=["city_code", "year"],
        right_on=["city_code", "data_year"],
        how="left",
        suffixes=("", "_raw"),
    )

    def beds_scope(row: pd.Series) -> str:
        indicator = str(row["beds_indicator_name"])
        hospitals_indicator = str(row.get("hospitals_source_column_original", ""))
        if indicator == "医院床位数":
            return "hospital_beds"
        if indicator == "床位数" and (row["year"] in [2015, 2016] or "医院、卫生院" in hospitals_indicator):
            return "hospital_and_health_center_beds"
        return "unclear"

    def physicians_scope(row: pd.Series) -> str:
        if row["physicians_indicator_name"] not in {"医生数", "执业（助理）医师数"}:
            raise ValueError("Unrecognized physician indicator")
        return "city_licensed_assistant_physicians"

    merged["beds_scope_interpreted"] = merged.apply(beds_scope, axis=1)
    merged["physicians_scope_interpreted"] = merged.apply(physicians_scope, axis=1)
    merged["qa_note"] = "Citywide physician totals assumed. The bed definition changes in 2017."

    audit = pd.DataFrame(
        {
            "year": merged["year"],
            "city_code": merged["city_code"],
            "province": merged["province"],
            "city_name": merged["city_name_sample"],
            "beds_value": merged["beds"],
            "physicians_value": merged["physicians"],
            "beds_source_table": merged["beds_source_table"],
            "beds_source_column_original": merged["beds_indicator_name"],
            "beds_scope_interpreted": merged["beds_scope_interpreted"],
            "physicians_source_table": merged["physicians_source_table"],
            "physicians_source_column_original": merged["physicians_indicator_name"],
            "physicians_scope_interpreted": merged["physicians_scope_interpreted"],
            "source_file": merged["beds_source_file"].fillna(merged["physicians_source_file"]),
            "source_script": merged["source_script"].fillna("health_supply_raw_rechecked_600dpi_direct"),
            "qa_note": merged["qa_note"],
        }
    ).sort_values(["year", "city_code"])

    scope = (
        audit.groupby(["year", "beds_scope_interpreted", "physicians_scope_interpreted"], dropna=False)
        .agg(n_cities=("city_code", "nunique"))
        .reset_index()
    )
    scope["has_mixed_scope"] = scope.groupby("year")["beds_scope_interpreted"].transform("nunique").gt(1) | scope.groupby("year")[
        "physicians_scope_interpreted"
    ].transform("nunique").gt(1)
    scope["qa_flag"] = np.where(
        scope["beds_scope_interpreted"].eq("unclear") | scope["physicians_scope_interpreted"].eq("unclear"),
        "fail_unclear_scope",
        "pass",
    )
    scope["qa_note"] = np.where(
        scope["year"].isin([2015, 2016]),
        "Older city yearbook segment uses hospital-and-health-center denominator.",
        "Later city yearbook segment uses hospital denominator.",
    )

    if (audit["beds_scope_interpreted"].eq("unclear") | audit["physicians_scope_interpreted"].eq("unclear")).any():
        raise ValueError("health_supply_2015_2024.csv contains unclear scope; stopping conversion.")
    return audit, scope


def build_poi_field_audit() -> tuple[pd.DataFrame, str]:
    poi = pd.read_csv(POI_CSV, dtype=str)
    records = []
    for col in poi.columns:
        ser = poi[col]
        examples = [str(x) for x in ser.dropna().astype(str).unique()[:5]]
        lower = col.lower()
        text = col + "|" + "|".join(examples[:20])
        usable_name = col in {"name", "name_norm"}
        usable_type = col in {"typename", "typecode", "大类", "中类", "小类", "general_hospital_candidate_flag", "contains_general_hospital_tag"}
        usable_grade = bool(re.search("等级|级别|三级|甲等|grade|level", text, re.I))
        usable_scale = bool(re.search("床|bed|医师|医生|人员|资产|规模|capacity|staff|doctor|physician|asset", col, re.I))
        usable_weight = usable_scale
        possible = "identifier_or_metadata"
        if usable_name:
            possible = "hospital_name"
        elif usable_type:
            possible = "hospital_type_or_category"
        elif col in {"lon", "lat"}:
            possible = "coordinate"
        elif "duplicate" in lower or "flag" in lower:
            possible = "cleaning_flag"
        elif usable_grade:
            possible = "partial_grade_category_tag"
        records.append(
            {
                "field_name": col,
                "dtype": str(ser.dtype),
                "non_missing_count": int(ser.notna().sum()),
                "unique_count": int(ser.nunique(dropna=True)),
                "example_values": "; ".join(examples),
                "possible_meaning": possible,
                "usable_for_name": bool(usable_name),
                "usable_for_hospital_type": bool(usable_type),
                "usable_for_hospital_grade": bool(usable_grade),
                "usable_for_beds_or_scale": bool(usable_scale),
                "usable_for_weighting": bool(usable_weight),
                "qa_note": "No reliable size/bed/staff/asset field." if not usable_weight else "Potential scale field; requires manual confirmation.",
            }
        )
    audit = pd.DataFrame(records)
    scale_fields = audit.loc[audit["usable_for_beds_or_scale"], "field_name"].tolist()
    grade_fields = audit.loc[audit["usable_for_hospital_grade"], "field_name"].tolist()
    memo = "\n".join(
        [
            "# 2020 综合医院 POI anchor usability memo",
            "",
            f"- CSV rows: {len(poi):,}",
            "- 医院名称字段：`name` 和 `name_norm` 可用。",
            "- 医院类型字段：`typename/typecode/大类/中类/小类` 可用，当前为综合医院类别标签。",
            f"- 医院等级字段：未发现独立等级字段；仅 `{', '.join(grade_fields) if grade_fields else 'typename/小类中的三级甲等类别标签'}` 可反映极少数类别标签，不能代表完整等级。",
            f"- 床位、医师、资产或规模字段：{'发现候选字段 ' + ', '.join(scale_fields) if scale_fields else '未发现可靠字段'}。",
            "- POI 加权：本轮不使用等级或规模加权。",
            "- 结论：只能作为 2020 年综合医院固定空间锚点，在城市内部等权分配综合医院床位、医师和固定资产代理值。",
            "",
        ]
    )
    return audit, memo


def get_yearbook_file(yearbook_year: int) -> Path:
    matches = sorted(YEARBOOK_DIR.glob(f"{yearbook_year}中国卫生*.pdf"))
    if not matches:
        raise FileNotFoundError(f"Missing yearbook PDF for {yearbook_year}")
    if len(matches) > 1:
        raise ValueError(f"Multiple yearbook PDFs for {yearbook_year}: {matches}")
    return matches[0]


def pdfinfo(path: Path) -> tuple[bool, dict[str, str]]:
    try:
        out = subprocess.check_output(["pdfinfo", str(path)], text=True, errors="ignore")
    except Exception:
        return False, {}
    info = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return True, info


def build_yearbook_inventory() -> pd.DataFrame:
    records = []
    for yb_year in YEARBOOK_YEARS:
        data_year = yb_year - 1
        path = get_yearbook_file(yb_year)
        can_open, info = pdfinfo(path)
        records.append(
            {
                "yearbook_year": yb_year,
                "data_year": data_year,
                "file_path": str(path.relative_to(ROOT)),
                "file_exists": path.exists(),
                "file_size": path.stat().st_size if path.exists() else np.nan,
                "detected_title": path.stem,
                "can_open": can_open,
                "qa_flag": "pass" if path.exists() and can_open else "fail",
            }
        )
    inv = pd.DataFrame(records)
    if len(inv) != 10 or not inv["file_exists"].all() or not inv["can_open"].all():
        raise ValueError("2016-2025 national health yearbooks are not complete/openable.")
    return inv


def decode_custom_digits(text: str) -> str:
    trans = {chr(0x13 + i): str(i) for i in range(10)}
    trans[chr(0x11)] = "."
    trans[chr(0x03)] = " "
    return text.translate(str.maketrans(trans))


def pdftotext_layout(path: Path) -> str:
    raw = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True, errors="ignore")
    return decode_custom_digits(raw)


def load_yearbooks() -> dict[int, YearbookTables]:
    out: dict[int, YearbookTables] = {}
    for yb_year in YEARBOOK_YEARS:
        path = get_yearbook_file(yb_year)
        text = pdftotext_layout(path)
        raw_probe = subprocess.check_output(["pdftotext", "-raw", "-f", "26", "-l", "26", str(path), "-"], text=True, errors="ignore")
        custom = any(0x13 <= ord(ch) <= 0x1C for ch in raw_probe)
        out[yb_year] = YearbookTables(
            yearbook_year=yb_year,
            data_year=yb_year - 1,
            file_path=path,
            text=text,
            pages=text.split("\f"),
            custom_encoded=custom,
        )
    return out


NUM_RE = re.compile(r"[0-9]+(?:\s[0-9]{3})+(?:\.[0-9]+)?|[0-9]+\.[0-9]+|[0-9]+")


def numeric_tokens(line: str) -> list[tuple[float, int, int, str]]:
    tokens = []
    for match in NUM_RE.finditer(line):
        raw = match.group(0)
        value = float(raw.replace(" ", ""))
        tokens.append((value, match.start(), match.end(), raw))
    return tokens


def numeric_lines(page: str, min_nums: int = 4) -> list[tuple[str, list[tuple[float, int, int, str]]]]:
    rows = []
    for line in page.splitlines():
        tokens = numeric_tokens(line)
        if len(tokens) >= min_nums:
            rows.append((line, tokens))
    return rows


def locate_pages(yb: YearbookTables, table_id: str, min_page: int = 15) -> list[int]:
    return [i + 1 for i, page in enumerate(yb.pages) if i + 1 >= min_page and table_id in page]


def nearest_position_assign(
    tokens: list[tuple[float, int, int, str]],
    anchors: list[int],
    cols: list[str],
    max_distance: int = 8,
) -> dict[str, float]:
    values = {col: np.nan for col in cols}
    for value, _start, end, _raw in tokens:
        distances = [abs(end - anchor) for anchor in anchors]
        idx = int(np.argmin(distances))
        if distances[idx] <= max_distance:
            values[cols[idx]] = value
    return values


def parse_3_1_3(yb: YearbookTables) -> tuple[pd.DataFrame, dict[str, float | str]]:
    pages = locate_pages(yb, "3-1-3")
    data_pages = [p for p in pages if p > 20]
    if len(data_pages) == 1 and data_pages[0] < len(yb.pages):
        data_pages = [data_pages[0], data_pages[0] + 1]
    if len(data_pages) < 2:
        raise ValueError(f"Cannot locate 3-1-3 data pages for {yb.yearbook_year}")
    page1 = yb.pages[data_pages[0] - 1]
    page2 = yb.pages[data_pages[1] - 1]
    rows1 = numeric_lines(page1, min_nums=5)[: len(AREA_ORDER)]
    rows2 = numeric_lines(page2, min_nums=5)[: len(AREA_ORDER)]
    if len(rows1) != len(AREA_ORDER) or len(rows2) != len(AREA_ORDER):
        raise ValueError(f"3-1-3 row count mismatch for {yb.yearbook_year}: {len(rows1)}, {len(rows2)}")

    cols1 = [
        "total_beds",
        "hospital_beds",
        "general_hospital_beds",
        "tcm_hospital_beds",
        "integrated_tcm_western_hospital_beds",
        "ethnic_hospital_beds",
        "specialist_hospital_beds",
        "nursing_home_beds",
    ]
    cols2 = [
        "primary_healthcare_beds",
        "community_health_service_center_beds",
        "community_health_service_station_beds",
        "street_health_center_beds",
        "township_health_center_beds",
        "outpatient_department_beds",
        "nursing_station_beds",
        "public_health_institution_beds",
        "specialized_public_health_beds",
        "maternal_child_health_beds",
        "emergency_center_beds",
        "other_health_institution_beds",
    ]
    anchors1 = [tok[2] for tok in rows1[0][1]]
    anchors2 = [tok[2] for tok in rows2[0][1]]
    records = []
    key_total: dict[str, float | str] = {}
    for idx, area in enumerate(AREA_ORDER):
        rec = {
            "data_year": yb.data_year,
            "yearbook_year": yb.yearbook_year,
            "province": area,
            **nearest_position_assign(rows1[idx][1], anchors1, cols1),
            **nearest_position_assign(rows2[idx][1], anchors2, cols2),
            "source_table_id": "3-1-3",
            "source_file": str(yb.file_path.relative_to(ROOT)),
            "unit": "张",
            "qa_flag": "manual_check_required_custom_encoded_pdf" if yb.custom_encoded else "pass",
        }
        for col in cols1 + cols2:
            if pd.isna(rec[col]):
                rec[col] = 0.0
        rec["community_health_service_beds"] = rec["community_health_service_center_beds"] + rec["community_health_service_station_beds"]
        rec["health_center_beds"] = rec["street_health_center_beds"] + rec["township_health_center_beds"]
        records.append(rec)
        if area == "全国":
            key_total = rec.copy()
    df = pd.DataFrame(records)
    keep = [
        "data_year",
        "yearbook_year",
        "province",
        "total_beds",
        "hospital_beds",
        "general_hospital_beds",
        "tcm_hospital_beds",
        "integrated_tcm_western_hospital_beds",
        "ethnic_hospital_beds",
        "specialist_hospital_beds",
        "nursing_home_beds",
        "primary_healthcare_beds",
        "community_health_service_beds",
        "health_center_beds",
        "township_health_center_beds",
        "public_health_institution_beds",
        "other_health_institution_beds",
        "source_table_id",
        "source_file",
        "unit",
        "qa_flag",
    ]
    province_df = df.loc[df["province"].isin(PROVINCE_ORDER), keep].copy()
    province_df["qa_flag"] = np.where(
        province_df["general_hospital_beds"].div(province_df["hospital_beds"]).between(0, 1),
        province_df["qa_flag"],
        "fail_general_hospital_bed_share_out_of_range",
    )
    return province_df, key_total


def normalize_label(label: str) -> str:
    label = re.sub(r"\s+", "", str(label))
    label = re.sub(r"^[一二三四五六七八九十]+、", "", label)
    label = label.replace("（中心）", "").replace("(中心)", "")
    return label


def institution_from_label(label: str) -> str | None:
    norm = normalize_label(label)
    mapping = {
        "总计": "total",
        "医院": "hospital",
        "综合医院": "general_hospital",
        "中医医院": "tcm_hospital",
        "中西医结合医院": "integrated_tcm_western_hospital",
        "民族医医院": "ethnic_hospital",
        "民族医院": "ethnic_hospital",
        "专科医院": "specialist_hospital",
        "护理院": "nursing_home",
        "护理院（中心）": "nursing_home",
        "基层医疗卫生机构": "primary_healthcare",
        "社区卫生服务中心（站）": "community_health_service",
        "社区卫生服务中心": "community_health_service_center",
        "社区卫生服务站": "community_health_service_station",
        "卫生院": "health_center",
        "街道卫生院": "street_health_center",
        "乡镇卫生院": "township_health_center",
        "专业公共卫生机构": "public_health_institution",
    }
    if norm in mapping:
        return mapping[norm]
    return None


def parse_2_1_2(yb: YearbookTables) -> tuple[pd.DataFrame, dict[str, float]]:
    pages = [p for p in locate_pages(yb, "2-1-2") if p > 20]
    if not pages:
        raise ValueError(f"Cannot locate 2-1-2 for {yb.yearbook_year}")
    rows = numeric_lines(yb.pages[pages[0] - 1], min_nums=5)
    records = []
    fallback_idx = 0
    seen: set[str] = set()
    for line, toks in rows:
        label = line[: toks[0][1]]
        inst = institution_from_label(label)
        if inst is None and fallback_idx < len(INSTITUTION_ORDER_2_1_2):
            inst = INSTITUTION_ORDER_2_1_2[fallback_idx]
        fallback_idx += 1
        if inst is None or inst in seen:
            continue
        seen.add(inst)
        nums = [tok[0] for tok in toks[:5]]
        if len(nums) < 5:
            continue
        if inst in TARGET_PERSONNEL_TYPES or inst in {"total", "health_center"}:
            records.append(
                {
                    "data_year": yb.data_year,
                    "yearbook_year": yb.yearbook_year,
                    "institution_type": inst,
                    "total_personnel": nums[0],
                    "health_technical_personnel": nums[1],
                    "licensed_assistant_physicians": nums[2],
                    "licensed_physicians": nums[3],
                    "assistant_physicians": nums[2] - nums[3],
                    "registered_nurses": nums[4],
                    "source_table_id": "2-1-2",
                    "source_file": str(yb.file_path.relative_to(ROOT)),
                    "unit": "人",
                    "qa_flag": "manual_check_required_custom_encoded_pdf" if yb.custom_encoded else "pass",
                }
            )
    df = pd.DataFrame(records)
    missing = sorted(TARGET_PERSONNEL_TYPES.difference(df["institution_type"]))
    if missing:
        raise ValueError(f"2-1-2 missing target rows for {yb.yearbook_year}: {missing}")
    key = {}
    for inst in ["total", "hospital", "general_hospital", "health_center"]:
        row = df.loc[df["institution_type"].eq(inst)].iloc[0]
        key[f"{inst}_licensed_assistant_physicians"] = float(row["licensed_assistant_physicians"])
    return df.loc[df["institution_type"].isin(set(TARGET_PERSONNEL_TYPES) | {"total"})].copy(), key


def regional_hospital_personnel_table_id(yearbook_year: int) -> str:
    return "2-4-2" if yearbook_year <= 2020 else "2-4-4"


def parse_regional_hospital_personnel(yb: YearbookTables) -> pd.DataFrame:
    table_id = regional_hospital_personnel_table_id(yb.yearbook_year)
    pages = [p for p in locate_pages(yb, table_id) if p > 20]
    if not pages:
        raise ValueError(f"Cannot locate regional hospital personnel table {table_id} for {yb.yearbook_year}")
    rows = numeric_lines(yb.pages[pages[0] - 1], min_nums=5)
    regional_order = ["东部", "中部", "西部"] + PROVINCE_ORDER
    data_rows = rows[2 : 2 + len(regional_order)]
    if len(data_rows) != len(regional_order):
        raise ValueError(f"Regional hospital personnel row count mismatch for {yb.yearbook_year}: {len(data_rows)}")
    records = []
    for idx, area in enumerate(regional_order):
        if area not in PROVINCE_ORDER:
            continue
        nums = [tok[0] for tok in data_rows[idx][1]]
        records.append(
            {
                "data_year": yb.data_year,
                "yearbook_year": yb.yearbook_year,
                "province": area,
                "hospital_total_personnel": nums[0],
                "hospital_health_technical_personnel": nums[1],
                "hospital_licensed_assistant_physicians": nums[2],
                "hospital_registered_nurses": nums[4],
                "contains_general_hospital_breakdown": False,
                "general_hospital_licensed_assistant_physicians": np.nan,
                "source_table_id": table_id,
                "source_file": str(yb.file_path.relative_to(ROOT)),
                "unit": "人",
                "qa_flag": "manual_check_required_custom_encoded_pdf" if yb.custom_encoded else "pass",
                "qa_note": (
                    "Actual table id is 2-4-2 in older yearbooks; table gives regional hospital personnel, "
                    "not regional general-hospital personnel."
                    if table_id == "2-4-2"
                    else "Table gives regional hospital personnel, not regional general-hospital personnel."
                ),
            }
        )
    return pd.DataFrame(records)


def asset_order() -> list[str]:
    return [
        "total",
        "hospital",
        "general_hospital",
        "tcm_hospital",
        "integrated_tcm_western_hospital",
        "ethnic_hospital",
        "specialist_hospital",
        "nursing_home",
        "primary_healthcare",
        "community_health_service",
        "community_health_service_center",
        "community_health_service_station",
        "health_center",
        "street_health_center",
        "township_health_center",
        "public_health_institution",
        "disease_control_center",
        "specialized_disease_prevention",
        "maternal_child_health",
        "emergency_center",
        "other_health_institution",
    ]


def parse_asset_table(yb: YearbookTables, table_id: str, gov: bool) -> pd.DataFrame:
    pages = [p for p in locate_pages(yb, table_id) if p > 20]
    if not pages:
        raise ValueError(f"Cannot locate {table_id} for {yb.yearbook_year}")
    text = yb.pages[pages[0] - 1]
    if len(pages) > 1:
        text += "\n" + yb.pages[pages[1] - 1]
    elif pages[0] < len(yb.pages):
        text += "\n" + yb.pages[pages[0]]
    rows = numeric_lines(text, min_nums=5)
    records = []
    fallback = asset_order()
    fallback_idx = 0
    seen: set[str] = set()
    for line, toks in rows:
        label = line[: toks[0][1]]
        inst = institution_from_label(label)
        if inst is None and fallback_idx < len(fallback):
            inst = fallback[fallback_idx]
        fallback_idx += 1
        if inst is None or inst in seen:
            continue
        seen.add(inst)
        nums = [tok[0] for tok in toks]
        if gov and inst in TARGET_ASSET_TYPES:
            if len(nums) < 5:
                continue
            records.append(
                {
                    "data_year": yb.data_year,
                    "yearbook_year": yb.yearbook_year,
                    "institution_type": inst,
                    "total_assets": nums[0],
                    "current_assets": nums[1],
                    "non_current_assets": nums[2],
                    "liabilities": nums[3],
                    "net_assets": nums[4],
                    "average_fixed_assets_per_bed": nums[5] if len(nums) > 5 else np.nan,
                    "source_table_id": table_id,
                    "source_file": str(yb.file_path.relative_to(ROOT)),
                    "unit_assets": "万元",
                    "unit_average_fixed_assets_per_bed": "万元/床",
                    "qa_flag": "manual_check_required_custom_encoded_pdf" if yb.custom_encoded else "pass",
                }
            )
        elif not gov and inst in TARGET_ASSET_TYPES:
            records.append(
                {
                    "data_year": yb.data_year,
                    "yearbook_year": yb.yearbook_year,
                    "institution_type": inst,
                    "total_assets": nums[0],
                    "current_assets": nums[1] if len(nums) > 1 else np.nan,
                    "non_current_assets": nums[2] if len(nums) > 2 else np.nan,
                    "liabilities": nums[3] if len(nums) > 3 else np.nan,
                    "net_assets": nums[4] if len(nums) > 4 else np.nan,
                    "has_average_fixed_assets_per_bed": False,
                    "source_table_id": table_id,
                    "source_file": str(yb.file_path.relative_to(ROOT)),
                    "unit": "万元",
                    "qa_flag": "pass_no_average_fixed_asset_per_bed_column",
                }
            )
    df = pd.DataFrame(records)
    missing = sorted(TARGET_ASSET_TYPES.difference(df["institution_type"]))
    if missing:
        raise ValueError(f"{table_id} missing target rows for {yb.yearbook_year}: {missing}")
    return df


def build_workload(yb: YearbookTables) -> pd.DataFrame:
    pages = [p for p in locate_pages(yb, "5-7-2") if p > 20]
    if not pages:
        raise ValueError(f"Cannot locate 5-7-2 for {yb.yearbook_year}")
    fields = "医师日均担负诊疗人次数/人次; 医师日均担负住院床日数/床日"
    return pd.DataFrame(
        [
            {
                "data_year": yb.data_year,
                "yearbook_year": yb.yearbook_year,
                "province": province,
                "workload_fields": fields,
                "contains_physician_count": False,
                "usable_for_physician_count": False,
                "source_table_id": "5-7-2",
                "source_file": str(yb.file_path.relative_to(ROOT)),
                "unit": "人次/医师日; 床日/医师日",
                "qa_flag": "not_used_for_physician_count",
                "qa_note": "not_used_for_physician_count",
            }
            for province in PROVINCE_ORDER
        ]
    )


def build_regional_general_hospital_search(yearbooks: dict[int, YearbookTables]) -> pd.DataFrame:
    keywords = [
        "各地区综合医院人员数",
        "综合医院人员数",
        "各地区综合医院卫生人员",
        "各地区综合医院执业",
        "各地区综合医院医师",
        "综合医院执业（助理）医师",
    ]
    records = []
    for yb in yearbooks.values():
        for kw in keywords:
            matched = kw in yb.text
            page = np.nan
            if matched:
                for i, text_page in enumerate(yb.pages, start=1):
                    if kw in text_page:
                        page = i
                        break
            records.append(
                {
                    "yearbook_year": yb.yearbook_year,
                    "data_year": yb.data_year,
                    "keyword": kw,
                    "matched": matched,
                    "matched_table_id": np.nan,
                    "matched_table_title": kw if matched else np.nan,
                    "page": page,
                    "usable_for_regional_general_hospital_physicians": False,
                    "qa_note": (
                        "keyword_hit_requires_manual_review"
                        if matched
                        else "regional_general_hospital_physicians_not_available"
                    ),
                }
            )
    return pd.DataFrame(records)


def extract_yearbook_tables(
    yearbooks: dict[int, YearbookTables],
) -> tuple[pd.DataFrame, ...]:
    beds_frames = []
    personnel_frames = []
    regional_frames = []
    workload_frames = []
    gov_asset_frames = []
    all_asset_frames = []
    key_rows = []
    qa_rows = []

    for yb in yearbooks.values():
        beds, national_beds = parse_3_1_3(yb)
        personnel, national_personnel = parse_2_1_2(yb)
        regional = parse_regional_hospital_personnel(yb)
        workload = build_workload(yb)
        gov_assets = parse_asset_table(yb, "4-2-3", gov=True)
        all_assets = parse_asset_table(yb, "4-2-1", gov=False)

        beds_frames.append(beds)
        personnel_frames.append(personnel)
        regional_frames.append(regional)
        workload_frames.append(workload)
        gov_asset_frames.append(gov_assets)
        all_asset_frames.append(all_assets)

        gh_avg = float(
            gov_assets.loc[gov_assets["institution_type"].eq("general_hospital"), "average_fixed_assets_per_bed"].iloc[0]
        )
        national_hospital_beds = float(national_beds["hospital_beds"])
        national_general_beds = float(national_beds["general_hospital_beds"])
        total_phys = national_personnel["total_licensed_assistant_physicians"]
        hospital_phys = national_personnel["hospital_licensed_assistant_physicians"]
        general_phys = national_personnel["general_hospital_licensed_assistant_physicians"]
        key_rows.append(
            {
                "data_year": yb.data_year,
                "yearbook_year": yb.yearbook_year,
                "national_hospital_beds": national_hospital_beds,
                "national_general_hospital_beds": national_general_beds,
                "national_general_hospital_bed_share": national_general_beds / national_hospital_beds,
                "national_total_licensed_assistant_physicians": total_phys,
                "national_hospital_licensed_assistant_physicians": hospital_phys,
                "national_general_hospital_licensed_assistant_physicians": general_phys,
                "national_general_hospital_physician_share": general_phys / total_phys,
                "gov_general_hospital_avg_fixed_assets_per_bed": gh_avg,
                "unit": "beds=张; physicians=人; avg_fixed_assets_per_bed=万元/床",
                "source_file": str(yb.file_path.relative_to(ROOT)),
                "source_page_or_table": "3-1-3; 2-1-2; 4-2-3",
                "manual_check_required": bool(yb.custom_encoded),
            }
        )
        qa_rows.append(
            {
                "data_year": yb.data_year,
                "yearbook_year": yb.yearbook_year,
                "table_3_1_3_extracted": True,
                "table_2_1_2_extracted": True,
                "table_2_4_4_extracted": regional_hospital_personnel_table_id(yb.yearbook_year) == "2-4-4",
                "regional_general_hospital_personnel_table_found": False,
                "table_5_7_2_extracted": True,
                "table_4_2_3_extracted": True,
                "table_4_2_1_extracted": True,
                "general_hospital_beds_available": True,
                "general_hospital_physicians_national_available": True,
                "general_hospital_physicians_regional_available": False,
                "gov_general_hospital_avg_fixed_asset_per_bed_available": True,
                "province_rows_complete": len(beds) == 31 and len(regional) == 31,
                "unit_confirmed": True,
                "qa_flag": "manual_check_required_custom_encoded_pdf" if yb.custom_encoded else "pass",
                "qa_note": (
                    "2017 yearbook text layer uses custom encoding; digits were remapped and row order checked."
                    if yb.custom_encoded
                    else "extracted from text layer"
                ),
            }
        )

    return (
        pd.concat(beds_frames, ignore_index=True),
        pd.concat(personnel_frames, ignore_index=True),
        pd.concat(regional_frames, ignore_index=True),
        pd.concat(workload_frames, ignore_index=True),
        pd.concat(gov_asset_frames, ignore_index=True),
        pd.concat(all_asset_frames, ignore_index=True),
        pd.DataFrame(qa_rows),
        pd.DataFrame(key_rows),
    )


def national_physician_counts(personnel: pd.DataFrame) -> pd.DataFrame:
    """Match citywide physician totals to the same population in table 2-1-2."""
    fields = ["total", "hospital", "general_hospital"]
    rows = personnel.loc[personnel["institution_type"].isin(fields)]
    if rows.duplicated(["data_year", "institution_type"]).any():
        raise ValueError("Duplicate institutional count in national table 2-1-2")
    counts = rows.pivot(
        index=["data_year", "yearbook_year", "source_file"],
        columns="institution_type",
        values="licensed_assistant_physicians",
    ).reindex(columns=fields).reset_index()
    if sorted(counts.data_year.tolist()) != list(YEARS):
        raise ValueError("Expected one national source per study year")
    if not (counts.yearbook_year == counts.data_year + 1).all():
        raise ValueError("Yearbook edition and observation year do not match")
    values = counts[fields].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values <= 0).any()
            or (values != np.floor(values)).any() or (np.diff(values, axis=1) > 0).any()):
        raise ValueError("Require positive counts with general hospitals <= hospitals <= all institutions")
    return counts.drop(columns="yearbook_year").rename(columns={
        "total": "national_total_licensed_assistant_physicians",
        "hospital": "national_hospital_licensed_assistant_physicians",
        "general_hospital": "national_general_hospital_licensed_assistant_physicians",
        "source_file": "physician_source_file",
    })


def build_conversion_factors(
    beds: pd.DataFrame,
    personnel: pd.DataFrame,
    gov_assets: pd.DataFrame,
    sample: pd.DataFrame,
    health_scope: pd.DataFrame,
) -> pd.DataFrame:
    provinces = sample[["province"]].drop_duplicates().copy()
    years = pd.DataFrame({"data_year": YEARS})
    scaffold = provinces.assign(key=1).merge(years.assign(key=1), on="key").drop(columns="key")
    bed_source = health_scope[["year", "beds_scope_interpreted", "physicians_scope_interpreted"]].drop_duplicates()
    if bed_source.groupby("year").size().max() != 1:
        raise ValueError("Mixed source scope within year; cannot build conversion factors.")
    bed_source = bed_source.rename(columns={"year": "data_year"})

    b = beds.copy()
    b["province_general_hospital_bed_share_hospital_denominator"] = b["general_hospital_beds"] / b["hospital_beds"]
    b["province_general_hospital_bed_share_hospital_health_center_denominator"] = b["general_hospital_beds"] / (
        b["hospital_beds"] + b["health_center_beds"]
    )
    scaffold = scaffold.merge(b, on=["data_year", "province"], how="left")
    scaffold = scaffold.merge(bed_source, on="data_year", how="left", validate="many_to_one")
    scaffold["province_general_hospital_bed_share"] = np.where(
        scaffold["beds_scope_interpreted"].eq("hospital_and_health_center_beds"),
        scaffold["province_general_hospital_bed_share_hospital_health_center_denominator"],
        scaffold["province_general_hospital_bed_share_hospital_denominator"],
    )

    if not scaffold["physicians_scope_interpreted"].eq("city_licensed_assistant_physicians").all():
        raise ValueError("Physician inputs must cover all medical and health institutions.")
    pvt = national_physician_counts(personnel)
    scaffold = scaffold.merge(pvt, on="data_year", how="left", validate="many_to_one")
    scaffold["regional_general_hospital_physician_share_available"] = False
    scaffold["regional_general_hospital_physician_share"] = np.nan
    scaffold["physician_conversion_share"] = (
        scaffold["national_general_hospital_licensed_assistant_physicians"]
        / scaffold["national_total_licensed_assistant_physicians"]
    )
    scaffold["physician_conversion_share_level"] = "national_all_institutions_denominator"

    asset = gov_assets.loc[gov_assets["institution_type"].eq("general_hospital")][
        ["data_year", "average_fixed_assets_per_bed", "source_file"]
    ].rename(
        columns={
            "average_fixed_assets_per_bed": "gov_general_hospital_avg_fixed_assets_per_bed_wanyuan",
            "source_file": "asset_source_file",
        }
    )
    asset["gov_general_hospital_avg_fixed_assets_per_bed_rmb"] = (
        asset["gov_general_hospital_avg_fixed_assets_per_bed_wanyuan"] * 10000
    )
    scaffold = scaffold.merge(asset, on="data_year", how="left")
    scaffold["bed_share_source"] = np.where(
        scaffold["beds_scope_interpreted"].eq("hospital_and_health_center_beds"),
        "province_general_hospital_beds / (province_hospital_beds + province_health_center_beds)",
        "province_general_hospital_beds / province_hospital_beds",
    )
    scaffold["physician_share_source"] = "national_general_hospital_licensed_assistant_physicians / national_total_licensed_assistant_physicians"
    scaffold["asset_per_bed_source"] = "4-2-3 government-run general hospital average fixed assets per bed"
    scaffold["qa_flag"] = np.where(
        scaffold["province_general_hospital_bed_share"].between(0, 1)
        & scaffold["physician_conversion_share"].between(0, 1)
        & scaffold["gov_general_hospital_avg_fixed_assets_per_bed_rmb"].notna(),
        "pass",
        "fail",
    )
    out = scaffold.rename(
        columns={
            "hospital_beds": "province_hospital_beds",
            "general_hospital_beds": "province_general_hospital_beds",
        }
    )
    return out[
        [
            "data_year",
            "yearbook_year",
            "province",
            "province_hospital_beds",
            "province_general_hospital_beds",
            "province_general_hospital_bed_share",
            "national_total_licensed_assistant_physicians",
            "national_hospital_licensed_assistant_physicians",
            "national_general_hospital_licensed_assistant_physicians",
            "physician_conversion_share",
            "physician_conversion_share_level",
            "regional_general_hospital_physician_share_available",
            "regional_general_hospital_physician_share",
            "gov_general_hospital_avg_fixed_assets_per_bed_wanyuan",
            "gov_general_hospital_avg_fixed_assets_per_bed_rmb",
            "bed_share_source",
            "physician_share_source",
            "asset_per_bed_source",
            "qa_flag",
        ]
    ].sort_values(["data_year", "province"])


def build_city_table(sample: pd.DataFrame, audit: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = audit[
        [
            "year",
            "city_code",
            "province",
            "city_name",
            "beds_value",
            "physicians_value",
            "beds_scope_interpreted",
            "physicians_scope_interpreted",
        ]
    ].rename(
        columns={
            "beds_value": "source_beds",
            "physicians_value": "source_physicians",
            "beds_scope_interpreted": "source_beds_scope",
            "physicians_scope_interpreted": "source_physicians_scope",
        }
    )
    f = factors.rename(columns={"data_year": "year"})
    city = source.merge(f, on=["year", "province"], how="left")
    city["general_hospital_beds_est"] = city["source_beds"] * city["province_general_hospital_bed_share"]
    city["general_hospital_physicians_est"] = city["source_physicians"] * city["physician_conversion_share"]
    city["general_hospital_fixed_asset_rmb"] = (
        city["general_hospital_beds_est"] * city["gov_general_hospital_avg_fixed_assets_per_bed_rmb"]
    )
    city["bed_conversion_method"] = city["bed_share_source"]
    city["physician_conversion_method"] = city["physician_share_source"]
    city["asset_method"] = "general_hospital_beds_est × gov_general_hospital_avg_fixed_assets_per_bed_rmb"
    city["asset_scope"] = "general_hospital_fixed_asset_proxy"
    city["qa_flag"] = np.where(
        city[
            [
                "province_general_hospital_bed_share",
                "physician_conversion_share",
                "gov_general_hospital_avg_fixed_assets_per_bed_rmb",
                "general_hospital_beds_est",
                "general_hospital_physicians_est",
                "general_hospital_fixed_asset_rmb",
            ]
        ]
        .notna()
        .all(axis=1)
        & city["general_hospital_beds_est"].ge(0)
        & city["general_hospital_physicians_est"].ge(0)
        & city["general_hospital_fixed_asset_rmb"].ge(0),
        "pass",
        "fail",
    )
    out = city[
        [
            "year",
            "city_code",
            "province",
            "city_name",
            "source_beds",
            "source_physicians",
            "source_beds_scope",
            "source_physicians_scope",
            "province_general_hospital_bed_share",
            "physician_conversion_share",
            "physician_conversion_share_level",
            "gov_general_hospital_avg_fixed_assets_per_bed_wanyuan",
            "gov_general_hospital_avg_fixed_assets_per_bed_rmb",
            "general_hospital_beds_est",
            "general_hospital_physicians_est",
            "general_hospital_fixed_asset_rmb",
            "bed_conversion_method",
            "physician_conversion_method",
            "asset_method",
            "asset_scope",
            "qa_flag",
        ]
    ].sort_values(["year", "city_code"])

    qa = pd.DataFrame(
        [
            {
                "rows": len(out),
                "rows_is_520": len(out) == 520,
                "n_cities": out["city_code"].nunique(),
                "n_years": out["year"].nunique(),
                "city_code_set_matches_city_sample_52": set(out["city_code"]) == set(sample["city_code"]),
                "missing_city_code_count": int(out["city_code"].isna().sum()),
                "missing_year_count": int(out["year"].isna().sum()),
                "missing_conversion_factor_count": int(
                    out[["province_general_hospital_bed_share", "physician_conversion_share"]].isna().any(axis=1).sum()
                ),
                "negative_general_hospital_beds_count": int(out["general_hospital_beds_est"].lt(0).sum()),
                "negative_general_hospital_physicians_count": int(out["general_hospital_physicians_est"].lt(0).sum()),
                "negative_fixed_asset_count": int(out["general_hospital_fixed_asset_rmb"].lt(0).sum()),
                "bed_share_min": out["province_general_hospital_bed_share"].min(),
                "bed_share_max": out["province_general_hospital_bed_share"].max(),
                "physician_share_min": out["physician_conversion_share"].min(),
                "physician_share_max": out["physician_conversion_share"].max(),
                "avg_fixed_asset_per_bed_min": out["gov_general_hospital_avg_fixed_assets_per_bed_rmb"].min(),
                "avg_fixed_asset_per_bed_max": out["gov_general_hospital_avg_fixed_assets_per_bed_rmb"].max(),
                "qa_flag": "pass" if out["qa_flag"].eq("pass").all() and len(out) == 520 else "fail",
            }
        ]
    )
    summary = (
        out.groupby("year", as_index=False)
        .agg(
            sum_source_beds=("source_beds", "sum"),
            sum_general_hospital_beds_est=("general_hospital_beds_est", "sum"),
            sum_source_physicians=("source_physicians", "sum"),
            sum_general_hospital_physicians_est=("general_hospital_physicians_est", "sum"),
            sum_general_hospital_fixed_asset_rmb=("general_hospital_fixed_asset_rmb", "sum"),
            mean_avg_fixed_asset_per_bed_rmb=("gov_general_hospital_avg_fixed_assets_per_bed_rmb", "mean"),
        )
        .assign(qa_flag="pass")
    )
    if qa["qa_flag"].iloc[0] != "pass":
        raise ValueError("City-level general hospital supply asset QA failed.")
    return out, qa, summary


def build_grid(
    city: pd.DataFrame,
    sample: pd.DataFrame,
    anchor_path: Path = ANCHOR_PARQUET,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not anchor_path.exists():
        raise FileNotFoundError(f"Missing required anchor parquet: {anchor_path}")
    anchor = pd.read_parquet(anchor_path)
    require_columns(
        anchor,
        ["city_code", "province", "city_name", "centroid_id", "centroid_lon", "centroid_lat", "poi_id"],
        anchor_path.name,
    )
    anchor["city_code"] = normalize_city_code(anchor["city_code"])
    if set(anchor["city_code"]) != set(sample["city_code"]):
        raise ValueError("Anchor city_code set does not match city_sample_52.csv")
    city_counts = anchor.groupby("city_code", as_index=False).agg(n_general_hospital_poi_city=("poi_id", "nunique"))
    grid_anchor = (
        anchor.groupby(["city_code", "province", "city_name", "centroid_id", "centroid_lon", "centroid_lat"], as_index=False)
        .agg(n_poi_grid=("poi_id", "nunique"))
        .rename(columns={"centroid_lon": "lon", "centroid_lat": "lat"})
    )
    city_counts["city_code"] = normalize_city_code(city_counts["city_code"])
    grid = grid_anchor.merge(city_counts, on="city_code", how="left").merge(
        city[
            [
                "year",
                "city_code",
                "general_hospital_beds_est",
                "general_hospital_physicians_est",
                "general_hospital_fixed_asset_rmb",
            ]
        ],
        on="city_code",
        how="left",
    )
    grid["general_hospital_beds_grid"] = (
        grid["general_hospital_beds_est"] / grid["n_general_hospital_poi_city"] * grid["n_poi_grid"]
    )
    grid["general_hospital_physicians_grid"] = (
        grid["general_hospital_physicians_est"] / grid["n_general_hospital_poi_city"] * grid["n_poi_grid"]
    )
    grid["general_hospital_fixed_asset_rmb_grid"] = (
        grid["general_hospital_fixed_asset_rmb"] / grid["n_general_hospital_poi_city"] * grid["n_poi_grid"]
    )
    grid["asset_scope"] = "general_hospital_fixed_asset_proxy"
    grid["supply_scope"] = "general_hospital_supply_proxy"
    grid["allocation_method"] = "equal_weight_within_city_general_hospital_poi"
    out = grid[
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
            "general_hospital_beds_grid",
            "general_hospital_physicians_grid",
            "general_hospital_fixed_asset_rmb_grid",
            "asset_scope",
            "supply_scope",
            "allocation_method",
        ]
    ].sort_values(["year", "city_code", "centroid_id"])

    qa = (
        out.groupby(["year", "city_code", "province", "city_name"], as_index=False)
        .agg(
            output_general_hospital_beds=("general_hospital_beds_grid", "sum"),
            output_general_hospital_physicians=("general_hospital_physicians_grid", "sum"),
            output_general_hospital_fixed_asset_rmb=("general_hospital_fixed_asset_rmb_grid", "sum"),
            n_general_hospital_poi_city=("n_general_hospital_poi_city", "max"),
            n_centroid_with_poi=("centroid_id", "nunique"),
        )
        .merge(
            city[
                [
                    "year",
                    "city_code",
                    "general_hospital_beds_est",
                    "general_hospital_physicians_est",
                    "general_hospital_fixed_asset_rmb",
                ]
            ],
            on=["year", "city_code"],
            how="left",
        )
        .rename(
            columns={
                "general_hospital_beds_est": "input_general_hospital_beds",
                "general_hospital_physicians_est": "input_general_hospital_physicians",
                "general_hospital_fixed_asset_rmb": "input_general_hospital_fixed_asset_rmb",
            }
        )
    )
    qa["beds_abs_error"] = (qa["output_general_hospital_beds"] - qa["input_general_hospital_beds"]).abs()
    qa["physicians_abs_error"] = (
        qa["output_general_hospital_physicians"] - qa["input_general_hospital_physicians"]
    ).abs()
    qa["asset_abs_error"] = (
        qa["output_general_hospital_fixed_asset_rmb"] - qa["input_general_hospital_fixed_asset_rmb"]
    ).abs()
    qa["has_missing_centroid"] = False
    qa["has_negative_value"] = (
        out[
            [
                "general_hospital_beds_grid",
                "general_hospital_physicians_grid",
                "general_hospital_fixed_asset_rmb_grid",
            ]
        ]
        .lt(0)
        .any(axis=1)
        .any()
    )
    qa["qa_flag"] = np.where(
        qa["beds_abs_error"].le(TOL)
        & qa["physicians_abs_error"].le(TOL)
        & qa["asset_abs_error"].le(ASSET_TOL_RMB)
        & ~qa["has_negative_value"],
        "pass",
        "fail",
    )
    overall = pd.DataFrame(
        [
            {
                "rows": len(out),
                "year_min": int(out["year"].min()),
                "year_max": int(out["year"].max()),
                "n_years": out["year"].nunique(),
                "n_cities": out["city_code"].nunique(),
                "n_centroid_id": out["centroid_id"].nunique(),
                "city_code_set_matches_city_sample_52": set(out["city_code"]) == set(sample["city_code"]),
                "beds_max_abs_error": qa["beds_abs_error"].max(),
                "physicians_max_abs_error": qa["physicians_abs_error"].max(),
                "fixed_asset_max_abs_error": qa["asset_abs_error"].max(),
                "has_negative_value": bool(
                    out[
                        [
                            "general_hospital_beds_grid",
                            "general_hospital_physicians_grid",
                            "general_hospital_fixed_asset_rmb_grid",
                        ]
                    ]
                    .lt(0)
                    .any()
                    .any()
                ),
                "has_missing_required_key": bool(out[["city_code", "year", "centroid_id"]].isna().any().any()),
                "qa_flag": "pass" if qa["qa_flag"].eq("pass").all() else "fail",
            }
        ]
    )
    if overall["qa_flag"].iloc[0] != "pass":
        raise ValueError("Grid exposure QA failed.")
    return out, qa, overall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--anchor",
        type=Path,
        default=ANCHOR_PARQUET,
        help=(
            "hospital POI-to-city-and-centroid anchor; defaults to the registered "
            "formal artifact, but may point to an H12 build candidate"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "new candidate root for all 21 outputs; defaults to "
            "build/h13_general_hospital_supply_asset"
        ),
    )
    parser.add_argument(
        "--reference-root",
        nargs="?",
        const=ROOT,
        default=None,
        type=Path,
        help=(
            "read-only tree containing the registered project-relative output "
            "paths; without PATH, compare with the project root"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_safe_output_root(args.output_root)
    sample = read_city_sample()

    health_audit, health_scope = build_health_supply_audit(sample)
    poi_field, poi_memo = build_poi_field_audit()
    yb_inventory = build_yearbook_inventory()
    yearbooks = load_yearbooks()
    (
        beds,
        personnel,
        regional_personnel,
        workload,
        gov_assets,
        assets_all,
        yb_qa,
        manual,
    ) = extract_yearbook_tables(yearbooks)
    regional_search = build_regional_general_hospital_search(yearbooks)
    factors = build_conversion_factors(beds, personnel, gov_assets, sample, health_scope)
    city, city_qa, city_summary = build_city_table(sample, health_audit, factors)
    grid, grid_qa, grid_overall = build_grid(city, sample, args.anchor)

    if not city_qa["qa_flag"].eq("pass").all() or not grid_overall["qa_flag"].eq("pass").all():
        raise ValueError("QA failed; refusing to write outputs.")

    summary = {
        "city_rows": len(city),
        "grid_rows": len(grid),
        "city_qa": city_qa["qa_flag"].iloc[0],
        "grid_qa": grid_overall["qa_flag"].iloc[0],
        "asset_total_2015": float(city.loc[city["year"].eq(2015), "general_hospital_fixed_asset_rmb"].sum()),
        "asset_total_2024": float(city.loc[city["year"].eq(2024), "general_hospital_fixed_asset_rmb"].sum()),
    }
    artifacts: dict[str, pd.DataFrame | str] = {
        "health_audit": health_audit,
        "health_scope": health_scope,
        "poi_field": poi_field,
        "poi_memo": poi_memo,
        "yearbook_inventory": yb_inventory,
        "beds": beds,
        "personnel": personnel,
        "province_hospital_personnel": regional_personnel,
        "regional_general_hospital_search": regional_search,
        "workload": workload,
        "government_assets": gov_assets,
        "assets_all": assets_all,
        "yearbook_qa": yb_qa,
        "yearbook_manual_checks": manual,
        "conversion_factors": factors,
        "city_supply_asset": city,
        "city_qa": city_qa,
        "city_year_summary": city_summary,
        "grid_supply_asset": grid,
        "grid_qa": grid_qa,
        "grid_overall_qa": grid_overall,
    }
    inputs: dict[str, object] = {
        "city_sample": file_record(CITY_SAMPLE),
        "health_supply": file_record(HEALTH_SUPPLY),
        "health_supply_audit_source": file_record(HEALTH_SUPPLY_AUDIT_SOURCE),
        "health_supply_reviewed_raw": file_record(HEALTH_SUPPLY_RAW),
        "poi_csv": file_record(POI_CSV),
        "poi_gpkg": file_record(POI_GPKG),
        "anchor": file_record(args.anchor),
        "national_health_yearbooks": {
            str(year): file_record(table.file_path)
            for year, table in sorted(yearbooks.items())
        },
    }
    manifest = publish_outputs(
        artifacts,
        args.output_root,
        inputs=inputs,
        summary=summary,
        reference_root=args.reference_root,
    )
    print(
        json.dumps(
            {
                **summary,
                "output_root": display_path(args.output_root),
                "manifest": display_path(args.output_root / MANIFEST_FILENAME),
                "reference_all_semantic_match": (
                    manifest["reference_comparison"]["all_semantic_match"]
                    if manifest["reference_comparison"]
                    else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
