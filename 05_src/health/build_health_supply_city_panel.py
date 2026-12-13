#!/usr/bin/env python3
"""Build the formal 52-city health-supply panel from reviewed source rows.

The source rows retain the yearbook references and any municipal corrections.
OCR reconciliation records differences from the initial extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REVIEWED_RAW = ROOT / "02_extract/health_supply_raw.csv"
DEFAULT_INITIAL_OCR = (
    ROOT / "02_extract/city_yearbook_tables/health_supply_city_year_raw.csv"
)
DEFAULT_CITY_SAMPLE = ROOT / "03_clean/scope/city_sample_52.csv"
DEFAULT_OUTPUT_DIR = ROOT / "build/health_supply_city_panel"
PROTECTED_OUTPUT_ROOTS = [
    ROOT / "01_raw",
    ROOT / "02_extract",
    ROOT / "03_clean",
    ROOT / "04_model",
    ROOT / "06_results",
    ROOT / "release",
]

EXPECTED_CITY_COUNT = 52
EXPECTED_YEARS = tuple(range(2015, 2025))
ALLOWED_REVIEW_STAGES = {
    "verified_municipal_table",
    "rechecked_600dpi_direct",
    "manual_official_yearbook_user_provided",
}

FORMAL_COLUMNS = [
    "city_name",
    "city_code",
    "data_year",
    "beds_indicator_name",
    "physicians_indicator_name",
    "beds_source_file",
    "beds_source_table",
    "beds_source_page",
    "physicians_source_file",
    "physicians_source_table",
    "physicians_source_page",
    "beds",
    "physicians",
    "notes",
    "status_beds",
    "status_physicians",
]

REVIEWED_REQUIRED = [
    "city_name",
    "city_code",
    "data_year",
    "beds_indicator_name",
    "physicians_indicator_name",
    "source_file",
    "source_table",
    "source_page",
    "beds_raw",
    "physicians_raw",
    "notes",
    "extraction_stage",
]

INITIAL_OCR_REQUIRED = [
    "source_file",
    "data_year",
    "page_no",
    "city_name_cn",
    "hospital_beds_raw",
    "doctor_count_raw",
]


def require_columns(
    frame: pd.DataFrame, required: Iterable[str], label: str
) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def normalize_city_code(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return f"<external>/{resolved.name}"


def file_record(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": display_path(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def ensure_safe_output_dir(output_dir: Path) -> None:
    resolved = output_dir.resolve()
    for protected in PROTECTED_OUTPUT_ROOTS:
        protected_resolved = protected.resolve()
        if resolved == protected_resolved or protected_resolved in resolved.parents:
            raise ValueError(
                f"refusing to write H10 candidate under protected directory: {protected.name}"
            )


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(
        {"1", "true", "yes", "y"}
    )


def read_city_sample(path: Path) -> pd.DataFrame:
    sample = pd.read_csv(path, dtype=str)
    require_columns(sample, ["city_code", "city_name"], str(path))
    sample["city_code"] = normalize_city_code(sample["city_code"])

    failures: list[str] = []
    if len(sample) != EXPECTED_CITY_COUNT:
        failures.append(f"row_count={len(sample)}")
    if sample["city_code"].duplicated().any():
        failures.append("duplicate_city_code")
    if sample["city_name"].duplicated().any():
        failures.append("duplicate_city_name")
    if sample["city_name"].astype(str).str.contains("三沙", na=False).any():
        failures.append("contains_sansha")
    if "sample_included" in sample and not truthy(sample["sample_included"]).all():
        failures.append("sample_included_not_all_true")
    if failures:
        raise ValueError("city sample preflight failed: " + "; ".join(failures))

    return sample[["city_code", "city_name"]].copy()


def read_reviewed_raw(path: Path, sample: pd.DataFrame) -> pd.DataFrame:
    reviewed = pd.read_csv(path, dtype={"city_code": str})
    require_columns(reviewed, REVIEWED_REQUIRED, str(path))
    reviewed["city_code"] = normalize_city_code(reviewed["city_code"])
    reviewed["data_year"] = pd.to_numeric(
        reviewed["data_year"], errors="raise"
    ).astype(int)
    for column in ["beds_raw", "physicians_raw", "source_page"]:
        reviewed[column] = pd.to_numeric(reviewed[column], errors="coerce")

    if reviewed.duplicated(["city_code", "data_year"]).any():
        duplicate = reviewed.loc[
            reviewed.duplicated(["city_code", "data_year"], keep=False),
            ["city_code", "data_year"],
        ].head(5)
        raise ValueError(
            "reviewed raw contains duplicate city-year keys: "
            + duplicate.to_dict("records").__repr__()
        )

    retained = reviewed[reviewed["city_code"].isin(sample["city_code"])].copy()
    expected_keys = pd.MultiIndex.from_product(
        [sorted(sample["city_code"]), EXPECTED_YEARS],
        names=["city_code", "data_year"],
    )
    actual_keys = pd.MultiIndex.from_frame(retained[["city_code", "data_year"]])
    missing_keys = expected_keys.difference(actual_keys)
    extra_keys = actual_keys.difference(expected_keys)
    if len(missing_keys) or len(extra_keys):
        raise ValueError(
            "reviewed raw key set is not the complete 52 x 10 panel: "
            f"missing={list(missing_keys[:5])}; extra={list(extra_keys[:5])}"
        )

    name_map = sample.set_index("city_code")["city_name"]
    expected_names = retained["city_code"].map(name_map)
    bad_names = retained["city_name"].astype(str).ne(expected_names.astype(str))
    if bad_names.any():
        raise ValueError(
            "reviewed raw city names conflict with city_sample_52.csv: "
            + retained.loc[bad_names, ["city_code", "city_name"]]
            .head(5)
            .to_dict("records")
            .__repr__()
        )

    for column in ["beds_raw", "physicians_raw"]:
        if retained[column].isna().any() or retained[column].le(0).any():
            raise ValueError(
                f"reviewed raw {column} must be complete and positive for all retained keys"
            )
    for column in [
        "beds_indicator_name",
        "physicians_indicator_name",
        "source_file",
        "source_table",
        "extraction_stage",
    ]:
        missing = retained[column].isna() | retained[column].astype(str).str.strip().eq("")
        if missing.any():
            raise ValueError(f"reviewed raw {column} has blank retained values")

    retained["extraction_stage"] = retained["extraction_stage"].str.strip()
    stages = set(retained["extraction_stage"])
    unknown_stages = sorted(stages.difference(ALLOWED_REVIEW_STAGES))
    if unknown_stages:
        raise ValueError(
            "reviewed raw contains unregistered extraction_stage values: "
            f"{unknown_stages}"
        )
    return retained.sort_values(["data_year", "city_code"]).reset_index(drop=True)


def build_formal_panel(reviewed: pd.DataFrame) -> pd.DataFrame:
    panel = pd.DataFrame(
        {
            "city_name": reviewed["city_name"],
            "city_code": reviewed["city_code"],
            "data_year": reviewed["data_year"],
            "beds_indicator_name": reviewed["beds_indicator_name"],
            "physicians_indicator_name": reviewed["physicians_indicator_name"],
            "beds_source_file": reviewed["source_file"],
            "beds_source_table": reviewed["source_table"],
            "beds_source_page": reviewed["source_page"],
            "physicians_source_file": reviewed["source_file"],
            "physicians_source_table": reviewed["source_table"],
            "physicians_source_page": reviewed["source_page"],
            "beds": reviewed["beds_raw"],
            "physicians": reviewed["physicians_raw"],
            "notes": reviewed["notes"],
            "status_beds": "ok",
            "status_physicians": "ok",
        }
    )
    panel = panel[FORMAL_COLUMNS].sort_values(
        ["data_year", "city_code"]
    ).reset_index(drop=True)
    if len(panel) != EXPECTED_CITY_COUNT * len(EXPECTED_YEARS):
        raise AssertionError("internal error: formal panel row count changed")
    return panel


def read_initial_ocr(path: Path, sample: pd.DataFrame) -> pd.DataFrame:
    initial = pd.read_csv(path)
    require_columns(initial, INITIAL_OCR_REQUIRED, str(path))
    initial["data_year"] = pd.to_numeric(
        initial["data_year"], errors="raise"
    ).astype(int)
    for column in ["page_no", "hospital_beds_raw", "doctor_count_raw"]:
        initial[column] = pd.to_numeric(initial[column], errors="coerce")

    name_to_code = sample.set_index("city_name")["city_code"]
    initial["city_code"] = initial["city_name_cn"].map(name_to_code)
    initial = initial[initial["city_code"].notna()].copy()
    initial["city_code"] = normalize_city_code(initial["city_code"])
    if initial.duplicated(["city_code", "data_year"]).any():
        raise ValueError("initial OCR contains duplicate retained city-year keys")
    return initial.sort_values(["data_year", "city_code"]).reset_index(drop=True)


def value_change_type(initial: pd.Series, reviewed: pd.Series) -> pd.Series:
    initial_num = pd.to_numeric(initial, errors="coerce")
    reviewed_num = pd.to_numeric(reviewed, errors="coerce")
    return pd.Series(
        np.select(
            [initial_num.isna(), initial_num.eq(reviewed_num)],
            ["added_from_missing_initial_ocr", "unchanged"],
            default="value_changed_after_review",
        ),
        index=reviewed.index,
        dtype="object",
    )


def build_reconciliation(
    reviewed: pd.DataFrame, initial: pd.DataFrame
) -> pd.DataFrame:
    initial_keep = initial[
        [
            "city_code",
            "data_year",
            "source_file",
            "page_no",
            "hospital_beds_raw",
            "doctor_count_raw",
        ]
    ].rename(
        columns={
            "source_file": "initial_ocr_source_pdf",
            "page_no": "initial_ocr_source_page",
            "hospital_beds_raw": "initial_ocr_beds",
            "doctor_count_raw": "initial_ocr_physicians",
        }
    )
    merged = reviewed.merge(
        initial_keep,
        on=["city_code", "data_year"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    merged["initial_ocr_row_present"] = merged["_merge"].eq("both")
    merged["beds_change_type"] = value_change_type(
        merged["initial_ocr_beds"], merged["beds_raw"]
    )
    merged["physicians_change_type"] = value_change_type(
        merged["initial_ocr_physicians"], merged["physicians_raw"]
    )
    missing_row = ~merged["initial_ocr_row_present"]
    merged.loc[missing_row, "beds_change_type"] = "initial_ocr_row_missing"
    merged.loc[missing_row, "physicians_change_type"] = "initial_ocr_row_missing"
    merged["any_value_change"] = (
        merged["beds_change_type"].ne("unchanged")
        | merged["physicians_change_type"].ne("unchanged")
    )
    merged["review_reason"] = np.where(
        merged["any_value_change"],
        "review_reason_not_recorded",
        "not_applicable_no_value_change",
    )

    verified = merged["extraction_stage"].eq("verified_municipal_table")
    if merged.loc[verified, "notes"].fillna("").str.strip().eq("").any():
        raise ValueError("Municipal source corrections require a documented reason")
    merged.loc[verified, "review_reason"] = merged.loc[verified, "notes"]

    reconciliation = pd.DataFrame(
        {
            "city_code": merged["city_code"],
            "city_name": merged["city_name"],
            "data_year": merged["data_year"],
            "initial_ocr_row_present": merged["initial_ocr_row_present"],
            "initial_ocr_source_pdf": merged["initial_ocr_source_pdf"],
            "initial_ocr_source_page": merged["initial_ocr_source_page"],
            "initial_ocr_beds": merged["initial_ocr_beds"],
            "reviewed_beds": merged["beds_raw"],
            "beds_change_type": merged["beds_change_type"],
            "initial_ocr_physicians": merged["initial_ocr_physicians"],
            "reviewed_physicians": merged["physicians_raw"],
            "physicians_change_type": merged["physicians_change_type"],
            "reviewed_source_pdf": merged["source_file"],
            "reviewed_source_page": merged["source_page"],
            "review_notes": merged["notes"],
            "extraction_stage": merged["extraction_stage"],
            "any_value_change": merged["any_value_change"],
            "review_reason": merged["review_reason"],
        }
    )
    return reconciliation.sort_values(
        ["data_year", "city_code"]
    ).reset_index(drop=True)


def compare_reference(panel: pd.DataFrame, reference_path: Path) -> dict[str, object]:
    reference = pd.read_csv(reference_path, dtype={"city_code": str})
    require_columns(reference, FORMAL_COLUMNS, str(reference_path))
    reference = reference[FORMAL_COLUMNS].copy()
    reference["city_code"] = normalize_city_code(reference["city_code"])
    reference["data_year"] = pd.to_numeric(
        reference["data_year"], errors="raise"
    ).astype(int)
    reference = reference.sort_values(["data_year", "city_code"]).reset_index(
        drop=True
    )

    if panel.shape != reference.shape:
        raise ValueError(
            f"reference shape mismatch: built={panel.shape}, reference={reference.shape}"
        )
    if not panel[["city_code", "data_year"]].equals(
        reference[["city_code", "data_year"]]
    ):
        raise ValueError("reference city-year key order or set differs from built panel")

    numeric_columns = {
        "data_year",
        "beds_source_page",
        "physicians_source_page",
        "beds",
        "physicians",
    }
    mismatch_counts: dict[str, int] = {}
    for column in FORMAL_COLUMNS:
        if column in numeric_columns:
            left = pd.to_numeric(panel[column], errors="coerce")
            right = pd.to_numeric(reference[column], errors="coerce")
            equal = left.eq(right) | (left.isna() & right.isna())
        else:
            left = panel[column].fillna("<NA>").astype(str)
            right = reference[column].fillna("<NA>").astype(str)
            equal = left.eq(right)
        if not equal.all():
            mismatch_counts[column] = int((~equal).sum())
    if mismatch_counts:
        raise ValueError(
            "reference field mismatch: "
            + ", ".join(
                f"{column}={count}" for column, count in mismatch_counts.items()
            )
        )
    return {
        "reference_path": str(reference_path),
        "reference_rows": len(reference),
        "all_fields_match": True,
    }


def build_summary(
    reviewed: pd.DataFrame,
    panel: pd.DataFrame,
    reconciliation: pd.DataFrame,
    reference_result: dict[str, object] | None,
) -> dict[str, object]:
    return {
        "contract": "reviewed_structured_source_to_formal_panel_not_pdf_ocr",
        "rows": len(panel),
        "cities": int(panel["city_code"].nunique()),
        "years": sorted(panel["data_year"].astype(int).unique().tolist()),
        "review_stage_counts": {
            str(key): int(value)
            for key, value in reviewed["extraction_stage"].value_counts().items()
        },
        "initial_ocr_rows_missing": int(
            (~reconciliation["initial_ocr_row_present"]).sum()
        ),
        "beds_change_counts": {
            str(key): int(value)
            for key, value in reconciliation["beds_change_type"].value_counts().items()
        },
        "physicians_change_counts": {
            str(key): int(value)
            for key, value in reconciliation[
                "physicians_change_type"
            ].value_counts().items()
        },
        "rows_with_any_initial_ocr_value_change": int(
            reconciliation["any_value_change"].sum()
        ),
        "undocumented_review_reason_rows": int(
            reconciliation["review_reason"]
            .eq("review_reason_not_recorded")
            .sum()
        ),
        "reference_validation": reference_result,
    }


def write_outputs(
    output_dir: Path,
    panel: pd.DataFrame,
    reconciliation: pd.DataFrame,
    summary: dict[str, object],
    replace: bool,
) -> dict[str, Path]:
    ensure_safe_output_dir(output_dir)
    paths = {
        "panel": output_dir / "health_supply_2015_2024.csv",
        "reconciliation": output_dir / "ocr_to_reviewed_reconciliation.csv",
        "qa": output_dir / "build_health_supply_city_panel_qa.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not replace:
        raise FileExistsError(
            "refusing to overwrite existing outputs; pass --replace: "
            + "; ".join(existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(paths["panel"], index=False, encoding="utf-8-sig", lineterminator="\n")
    reconciliation.to_csv(
        paths["reconciliation"],
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
    )
    summary["outputs"] = {
        "panel": file_record(paths["panel"]),
        "reconciliation": file_record(paths["reconciliation"]),
    }
    paths["qa"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return paths


def run(
    reviewed_raw_path: Path,
    initial_ocr_path: Path,
    city_sample_path: Path,
    output_dir: Path,
    reference_path: Path | None,
    replace: bool = False,
) -> tuple[dict[str, Path], dict[str, object]]:
    sample = read_city_sample(city_sample_path)
    reviewed = read_reviewed_raw(reviewed_raw_path, sample)
    panel = build_formal_panel(reviewed)
    initial = read_initial_ocr(initial_ocr_path, sample)
    reconciliation = build_reconciliation(reviewed, initial)
    reference_result = (
        compare_reference(panel, reference_path) if reference_path else None
    )
    summary = build_summary(reviewed, panel, reconciliation, reference_result)
    summary["inputs"] = {
        "reviewed_raw": file_record(reviewed_raw_path),
        "initial_ocr": file_record(initial_ocr_path),
        "city_sample": file_record(city_sample_path),
    }
    if reference_path:
        summary["inputs"]["reference"] = file_record(reference_path)
    paths = write_outputs(output_dir, panel, reconciliation, summary, replace)
    return paths, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed-raw", type=Path, default=DEFAULT_REVIEWED_RAW)
    parser.add_argument("--initial-ocr", type=Path, default=DEFAULT_INITIAL_OCR)
    parser.add_argument("--city-sample", type=Path, default=DEFAULT_CITY_SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional formal CSV to compare field by field before writing outputs.",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace only the three registered files in --output-dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths, summary = run(
        reviewed_raw_path=args.reviewed_raw,
        initial_ocr_path=args.initial_ocr,
        city_sample_path=args.city_sample,
        output_dir=args.output_dir,
        reference_path=args.reference,
        replace=args.replace,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for label, path in paths.items():
        print(f"{label}={path}")


if __name__ == "__main__":
    main()
