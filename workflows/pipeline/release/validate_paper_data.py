#!/usr/bin/env python3
"""Validate a paper-data release without changing the package or workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import PAPER_DATA_DIR  # noqa: E402


CHECKSUM_LINE = re.compile(r"^([0-9a-f]{64})  ([^\r\n]+)$")
CHECKSUM_FILE = "metadata/SHA256SUMS.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=PAPER_DATA_DIR,
        help="Paper-data directory to validate.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON report path. No file is written when omitted.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_close(left: pd.Series, right: pd.Series, tolerance: float = 1e-10) -> bool:
    scale = np.maximum(np.maximum(np.abs(left), np.abs(right)), 1.0)
    return bool(np.max(np.abs(left - right) / scale) < tolerance)


def is_safe_package_path(value: object) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return (
        not path.is_absolute()
        and value == path.as_posix()
        and "." not in path.parts
        and ".." not in path.parts
    )


def read_checksum_manifest(
    path: Path,
) -> tuple[dict[str, str], dict[str, bool]]:
    entries: dict[str, str] = {}
    flags = {
        "checksum_manifest_format_valid": True,
        "checksum_manifest_paths_unique": True,
        "checksum_manifest_paths_safe": True,
    }
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        flags["checksum_manifest_format_valid"] = False
    for line in lines:
        match = CHECKSUM_LINE.fullmatch(line)
        if match is None:
            flags["checksum_manifest_format_valid"] = False
            continue
        digest, relative = match.groups()
        if relative in entries:
            flags["checksum_manifest_paths_unique"] = False
            continue
        if not is_safe_package_path(relative):
            flags["checksum_manifest_paths_safe"] = False
            continue
        entries[relative] = digest
    return entries, flags


def actual_package_files(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() != CHECKSUM_FILE
    }


def read_table(path: Path, *, columns_only: bool = False) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, nrows=0 if columns_only else None)


def contains_local_absolute_path(frame: pd.DataFrame) -> bool:
    pattern = re.compile(r"(?:^|[\s|;])/(?:Users|Volumes|private|opt)/")
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        if frame[column].dropna().astype(str).str.contains(pattern).any():
            return True
    return False


def validate(root: Path) -> dict[str, object]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    checks: dict[str, bool] = {}

    manifest = pd.read_csv(root / "metadata/table_manifest.csv")
    manifest_paths = manifest["package_file"].astype(str)
    checks["manifest_paths_unique"] = bool(manifest_paths.is_unique)
    checks["manifest_paths_safe"] = bool(manifest_paths.map(is_safe_package_path).all())
    safe_manifest_paths = [
        relative for relative in manifest_paths if is_safe_package_path(relative)
    ]
    checks["manifest_files_exist"] = (
        len(safe_manifest_paths) == len(manifest)
        and all((root / relative).is_file() for relative in safe_manifest_paths)
    )
    checks["manifest_files_not_symlinks"] = (
        len(safe_manifest_paths) == len(manifest)
        and all(not (root / relative).is_symlink() for relative in safe_manifest_paths)
    )
    checks["manifest_hashes_match"] = (
        len(safe_manifest_paths) == len(manifest)
        and all(
            (root / row.package_file).is_file()
            and sha256(root / row.package_file) == row.sha256
            for row in manifest.itertuples(index=False)
            if is_safe_package_path(row.package_file)
        )
    )

    checksum_path = root / CHECKSUM_FILE
    checksums, checksum_flags = read_checksum_manifest(checksum_path)
    checks.update(checksum_flags)
    actual_files = actual_package_files(root)
    listed_files = set(checksums)
    checks["package_checksum_list_exhaustive"] = listed_files == actual_files
    checks["package_checksum_files_not_symlinks"] = all(
        not (root / relative).is_symlink() for relative in listed_files
    )
    checks["package_checksums_match"] = all(
        (root / relative).is_file()
        and not (root / relative).is_symlink()
        and sha256(root / relative) == digest
        for relative, digest in checksums.items()
    )
    checks["package_contains_no_symlinks"] = not any(
        path.is_symlink() for path in root.rglob("*")
    )

    version_info = json.loads(
        (root / "metadata/package_version.json").read_text(encoding="utf-8")
    )
    if version_info.get("metadata_schema_version") == 2:
        dictionary_path = root / "metadata/variable_dictionary.csv"
        dictionary = pd.read_csv(dictionary_path, keep_default_na=False)
        required_dictionary_columns = [
            "variable",
            "description",
            "semantic_type",
            "unit_or_scale",
            "logical_dtype",
            "unit_source",
            "observed_storage_types",
            "tables",
            "notes",
        ]
        columns_exact = list(dictionary.columns) == required_dictionary_columns
        checks["variable_dictionary_columns_exact"] = columns_exact
        checks["variable_dictionary_variables_unique"] = bool(
            columns_exact and dictionary["variable"].is_unique
        )

        expected_uses: dict[str, set[str]] = {}
        source_map = pd.read_csv(root / "metadata/source_to_table_map.csv")
        tables_portable = not (
            contains_local_absolute_path(manifest)
            or contains_local_absolute_path(source_map)
        )
        for relative in safe_manifest_paths:
            if relative == "metadata/variable_dictionary.csv":
                continue
            path = root / relative
            if not path.is_file() or path.suffix not in {".csv", ".parquet"}:
                continue
            header = read_table(path, columns_only=True)
            for column in header.columns:
                expected_uses.setdefault(column, set()).add(relative)
            if contains_local_absolute_path(read_table(path)):
                tables_portable = False

        if columns_exact and dictionary["variable"].is_unique:
            observed_variables = set(dictionary["variable"])
            checks["variable_dictionary_coverage_exact"] = (
                observed_variables == set(expected_uses)
            )
            recorded_uses = {
                row.variable: set(row.tables.split(" | "))
                for row in dictionary.itertuples(index=False)
            }
            checks["variable_dictionary_table_uses_exact"] = (
                recorded_uses == expected_uses
            )
            required_text = dictionary[
                [
                    "variable",
                    "description",
                    "semantic_type",
                    "unit_or_scale",
                    "logical_dtype",
                    "unit_source",
                    "observed_storage_types",
                    "tables",
                ]
            ]
            checks["variable_dictionary_required_values_complete"] = not bool(
                required_text.apply(
                    lambda column: column.astype(str).str.strip().eq("")
                )
                .any()
                .any()
            )
            placeholder = re.compile(
                r"\b(?:varies|unknown|tbd)\b|see (?:the )?(?:table|field)",
                flags=re.IGNORECASE,
            )
            combined = dictionary[["description", "unit_or_scale"]].agg(
                " ".join, axis=1
            )
            checks["variable_dictionary_has_no_placeholders"] = not bool(
                combined.str.contains(placeholder).any()
            )
            context_sources = {
                "value": "row:unit",
                "return_level": "row:unit",
                "estimate": "row:metric",
                "standard_error": "row:metric",
                "observed": "row:check",
                "expected_or_tolerance": "row:check",
                "asset": "table_override",
                "pop65": "table_override",
                "exposed65": "table_override",
            }
            indexed = dictionary.set_index("variable")
            checks["variable_dictionary_context_units_declared"] = all(
                variable in indexed.index
                and indexed.at[variable, "unit_source"] == source
                for variable, source in context_sources.items()
            )
        else:
            for name in (
                "variable_dictionary_coverage_exact",
                "variable_dictionary_table_uses_exact",
                "variable_dictionary_required_values_complete",
                "variable_dictionary_has_no_placeholders",
                "variable_dictionary_context_units_declared",
            ):
                checks[name] = False

        checks["metadata_tables_contain_no_local_absolute_paths"] = tables_portable
        checks["package_version_is_portable"] = (
            version_info.get("portable_root") == "."
            and version_info.get("external_data_root_token")
            == "CHINA_TC_HEALTH_T9_DATA"
            and "active_path" not in version_info
        )

    forbidden_names = ("zhang_chen", "f33", "ipf_main", "candidate")
    checks["paper_paths_use_semantic_names"] = not any(
        token in str(path.relative_to(root)).lower()
        for path in root.rglob("*")
        for token in forbidden_names
    )

    historical = pd.read_csv(
        root / "historical/city_period_impacts_and_diagnostics.csv",
        dtype={"city_code": "string"},
    )
    checks["historical_city_rows_52"] = len(historical) == 52
    checks["historical_core_count_10"] = (
        int(historical["core_compound_mismatch"].sum()) == 10
    )

    city = pd.read_csv(
        root / "midcentury/city_metrics_by_climate_model.csv",
        dtype={"city_code": "string"},
    )
    region = pd.read_csv(
        root / "midcentury/marine_circle_metrics_by_climate_model.csv"
    )
    study = pd.read_csv(root / "midcentury/study_area_metrics_by_climate_model.csv")
    checks["midcentury_city_model_keys_unique"] = not city.duplicated(
        ["climate_model", "city_code"]
    ).any()
    checks["midcentury_region_model_keys_unique"] = not region.duplicated(
        ["climate_model", "macro_region"]
    ).any()

    additive = [
        "older_population_65plus_persons",
        "expected_annual_exposed_65plus_ge17p2_persons",
        "expected_annual_exposed_65plus_ge24p5_persons",
        "expected_annual_exposed_65plus_ge32p7_persons",
        "expected_annual_hospital_asset_loss_rmb_2020",
        "general_hospital_fixed_asset_rmb_2020",
        "general_hospital_physicians_2020",
    ]
    city_sum = city.groupby("climate_model", as_index=False)[additive].sum()
    region_sum = region.groupby("climate_model", as_index=False)[additive].sum()
    city_study = city_sum.merge(
        study[["climate_model", *additive]],
        on="climate_model",
        suffixes=("_city", "_study"),
        validate="one_to_one",
    )
    region_study = region_sum.merge(
        study[["climate_model", *additive]],
        on="climate_model",
        suffixes=("_region", "_study"),
        validate="one_to_one",
    )
    checks["city_to_study_area_closure"] = all(
        check_close(city_study[f"{name}_city"], city_study[f"{name}_study"])
        for name in additive
    )
    checks["region_to_study_area_closure"] = all(
        check_close(region_study[f"{name}_region"], region_study[f"{name}_study"])
        for name in additive
    )

    checks["city_exposure_lq_identity"] = check_close(
        city["exposure_location_quotient"],
        city["exposed_65plus_share"] / city["older_population_65plus_share"],
    )
    checks["city_loss_lq_identity"] = check_close(
        city["loss_location_quotient"],
        city["ead_loss_share"] / city["asset_share"],
    )
    checks["city_support_lq_identity"] = check_close(
        city["physician_support_location_quotient"],
        city["physicians_share"] / city["exposed_65plus_share"],
    )

    transitions = pd.read_csv(root / "comparison/city_transition_stability.csv")
    counts = transitions["transition_all_four_gcms"].value_counts().to_dict()
    checks["transition_counts_exact"] = counts == {
        "stable_non_core": 29,
        "persistent_core": 13,
        "new_core": 4,
        "climate_model_dependent": 4,
        "no_longer_core_in_all_four": 2,
    }
    checks["future_common_core_count_17"] = (
        int(transitions["future_core_all_four_gcms"].sum()) == 17
    )

    population_stability = pd.read_csv(
        root / "robustness/population_assumption_city_stability.csv",
        dtype={"city_code": "string"},
    )
    checks["cross_population_model_stable_count_12"] = (
        int(
            population_stability.groupby("city_code")[
                "core_compound_all_four_gcms"
            ]
            .all()
            .sum()
        )
        == 12
    )

    driver = pd.read_csv(root / "drivers/exposure_driver_effects_study_area.csv")
    driver_scale = max(float(driver["combined_change_persons"].abs().max()), 1.0)
    checks["driver_finite_difference_closure"] = (
        float(driver["finite_difference_closure_error"].abs().max()) / driver_scale
        < 1e-12
    )
    checks["driver_shapley_closure"] = (
        float(driver["shapley_closure_error"].abs().max()) / driver_scale < 1e-12
    )

    returns = pd.read_csv(root / "midcentury/return_period_metrics_by_catalogue.csv")
    checks["return_levels_monotonic"] = bool(
        returns.sort_values("return_period_year")
        .groupby(["climate_model", "variable"])["return_level_value"]
        .apply(lambda values: values.is_monotonic_increasing)
        .all()
    )
    oep = returns.loc[
        returns["variable"].eq("single_event_hospital_asset_loss")
    ]
    checks["strict_oep_label"] = bool(
        oep["curve_type"].eq("OEP_annual_max_single_event_loss").all()
    )

    package_qa = json.loads(
        (root / "qa/package_qa.json").read_text(encoding="utf-8")
    )
    checks["builder_qa_passed"] = bool(package_qa["all_pass"])
    checks["source_analysis_qa_passed"] = bool(
        pd.read_csv(root / "qa/source_analysis_checks.csv")["passed"].all()
    )

    return {
        "package": str(root),
        "checks": checks,
        "checks_passed": int(sum(checks.values())),
        "checks_total": len(checks),
        "all_pass": bool(all(checks.values())),
    }


def main() -> None:
    args = parse_args()
    report = validate(args.root)
    if args.report is not None:
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_pass"]:
        failed = [
            name for name, passed in report["checks"].items() if not passed
        ]
        raise SystemExit(f"Release validation failed: {failed}")


if __name__ == "__main__":
    main()
