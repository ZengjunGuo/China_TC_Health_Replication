#!/usr/bin/env python3
"""Validate the registered Figure 7 data release without model inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = PROJECT_ROOT / "data/figures/scenarios"
FUTURE_MODELS = (
    "EC-Earth3P-HR",
    "CMCC-CM2-VHR4",
    "HadGEM3-GC31-HM",
    "CNRM-CM6-1-HR",
)
TYPE_COUNTS_BASELINE = {
    "低影响型": 22,
    "供给支撑型": 9,
    "人群暴露主导型": 6,
    "医院资产损失承压型": 0,
    "复合承压型": 15,
}
TYPE_COUNTS_MIDCENTURY = {
    "低影响型": 22,
    "供给支撑型": 2,
    "人群暴露主导型": 6,
    "医院资产损失承压型": 2,
    "复合承压型": 20,
}
REQUIRED_FILES = {
    "README.md",
    "city_typology.csv",
    "city_typology_by_climate_model.csv",
    "return_period_exposure.csv",
    "return_period_loss.csv",
    "source_provenance.csv",
    "figure7_metadata.json",
    "SHA256SUMS.txt",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksum_inventory(root: Path) -> tuple[dict[str, str], list[str]]:
    checksums: dict[str, str] = {}
    errors: list[str] = []
    path = root / "SHA256SUMS.txt"
    if not path.is_file():
        return {}, ["missing SHA256SUMS.txt"]
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            digest, relative = line.split("  ", 1)
        except ValueError:
            errors.append(f"SHA256SUMS.txt line {line_number}: invalid format")
            continue
        logical = PurePosixPath(relative)
        if (
            logical.is_absolute()
            or ".." in logical.parts
            or "." in logical.parts
            or relative != logical.as_posix()
        ):
            errors.append(f"SHA256SUMS.txt line {line_number}: unsafe path")
            continue
        if relative in checksums:
            errors.append(f"SHA256SUMS.txt: duplicate path {relative}")
            continue
        checksums[relative] = digest
    return checksums, errors


def classify(exposure_lq: float, loss_lq: float, support_lq: float) -> str:
    exposure_high = exposure_lq > 1.05
    loss_high = loss_lq > 1.05
    supply_constrained = support_lq < 0.95
    if not exposure_high and not loss_high:
        return "低影响型"
    if not supply_constrained:
        return "供给支撑型"
    if exposure_high and loss_high:
        return "复合承压型"
    if exposure_high:
        return "人群暴露主导型"
    return "医院资产损失承压型"


def validate(root: Path) -> dict[str, object]:
    root = root.resolve()
    checks: dict[str, bool] = {}
    details: list[str] = []

    checks["root_is_directory"] = root.is_dir()
    if not root.is_dir():
        return {
            "root": str(root),
            "checks": checks,
            "checks_passed": 0,
            "checks_total": 1,
            "all_pass": False,
            "details": ["release root is missing"],
        }

    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    checks["required_files_present"] = REQUIRED_FILES.issubset(actual_files)
    checks["no_symlinks"] = not any(path.is_symlink() for path in root.rglob("*"))

    inventory, inventory_errors = read_checksum_inventory(root)
    listed_files = set(inventory)
    expected_listed_files = actual_files - {"SHA256SUMS.txt"}
    checks["checksum_inventory_safe"] = not inventory_errors
    checks["checksum_inventory_exhaustive"] = listed_files == expected_listed_files
    mismatches = [
        relative
        for relative, expected in inventory.items()
        if not (root / relative).is_file() or sha256(root / relative) != expected
    ]
    checks["all_file_hashes_match"] = not mismatches
    details.extend(inventory_errors)
    if mismatches:
        details.append("checksum mismatches: " + ", ".join(mismatches))

    try:
        city = pd.read_csv(root / "city_typology.csv", dtype={"city_code": "string"})
        by_model = pd.read_csv(
            root / "city_typology_by_climate_model.csv",
            dtype={"city_code": "string"},
        )
        exposure = pd.read_csv(root / "return_period_exposure.csv")
        loss = pd.read_csv(root / "return_period_loss.csv")
        provenance = pd.read_csv(root / "source_provenance.csv")
        metadata = json.loads(
            (root / "figure7_metadata.json").read_text(encoding="utf-8")
        )
    except Exception as exc:
        checks["tables_readable"] = False
        details.append(f"table read failed: {exc}")
        return {
            "root": str(root),
            "checks": checks,
            "checks_passed": int(sum(checks.values())),
            "checks_total": len(checks),
            "all_pass": False,
            "details": details,
        }
    checks["tables_readable"] = True

    checks["city_sample_is_52_unique_cities"] = (
        len(city) == 52
        and city["city_code"].nunique() == 52
        and city["city_code"].str.fullmatch(r"\d{6}").all()
    )
    checks["four_model_city_table_is_complete"] = (
        len(by_model) == 208
        and by_model[["city_code", "climate_model"]].drop_duplicates().shape[0] == 208
        and set(by_model["climate_model"]) == set(FUTURE_MODELS)
    )

    baseline_counts = city["baseline_matching_type"].value_counts().to_dict()
    future_counts = city["midcentury_matching_type"].value_counts().to_dict()
    checks["baseline_type_counts_match"] = all(
        baseline_counts.get(name, 0) == count
        for name, count in TYPE_COUNTS_BASELINE.items()
    )
    checks["midcentury_type_counts_match"] = all(
        future_counts.get(name, 0) == count
        for name, count in TYPE_COUNTS_MIDCENTURY.items()
    )
    sanya = city.loc[city["city_name"].eq("三亚市")]
    checks["sanya_is_registered_20th_compound_city"] = (
        len(sanya) == 1
        and sanya.iloc[0]["midcentury_matching_type"] == "复合承压型"
        and np.isclose(
            sanya.iloc[0]["midcentury_loss_location_quotient"],
            1.062627,
            rtol=0,
            atol=5e-7,
        )
    )
    checks["type_change_count_and_labels_match"] = (
        int(city["matching_type_changed"].sum()) == 11
        and city.loc[
            ~city["matching_type_changed"], "matching_type_transition"
        ].eq("未变化").all()
    )

    reconstructed = city.apply(
        lambda row: classify(
            row["midcentury_exposure_location_quotient"],
            row["midcentury_loss_location_quotient"],
            row["midcentury_physician_support_location_quotient"],
        ),
        axis=1,
    )
    checks["midcentury_types_recompute_from_lq"] = reconstructed.equals(
        city["midcentury_matching_type"]
    )

    expected_rp = np.arange(2, 501)
    checks["return_period_rows_are_2_to_500"] = (
        np.array_equal(exposure["return_period_years"].to_numpy(), expected_rp)
        and np.array_equal(loss["return_period_years"].to_numpy(), expected_rp)
    )
    curve_columns = [
        "present_climate_baseline",
        *FUTURE_MODELS,
        "midcentury_four_model_mean",
        "midcentury_model_min",
        "midcentury_model_max",
    ]
    checks["all_curves_monotonic"] = all(
        np.all(np.diff(frame[column].to_numpy(float)) >= 0)
        for frame in (exposure, loss)
        for column in curve_columns
    )
    checks["future_curve_summary_closes"] = all(
        np.allclose(
            frame["midcentury_four_model_mean"],
            frame[list(FUTURE_MODELS)].mean(axis=1),
            rtol=1e-12,
            atol=1e-6,
        )
        and np.allclose(
            frame["midcentury_model_min"],
            frame[list(FUTURE_MODELS)].min(axis=1),
            rtol=1e-12,
            atol=1e-6,
        )
        and np.allclose(
            frame["midcentury_model_max"],
            frame[list(FUTURE_MODELS)].max(axis=1),
            rtol=1e-12,
            atol=1e-6,
        )
        for frame in (exposure, loss)
    )

    exp100 = exposure.loc[exposure["return_period_years"].eq(100)].iloc[0]
    loss100 = loss.loc[loss["return_period_years"].eq(100)].iloc[0]
    checks["manuscript_100year_nodes_match"] = (
        np.isclose(
            exp100["midcentury_four_model_mean"] / 1e4,
            8237.384788176696,
            rtol=0,
            atol=1e-8,
        )
        and np.isclose(
            loss100["present_climate_baseline"] / 1e8,
            11.853439253132443,
            rtol=0,
            atol=1e-10,
        )
        and np.isclose(
            loss100["midcentury_four_model_mean"] / 1e8,
            22.756978094714036,
            rtol=0,
            atol=1e-10,
        )
    )
    checks["source_paths_are_portable"] = (
        provenance["source_path"].map(
            lambda value: not str(value).startswith(("/", "~"))
            and "/Users/" not in str(value)
            and "/Volumes/" not in str(value)
        ).all()
    )
    checks["metadata_declares_d113_and_workbook_hash"] = (
        metadata.get("decision_id") == "D113"
        and metadata.get("ensemble_statistic") == "component_arithmetic_mean"
        and metadata.get("reference_workbook_sha256")
        == "0e703bcf68d4a0a6222d94bbbfae6d201fb4d7cf00faa4fd5778f9f52ff9848a"
    )

    checks = {name: bool(passed) for name, passed in checks.items()}
    return {
        "root": str(root),
        "checks": checks,
        "checks_passed": int(sum(checks.values())),
        "checks_total": len(checks),
        "all_pass": bool(all(checks.values())),
        "details": details,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = validate(args.root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
