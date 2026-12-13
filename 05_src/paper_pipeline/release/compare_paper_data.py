#!/usr/bin/env python3
"""Compare two validated paper-data releases table by table.

CSV files are normally byte-identical.  Parquet byte streams may differ across
Arrow builds even when their schemas and values are exactly equal, so Parquet
tables are compared after decoding as well as by SHA-256.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from release.validate_paper_data import sha256, validate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, keep_default_na=False)


def compare(reference: Path, candidate: Path) -> dict[str, object]:
    reference = reference.expanduser().resolve()
    candidate = candidate.expanduser().resolve()
    reference_validation = validate(reference)
    candidate_validation = validate(candidate)

    reference_manifest = pd.read_csv(reference / "metadata/table_manifest.csv")
    candidate_manifest = pd.read_csv(candidate / "metadata/table_manifest.csv")
    reference_paths = set(reference_manifest["package_file"])
    candidate_paths = set(candidate_manifest["package_file"])

    results: list[dict[str, object]] = []
    for relative in sorted(reference_paths & candidate_paths):
        left = reference / relative
        right = candidate / relative
        byte_equal = sha256(left) == sha256(right)
        semantic_equal = byte_equal
        difference = ""
        if not byte_equal or left.suffix == ".parquet":
            try:
                pd.testing.assert_frame_equal(
                    read_table(left),
                    read_table(right),
                    check_dtype=True,
                    check_exact=True,
                    check_like=False,
                )
                semantic_equal = True
            except AssertionError as error:
                semantic_equal = False
                difference = str(error).splitlines()[0]
        results.append(
            {
                "package_file": relative,
                "byte_equal": byte_equal,
                "semantic_equal": semantic_equal,
                "difference": difference,
            }
        )

    missing_from_candidate = sorted(reference_paths - candidate_paths)
    extra_in_candidate = sorted(candidate_paths - reference_paths)
    all_semantic_equal = (
        reference_validation["all_pass"]
        and candidate_validation["all_pass"]
        and not missing_from_candidate
        and not extra_in_candidate
        and all(row["semantic_equal"] for row in results)
    )
    return {
        "reference": str(reference),
        "candidate": str(candidate),
        "reference_validation_passed": reference_validation["all_pass"],
        "candidate_validation_passed": candidate_validation["all_pass"],
        "reference_tables": len(reference_paths),
        "candidate_tables": len(candidate_paths),
        "byte_identical_tables": sum(row["byte_equal"] for row in results),
        "semantically_identical_tables": sum(
            row["semantic_equal"] for row in results
        ),
        "missing_from_candidate": missing_from_candidate,
        "extra_in_candidate": extra_in_candidate,
        "table_results": results,
        "all_semantic_equal": bool(all_semantic_equal),
    }


def main() -> None:
    args = parse_args()
    report = compare(args.reference, args.candidate)
    if args.report is not None:
        output = args.report.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_semantic_equal"]:
        raise SystemExit("Paper-data releases differ")


if __name__ == "__main__":
    main()
