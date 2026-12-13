#!/usr/bin/env python3
"""Validate the fixed Figure 3 table and, optionally, a rendered PNG."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = PROJECT_ROOT / "release/figure3_data"
EXPECTED_TABLE_SHA256 = (
    "5382ed09879f6ec7d902a43fdaddc58b0314d808e7aa61f84883b915d245f52b"
)
EXPECTED_PNG_SHA256 = (
    "6121cc63abcc415c5db60829d4e7519ff51e43a9fed68843e062a3562ace65be"
)
EXPECTED_PNG_SIZE = (6547, 1495)
TABLE_NAME = "annual_tc_medical_risk_2015_2024.csv"
EXPECTED_COLUMNS = [
    "year",
    "tc_event_count",
    "affected_city_count",
    "pop65_total",
    "pop65_exposed",
    "pop65_exposure_rate_percent",
    "loss_rmb_2020",
    "loss_rate_percent",
    "pop65_exposed_10k",
    "loss_100m_rmb_2020",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    return struct.unpack(">II", header[16:24])


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)


def validate(root: Path, rendered_png: Path | None) -> dict[str, object]:
    table = root / TABLE_NAME
    sums = root / "SHA256SUMS.txt"
    checks: dict[str, bool] = {
        "table_exists": table.is_file(),
        "checksum_manifest_exists": sums.is_file(),
    }
    if not all(checks.values()):
        return {"checks": checks, "passed": sum(checks.values()), "total": len(checks)}

    table_digest = sha256(table)
    manifest_line = sums.read_text(encoding="utf-8").strip()
    checks["table_sha256_expected"] = table_digest == EXPECTED_TABLE_SHA256
    checks["checksum_manifest_matches"] = manifest_line == (
        f"{table_digest}  {TABLE_NAME}"
    )

    with table.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        columns = reader.fieldnames or []
    checks["columns_exact"] = columns == EXPECTED_COLUMNS
    checks["years_exact"] = [int(row["year"]) for row in rows] == list(
        range(2015, 2025)
    )
    checks["counts_in_range"] = all(
        0 <= int(row["tc_event_count"]) <= 303
        and 0 <= int(row["affected_city_count"]) <= 52
        for row in rows
    )
    checks["exposure_rate_consistent"] = all(
        close(
            float(row["pop65_exposure_rate_percent"]),
            float(row["pop65_exposed"]) / float(row["pop65_total"]) * 100,
        )
        for row in rows
    )
    checks["display_units_consistent"] = all(
        close(float(row["pop65_exposed_10k"]), float(row["pop65_exposed"]) / 1e4)
        and close(
            float(row["loss_100m_rmb_2020"]),
            float(row["loss_rmb_2020"]) / 1e8,
        )
        for row in rows
    )

    if rendered_png is not None:
        checks["rendered_png_exists"] = rendered_png.is_file()
        if rendered_png.is_file():
            checks["rendered_png_sha256_expected"] = (
                sha256(rendered_png) == EXPECTED_PNG_SHA256
            )
            checks["rendered_png_dimensions_expected"] = (
                png_size(rendered_png) == EXPECTED_PNG_SIZE
            )

    return {
        "root": root.as_posix(),
        "rendered_png": rendered_png.as_posix() if rendered_png else None,
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
        "ok": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--rendered-png", type=Path)
    args = parser.parse_args()
    report = validate(args.root.resolve(), args.rendered_png)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
